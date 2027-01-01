"""Find and prepare analogue candidates of a hit, with every step counted.

:class:`CandidateWorkflow` is the one object a scientist calls. It chains tools
that already exist (library search, analogue enumeration, local property and
docking-input checks) so that everything that can be settled without paying for
it is settled first, every
candidate that leaves the chain is counted with a reason, and what a run would
do and cost can be read before anything is registered or paid for:

- :meth:`CandidateWorkflow.plan` runs the free steps (the library searches and
  the enumerations, in parallel), assembles the candidates, screens them locally
  for what the docking tool would reject and returns the candidates that would
  be docked, the stage counts and, when asked, a price estimate. It creates no
  ligand and no paid execution.
- :meth:`CandidateWorkflow.status` and :meth:`CandidateWorkflow.cancel` read and
  stop what the run has on the platform.
- :meth:`CandidateWorkflow.find_runs` lists the runs of a project, which is the
  way back to a run id that was not written down.

The run id is the one thing to keep. It is required, it is the session of the
client every step uses, and every platform step carries a name derived from it
and from the step's inputs. Calling again with the same run id and the same
inputs finds those executions and carries on from them, so a restarted kernel
repeats nothing and pays for nothing twice. There is no state file: the platform
is the only memory.

The workflow confirms one kind of execution: the docking of the candidates that
were chosen. It never confirms a library search or an enumeration, whatever the
platform asks for one, and it never relies on what such a step is priced at
today: a search or an enumeration the platform parks as a quote is cancelled
and refused instead. Both are created with an approve amount of 0, so one that
becomes priced is parked as a quote and is not confirmed by the platform under
the approval rules of the organization, outside the cost limit.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent import futures
import copy
from dataclasses import dataclass
from datetime import datetime
import logging
import math
import os
import threading
import time
from typing import Any, Literal, get_args

from beartype.roar import BeartypeException
import httpx
import numpy as np
import pandas as pd

from deeporigin import auth
from deeporigin.drug_discovery.candidate_pool import (
    DEFAULT_PROPERTY_FILTERS,
    StageCount,
    _AmbiguousCore,
    assemble_candidates,
    attachment_sites,
    checked_core,
    checked_exclude,
    checked_filters,
    checked_shares,
    enumeration_to_candidates,
    search_hits_to_candidates,
)
from deeporigin.drug_discovery.candidate_selection import PropertyFilter
from deeporigin.drug_discovery.constrained_docking import ConstrainedDocking
from deeporigin.drug_discovery.docking_prescreen import screen_for_docking
from deeporigin.drug_discovery.enumerator import Enumerator
from deeporigin.drug_discovery.ligand_search import LigandSearch
from deeporigin.drug_discovery.run_identity import (
    EXECUTION_STEP_DOCK,
    EXECUTION_STEP_ENUM,
    EXECUTION_STEP_SEARCH,
    _awaiting_quote,
    execution_name,
    list_run_executions,
    list_runs,
    select_execution,
    validate_run_id,
)
from deeporigin.drug_discovery.sharded_docking import (
    CostLedger,
    DockingSettings,
    plan_shards,
    read_scores,
    sync_inputs,
)
from deeporigin.drug_discovery.structures.ligand import Ligand, LigandSet
from deeporigin.drug_discovery.structures.pocket import Pocket
from deeporigin.drug_discovery.structures.protein import Protein
from deeporigin.exceptions import (
    ApprovalError,
    DeepOriginException,
    PlatformRestrictionError,
    RegistrationError,
    RunMismatchError,
    StageError,
    TokenExpiryError,
    WorkflowError,
)
from deeporigin.platform.client import DeepOriginClient
from deeporigin.platform.constants import (
    TERMINAL_STATES,
    TOOL_KEYS_AND_VERSIONS,
    is_success_status,
    normalize_platform_status,
)
from deeporigin.utils.constants import (
    CANDIDATE_BUDGET_MAX,
    CANDIDATE_MAX_SEED,
    CANDIDATE_REASON_BELOW_BUDGET,
    CANDIDATE_REASON_DUPLICATE,
    CANDIDATE_REASON_EXECUTION_FAILED,
    CANDIDATE_REASON_NO_POSE,
    CANDIDATE_STAGES,
    CANDIDATE_STRUCTURE_KEY_COLUMN,
    CANDIDATE_TABLE_DTYPES,
    DATA_PLATFORM_INGESTION_TIMEOUT_SECONDS,
    ENUMERATOR_MMP_JOB_TYPES,
    ENUMERATOR_RADIUS_MIN,
    LIGAND_SEARCH_CAPPED_LIBRARIES,
    LIGAND_SEARCH_CAPPED_LIMIT_MAX,
    LIGAND_SEARCH_DEFAULT_LIBRARIES,
    LIGAND_SEARCH_DEFAULT_LIMIT,
    LIGAND_SEARCH_DEFAULT_THRESHOLD,
    LIGAND_SEARCH_FINGERPRINTS,
)

__all__ = [
    "DEFAULT_PROPERTY_FILTERS",
    "ApprovalError",
    "CandidateWorkflow",
    "DockingSettings",
    "EnumerationSettings",
    "RegistrationError",
    "RunLimits",
    "RunMismatchError",
    "SearchSettings",
    "StageCount",
    "StageError",
    "TokenExpiryError",
    "WorkflowError",
    "WorkflowPlan",
    "WorkflowStatus",
]

logger = logging.getLogger(__name__)

(
    _STAGE_DECOMPOSE,
    _STAGE_SEARCH,
    _STAGE_ENUMERATE,
    _STAGE_ASSEMBLE,
    _STAGE_PRESCREEN,
    _STAGE_REGISTER,
    _STAGE_DOCK,
    _STAGE_RANK,
    _STAGE_ANNOTATE,
) = CANDIDATE_STAGES

_GOT = ", got "
_STATE_NOT_STARTED = "not_started"
_STATE_AWAITING_APPROVAL = "awaiting_approval"
_STATE_RUNNING = "running"
_STATE_FINISHED = "finished"

RANKING_BASIS = "pose_score (higher is better); no trained model is applied"
"""What the candidates are ranked on, as reported by :class:`WorkflowStatus`."""

_BASIS_CALLER = "caller unit price"
_BASIS_PROBE = "probe quote"
_BASIS_PROBE_ZERO = "probe quote read 0"
_BASIS_UNAVAILABLE = "unavailable"

_QUOTED = "Quoted"
_FAILED = "Failed"
_CANCELLED = "Cancelled"
_FAILED_QUOTATION = "FailedQuotation"
_INSUFFICIENT_FUNDS = "InsufficientFunds"
_ENDED_ATTEMPT = frozenset({_FAILED, _FAILED_QUOTATION, _INSUFFICIENT_FUNDS})
"""Statuses of a step that used up an attempt.

A resume adopts none of them, so an execution that ended in one of them is work
that will not come back and has to be made again. ``Cancelled`` is not one of
them: a caller who cancels a run and plans it again starts with every attempt
open.
"""
_NOT_LIVE = _ENDED_ATTEMPT | {_CANCELLED}
"""Statuses of an execution that no longer stands for work of the run."""
_CANCELLABLE_STATES = frozenset(
    {
        "Created",
        _QUOTED,
        "Queued",
        "Running",
        "Suspended",
        "Finishing",
        "PendingCallback",
    }
)
"""Statuses of an execution that the platform still accepts a cancel for."""
_HTTP_CONFLICT = 409

_COL_NAME = "name"
_COL_EXECUTION_ID = "execution_id"
_COL_STATUS = "status"
_COL_QUOTE = "quote"
_COL_STEP = "step"
_COL_INDEX = "index"
_COL_HASH = "hash"
_COL_STATUS_REASON = "status_reason"
_COL_LIGAND_ID = "ligand_id"
_COL_CONSTRAINED = "constrained"

_COL_SMILES = "smiles"
_COL_LIBRARY = "library"
"""Column of a search result naming the library each hit came from."""
_DROPPED_COLUMNS = (_COL_SMILES, "source", "stage", "reason", "detail")
_TOOL_VERSION = "tool_version"
_EXECUTION_ID = "executionId"
_SEED = "seed"
_TARGET_COUNT = "target_count"
_WAIT_SLICE_SECONDS = 60.0
_COLLECT_SLICE_SECONDS = 0.2
_SOURCE_SEARCH_PREFIX = "search:"
_SOURCE_ENUM_PREFIX = "enum:"
_DEFAULT_FINAL_SIZE = 100
_FILTERED_WARNING_FRACTION = 0.5
"""The share of the rows entering the assembly that its checks may remove before a warning."""
_NOT_A_REJECTION = frozenset(
    {CANDIDATE_REASON_DUPLICATE, CANDIDATE_REASON_BELOW_BUDGET}
)
"""Why a row leaves the assembly without being rejected: it repeats another row, or it is cut to the budget."""
CoreFormat = Literal["smarts", "smiles"]
"""How the core is written: SMARTS or SMILES."""
CoreScope = Literal["enumeration", "all"]
"""Which candidates the fixed core applies to."""
_FORMATS = get_args(CoreFormat)
_SCOPES = get_args(CoreScope)

_LIGAND_SEARCH_VERSION = TOOL_KEYS_AND_VERSIONS["ligand_search"][_TOOL_VERSION]
_ENUMERATOR_VERSION = TOOL_KEYS_AND_VERSIONS["enumerator"][_TOOL_VERSION]
_DOCKING_PASSED_SETTINGS = (
    "effort",
    "constraint_energy",
    "batch_size",
    _TOOL_VERSION,
    "mcs_smarts",
    "mcs_smiles",
)
"""Docking settings handed to the docking object of the price probe when they are set."""


# -- argument checks -------------------------------------------------------------


def _plain_int(
    name: str,
    value: Any,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
    optional: bool = False,
) -> int | None:
    """Return a whole number as a plain ``int`` after a range check.

    NumPy integers are accepted and converted, because the tool classes refuse
    them; a ``bool`` is not a number here.

    Args:
        name: The argument name, for the error message.
        value: The value to check.
        minimum: The smallest accepted value, or ``None``.
        maximum: The largest accepted value, or ``None``.
        optional: Whether ``None`` is accepted.

    Returns:
        The value as an ``int``, or ``None`` when ``optional`` and ``value`` is
        ``None``.

    Raises:
        ValueError: If the value is not a whole number or is out of range.
    """
    if value is None and optional:
        return None
    if isinstance(value, bool) or not isinstance(value, int | np.integer):
        raise ValueError(f"{name} must be a whole number, got {value!r}")
    number = int(value)
    if (minimum is not None and number < minimum) or (
        maximum is not None and number > maximum
    ):
        bounds = " and ".join(
            text
            for text in (
                None if minimum is None else f"at least {minimum}",
                None if maximum is None else f"at most {maximum}",
            )
            if text is not None
        )
        raise ValueError(f"{name} must be {bounds}{_GOT}{number}")
    return number


def _finite_number(name: str, value: Any, *, positive: bool = False) -> float:
    """Return a finite number as a ``float`` after a range check.

    Args:
        name: The argument name, for the error message.
        value: The value to check.
        positive: Whether the number must be greater than zero (otherwise it
            must not be negative).

    Returns:
        The value as a ``float``.

    Raises:
        ValueError: If the value is not a finite number or is out of range.
    """
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float | np.number)
        or not math.isfinite(value)
    ):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    number = float(value)
    if number <= 0 if positive else number < 0:
        raise ValueError(
            f"{name} must be {'greater than' if positive else 'at least'} zero, got {number}"
        )
    return number


class _ModeNumbers(dict[str, float]):
    """Mode to number, refusing every write but otherwise a plain dictionary.

    A :class:`types.MappingProxyType` is read-only too, but neither it nor a
    settings object that holds one can be copied, pickled or walked by
    :func:`dataclasses.asdict`. This mapping refuses every write and keeps all
    of those, and it can be hashed, so the settings that hold it can be too.
    """

    __slots__ = ()

    def _refuse(self, *args: object, **kwargs: object) -> None:
        """Refuse a write.

        Raises:
            TypeError: Always, because the numbers are read-only.
        """
        raise TypeError("the numbers of a mode mapping are read-only.")

    __setitem__ = _refuse
    __delitem__ = _refuse
    __ior__ = _refuse
    clear = _refuse
    pop = _refuse
    popitem = _refuse
    setdefault = _refuse
    update = _refuse

    def __reduce__(self) -> tuple[type[_ModeNumbers], tuple[dict[str, float]]]:
        """Return how to rebuild the mapping, so copying and pickling work.

        Returns:
            The class and its argument.
        """
        return (type(self), (dict(self),))

    def __hash__(self) -> int:  # type: ignore[override]
        """Hash what equality compares, the modes with their numbers, in any order.

        Returns:
            The hash.
        """
        return hash(frozenset(self.items()))


def _mode_numbers(
    name: str, value: Any, modes: Sequence[str]
) -> float | Mapping[str, float]:
    """Return a cutoff that holds for every mode, or one cutoff per mode.

    Args:
        name: The argument name, for the error message.
        value: A number, or a mapping of mode to number.
        modes: The modes the mapping must name, each exactly once.

    Returns:
        The number, or a read-only mapping of every mode to its number.

    Raises:
        ValueError: If a value is not a finite number, or the mapping does not
            name every mode.
    """
    if not isinstance(value, Mapping):
        return _finite_number(name, value)
    if set(value) != set(modes):
        raise ValueError(
            f"{name} as a mapping must name every mode of search.modes once, "
            f"{sorted(modes)}{_GOT}{sorted(value, key=str)}"
        )
    return _ModeNumbers(
        {mode: _finite_number(f"{name}[{mode!r}]", value[mode]) for mode in modes}
    )


def _optional_text(name: str, value: Any) -> str | None:
    """Return ``value`` when it is ``None`` or a non-empty string.

    Args:
        name: The argument name, for the error message.
        value: The value to check.

    Returns:
        The value.

    Raises:
        ValueError: If it is neither ``None`` nor a non-empty string.
    """
    if value is not None and (not isinstance(value, str) or not value.strip()):
        raise ValueError(f"{name} must be a non-empty string or None, got {value!r}")
    return value


def _text_tuple(name: str, value: Any) -> tuple[str, ...]:
    """Return a list or tuple of strings as a tuple.

    Args:
        name: The argument name, for the error message.
        value: A list or tuple of strings.

    Returns:
        The strings as a tuple.

    Raises:
        ValueError: If ``value`` is a bare string, not a list or tuple, or has a
            member that is not a string.
    """
    if isinstance(value, str) or not isinstance(value, list | tuple):
        raise ValueError(f"{name} must be a list or tuple of strings, got {value!r}")
    if not all(isinstance(item, str) for item in value):
        raise ValueError(f"{name} must hold strings only, got {value!r}")
    return tuple(value)


def _checked_mapping(name: str, value: Any) -> Mapping[str, Any] | None:
    """Return a mapping argument, or ``None``.

    Args:
        name: The argument name, for the error message.
        value: The value to check.

    Returns:
        The value.

    Raises:
        ValueError: If it is neither ``None`` nor a mapping. Every argument of a
            workflow is refused with a ``ValueError`` that names it, so the type
            is checked before anything reads the value.
    """
    if value is not None and not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping or None{_GOT}{value!r}")
    return value


def _checked_iterable(name: str, value: Any) -> Any:
    """Return an argument that can be iterated over, or ``None``.

    Args:
        name: The argument name, for the error message.
        value: The value to check.

    Returns:
        The value, which may be an iterator and is therefore not read here.

    Raises:
        ValueError: If it is neither ``None`` nor iterable.
    """
    if value is not None and not isinstance(value, Iterable):
        raise ValueError(f"{name} must be an iterable or None{_GOT}{value!r}")
    return value


# -- settings --------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class SearchSettings:
    """How the hit is searched for in the compound libraries.

    One search is made per mode over the libraries that score by fingerprint,
    and one more over the libraries that search by their own method, which take
    neither a mode nor a cutoff. The results are merged and de-duplicated when
    the candidates are assembled.

    Attributes:
        modes: The similarity methods to search with, a non-empty subset of
            ``ECFP4`` and ``MCS``. One execution per mode, for the libraries
            that are scored by a fingerprint.
        libraries: The libraries to search. Including ``onepot`` sends the
            structure of the hit to a third party, so it is never added for
            you; it is searched once, whatever the modes are, and its rows are
            labelled with the library rather than with a mode.
        limit: The most hits one search returns, from 1 to 100,000. The search
            of ``onepot`` is held to 1,000, the most it accepts on its own.
        threshold: The lowest similarity score a hit may have, from 0 to 1. One
            number holds for every mode; a mapping of mode to number gives each
            mode its own cutoff and must name every mode of ``modes``, because
            what counts as similar differs between the methods.
        tool_version: The search tool version, or ``None`` for the SDK's pin.
        timeout_seconds: How long to wait for one free step to finish. It bounds
            the wait for a search and for an enumeration that is already
            running. A new enumeration is created with one request that returns
            when the enumeration is done, so this setting does not bound it: the
            SDK's own limit for creating a tool execution, 600 seconds, does.
            The step keeps running on the platform when a wait runs out, and
            the next call picks it up.
    """

    modes: tuple[str, ...] = ("ECFP4", "MCS")
    libraries: tuple[str, ...] = LIGAND_SEARCH_DEFAULT_LIBRARIES
    limit: int = LIGAND_SEARCH_DEFAULT_LIMIT
    threshold: float | Mapping[str, float] = LIGAND_SEARCH_DEFAULT_THRESHOLD
    tool_version: str | None = None
    timeout_seconds: float = 3600.0

    def __post_init__(self) -> None:
        """Check the fields that need no search object and normalise the types.

        Raises:
            ValueError: If a field is not valid. The limit and the threshold, and
                whether a library is one the tool knows, are checked by the
                search object when the workflow is built.
        """
        modes = _text_tuple("search.modes", self.modes)
        unknown = sorted(set(modes) - LIGAND_SEARCH_FINGERPRINTS)
        if not modes or unknown or len(set(modes)) != len(modes):
            raise ValueError(
                "search.modes must name each of "
                f"{sorted(LIGAND_SEARCH_FINGERPRINTS)} at most once and at least "
                f"one of them, got {list(modes)}"
            )
        object.__setattr__(self, "modes", modes)
        libraries = _text_tuple("search.libraries", self.libraries)
        if not libraries:
            raise ValueError("search.libraries must name at least one library")
        object.__setattr__(self, "libraries", libraries)
        object.__setattr__(self, "limit", _plain_int("search.limit", self.limit))
        object.__setattr__(
            self,
            "threshold",
            _mode_numbers("search.threshold", self.threshold, modes),
        )
        _optional_text("search.tool_version", self.tool_version)
        object.__setattr__(
            self,
            "timeout_seconds",
            _finite_number(
                "search.timeout_seconds", self.timeout_seconds, positive=True
            ),
        )

    def threshold_for(self, mode: str) -> float:
        """Return the lowest similarity score a hit of one mode may have.

        Args:
            mode: One of ``modes``.

        Returns:
            The cutoff of that mode, which is ``threshold`` itself unless a
            cutoff per mode was given.
        """
        if isinstance(self.threshold, Mapping):
            return self.threshold[mode]
        return self.threshold


@dataclass(frozen=True, kw_only=True)
class EnumerationSettings:
    """How analogues of the hit are enumerated, one execution per site.

    There is no wait of its own here. A new enumeration is created with one
    request that returns when it is done, which the SDK's limit for creating a
    tool execution (600 seconds) bounds and
    :attr:`SearchSettings.timeout_seconds` does not; an enumeration that is
    already running is waited for up to that setting.

    Attributes:
        enabled: Whether to enumerate at all. ``False`` skips the stage: no site
            is sent to the tool, and because no enumerator is built, the ranges
            of the fields below are not checked either.
        job_type: The enumeration mode, ``ANALOGUE`` or ``SCAFFOLD``.
        target_count: The number of products to ask for per site, from 1 to
            10,000, or ``None`` to send nothing and leave the tool's own limit
            in place. A site returns that many whenever the tool finds that
            many distinct products, and the stage carries a ``capped`` note
            when it found more and dropped the surplus (with ``None`` that is
            the tool's own limit, and the warning says so). A site that comes back
            with fewer ran out of products within the tool's search, and the
            stage carries a ``below_target`` note instead. With ``None`` there
            is no count to compare an answer with, so no ``below_target`` note
            can appear.
        seed: The sampling seed of the enumeration, or ``None`` to send nothing
            and let the tool choose one, which it derives from the execution.
            The workflow's own ``seed`` does not reach the tool: set this one to
            have a site sample the same products under another run id.
        radius: The environment radius of the enumeration, from 1 to 5.
        max_fragment_size: The most heavy atoms in an added fragment, from 1 to 15.
        max_parallel_sites: How many sites are enumerated at once. The service
            takes one request at a time, so the default is 1.
        tool_version: The enumerator tool version, or ``None`` for the SDK's pin.
    """

    enabled: bool = True
    job_type: str = "ANALOGUE"
    target_count: int | None = None
    seed: int | None = None
    radius: int = ENUMERATOR_RADIUS_MIN
    max_fragment_size: int = 10
    max_parallel_sites: int = 1
    tool_version: str | None = None

    def __post_init__(self) -> None:
        """Check the fields that need no enumerator object and normalise the types.

        Raises:
            ValueError: If a field is not valid. The ranges of the target count,
                the seed, the radius and the fragment size are checked by the
                enumerator object when the workflow is built, which happens only
                when the stage is enabled.
        """
        if not isinstance(self.enabled, bool):
            raise ValueError(
                f"enumeration.enabled must be a bool, got {self.enabled!r}"
            )
        if (
            not isinstance(self.job_type, str)
            or self.job_type not in ENUMERATOR_MMP_JOB_TYPES
        ):
            raise ValueError(
                f"enumeration.job_type must be one of "
                f"{sorted(ENUMERATOR_MMP_JOB_TYPES)}{_GOT}{self.job_type!r}"
            )
        for name in (_TARGET_COUNT, _SEED):
            object.__setattr__(
                self,
                name,
                _plain_int(f"enumeration.{name}", getattr(self, name), optional=True),
            )
        for name in ("radius", "max_fragment_size"):
            object.__setattr__(
                self,
                name,
                _plain_int(f"enumeration.{name}", getattr(self, name)),
            )
        object.__setattr__(
            self,
            "max_parallel_sites",
            _plain_int(
                "enumeration.max_parallel_sites", self.max_parallel_sites, minimum=1
            ),
        )
        _optional_text("enumeration.tool_version", self.tool_version)


@dataclass(frozen=True, kw_only=True)
class RunLimits:
    """Time and attempt limits of a run.

    Attributes:
        ingestion_timeout_seconds: How long to wait for the platform to finish
            storing the rows of a docking execution, which is the step whose
            results are read back from a table. A search and an enumeration
            carry their results with the execution, so they do not wait for
            this and raising it does not lengthen a plan.
        max_free_step_attempts: How many executions of a search or an
            enumeration may end without a result before it stops: 2 means one
            re-create. Every status a resume never adopts counts (the execution
            failed, its quotation failed or it ran out of funds); one that was
            cancelled does not. The count is read from the platform, so it holds
            across a restart.
        token_margin_seconds: A step is not started when the access token expires
            within this many seconds of the time it needs.
        min_token_seconds_at_start: The time the access token must still be valid
            for when a run starts.
        poll_interval_seconds: Seconds between status checks while waiting.
    """

    ingestion_timeout_seconds: float = DATA_PLATFORM_INGESTION_TIMEOUT_SECONDS
    max_free_step_attempts: int = 2
    token_margin_seconds: float = 900.0
    min_token_seconds_at_start: float = 7_200.0
    poll_interval_seconds: float = 5.0

    def __post_init__(self) -> None:
        """Check every field and normalise the types.

        Raises:
            ValueError: If a field is not a number in its range.
        """
        object.__setattr__(
            self,
            "max_free_step_attempts",
            _plain_int(
                "limits.max_free_step_attempts", self.max_free_step_attempts, minimum=1
            ),
        )
        for name, positive in (
            ("ingestion_timeout_seconds", True),
            ("poll_interval_seconds", True),
            ("token_margin_seconds", False),
            ("min_token_seconds_at_start", False),
        ):
            object.__setattr__(
                self,
                name,
                _finite_number(
                    f"limits.{name}", getattr(self, name), positive=positive
                ),
            )


# -- results ---------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class WorkflowPlan:
    """What a run would do, and what it would cost, without having done any of it.

    Attributes:
        run_id: The run id.
        sites: Site label to the atom indices of the hit that were sent to the
            enumeration.
        stages: The stage counts so far (``decompose``, ``search``,
            ``enumerate``, ``assemble`` and ``prescreen``).
        candidates: The candidates that a run would register and dock, best
            first. ``budget`` is an upper bound on their number: the local
            docking-input screen can remove a few after the cut.
        n_shards: How many docking executions those candidates would make.
        estimated_cost: An estimate of what docking them would cost, or ``None``
            when no price source was given or the probe read no price.
        estimate_basis: Where the estimate comes from: ``caller unit price``,
            ``probe quote`` or ``unavailable`` (or a note that the probe read 0).
        warnings: Things to know before running: capped enumerations,
            candidates removed by the local screen, a third-party library.
    """

    run_id: str
    sites: Mapping[str, tuple[int, ...]]
    stages: tuple[StageCount, ...]
    candidates: pd.DataFrame
    n_shards: int
    estimated_cost: float | None
    estimate_basis: str
    warnings: tuple[str, ...]


@dataclass(frozen=True, eq=False)
class WorkflowStatus:
    """What the platform shows about a run.

    Everything here is derived from the executions the run has on the platform
    (and, for a deep status, from the results they produced). Reading it creates
    nothing.

    Attributes:
        run_id: The run id.
        state: ``not_started`` (the run has no execution), ``running`` (an
            execution has not finished), ``awaiting_approval`` (a docking
            execution is parked as a quote and nothing runs) or ``finished``
            (every execution has ended, whether it completed, failed or was
            cancelled: the executions alone cannot say why, so look at the stage
            counts and at ``has_gaps``).
        stages: The stage counts this instance knows of.
        committed_cost: The total of the docking quotes that were confirmed.
        quoted_cost: The total of the docking quotes that are parked and not
            confirmed.
        max_cost: The spending cap of the last run started on this instance, or
            ``None``.
        has_gaps: Whether any candidate ended without a docking score, or
            ``None`` until a deep status or a run established it.
        free_docked: How many scored candidates the tool docked without the
            constraint, or ``None`` until known.
        executions: The run's executions as the platform lists them.
        ranking_basis: What candidates are ranked on.
        notes: Remarks: duplicate executions, executions that cannot be
            cancelled, a search or an enumeration the platform left parked as a
            quote, an unknown token expiry.
    """

    run_id: str
    state: str
    stages: tuple[StageCount, ...]
    committed_cost: float
    quoted_cost: float
    max_cost: float | None
    has_gaps: bool | None
    free_docked: int | None
    executions: pd.DataFrame
    ranking_basis: str = RANKING_BASIS
    notes: tuple[str, ...] = ()


# -- the token guard -------------------------------------------------------------


class _TokenGuard:
    """Stops new work when the access token is about to expire.

    The client reads its token once and never refreshes it, and every request is
    refused once it has expired, so a long run would otherwise fail half way. The
    token is read (not verified) for its expiry time. A token of another shape has
    no readable expiry: that is warned about once and the guard does nothing.
    """

    def __init__(
        self,
        client: DeepOriginClient,
        *,
        margin_seconds: float,
        min_start_seconds: float,
    ) -> None:
        """Remember the client and the limits.

        Args:
            client: The client whose token is watched.
            margin_seconds: The safety margin added to every requirement.
            min_start_seconds: The time the token must still be valid for when a
                run starts.
        """
        self._client = client
        self.margin_seconds = margin_seconds
        self.min_start_seconds = min_start_seconds
        self._warned = False
        self._lock = threading.Lock()

    def seconds_left(self) -> float | None:
        """Return the seconds until the token expires.

        Returns:
            The seconds left (negative when it has expired), or ``None`` when the
            token has no readable expiry.
        """
        try:
            expiry = auth.decode_access_token(self._client.token)["exp"]
            return float(expiry) - time.time()
        except Exception:
            with self._lock:
                first = not self._warned
                self._warned = True
            if first:
                logger.warning(
                    "the access token has no readable expiry time, so the token "
                    "check is off: a token that expires during a run stops it with "
                    "a platform error instead of an early, resumable one"
                )
            return None

    def check(self, required: float = 0.0) -> None:
        """Raise when the token will not last for what is about to be done.

        Args:
            required: The seconds the next step needs, without the margin.

        Raises:
            TokenExpiryError: If the token expires within ``required`` plus the
                margin.
        """
        left = self.seconds_left()
        if left is None or left >= required + self.margin_seconds:
            return
        raise TokenExpiryError(
            f"The access token expires in {max(left, 0.0):.0f} s, which is less "
            f"than the {required + self.margin_seconds:.0f} s this step needs "
            f"(including a safety margin of {self.margin_seconds:.0f} s).",
            seconds_left=left,
            required=required,
            fix=(
                "Get a new token, build a new client and call again with the same "
                "run id. Executions that were already created keep running on the "
                "platform and are picked up again."
            ),
        )


# -- the run client --------------------------------------------------------------

_COPIED_CLIENT_SETTINGS = (
    "max_retries",
    "retry_backoff_factor",
    "max_retry_delay",
    "record",
    "tag",
    "billing_tag",
)


def _reported(failed: list[BaseException]) -> BaseException:
    """Choose the error that a wait reports when several workers failed in it.

    A platform restriction goes first, because it names a limit that the caller
    has to change and that another call would meet again. An error that only
    says the workers were stopped goes last. Among the rest the worker that was
    submitted first reports. The errors that are not reported are logged, so
    that none of them goes unseen.

    Args:
        failed: The errors of the workers that failed, in the order the workers
            were submitted.

    Returns:
        The error to raise.
    """
    chosen = min(
        failed,
        key=lambda error: (
            not isinstance(error, PlatformRestrictionError),
            isinstance(error, _Stopped),
        ),
    )
    for error in failed:
        if error is not chosen and not isinstance(error, _Stopped):
            logger.warning(
                "another worker failed in the same wait: %s: %s",
                type(error).__name__,
                error,
            )
    return chosen


# The registry that the client class keeps looks a client up and stores a new one
# in two steps without a lock, so two threads that build workflows for one run id
# at the same moment could each make a client of their own, and the registry would
# keep only one of them. One thread at a time builds the client of a run, so that
# every workflow of a run id shares one client.
_RUN_CLIENTS = threading.Lock()


def _reset_run_clients_lock_in_child() -> None:
    """Give a forked child a fresh lock.

    A lock that another thread holds at the moment of ``fork()`` stays locked in
    the child, where nothing can release it, so the first workflow the child
    built would wait for it for ever.
    """
    global _RUN_CLIENTS
    _RUN_CLIENTS = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_run_clients_lock_in_child)


def _build_run_client(
    base: DeepOriginClient, *, run_id: str, project_id: str
) -> DeepOriginClient:
    """Build the one client every step of the run uses.

    Its session is the run id, so every execution it creates carries the run id
    and can be found again. The client is a singleton keyed by its credentials,
    application and session, and it ignores the other arguments when it already
    exists, so the timeout and the retry settings of the caller's client are
    assigned after it is built, not passed. The project is not part of the key,
    so it is checked first, and a client of another project is left as it is. One
    thread at a time builds a run's client, because the registry of the client
    class does not guard its look-up.

    Args:
        base: The caller's client.
        run_id: The run id, used as the session.
        project_id: The project the run works in.

    Returns:
        The run's client.

    Raises:
        RunMismatchError: If a client with this session already exists for
            another project.
    """
    with _RUN_CLIENTS:
        run_client = DeepOriginClient(
            base_url=base.base_url,
            token=base.token,
            org_key=base._org_key,
            project_id=project_id,
            max_retries=base.max_retries,
            retry_backoff_factor=base.retry_backoff_factor,
            max_retry_delay=base.max_retry_delay,
            record=base.record,
            tag=base.tag,
            billing_tag=base.billing_tag,
            _app=base._app,
            _session=run_id,
            _visibility=base._visibility,
        )
        if run_client.project_id != project_id:
            raise RunMismatchError(
                "this run id is already in use for another project in this session: "
                f"it is bound to project {run_client.project_id!r}, not {project_id!r}.",
                fix="Use a new run id for a run in another project.",
            )
        run_client._client.timeout = base._client.timeout
        for name in _COPIED_CLIENT_SETTINGS:
            setattr(run_client, name, getattr(base, name))
    return run_client


# -- free steps ------------------------------------------------------------------


@dataclass(frozen=True)
class _Read:
    """The results of a free step.

    Attributes:
        frame: The rows the step produced.
        cap_hit: Whether the tool reported its result as cut short, or ``None``.
    """

    frame: pd.DataFrame
    cap_hit: bool | None


@dataclass(frozen=True)
class _FreeStep:
    """One search or enumeration, ready to be found or created.

    Attributes:
        kind: The step (``search`` or ``enum``).
        index: The position within the step (the mode, or the site label).
        label: The name the step is reported under (the mode as the caller wrote
            it, or the site label).
        name: The execution name.
        digest: The hash of the inputs, as in the name.
        create: Creates the execution. Returns its DTO and, when creating it also
            read its results, those results.
        read: Reads the results of a completed execution from its DTO.
    """

    kind: str
    index: str
    label: str
    name: str
    digest: str
    create: Callable[[], tuple[dict[str, Any], _Read | None]]
    read: Callable[[dict[str, Any]], _Read]


@dataclass(frozen=True)
class _StepOutcome:
    """How a free step ended.

    Attributes:
        step: The step.
        result: Its results, or ``None`` when it failed for good.
        adopted: Whether an execution that already existed was used.
        failures: Why the step failed for good, one line per execution.
        execution_id: The execution the results were read from, or ``None`` when
            the step failed for good.
    """

    step: _FreeStep
    result: _Read | None
    adopted: bool
    failures: tuple[str, ...] = ()
    execution_id: str | None = None


@dataclass
class _Slot:
    """A free step that is being carried out.

    Attributes:
        step: The step.
        dto: The execution found or created, or ``None`` when no attempt is left.
        preread: Results read while creating the execution, if any.
        attempts_left: How many executions may still be created for the step.
        adopted: Whether the first execution was found, not created.
    """

    step: _FreeStep
    dto: dict[str, Any] | None
    preread: _Read | None
    attempts_left: int
    adopted: bool


class _Stopped(Exception):
    """A worker saw the stop flag and left: not an error."""


def _reason_text(status_reason: Any) -> str:
    """Write a status reason on one line.

    Args:
        status_reason: The platform's ``statusReason``: a dictionary, text or
            ``None``.

    Returns:
        Its message (or code), or ``no reason given``.
    """
    if isinstance(status_reason, Mapping):
        text = status_reason.get("message") or status_reason.get("code")
        return str(text) if text else "no reason given"
    return str(status_reason) if status_reason else "no reason given"


class _StepRunner:
    """Finds or creates the free steps of one run and waits for them.

    A step is found by its name, so a call that repeats an earlier one creates
    nothing new. A step that was found parked as a quote is refused (the tool has
    become a priced one) and cancelled, because the chain never confirms a free
    step. A step that failed is created again until the platform shows
    ``max_attempts`` failed executions under its name.
    """

    def __init__(
        self,
        *,
        client: DeepOriginClient,
        run_id: str,
        project_id: str,
        limits: RunLimits,
        timeout_seconds: float,
        guard: _TokenGuard,
        stop: threading.Event,
    ) -> None:
        """Remember what every step of the run shares.

        Args:
            client: The run's client.
            run_id: The run id.
            project_id: The project of the run.
            limits: The attempt and polling limits.
            timeout_seconds: How long to wait for one execution to finish.
            guard: The token guard, checked before every create.
            stop: Set when the caller is leaving. It is read between two wait
                slices, so a wait ends within ``_WAIT_SLICE_SECONDS`` of it
                being set, and no step is created after it.
        """
        self._client = client
        self._run_id = run_id
        self._project_id = project_id
        self._limits = limits
        self._timeout = timeout_seconds
        self._guard = guard
        self._stop = stop

    def run(self, steps: Sequence[_FreeStep]) -> list[_StepOutcome]:
        """Carry out steps: start every one, then wait for each in turn.

        Args:
            steps: The steps to carry out.

        Returns:
            One outcome per step, in order.

        Raises:
            ApprovalError: If a step was found parked as a quote.
            StageError: If a step does not finish in time.
            RunMismatchError: If a step exists under other inputs.
        """
        slots = [self._start(step) for step in steps]
        return [self._finish(slot) for slot in slots]

    def _check_stop(self) -> None:
        """Leave the step at once when the caller is no longer waiting for it.

        The flag is set when a worker failed or the call was interrupted. A step
        that is not started then is never created, so an abandoned call leaves
        no execution behind.

        Raises:
            _Stopped: If the caller is leaving.
        """
        if self._stop.is_set():
            raise _Stopped

    def _rows(self) -> pd.DataFrame:
        """List the executions of the run.

        Returns:
            The run's executions, oldest first.
        """
        return list_run_executions(
            self._client, run_id=self._run_id, project_id=self._project_id
        )

    def _start(self, step: _FreeStep) -> _Slot:
        """Find the step's execution or create it, without waiting for it.

        Args:
            step: The step.

        Returns:
            The slot holding the execution (``dto`` is ``None`` when the platform
            already shows as many failed attempts as are allowed).

        Raises:
            _Stopped: If the caller is leaving. Nothing is listed or created.
        """
        self._check_stop()
        rows = self._rows()
        found = select_execution(
            rows, step=step.kind, index=step.index, hash=step.digest
        )
        left = self._limits.max_free_step_attempts - len(self._failed(rows, step))
        if found is not None:
            dto = self._client.executions.get(found[_COL_EXECUTION_ID])
            return _Slot(step, dto, None, left - 1, True)
        slot = _Slot(step, None, None, left, False)
        return self._create(slot) if left > 0 else slot

    @staticmethod
    def _failed(rows: pd.DataFrame, step: _FreeStep) -> pd.DataFrame:
        """Select the executions of a step that ended without a result.

        Every status a resume never adopts counts, not only ``Failed``: an
        execution whose quotation failed or that ran out of funds is as gone as
        one that failed, so leaving it out would give a step a fresh attempt
        budget on every call.

        Args:
            rows: The run's executions.
            step: The step.

        Returns:
            The rows with the step's name whose status says the attempt is used
            up, as the platform shows them.
        """
        return rows[
            (rows[_COL_STEP] == step.kind)
            & (rows[_COL_INDEX] == step.index)
            & (rows[_COL_HASH] == step.digest)
            & (rows[_COL_STATUS].isin(_ENDED_ATTEMPT))
        ]

    def _create(self, slot: _Slot) -> _Slot:
        """Create the execution of a step, using up one attempt.

        A create that raises is recovered by name: the execution may have landed
        although its answer was lost.

        Args:
            slot: The slot of the step.

        Returns:
            The slot with the new execution.

        Raises:
            PlatformRestrictionError: If the platform refuses the request.
            DeepOriginException: If the create failed and no execution of the
                step exists.
            _Stopped: If the caller is leaving. Nothing is created.
        """
        self._check_stop()
        self._guard.check()
        slot.attempts_left -= 1
        try:
            slot.dto, slot.preread = slot.step.create()
            slot.adopted = False
        except PlatformRestrictionError:
            raise
        except (DeepOriginException, httpx.TransportError) as error:
            slot.dto, slot.preread = self._recover(slot.step, error), None
            slot.adopted = True
        return slot

    def _recover(self, step: _FreeStep, error: Exception) -> dict[str, Any]:
        """Find the execution of a create that raised.

        Args:
            step: The step.
            error: What the create raised.

        Returns:
            The DTO of the execution that exists under the step's name.

        Raises:
            Exception: ``error`` itself, when no execution of the step exists.
        """
        found = select_execution(
            self._rows(), step=step.kind, index=step.index, hash=step.digest
        )
        if found is None:
            raise error
        logger.warning(
            "creating %s raised an error, but the execution exists: using it", step.name
        )
        return self._client.executions.get(found[_COL_EXECUTION_ID])

    def _finish(self, slot: _Slot) -> _StepOutcome:
        """Wait for a step and read it, creating it again while it fails.

        Args:
            slot: The slot of the step.

        Returns:
            The outcome: the results, or the reasons it failed for good.
        """
        failures: list[str] = []
        while (found := slot.dto) is not None:
            dto = self._settle(slot, found)
            if is_success_status(normalize_platform_status(dto.get(_COL_STATUS))):
                return _StepOutcome(
                    slot.step,
                    slot.preread or self._read(slot.step, dto),
                    slot.adopted,
                    execution_id=str(dto[_EXECUTION_ID]),
                )
            failures.append(self._failure_line(dto))
            if slot.attempts_left <= 0:
                break
            slot = self._create(slot)
        return _StepOutcome(
            slot.step, None, slot.adopted, tuple(failures or self._earlier(slot))
        )

    def _read(self, step: _FreeStep, dto: Mapping[str, Any]) -> _Read:
        """Read the results of a step that completed.

        The execution ran, so this is not an attempt that can be used up: the
        rows are on the platform and the same execution is read again on the
        next call.

        Args:
            step: The step.
            dto: Its completed execution.

        Returns:
            The results.

        Raises:
            StageError: If the results cannot be read, naming the run, the step
                and the execution.
        """
        try:
            return step.read(dict(dto))
        except WorkflowError:
            raise
        except (DeepOriginException, httpx.TransportError) as error:
            execution_id = str(dto.get(_EXECUTION_ID))
            raise StageError(
                f"The {step.kind} step {step.name!r} of run {self._run_id} "
                f"completed as execution {execution_id}, but its results could "
                f"not be read: {error}",
                stage=_STAGE_SEARCH
                if step.kind == EXECUTION_STEP_SEARCH
                else _STAGE_ENUMERATE,
                fix=(
                    "The execution keeps its results, so call plan() again with "
                    "the same run id to read them again. Results that have just "
                    "been written can take a moment to become readable. A read "
                    "that keeps failing needs a new run id, which makes the step "
                    "again."
                ),
            ) from error

    def _earlier(self, slot: _Slot) -> list[str]:
        """Name the ended executions of a step that the platform already shows.

        Args:
            slot: The slot of a step that has no attempt left.

        Returns:
            One line per used-up attempt under the step's name.
        """
        failed = self._failed(self._rows(), slot.step)
        return [
            f"{row[_COL_EXECUTION_ID]}: {_reason_text(row[_COL_STATUS_REASON])}"
            for _, row in failed.iterrows()
        ]

    @staticmethod
    def _failure_line(dto: Mapping[str, Any]) -> str:
        """Describe how an execution ended.

        Args:
            dto: The execution.

        Returns:
            Its id, status and reason on one line.
        """
        return (
            f"{dto.get('executionId')}: ended {dto.get(_COL_STATUS)} "
            f"({_reason_text(dto.get('statusReason'))})"
        )

    def _settle(self, slot: _Slot, dto: dict[str, Any]) -> dict[str, Any]:
        """Refuse a parked quote and wait for an execution to finish.

        Args:
            slot: The slot holding the execution.
            dto: The execution the slot holds.

        Returns:
            The DTO of the execution in a terminal state.

        Raises:
            ApprovalError: If the execution is parked as a quote.
        """
        self._refuse_quote(slot.step, dto)
        if dto.get(_COL_STATUS) not in TERMINAL_STATES:
            dto = self._wait(slot.step, str(dto[_EXECUTION_ID]))
            self._refuse_quote(slot.step, dto)
        slot.dto = dto
        return dto

    def _refuse_quote(self, step: _FreeStep, dto: Mapping[str, Any]) -> None:
        """Cancel and refuse an execution that is parked as a quote.

        A step this chain runs without confirming it only parks when the
        platform wants it approved, which this chain never does.

        Args:
            step: The step.
            dto: The execution.

        Raises:
            ApprovalError: If the execution is parked as a quote.
        """
        if dto.get(_COL_STATUS) != _QUOTED:
            return
        cancelled = self._cancel_quote(step, str(dto[_EXECUTION_ID]))
        raise ApprovalError(
            f"The {step.kind} step {step.name!r} was parked as a quote, which a "
            "free step is not: its tool may no longer be free, or the platform "
            "wants this execution approved. It was not confirmed, so nothing was "
            "spent on it"
            + (
                " and the quote was cancelled."
                if cancelled
                else ". The quote could not be cancelled, so it may still be "
                "parked; it costs nothing while nothing confirms it."
            ),
            stage=_STAGE_SEARCH
            if step.kind == EXECUTION_STEP_SEARCH
            else _STAGE_ENUMERATE,
            fix=(
                "Check what the tool costs, and why the platform wants it "
                "approved, before running the workflow again."
                if cancelled
                else "Cancel the parked execution, with cancel() or in the "
                "platform, and check what the tool costs, and why the platform "
                "wants it approved, before running the workflow again."
            ),
        )

    def _cancel_quote(self, step: _FreeStep, execution_id: str) -> bool:
        """Cancel an execution that is parked as a quote.

        Args:
            step: The step, for the log line.
            execution_id: The execution to cancel.

        Returns:
            Whether the platform cancelled it. A cancel that fails is logged and
            not raised: the quote costs nothing while nothing confirms it, and
            the refusal that follows is what the caller has to hear.
        """
        try:
            self._client.executions.cancel(execution_id)
        except (DeepOriginException, httpx.TransportError) as error:
            logger.warning("could not cancel the parked quote %s: %s", step.name, error)
            return False
        return True

    def _wait(self, step: _FreeStep, execution_id: str) -> dict[str, Any]:
        """Wait for an execution to reach a terminal state, in short slices.

        Args:
            step: The step, for the messages.
            execution_id: The execution to wait for.

        Returns:
            The execution's DTO.

        Raises:
            PlatformRestrictionError: If the platform refuses the read.
            StageError: If it does not finish within the timeout, or the wait is
                cut short by an error of the platform or the network. It keeps
                running on the platform in both cases.
            _Stopped: If the caller is leaving.
        """
        deadline = time.monotonic() + self._timeout
        while True:
            self._check_stop()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise StageError(
                    f"The {step.kind} step {step.name!r} did not finish within "
                    f"{self._timeout:.0f} s. It keeps running on the platform.",
                    stage=_STAGE_SEARCH
                    if step.kind == EXECUTION_STEP_SEARCH
                    else _STAGE_ENUMERATE,
                    fix=(
                        "Call plan() again with the same run id to wait for it, "
                        "or raise search.timeout_seconds."
                    ),
                )
            try:
                return self._client.executions.wait(
                    [execution_id],
                    poll_interval=min(self._limits.poll_interval_seconds, remaining),
                    timeout=min(_WAIT_SLICE_SECONDS, remaining),
                )[0]
            except TimeoutError:
                continue
            except (PlatformRestrictionError, WorkflowError):
                raise
            except (DeepOriginException, httpx.TransportError) as error:
                raise StageError(
                    f"The wait for the {step.kind} step {step.name!r} of run "
                    f"{self._run_id} to finish failed ({error}). The step keeps "
                    "running on the platform.",
                    stage=_STAGE_SEARCH
                    if step.kind == EXECUTION_STEP_SEARCH
                    else _STAGE_ENUMERATE,
                    fix=(
                        "Call plan() again with the same run id "
                        f"({self._run_id}): the execution is adopted and waited "
                        "for."
                    ),
                ) from error


class _StepFactory:
    """Builds the free steps of a run from the hit and the settings."""

    def __init__(
        self,
        *,
        client: DeepOriginClient,
        run_id: str,
        project_id: str,
        hit: Any,
        search: SearchSettings,
        enumeration: EnumerationSettings,
    ) -> None:
        """Remember the inputs the steps are made from.

        Args:
            client: The run's client, passed to every tool object.
            run_id: The run id.
            project_id: The project of the run.
            hit: The hit, a ligand with a SMILES string.
            search: The search settings.
            enumeration: The enumeration settings.
        """
        self._client = client
        self._run_id = run_id
        self._project_id = project_id
        self._hit = hit
        self._search = search
        self._enumeration = enumeration

    def _hydrate(self, cls: Any, dto: dict[str, Any]) -> Any:
        """Rebuild a tool object from an execution DTO.

        Rebuilding moves the client it is given to the project written in the
        DTO, and the other worker thread reads and creates against the run's
        client at the same time, without a lock it could take. The rebuild is
        therefore given a shallow copy of that client, so the move is made on
        the copy: the shared one keeps the run's project throughout, and the
        copy is put on the run's project again afterwards. The copy shares the
        service objects of the run's client, which read the project of the run's
        client, so what the tool object reads through them is scoped by the
        run's project. That is the project of the execution too, because a run
        adopts only executions of its own project. The copy shares the
        connection of the run's client and must never be closed.

        Args:
            cls: The tool class.
            dto: The execution.

        Returns:
            The tool object, which holds the copy.
        """
        private = copy.copy(self._client)
        try:
            return cls.from_dto(dto, client=private)
        finally:
            private.project_id = self._project_id

    def search_modes(self) -> list[str | None]:
        """Return what the run searches with, one entry per search execution.

        A library that scores by fingerprint is searched once per mode. A
        catalogue library runs its own similarity search and takes neither the
        mode nor the cutoff, so it is searched once, as ``None``, however many
        modes are asked for: repeating it per mode would send the hit to the
        third party again for the same rows.

        Returns:
            The modes of the scored libraries, then ``None`` when a catalogue
            library was asked for.
        """
        settings = self._search
        modes: list[str | None] = []
        if any(
            library not in LIGAND_SEARCH_CAPPED_LIBRARIES
            for library in settings.libraries
        ):
            modes.extend(settings.modes)
        if self._catalog_libraries():
            modes.append(None)
        return modes

    def _catalog_libraries(self) -> tuple[str, ...]:
        """Return the chosen libraries that run their own similarity search.

        Today these are the libraries whose answer is held to a smaller limit
        (:data:`~deeporigin.utils.constants.LIGAND_SEARCH_CAPPED_LIBRARIES`): the
        two properties go together for the one catalogue library there is. A
        library that had one without the other would need a list of its own.

        Returns:
            The libraries, in the order they were given.
        """
        return tuple(
            library
            for library in self._search.libraries
            if library in LIGAND_SEARCH_CAPPED_LIBRARIES
        )

    def _libraries_for(self, mode: str | None) -> tuple[str, ...]:
        """Return the libraries one search execution covers.

        Args:
            mode: The similarity method, or ``None`` for the catalogue search.

        Returns:
            The catalogue libraries for ``None``, the rest otherwise.
        """
        if mode is None:
            return self._catalog_libraries()
        return tuple(
            library
            for library in self._search.libraries
            if library not in LIGAND_SEARCH_CAPPED_LIBRARIES
        )

    def search_step(self, mode: str | None) -> _FreeStep:
        """Make the search step of one mode, or the catalogue search step.

        Args:
            mode: ``ECFP4``, ``MCS``, or ``None`` for the libraries that search
                by their own method.

        Returns:
            The step. The catalogue step is named after its libraries and its
            rows are labelled with them, because no fingerprint produced them.
        """
        settings = self._search
        libraries = self._libraries_for(mode)
        params: dict[str, Any] = {
            "hit": self._hit.smiles,
            "mode": mode,
            "libraries": sorted(libraries),
            "limit": self._limit_for(mode),
            _TOOL_VERSION: settings.tool_version or _LIGAND_SEARCH_VERSION,
        }
        if mode is not None:
            params["threshold"] = settings.threshold_for(mode)
        index = "-".join(libraries) if mode is None else mode.lower()
        name = execution_name(self._run_id, EXECUTION_STEP_SEARCH, index, params)
        return _FreeStep(
            kind=EXECUTION_STEP_SEARCH,
            index=index,
            label=index.upper() if mode is None else mode,
            name=name,
            digest=name.rsplit(":", 1)[1],
            create=lambda: self._create_search(mode, name),
            read=self._read_search,
        )

    def _limit_for(self, mode: str | None) -> int:
        """Return the most hits one search execution asks for.

        Args:
            mode: The similarity method, or ``None`` for the catalogue search.

        Returns:
            The limit of the settings, held to what a catalogue-only search
            accepts for the catalogue step.
        """
        if mode is not None:
            return self._search.limit
        return min(self._search.limit, LIGAND_SEARCH_CAPPED_LIMIT_MAX)

    def make_search(self, mode: str | None) -> LigandSearch:
        """Make a search object for one mode, or for the catalogue libraries.

        Only the tool version that was set is passed, so the SDK's pin applies
        otherwise. The catalogue search is given no mode and no cutoff of its
        own, because its libraries use neither; the tool's defaults for them
        stay in its inputs, and those libraries ignore them.

        Args:
            mode: The similarity method, or ``None`` for the catalogue search.

        Returns:
            The search, which has not been started.
        """
        settings = self._search
        extra: dict[str, Any] = (
            {}
            if settings.tool_version is None
            else {_TOOL_VERSION: settings.tool_version}
        )
        if mode is not None:
            extra["fingerprint"] = mode
            extra["threshold"] = settings.threshold_for(mode)
        return LigandSearch(
            query=self._hit,
            libraries=list(self._libraries_for(mode)),
            limit=self._limit_for(mode),
            client=self._client,
            **extra,
        )

    def _create_search(
        self, mode: str | None, name: str
    ) -> tuple[dict[str, Any], _Read | None]:
        """Create one search, with an approval of zero.

        An approval of zero is the seatbelt: a tool that has become a priced one
        parks as a quote instead of running.

        Args:
            mode: The similarity method, or ``None`` for the catalogue search.
            name: The execution name.

        Returns:
            The execution's DTO and no results (the search runs on the platform).
        """
        search = self.make_search(mode)
        search.name = name
        search.start(approve_amount=0)
        return search.dto, None

    def _read_search(self, dto: dict[str, Any]) -> _Read:
        """Read the hits of a completed search.

        Args:
            dto: The search execution.

        Returns:
            The hits and whether the tool cut them short.
        """
        search = self._hydrate(LigandSearch, dto)
        frame = search.get_results(dto)
        return _Read(frame, search.cap_hit)

    def enumeration_step(self, site: str, atoms: Sequence[int]) -> _FreeStep:
        """Make the enumeration step of one site.

        Args:
            site: The site label.
            atoms: The atom indices of the site in the hit as written.

        Returns:
            The step.
        """
        settings = self._enumeration
        indices = [int(atom) for atom in atoms]
        params = {
            "hit": self._hit.smiles,
            "job_type": settings.job_type,
            "replace_ix": indices,
            "radius": settings.radius,
            "max_fragment_size": settings.max_fragment_size,
            _TARGET_COUNT: settings.target_count,
            _SEED: settings.seed,
            _TOOL_VERSION: settings.tool_version or _ENUMERATOR_VERSION,
        }
        name = execution_name(self._run_id, EXECUTION_STEP_ENUM, site, params)
        return _FreeStep(
            kind=EXECUTION_STEP_ENUM,
            index=site,
            label=site,
            name=name,
            digest=name.rsplit(":", 1)[1],
            create=lambda: self._create_enumeration(indices, name),
            read=self._read_enumeration,
        )

    def make_enumerator(self, indices: Sequence[int]) -> Enumerator:
        """Make an enumerator for one site.

        Only the settings that were set are passed, so with the defaults nothing
        new is sent and a tool version that predates them still accepts the call.

        Args:
            indices: The atom indices of the site.

        Returns:
            The enumerator, which has not been run.
        """
        settings = self._enumeration
        extra: dict[str, Any] = {}
        for name in (_TARGET_COUNT, _SEED, _TOOL_VERSION):
            if getattr(settings, name) is not None:
                extra[name] = getattr(settings, name)
        return Enumerator(
            ligand=self._hit,
            job_type=settings.job_type,
            replace_ix=list(indices),
            radius=settings.radius,
            max_fragment_size=settings.max_fragment_size,
            client=self._client,
            **extra,
        )

    def _create_enumeration(
        self, indices: Sequence[int], name: str
    ) -> tuple[dict[str, Any], _Read | None]:
        """Run the enumeration of one site, which returns when it is done.

        The run is made with an approval of zero, as a search is: a tool that has
        become a priced one parks as a quote, which the run then refuses, instead
        of running under the approval rules of the organization.

        Args:
            indices: The atom indices of the site.
            name: The execution name.

        Returns:
            The execution's DTO and, when it completed, its results.

        Raises:
            PlatformRestrictionError: If the platform refuses the request.
            DeepOriginException: If the create itself failed.
        """
        enumerator = self.make_enumerator(indices)
        enumerator.name = name
        try:
            frame = enumerator.run(approve_amount=0)
        except PlatformRestrictionError:
            raise
        except DeepOriginException:
            if enumerator.id is None:
                raise
            return enumerator.dto, None
        return enumerator.dto, _Read(frame, enumerator.cap_hit)

    def _read_enumeration(self, dto: dict[str, Any]) -> _Read:
        """Read the products of a completed enumeration.

        Args:
            dto: The enumeration execution.

        Returns:
            The products and whether the tool capped them.
        """
        enumerator = self._hydrate(Enumerator, dto)
        frame = enumerator.get_results(dto)
        return _Read(frame, enumerator.cap_hit)


# -- derived state ---------------------------------------------------------------


def _derive_state(rows: pd.DataFrame) -> str:
    """Derive the state of a run from its executions.

    Args:
        rows: The run's executions, as the run listing returns them.

    Returns:
        ``not_started`` when there is none, ``running`` when any has not reached
        a terminal state (a parked quote is terminal, and so is a docking
        execution the platform has not quoted yet, which is not running),
        ``awaiting_approval`` when a docking execution is parked as a quote and
        nothing runs, ``running`` when the only thing left is a docking
        execution that is still being quoted, else ``finished``.
    """
    if rows.empty:
        return _STATE_NOT_STARTED
    statuses = rows[_COL_STATUS]
    docking = rows[_COL_STEP] == EXECUTION_STEP_DOCK
    unquoted = docking & rows.apply(_awaiting_quote, axis=1)
    if (~statuses.isin(TERMINAL_STATES) & ~unquoted).any():
        return _STATE_RUNNING
    if (docking & (statuses == _QUOTED)).any():
        return _STATE_AWAITING_APPROVAL
    return _STATE_RUNNING if unquoted.any() else _STATE_FINISHED


def _quoted_cost(rows: pd.DataFrame) -> float:
    """Sum the quotes of the docking executions that are parked and not confirmed.

    Args:
        rows: The run's executions.

    Returns:
        The total, 0.0 when none is parked.
    """
    parked = rows[
        (rows[_COL_STEP] == EXECUTION_STEP_DOCK) & (rows[_COL_STATUS] == _QUOTED)
    ]
    quotes = pd.to_numeric(parked[_COL_QUOTE], errors="coerce")
    return float(quotes.sum(skipna=True)) if not quotes.empty else 0.0


def _execution_notes(rows: pd.DataFrame) -> list[str]:
    """Describe what the executions of a run show that the totals do not.

    Args:
        rows: The run's executions.

    Returns:
        Remarks about executions that share a name, about enumerations that are
        still running (they cannot be cancelled), about a search or an
        enumeration the platform left parked as a quote (the state of the run
        does not show one, because this workflow never confirms it) and about a
        run that has only made its free steps.
    """
    if rows.empty:
        return []
    notes = []
    live = rows[~rows[_COL_STATUS].isin(_NOT_LIVE)]
    repeated = int((live[_COL_NAME].value_counts() > 1).sum())
    if repeated:
        notes.append(
            f"{repeated} execution name(s) are used by more than one live execution: "
            "the run goes on with the oldest one that is running or has finished, "
            "else the oldest quote, and with one the platform has not quoted yet "
            "only when nothing else can go on"
        )
    running = rows[
        (rows[_COL_STEP] == EXECUTION_STEP_ENUM)
        & (~rows[_COL_STATUS].isin(TERMINAL_STATES))
    ]
    if not running.empty:
        notes.append(
            f"{len(running)} enumeration(s) are still running and cannot be "
            "cancelled: they finish by themselves"
        )
    parked = rows[
        (rows[_COL_STEP] != EXECUTION_STEP_DOCK) & (rows[_COL_STATUS] == _QUOTED)
    ]
    if not parked.empty:
        notes.append(
            f"{len(parked)} search or enumeration execution(s) are parked as "
            "quotes: this workflow confirms none of them, so they cost nothing "
            "where they are, and cancel() removes them"
        )
    if not (rows[_COL_STEP] == EXECUTION_STEP_DOCK).any():
        notes.append(
            "the listing shows no docking execution, only the free steps: that is "
            "what the platform listed, and a listing that lags or hides executions "
            "looks the same as a run that has not docked yet"
        )
    return notes


def _empty_dropped() -> pd.DataFrame:
    """Return a dropped-candidates frame with no row.

    Returns:
        The frame, with the columns of every dropped table and ``object`` dtype.
    """
    return pd.DataFrame(
        {column: pd.Series(dtype=object) for column in _DROPPED_COLUMNS}
    )


def _join_dropped(*frames: pd.DataFrame) -> pd.DataFrame:
    """Stack dropped-candidate frames, ignoring the ones that are empty.

    Args:
        *frames: Frames with the dropped-table columns.

    Returns:
        One frame with a fresh index.
    """
    parts = [frame for frame in frames if not frame.empty]
    if not parts:
        return _empty_dropped()
    return pd.concat(parts, ignore_index=True)


def _as_written(dropped: pd.DataFrame, screened: pd.DataFrame) -> pd.DataFrame:
    """Name the structures of the screen's dropped rows as their sources wrote them.

    The screen lists the column it read, which is the normalised structure key,
    while the assembly lists the structure as the source wrote it. Both end up
    in one table under one column name, so the screen's rows are mapped back
    through the table that was screened before they are joined.

    Args:
        dropped: The rows the screen removed.
        screened: The candidate table the screen was given.

    Returns:
        The dropped rows, with the structure spelled as its source wrote it
        wherever the key is one of the screened table's.
    """
    if dropped.empty or not {_COL_SMILES, CANDIDATE_STRUCTURE_KEY_COLUMN} <= set(
        screened.columns
    ):
        return dropped
    written = dict(
        zip(
            screened[CANDIDATE_STRUCTURE_KEY_COLUMN],
            screened[_COL_SMILES],
            strict=True,
        )
    )
    mapped = dropped.copy()
    mapped[_COL_SMILES] = [
        written.get(value, value) for value in mapped[_COL_SMILES].tolist()
    ]
    return mapped


def _empty_candidates() -> pd.DataFrame:
    """Return the candidate table with no row.

    Returns:
        A frame with every column of the candidate table and its dtype.
    """
    return pd.DataFrame(
        {
            column: pd.Series(dtype=dtype)
            for column, dtype in CANDIDATE_TABLE_DTYPES.items()
        }
    )


# -- the workflow ----------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class _FreeState:
    """What the free steps and the local screen produced.

    Attributes:
        stages: The stage counts.
        candidates: The candidates that would be registered and docked.
        dropped: Every candidate that was removed and listed.
        warnings: Things to know before running.
        execution_ids: The free-step executions the results were read from.
    """

    stages: tuple[StageCount, ...]
    candidates: pd.DataFrame
    dropped: pd.DataFrame
    warnings: tuple[str, ...]
    execution_ids: tuple[str, ...] = ()


@dataclass
class _Price:
    """The price of docking one candidate, as far as it is known.

    Attributes:
        per_ligand: The price of one candidate, or ``None`` when unknown.
        basis: Where it comes from.
    """

    per_ligand: float | None = None
    basis: str = _BASIS_UNAVAILABLE


class CandidateWorkflow:
    """Find, prepare and plan analogue candidates of a hit.

    The workflow looks for analogues of ``reference_ligand`` in compound libraries
    and by enumerating the groups outside ``core``, merges and filters what it
    finds, and keeps at most ``budget`` candidates. :meth:`plan` shows what that
    gives and what docking it would cost, and creates nothing that costs money or
    registers anything.

    Keep the ``run_id``. Every step of the run is an execution on the platform
    that carries a name made from the run id and the step's inputs, and the
    workflow finds them again from the run id: build a new workflow with the same
    run id and the same inputs and it carries on from what exists instead of
    repeating it. A new run id starts a new run. :meth:`find_runs` lists the runs
    of a project if the id was lost.

    Docking the chosen candidates is the only work this workflow confirms. A
    search or an enumeration that the platform parks as a quote is cancelled and
    refused, never confirmed here. Both are created with an approve amount of 0
    (see the module docstring).
    """

    def __init__(
        self,  # NOSONAR every setting of a run is a keyword argument
        *,
        protein: Protein,
        pocket: Pocket,
        reference_ligand: Ligand,
        reference_pose: Ligand,
        core: str,
        budget: int,
        run_id: str,
        core_format: CoreFormat = "smarts",
        project_id: str | None = None,
        client: DeepOriginClient | None = None,
        run_name: str | None = None,
        final_size: int | None = None,
        seed: int = 0,
        shares: Mapping[str, float] | None = None,
        search: SearchSettings | None = None,
        enumeration: EnumerationSettings | None = None,
        property_filters: Sequence[PropertyFilter] | None = None,
        fixed_core: str | None = None,
        fixed_core_scope: CoreScope = "enumeration",
        exclude: Iterable[str] | None = None,
        docking: DockingSettings | None = None,
        limits: RunLimits | None = None,
    ) -> None:
        """Check the arguments and set up the run. No request is made.

        Args:
            protein: The target protein.
            pocket: The binding pocket.
            reference_ligand: The hit: a ligand with a SMILES string, ideally one
                that is already registered (it has an id). Docking needs it to
                have a structure file on the platform, as constrained docking
                does; a ligand made from a SMILES string alone may have none.
            reference_pose: A 3D pose of the hit, as constrained docking expects.
            core: The part of the hit that every enumerated product keeps,
                written as SMARTS (or SMILES, see ``core_format``) with attachment
                points ``[*:1]``, ``[*:2]`` or none. The groups of the hit outside
                it are the sites that are enumerated.
            budget: An upper bound on the number of candidates that will be
                registered and docked, from 1 to
                :data:`~deeporigin.utils.constants.CANDIDATE_BUDGET_MAX`. The
                local docking-input screen can remove a few after the cut. Every
                candidate that is kept becomes a project ligand that no step of
                this package removes, so the ceiling bounds what one run writes.
            run_id: Names the run. Required: 8 to 64 letters, digits and hyphens,
                the first 8 letters or digits (a ``str(uuid.uuid4())`` qualifies).
                Write it into your notebook and keep it: it is how a restarted
                kernel finds this run's executions instead of paying for them again.
            core_format: ``"smarts"`` or ``"smiles"``.
            project_id: The project to work in. Defaults to the client's project;
                one of the two is required.
            client: The platform client. Defaults to ``DeepOriginClient()``.
            run_name: A label for the run, written on the final batch. Defaults to
                ``run-`` and the first 8 characters of the run id.
            final_size: The size of the final batch, from 1 to ``budget``.
                Defaults to 100, or ``budget`` when that is smaller.
            seed: The seed of the selection, from 0 to 2147483647. It only
                varies a diversity pick that has no score to start from, and
                every candidate of a run is scored by its similarity to the
                hit, so changing it does not change the pool this workflow
                produces. It does not seed the enumeration either, which has
                ``enumeration.seed`` of its own. Change ``budget``, ``exclude``,
                the shares or the property windows to get another selection.
            shares: How the budget is split between ``score``, ``diversity`` and
                ``coverage``. Defaults to 0.5, 0.3 and 0.2.
            search: The library search settings.
            enumeration: The enumeration settings.
            property_filters: Property windows a candidate must be inside. ``None``
                gives :data:`DEFAULT_PROPERTY_FILTERS`; an empty sequence applies
                none.
            fixed_core: A core every enumerated candidate must contain. ``None``
                means ``core``. It is one connected substructure: a pattern of
                several disconnected fragments is refused, so one run holds one
                motif. It is applied here, to the candidates: it is not sent to
                the docking tool, which works out its own common substructure
                from the structures it is given.
            fixed_core_scope: ``"enumeration"`` applies the fixed core to
                enumerated candidates, ``"all"`` to library hits too.
            exclude: Structures never to propose. The hit itself is always excluded.
            docking: The docking settings, including whether candidates are
                screened locally for the docking tool's input checks.
            limits: Time and attempt limits.

        Raises:
            ValueError: If an argument is of the wrong type or outside its range
                (the message names it; the protein, the pocket and the reference
                pose are not type-checked here, and a wrong one fails when the
                run first uses it), the core does not match the hit or the hit
                has no group outside it, or no project is given.
            RunMismatchError: If this run id is already bound to another project
                in this session.
        """
        self._run_id = validate_run_id(run_id)
        self._budget = _plain_int(
            "budget", budget, minimum=1, maximum=CANDIDATE_BUDGET_MAX
        )
        self._final_size = _plain_int(
            "final_size",
            min(_DEFAULT_FINAL_SIZE, self._budget)
            if final_size is None
            else final_size,
            minimum=1,
            maximum=self._budget,
        )
        self._seed = _plain_int(_SEED, seed, minimum=0, maximum=CANDIDATE_MAX_SEED)
        checked_shares(self._budget, _checked_mapping("shares", shares))
        self._shares = None if shares is None else dict(shares)
        self._search = _checked_settings("search settings", search, SearchSettings)
        self._enumeration = _checked_settings(
            "enumeration settings", enumeration, EnumerationSettings
        )
        self._docking = _checked_settings("docking settings", docking, DockingSettings)
        self._limits = _checked_settings("limits", limits, RunLimits)
        self._run_name = _checked_run_name(run_name, self._run_id)
        self._core_format = _checked_choice("core_format", core_format, _FORMATS)
        self._fixed_core_scope = _checked_choice(
            "fixed_core_scope", fixed_core_scope, _SCOPES
        )
        self._property_filters = checked_filters(
            _checked_iterable("property_filters", property_filters)
        )
        self._exclude = checked_exclude(_checked_iterable("exclude", exclude))
        fixed_core = _optional_text("fixed_core", fixed_core)
        self._fixed_core = core if fixed_core is None else fixed_core
        checked_core(self._fixed_core, self._core_format, self._fixed_core_scope)
        self._protein = protein
        self._pocket = pocket
        self._reference_ligand = reference_ligand
        self._reference_pose = reference_pose
        self._hit_smiles = _checked_hit_smiles(reference_ligand)
        try:
            self._sites = attachment_sites(
                self._hit_smiles, core, core_format=self._core_format
            )
        except _AmbiguousCore as error:
            raise ValueError(
                "the core matches the hit in more than one place, so its position "
                "is ambiguous; make the core more specific, or call "
                "attachment_sites yourself with allow_multiple_matches=True to "
                "see which match it would use"
            ) from error
        base = _checked_settings("client", client, DeepOriginClient)
        self._project_id = _checked_project(project_id, base)
        self._check_tool_inputs(base)
        self._client = _build_run_client(
            base, run_id=self._run_id, project_id=self._project_id
        )
        self._guard = _TokenGuard(
            self._client,
            margin_seconds=self._limits.token_margin_seconds,
            min_start_seconds=self._limits.min_token_seconds_at_start,
        )
        self._decompose = StageCount(
            _STAGE_DECOMPOSE, 1, 1, 0, 0, 0, {}, (f"sites:{len(self._sites)}",)
        )
        self._stages: tuple[StageCount, ...] = (self._decompose,)
        self._table: pd.DataFrame | None = None
        self._dropped: pd.DataFrame = _empty_dropped()
        self._free: _FreeState | None = None
        self._price = _Price()
        self._max_cost: float | None = None
        self._mark = time.perf_counter()

    # -- construction checks -----------------------------------------------------

    def _check_tool_inputs(self, client: DeepOriginClient) -> None:
        """Check the search and enumeration settings with throwaway tool objects.

        The tool classes check their own inputs, so the same checks apply here,
        and a bad setting fails at construction, before anything is created. Every
        site is checked, because the job type decides how many atoms a site may
        have. The objects are built with the caller's client, before the run's own
        client exists, so that a refusal leaves no client behind for a workflow
        that is never returned.

        Args:
            client: The caller's client.

        Raises:
            ValueError: If a setting is not accepted by its tool class.
        """
        factory = self._factory(client)
        try:
            for mode in factory.search_modes():
                factory.make_search(mode)
            if self._enumeration.enabled:
                for atoms in self._sites.values():
                    factory.make_enumerator(atoms)
        except BeartypeException as error:
            raise ValueError(
                "a search or enumeration argument has the wrong type (the hit "
                f"must be a Ligand): {error}"
            ) from error

    def _factory(self, client: DeepOriginClient | None = None) -> _StepFactory:
        """Make the step factory of this run.

        Args:
            client: The client the steps use. Defaults to the run's client.

        Returns:
            The factory.
        """
        return _StepFactory(
            client=self._client if client is None else client,
            run_id=self._run_id,
            project_id=self._project_id,
            hit=self._reference_ligand,
            search=self._search,
            enumeration=self._enumeration,
        )

    # -- read-only properties ----------------------------------------------------

    @property
    def run_id(self) -> str:
        """The run id (read-only)."""
        return self._run_id

    @property
    def run_name(self) -> str:
        """The label of the run (read-only)."""
        return self._run_name

    @property
    def project_id(self) -> str:
        """The project the run works in (read-only)."""
        return self._project_id

    @property
    def candidates(self) -> pd.DataFrame:
        """A copy of the candidate table at the latest completed stage.

        An empty table (with the table's columns) before any stage has produced
        candidates.
        """
        return _empty_candidates() if self._table is None else self._table.copy()

    @property
    def dropped(self) -> pd.DataFrame:
        """A copy of the candidates that were removed and listed, with the reason.

        The columns are ``smiles``, ``source``, ``stage``, ``reason`` and
        ``detail``. The structure is spelled as its source wrote it, whichever
        stage removed the row, so it can be matched against the candidate
        table's ``smiles``. Candidates merged into another of the same
        structure are counted in the stage counts and not listed.
        """
        return self._dropped.copy()

    # -- planning ----------------------------------------------------------------

    def plan(
        self, *, unit_price: float | None = None, probe_price: bool = False
    ) -> WorkflowPlan:
        """Run the free steps and show what a run would do and cost.

        The library searches and the enumerations run (in parallel, and only the
        ones the platform does not already hold for this run id), the results are
        assembled into at most ``budget`` candidates, and the candidates are
        screened locally for what the docking tool would reject. Nothing is
        registered and no paid execution is created. The results are kept, so a
        second call repeats nothing: it makes no request for them, and the
        access token has only to last for what the call itself does.

        A price estimate is given only when asked for: with ``unit_price`` (a price
        for docking one candidate, which you supply) or with ``probe_price=True``,
        which asks the platform to quote docking the hit alone, reads the price and
        cancels the quote without confirming it. A plan uploads and registers
        nothing, so for ``probe_price=True`` the hit, the protein and the reference
        pose must already be on the platform; the plan refuses before any request
        if one is not.

        Args:
            unit_price: The price of docking one candidate, a finite number above
                zero, to multiply by the number of candidates.
            probe_price: Quote docking the registered hit to read a price. The
                hit must have an id and a structure file, the protein an id and
                the reference pose a file on the platform.

        Returns:
            The plan.

        Raises:
            ValueError: If both price sources are given, ``unit_price`` is not a
                finite number above zero, or ``probe_price`` is set and the hit
                (its id and its structure file), the protein or the reference
                pose is not on the platform.
            TokenExpiryError: If the access token is too close to its expiry.
            StageError: If a search or enumeration failed for good, did not
                finish in time or completed without its results becoming
                readable, or no candidate is left.
            ApprovalError: If a free step was found parked as a quote.
            RunMismatchError: If a step of this run id exists with other inputs.
            PlatformRestrictionError: If the platform refuses a request.
        """
        price = self._checked_price_request(unit_price, probe_price)
        if self._free is None:
            self._guard.check(self._guard.min_start_seconds)
        free = self._free_state()
        estimate, basis, notes = self._estimate(
            price, probe_price, len(free.candidates)
        )
        shards = len(
            plan_shards(
                [f"candidate-{i}" for i in range(len(free.candidates))],
                self._docking.shard_size,
            )
        )
        return WorkflowPlan(
            run_id=self._run_id,
            sites=dict(self._sites),
            stages=free.stages,
            candidates=free.candidates.copy(),
            n_shards=shards,
            estimated_cost=estimate,
            estimate_basis=basis,
            warnings=free.warnings + tuple(notes),
        )

    def _checked_price_request(
        self, unit_price: float | None, probe_price: bool
    ) -> float | None:
        """Check how the plan is asked to price the candidates, before any request.

        Args:
            unit_price: The caller's price of one candidate, or ``None``.
            probe_price: Whether the price is to be read from a quote.

        Returns:
            The unit price as a number, or ``None``.

        Raises:
            ValueError: If both sources are given, the price is not a finite number
                above zero, or a probe is asked for and the hit (its id and its
                structure file), the protein or the reference pose is not on the
                platform yet. A plan uploads and registers nothing, so a probe
                cannot send them.
        """
        price = (
            None
            if unit_price is None
            else _finite_number("unit_price", unit_price, positive=True)
        )
        if price is not None and probe_price:
            raise ValueError("give unit_price or probe_price, not both")
        if probe_price:
            self._require_probe_inputs_on_platform()
        return price

    def _require_probe_inputs_on_platform(self) -> None:
        """Check that the price probe has nothing to upload or register.

        Raises:
            ValueError: If the hit has no id or no file on the platform, the
                protein has no id, or the reference pose has no file on the
                platform.
        """
        if not getattr(self._reference_ligand, "id", None):
            raise ValueError(
                "probe_price needs a registered hit: reference_ligand.id is not set"
            )
        if getattr(self._reference_ligand, "remote_path", None) is None:
            raise ValueError(
                "probe_price needs the structure file of the hit to be on the "
                "platform already (reference_ligand.remote_path is not set): a "
                "plan uploads and registers nothing, and docking the hit needs "
                "its file. A hit made from a SMILES string alone has no file even "
                "once it is registered: give unit_price. A hit read from a "
                "structure file can be synced first."
            )
        if not getattr(self._protein, "id", None):
            raise ValueError(
                "probe_price needs the protein to be on the platform already "
                "(protein.id is not set): a plan uploads and registers nothing. "
                "Sync the protein first, or give unit_price."
            )
        if getattr(self._reference_pose, "remote_path", None) is None:
            raise ValueError(
                "probe_price needs the reference pose to be on the platform already "
                "(reference_pose.remote_path is not set): a plan uploads and "
                "registers nothing. Sync the pose first, or give unit_price."
            )

    def _free_state(self) -> _FreeState:
        """Return the free steps' results, running them the first time.

        Returns:
            The kept state.
        """
        if self._free is None:
            self._free = self._compute_free_state()
        return self._free

    def _require_free_steps_listed(self) -> None:
        """Check that the platform's listing shows the free steps this instance used.

        The run finds its executions, and counts what it has spent, from the
        listing of its session. If the listing does not show an execution that
        this instance created or adopted, the run would not see its own work, so
        nothing paid may start. Nothing is checked before the free steps have run.

        Raises:
            StageError: If an execution that was read is not in the listing; the
                message names the run id and the missing execution ids.
        """
        if self._free is None or not self._free.execution_ids:
            return
        listed = set(self._list()[_COL_EXECUTION_ID])
        missing = sorted(set(self._free.execution_ids) - listed)
        if missing:
            raise StageError(
                f"The listing of run {self._run_id} does not show {len(missing)} "
                f"execution(s) that this run used: {', '.join(missing)}. A run "
                "that cannot see its own executions cannot count what it spends.",
                stage=_STAGE_SEARCH,
                fix="Wait a moment and call again with the same run id.",
            )

    def _compute_free_state(self) -> _FreeState:
        """Run the searches and enumerations, assemble and screen the candidates.

        Returns:
            The state, also kept on the instance as the current table, the dropped
            candidates and the stage counts.

        Raises:
            StageError: If a step failed for good or no candidate is left.
        """
        self._stages = (self._decompose,)
        warnings: list[str] = []
        logger.info(
            "starting the free steps of run %s: %d search mode(s), %d site(s)",
            self._run_id,
            len(self._search.modes),
            len(self._sites) if self._enumeration.enabled else 0,
        )
        self._mark = time.perf_counter()
        searches, enumerations = self._run_free_steps()
        silent = _libraries_without_rows(searches, self._search.libraries)
        self._record(
            _steps_stage(
                _STAGE_SEARCH,
                searches,
                "truncated",
                extra_notes=[f"no_rows:{library}" for library in silent],
            )
        )
        if self._enumeration.enabled:
            self._record(
                _steps_stage(
                    _STAGE_ENUMERATE,
                    enumerations,
                    "capped",
                    asked_for=self._enumeration.target_count,
                )
            )
        else:
            self._record(StageCount(_STAGE_ENUMERATE, 0, 0, 0, 0, 0, {}, ("disabled",)))
        _raise_for_failures(searches + enumerations)
        warnings.extend(self._free_step_warnings(enumerations, silent))
        assembled = self._assemble(searches, enumerations)
        candidates, dropped = assembled.candidates, assembled.dropped
        self._record(assembled.stages[0])
        filtered = _filtered_warning(assembled.stages[0])
        if filtered is not None:
            warnings.append(filtered)
            logger.warning("%s", filtered)
        if self._docking.prescreen:
            logger.info("starting prescreen: %d candidate(s)", len(candidates))
            screened = screen_for_docking(
                candidates, allowed_elements=self._docking.allowed_elements
            )
            self._record(screened.stages[0])
            dropped = _join_dropped(dropped, _as_written(screened.dropped, candidates))
            candidates = screened.candidates
            if screened.stages[0].n_dropped:
                warnings.append(_prescreen_warning(screened.stages[0]))
                logger.warning("%s", warnings[-1])
            self._dropped = dropped
            if candidates.empty:
                raise _empty_after_prescreen(screened.stages[0])
        self._table = candidates
        self._dropped = dropped
        read_from = tuple(
            outcome.execution_id
            for outcome in searches + enumerations
            if outcome.execution_id is not None
        )
        return _FreeState(self._stages, candidates, dropped, tuple(warnings), read_from)

    def _record(self, stage: StageCount) -> None:
        """Add a stage count to the ones this instance keeps, and log it.

        Args:
            stage: The stage count.
        """
        self._stages = self._stages + (stage,)
        now = time.perf_counter()
        logger.info(
            "%s: %d in, %d out, %d dropped, %d failed, %d skipped%s (%.1f s since the previous stage)",
            stage.stage,
            stage.n_in,
            stage.n_out,
            stage.n_dropped,
            stage.n_failed,
            stage.n_skipped,
            f" ({'; '.join(stage.notes)})" if stage.notes else "",
            now - self._mark,
        )
        self._mark = now

    def _free_step_warnings(
        self, enumerations: Sequence[_StepOutcome], silent: Sequence[str] = ()
    ) -> list[str]:
        """Collect what to know about the free steps before running.

        Args:
            enumerations: The outcomes of the enumerations.
            silent: The libraries that were searched and returned no row.

        Returns:
            The warnings: enumerations that dropped products beyond the target
            count or fell short of it, libraries that answered with nothing, and
            a third-party library.
        """
        warnings = []
        asked_for = self._enumeration.target_count
        for outcome in enumerations:
            text = _enumeration_warning(outcome, asked_for)
            if text is not None:
                warnings.append(text)
                logger.warning("%s", text)
        for library in silent:
            text = _no_rows_warning(library)
            warnings.append(text)
            logger.warning("%s", text)
        if "onepot" in self._search.libraries:
            warnings.append(
                "the structure of the hit is sent to a third party: onepot is searched"
            )
        return warnings

    def _run_free_steps(self) -> tuple[list[_StepOutcome], list[_StepOutcome]]:
        """Run the searches and the enumerations at the same time.

        Two worker threads of an explicit pool (never a ``with`` block, which would
        wait for the slowest worker on an interrupt) carry the two stages. An
        interrupt sets the stop flag, which a worker reads before it creates a
        step and between two wait slices, so a wait ends within a slice of the
        interrupt, and the call stops with a message that names the run id. A
        request that is already in flight is not cancelled: a worker that is
        inside the request that creates an enumeration stays there until the
        platform answers or the request limit is reached, and for up to as long
        again when the answer is lost and the execution has to be found again.
        The process waits for it when it exits.

        Returns:
            The outcomes of the searches and of the enumerations.

        Raises:
            StageError: On an interrupt, or if a step did not finish in time.
        """
        stop = threading.Event()
        runner = _StepRunner(
            client=self._client,
            run_id=self._run_id,
            project_id=self._project_id,
            limits=self._limits,
            timeout_seconds=self._search.timeout_seconds,
            guard=self._guard,
            stop=stop,
        )
        factory = self._factory()
        pool = futures.ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="candidate-workflow"
        )
        try:
            started = time.perf_counter()
            pending = [
                pool.submit(self._search_stage, runner, factory),
                pool.submit(self._enumeration_stage, runner, factory),
            ]
            self._collect(pending)
            logger.info("free steps: finished in %.1f s", time.perf_counter() - started)
            return pending[0].result(), pending[1].result()
        except KeyboardInterrupt:
            stop.set()
            raise StageError(
                f"Interrupted while the searches and enumerations of run {self._run_id} "
                "were running. Executions that were already created keep running on "
                "the platform.",
                stage=_STAGE_SEARCH,
                fix=(
                    "Call plan() again with the same run id to pick them up "
                    "instead of creating them again."
                ),
            ) from None
        except Exception:
            stop.set()
            raise
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    @staticmethod
    def _collect(pending: list[futures.Future]) -> None:
        """Wait for the workers in short slices, so that an interrupt is seen within one.

        Args:
            pending: The futures of the workers, in the order they were submitted.

        Raises:
            Exception: The exception a worker raised. When both workers failed
                in the same wait, a platform restriction if there is one, and
                otherwise the exception of the worker that was submitted first,
                except that one that only says the call was stopped goes last;
                the other one is logged.
        """
        order = {future: number for number, future in enumerate(pending)}
        remaining = set(pending)
        while remaining:
            done, remaining = futures.wait(
                remaining,
                timeout=_COLLECT_SLICE_SECONDS,
                return_when=futures.FIRST_EXCEPTION,
            )
            failed = [
                error
                for future in sorted(done, key=order.__getitem__)
                if (error := future.exception()) is not None
            ]
            if failed:
                # Re-raises the error that a worker raised, whatever its class.
                raise _reported(failed)  # NOSONAR

    def _search_stage(
        self, runner: _StepRunner, factory: _StepFactory
    ) -> list[_StepOutcome]:
        """Carry out the searches, one execution per mode.

        Args:
            runner: The step runner.
            factory: The step factory.

        Returns:
            One outcome per mode.
        """
        return runner.run(
            [factory.search_step(mode) for mode in factory.search_modes()]
        )

    def _enumeration_stage(
        self, runner: _StepRunner, factory: _StepFactory
    ) -> list[_StepOutcome]:
        """Carry out the enumerations, one execution per site.

        Sites run one after the other unless ``max_parallel_sites`` is above 1.
        Sites that run together are waited for like the two stages are: the
        first error is raised without waiting for the sites that are still
        running, a platform restriction is raised ahead of another error, and the
        errors that are not raised are logged.

        Args:
            runner: The step runner.
            factory: The step factory.

        Returns:
            One outcome per site, in site order; none when enumeration is off.

        Raises:
            Exception: The error of a site, chosen as described above.
        """
        if not self._enumeration.enabled:
            return []
        steps = [
            factory.enumeration_step(site, atoms) for site, atoms in self._sites.items()
        ]
        workers = min(self._enumeration.max_parallel_sites, len(steps))
        if workers <= 1:
            return [runner.run([step])[0] for step in steps]
        pool = futures.ThreadPoolExecutor(max_workers=workers)
        try:
            pending = [pool.submit(runner.run, [step]) for step in steps]
            self._collect(pending)
            return [future.result()[0] for future in pending]
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    def _assemble(
        self,
        searches: Sequence[_StepOutcome],
        enumerations: Sequence[_StepOutcome],
    ) -> Any:
        """Assemble the results of the free steps into the candidates.

        Args:
            searches: The outcomes of the searches.
            enumerations: The outcomes of the enumerations.

        Returns:
            The assembly result.

        Raises:
            StageError: If the steps returned no rows, or no candidate is left.
        """
        sources: dict[str, pd.DataFrame] = {}
        for outcome in searches:
            frame = _rows_of(outcome)
            if not frame.empty:
                sources[f"{_SOURCE_SEARCH_PREFIX}{outcome.step.index}"] = (
                    search_hits_to_candidates(
                        frame, mode=outcome.step.label, parent_smiles=self._hit_smiles
                    )
                )
        for outcome in enumerations:
            frame = _rows_of(outcome)
            if not frame.empty:
                sources[f"{_SOURCE_ENUM_PREFIX}{outcome.step.index}"] = (
                    enumeration_to_candidates(
                        frame, site=outcome.step.label, parent_smiles=self._hit_smiles
                    )
                )
        if not sources:
            raise _no_rows_error(searches, enumerations)
        logger.info(
            "starting assemble: %d row(s) from %d source(s)",
            sum(len(frame) for frame in sources.values()),
            len(sources),
        )
        return assemble_candidates(
            sources,
            hit_smiles=self._hit_smiles,
            budget=self._budget,
            run_id=self._run_id,
            seed=self._seed,
            shares=self._shares,
            property_filters=self._property_filters,
            fixed_core=self._fixed_core,
            fixed_core_format=self._core_format,
            fixed_core_scope=self._fixed_core_scope,
            exclude=self._exclude,
        )

    # -- price -------------------------------------------------------------------

    def _estimate(
        self, unit_price: float | None, probe: bool, n_candidates: int
    ) -> tuple[float | None, str, list[str]]:
        """Work out the price estimate of docking the candidates.

        The price of one candidate that was found is kept on the instance, for the
        check that comes before registering.

        Args:
            unit_price: The caller's price of one candidate, or ``None``.
            probe: Whether to read the price from a quote.
            n_candidates: How many candidates would be docked.

        Returns:
            The estimate (or ``None``), where it comes from and any warnings.
        """
        if unit_price is not None:
            self._price = _Price(unit_price, _BASIS_CALLER)
            return unit_price * n_candidates, _BASIS_CALLER, []
        if not probe:
            return None, _BASIS_UNAVAILABLE, []
        quote = self._probe_quote()
        if quote is None:
            return None, _BASIS_UNAVAILABLE, ["the probe quote carried no price"]
        if quote <= 0:
            return None, _BASIS_PROBE_ZERO, []
        self._price = _Price(quote, _BASIS_PROBE)
        return quote * n_candidates, _BASIS_PROBE, []

    def _probe_quote(self) -> float | None:
        """Quote docking the hit alone, read the price and cancel the quote.

        The quote is created with the quote flag, so nothing runs, and it is never
        confirmed. The docking object learns the quote only from a read of the
        execution, so it is synced before the price is read. Its name is not one
        of the run's, so it never counts towards the run's executions or its cost.

        Returns:
            The quoted total, or ``None`` when the quote carries no price.

        Raises:
            StageError: If the probe did not park as a quote, or the platform or
                the network failed it.
        """
        client = self._client
        sync_inputs(client, self._protein, self._reference_ligand, self._reference_pose)
        probe_name = f"quote-probe-{self._run_id[:8]}"
        settings = self._docking
        chosen = {
            name: getattr(settings, name)
            for name in _DOCKING_PASSED_SETTINGS
            if getattr(settings, name) is not None
        }
        docking = ConstrainedDocking(
            protein=self._protein,
            pocket=self._pocket,
            reference_ligand=self._reference_ligand,
            reference_pose=self._reference_pose,
            ligands=LigandSet(ligands=[self._reference_ligand]),
            client=client,
            name=probe_name,
            **chosen,
        )
        self._guard.check()
        try:
            docking.start(quote=True)
            docking.sync()
            if docking.status != _QUOTED:
                raise StageError(
                    f"The price probe did not park as a quote (it is {docking.status}).",
                    stage=_STAGE_DOCK,
                )
            return docking.estimate
        except (PlatformRestrictionError, WorkflowError):
            raise
        except (DeepOriginException, httpx.TransportError) as error:
            raise StageError(
                f"The price probe of run {self._run_id} failed ({error}). It is a "
                "quote that is never confirmed, so nothing was spent; if the "
                "platform stored it before the answer was lost, a quote named "
                f"{probe_name!r} is parked and costs nothing.",
                stage=_STAGE_DOCK,
                fix=(
                    "Call plan() again, or pass a unit_price instead of "
                    "probe_price. The parked quote, if there is one, can be "
                    "cancelled with client.executions.cancel."
                ),
            ) from error
        finally:
            self._cancel_probe(docking)

    @staticmethod
    def _cancel_probe(docking: ConstrainedDocking) -> None:
        """Cancel the price probe, whatever state it is in.

        A quote that stays parked costs nothing, so a failure here is only logged.

        Args:
            docking: The probe.
        """
        if docking.id is None:
            return
        try:
            docking.cancel()
        except (ValueError, DeepOriginException, httpx.TransportError) as error:
            logger.warning("could not cancel the price probe %s: %s", docking.id, error)

    # -- status, cancel and runs -------------------------------------------------

    def _list(self) -> pd.DataFrame:
        """List the executions of the run from the platform.

        Returns:
            The run's executions, oldest first.
        """
        return list_run_executions(
            self._client, run_id=self._run_id, project_id=self._project_id
        )

    def status(self, *, deep: bool = False) -> WorkflowStatus:
        """Read what the platform shows about the run. Nothing is created.

        The state, the committed and the quoted cost are derived from the
        executions of the run as the platform lists them, which is taken at face
        value: a listing that hides executions shows less than the run holds, and
        a note says when only free steps are listed. With ``deep=True`` the docking
        scores of the candidates this instance has registered are read as well, to
        fill ``has_gaps`` and ``free_docked``; an instance that has registered no
        candidates, or whose run stopped before the protein reached the
        platform, leaves them unknown and says so in the notes.

        Args:
            deep: Whether to read the docking results too (slower).

        Returns:
            The status.
        """
        return self._status_from(self._list(), deep=deep)

    def _status_from(
        self,
        rows: pd.DataFrame,
        *,
        deep: bool,
        extra_notes: Sequence[str] = (),
    ) -> WorkflowStatus:
        """Derive a status from a listing of the run's executions.

        Args:
            rows: The run's executions.
            deep: Whether to read the docking results too.
            extra_notes: Remarks to put after the others.

        Returns:
            The status.
        """
        state = _derive_state(rows)
        notes = _execution_notes(rows)
        stages = self._stages
        has_gaps: bool | None = None
        free_docked: int | None = None
        if deep:
            has_gaps, free_docked, extra, deep_notes = self._deep(rows, state)
            stages = stages + extra
            notes.extend(deep_notes)
        if self._guard.seconds_left() is None:
            notes.append(
                "the access token has no readable expiry, so the token check is off"
            )
        notes.extend(extra_notes)
        return WorkflowStatus(
            run_id=self._run_id,
            state=state,
            stages=stages,
            committed_cost=CostLedger.from_executions(rows, None).committed,
            quoted_cost=_quoted_cost(rows),
            max_cost=self._max_cost,
            has_gaps=has_gaps,
            free_docked=free_docked,
            executions=rows,
            notes=tuple(notes),
        )

    def _deep(
        self, rows: pd.DataFrame, state: str
    ) -> tuple[bool | None, int | None, tuple[StageCount, ...], list[str]]:
        """Read the docking scores of the registered candidates.

        Args:
            rows: The run's executions.
            state: The derived state of the run.

        Returns:
            Whether any candidate has no score, how many were docked without the
            constraint, the docking stage count and remarks. The first two are
            ``None`` when they cannot be known.
        """
        table = self._table
        if table is None or _COL_LIGAND_ID not in table:
            return (
                None,
                None,
                (),
                [
                    "this instance has registered no candidates, so docking results "
                    "were not read: has_gaps and free_docked are unknown"
                ],
            )
        ids = [str(i) for i in table[_COL_LIGAND_ID].dropna().unique()]
        if not ids:
            return None, None, (), ["no candidate has a ligand id yet: nothing to read"]
        if state != _STATE_FINISHED:
            return (
                None,
                None,
                (),
                [
                    f"the run is {state}: docking results are not final, so has_gaps and "
                    "free_docked are unknown"
                ],
            )
        protein_id = getattr(self._protein, "id", None)
        if not isinstance(protein_id, str) or not protein_id:
            return (
                None,
                None,
                (),
                [
                    "the protein is not on the platform yet, so docking results "
                    "were not read: has_gaps and free_docked are unknown"
                ],
            )
        docking_ids = rows.loc[
            rows[_COL_STEP] == EXECUTION_STEP_DOCK, _COL_EXECUTION_ID
        ]
        scores = read_scores(
            self._client,
            ligand_ids=ids,
            execution_ids=[str(i) for i in docking_ids],
            protein_id=protein_id,
        )
        missing = len(ids) - len(scores)
        stage = StageCount(
            _STAGE_DOCK,
            len(ids),
            len(scores),
            0,
            missing,
            0,
            {CANDIDATE_REASON_NO_POSE: missing} if missing else {},
        )
        constrained = _constrained_mask(scores)
        remarks = (
            [
                f"{missing} candidate(s) have no pose row. A docking execution "
                "that finished a moment ago may not have its results ingested "
                "yet, and a candidate that is waiting for them looks like one "
                "without a pose: call status(deep=True) again before treating "
                "them as failed"
            ]
            if missing
            else []
        )
        return missing > 0, int((~constrained).sum()), (stage,), remarks

    def cancel(self) -> WorkflowStatus:
        """Cancel every execution of the run that can still be cancelled.

        A parked quote, and an execution that is created, queued, running,
        suspended, finishing or waiting for a callback, is cancelled. An
        enumeration the service has taken cannot be cancelled and finishes by
        itself: it is listed in the notes. One parked as a quote has not been
        taken and nothing would finish it, so it is cancelled like any other
        quote. An execution that is already confirmed and running is cancelled
        too, but what it has already used may still be charged.

        It does not stop another call that is still working on the same run id:
        that call may create the cancelled executions again. Interrupt that call
        first, then cancel.

        It acts on the executions the platform lists for the run: one that the
        listing does not show is not cancelled.

        Returns:
            The status after cancelling, with a note for every execution that
            could not be cancelled.
        """
        rows = self._list()
        notes = []
        for _, row in rows[rows[_COL_STATUS].isin(_CANCELLABLE_STATES)].iterrows():
            note = self._cancel_row(row)
            if note is not None:
                notes.append(note)
        return self._status_from(self._list(), deep=False, extra_notes=notes)

    def _cancel_row(self, row: pd.Series) -> str | None:
        """Cancel one execution of the run, or say why it was not.

        An enumeration the service has taken is left to finish. One that is
        parked as a quote is cancelled: nothing is running, so the note would
        not be true of it, and a step the run finds parked is cancelled on the
        way through anyway.

        A conflict means the state changed, so it is read again before a second
        attempt. A read that the platform refuses, or that the network does not
        carry, is a note like any other: the executions after this one are still
        cancelled.

        Args:
            row: A row of the run's executions.

        Returns:
            A remark when the execution was not cancelled, else ``None``.
        """
        name = row[_COL_NAME]
        if row[_COL_STEP] == EXECUTION_STEP_ENUM and row[_COL_STATUS] != _QUOTED:
            return f"{name} cannot be cancelled: an enumeration finishes by itself"
        execution_id = str(row[_COL_EXECUTION_ID])
        error = self._try_cancel(execution_id)
        if error is not None and error.http_status == _HTTP_CONFLICT:
            try:
                state = self._client.executions.get(execution_id).get(_COL_STATUS)
            except (DeepOriginException, httpx.TransportError) as read_error:
                logger.warning(
                    "could not read %s after a conflict: %s", name, read_error
                )
                return f"{name} could not be cancelled: its state could not be read"
            error = (
                self._try_cancel(execution_id) if state in _CANCELLABLE_STATES else None
            )
        if error is None:
            return None
        logger.warning("could not cancel %s: %s", name, error)
        return f"{name} could not be cancelled: {error.user_message}"

    def _try_cancel(self, execution_id: str) -> DeepOriginException | None:
        """Ask the platform to cancel one execution.

        Args:
            execution_id: The execution.

        Returns:
            The error the platform answered with, or ``None`` when it cancelled.
            A network error is wrapped, so that it is a note like any other and
            the executions after this one are still cancelled.
        """
        try:
            self._client.executions.cancel(execution_id)
        except DeepOriginException as error:
            return error
        except httpx.TransportError as error:
            return DeepOriginException(
                title="The platform could not be reached",
                message=f"the platform could not be reached: {error}",
            )
        return None

    @staticmethod
    def find_runs(
        *,
        client: DeepOriginClient | None = None,
        project_id: str | None = None,
        created_after: datetime | str | None = None,
    ) -> pd.DataFrame:
        """List the runs found in a project. Nothing is created or cancelled.

        This is the way back to a run id that was not written down: the
        executions of every run carry its name, so they are grouped by the run
        they belong to. The runs are those that the platform's listing shows; an
        execution it leaves out is not counted.

        Args:
            client: The platform client. Defaults to ``DeepOriginClient()``.
            project_id: The project to look in. Defaults to the client's project;
                one of the two is required.
            created_after: Only executions created after this instant, a
                timezone-aware ``datetime`` or an ISO string. All of them when
                ``None``.

        Returns:
            One row per run, oldest first: ``run_id``, ``run8`` (the first 8
            characters, as the names carry them), ``n_executions``,
            ``first_created``, ``states`` (status to number of executions),
            ``committed_cost`` (the docking quotes that were confirmed) and
            ``n_docking``.

        Raises:
            ValueError: If no project is given.
        """
        platform = client if client is not None else DeepOriginClient()
        project = _checked_project(project_id, platform)
        return list_runs(platform, project_id=project, created_after=created_after)


# -- helpers of the workflow ----------------------------------------------------


def _checked_settings(name: str, value: Any, cls: type) -> Any:
    """Return a settings object, using the default when none was given.

    Args:
        name: The argument name, for the error message.
        value: The settings object or ``None``.
        cls: The settings class.

    Returns:
        ``value``, or ``cls()`` when ``value`` is ``None``.

    Raises:
        ValueError: If ``value`` is not an instance of ``cls``.
    """
    if value is None:
        return cls()
    if not isinstance(value, cls):
        raise ValueError(f"{name} must be a {cls.__name__}{_GOT}{type(value).__name__}")
    return value


def _checked_run_name(run_name: str | None, run_id: str) -> str:
    """Return the run's label.

    Args:
        run_name: The caller's label, or ``None``.
        run_id: The run id.

    Returns:
        The label, ``run-`` and the first 8 characters of the run id by default.

    Raises:
        ValueError: If a label is given that is not a non-empty string.
    """
    if run_name is None:
        return f"run-{run_id[:8]}"
    if not isinstance(run_name, str) or not run_name.strip():
        raise ValueError(f"run_name must be a non-empty string, got {run_name!r}")
    return run_name


def _checked_choice(name: str, value: Any, allowed: Sequence[str]) -> str:
    """Return ``value`` when it is one of the allowed strings.

    Args:
        name: The argument name, for the error message.
        value: The value to check.
        allowed: The accepted strings.

    Returns:
        The value.

    Raises:
        ValueError: If it is not one of them.
    """
    if value not in allowed:
        raise ValueError(f"{name} must be one of {list(allowed)}{_GOT}{value!r}")
    return value


def _checked_hit_smiles(reference_ligand: Any) -> str:
    """Return the SMILES of the hit.

    Args:
        reference_ligand: The hit.

    Returns:
        Its SMILES string.

    Raises:
        ValueError: If it has none.
    """
    smiles = getattr(reference_ligand, _COL_SMILES, None)
    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError("reference_ligand needs a SMILES string")
    return smiles


def _checked_project(project_id: str | None, client: DeepOriginClient | None) -> str:
    """Return the project to work in.

    Args:
        project_id: The caller's project, or ``None``.
        client: The caller's client, or ``None``.

    Returns:
        ``project_id``, or the client's project.

    Raises:
        ValueError: If neither gives a project.
    """
    project = project_id or (
        getattr(client, "project_id", None) if client is not None else None
    )
    if not isinstance(project, str) or not project.strip():
        raise ValueError("a project id is required")
    return project


def _steps_stage(
    stage: str,
    outcomes: Sequence[_StepOutcome],
    cap_note: str,
    *,
    asked_for: int | None = None,
    extra_notes: Sequence[str] = (),
) -> StageCount:
    """Count the free steps of one stage.

    Args:
        stage: The stage name.
        outcomes: The outcomes of the stage's steps.
        cap_note: The prefix of the note for a result the tool cut short.
        asked_for: The rows each step was asked for, or ``None`` when the step
            was given no count. A step that returned fewer rows than this
            without reporting a cut-short result is noted as well: the tool
            returns the count whenever it finds that many, so a short result
            means it ran out of products.
        extra_notes: Notes about the stage as a whole, added after the others.

    Returns:
        The count: executions requested, completed with results read, failed, with
        notes for empty results, cut-short results, results below the count that
        was asked for and executions that were found instead of created.
    """
    done = [
        (outcome, outcome.result) for outcome in outcomes if outcome.result is not None
    ]
    failed = len(outcomes) - len(done)
    notes = []
    adopted = sum(1 for outcome in outcomes if outcome.adopted)
    if adopted:
        notes.append(f"adopted:{adopted}")
    for outcome, result in done:
        if result.frame.empty:
            notes.append(f"empty_result:{outcome.step.label}")
        elif _below_target(result, asked_for):
            notes.append(f"below_target:{outcome.step.label}")
        if result.cap_hit:
            notes.append(f"{cap_note}:{outcome.step.label}")
    notes.extend(extra_notes)
    return StageCount(
        stage,
        len(outcomes),
        len(done),
        0,
        failed,
        0,
        {CANDIDATE_REASON_EXECUTION_FAILED: failed} if failed else {},
        tuple(notes),
    )


def _enumeration_warning(outcome: _StepOutcome, asked_for: int | None) -> str | None:
    """Say what to know about one site's products before running.

    Args:
        outcome: The outcome of the site's enumeration.
        asked_for: The products the site was asked for, or ``None`` when no count
            was given and the tool's own limit applies.

    Returns:
        The warning text, or ``None`` when the site returned what was asked for.
        For a result the tool cut short it says which limit was reached: the
        count that was asked for, or the tool's own when none was.
    """
    result = outcome.result
    if result is None:
        return None
    site = outcome.step.label
    if result.cap_hit and asked_for is None:
        return (
            f"the enumeration of site {site} stopped at the tool's own limit, "
            "because no target_count was set: the products kept are a sample, and "
            "more exist (EnumerationSettings(target_count=...) sets the number "
            "to ask for)"
        )
    if result.cap_hit:
        return (
            f"the enumeration of site {site} returned as many products as it was "
            "asked for: the products kept are a sample, and more exist"
        )
    if _below_target(result, asked_for):
        return (
            f"the enumeration of site {site} returned {len(result.frame)} of the "
            f"{asked_for} products asked for: the tool ran out of distinct "
            "products for that site within its search, so these are all it found"
        )
    return None


def _no_rows_warning(library: str) -> str:
    """Say what a library that returned no row at all may mean, by how it is searched.

    A library that scores by fingerprint is searched with the cutoff of the
    run, so nothing in it may have reached that cutoff, and it shares its
    search with the other libraries of the kind, which may have answered while
    the tool could not search this one. A catalogue library runs its own
    similarity search, takes no cutoff and is searched apart, so the cutoff is
    not the reason it returned nothing.

    Args:
        library: The library.

    Returns:
        The warning.
    """
    if library in LIGAND_SEARCH_CAPPED_LIBRARIES:
        return (
            f"the search of {library} came back with no rows at all: it found "
            "nothing for this structure. It searches by its own method, so the "
            "threshold of this run is not sent to it and a lower threshold would "
            "not change that"
        )
    return (
        f"the search of {library} came back with no rows at all: either nothing "
        "in it is similar enough at the threshold of this run (a lower "
        "threshold finds more), or the tool could not search it while the other "
        "libraries answered, which the log of the search execution shows. "
        "Searching it again with another threshold needs a new run id"
    )


def _libraries_without_rows(
    outcomes: Sequence[_StepOutcome], requested: Sequence[str]
) -> tuple[str, ...]:
    """Name the libraries that were searched and returned no row at all.

    The tool fails a search when every library of it fails. A library that no
    row names was therefore searched and returned nothing, or was one of several
    in a search and was left out while the others answered. The catalogue
    library is searched on its own, so when it is named here it was searched and
    returned nothing. Nothing else compares what came back with what was asked
    for.

    Args:
        outcomes: The outcomes of the searches.
        requested: The libraries the settings asked for.

    Returns:
        The requested libraries that no row names, in the order they were
        asked for; nothing when no result says which library its rows came
        from.
    """
    answered: set[str] = set()
    named = False
    for outcome in outcomes:
        frame = _rows_of(outcome)
        if _COL_LIBRARY not in frame.columns:
            continue
        named = True
        answered.update(str(value) for value in frame[_COL_LIBRARY].dropna().unique())
    if not named:
        return ()
    return tuple(library for library in requested if library not in answered)


def _constrained_mask(scores: pd.DataFrame) -> pd.Series:
    """Say for each score whether its docking was constrained.

    A score that does not say counts as constrained: only a docking that is known
    to have run without the constraint is counted as free. The values are read one
    by one, so no version of pandas has to guess a type for a column that holds
    truth values and missing ones together.

    Args:
        scores: The scores read back, with a ``constrained`` column.

    Returns:
        A boolean series on the index of ``scores``.
    """
    return pd.Series(
        [True if pd.isna(value) else bool(value) for value in scores[_COL_CONSTRAINED]],
        index=scores.index,
        dtype=bool,
    )


def _below_target(result: _Read, asked_for: int | None) -> bool:
    """Say whether a result holds fewer rows than the step was asked for.

    Args:
        result: The rows a step returned and what the tool said about them.
        asked_for: The rows the step was asked for, or ``None``.

    Returns:
        ``True`` when a count was asked for, the tool did not report the result
        as cut short and fewer rows came back than were asked for.
    """
    if asked_for is None or result.cap_hit:
        return False
    return len(result.frame) < asked_for


def _raise_for_failures(outcomes: Sequence[_StepOutcome]) -> None:
    """Stop when a search or enumeration failed for good.

    Args:
        outcomes: The outcomes of every free step.

    Raises:
        StageError: Naming each failed step with its execution ids and reasons.
    """
    failed = [outcome for outcome in outcomes if outcome.result is None]
    if not failed:
        return
    lines = [
        f"{outcome.step.kind} {outcome.step.label}: "
        + ("; ".join(outcome.failures) or "no execution was created")
        for outcome in failed
    ]
    raise StageError(
        "A search or enumeration failed every attempt: " + " | ".join(lines),
        stage=_STAGE_SEARCH
        if failed[0].step.kind == EXECUTION_STEP_SEARCH
        else _STAGE_ENUMERATE,
        fix=(
            "Look at the reasons above. The step has used up the attempts the "
            "platform shows for it, so another call under the same limits "
            "creates nothing and stops here again: build the workflow again "
            "with the same run id and the same inputs and a higher "
            "limits.max_free_step_attempts to let it try once more, or start a "
            "new run id once the cause is dealt with."
        ),
    )


def _step_counts(name: str, outcomes: Sequence[_StepOutcome]) -> str:
    """Say how many steps of a stage were asked for, how many completed and which were empty.

    Args:
        name: What the steps are called, in the plural.
        outcomes: The outcomes of the stage's steps.

    Returns:
        The counts as one phrase.
    """
    done = [outcome for outcome in outcomes if outcome.result is not None]
    empty = [outcome.step.label for outcome in done if _rows_of(outcome).empty]
    text = f"{name}: {len(outcomes)} requested, {len(done)} completed"
    return f"{text}, empty: {', '.join(empty)}" if empty else text


def _no_rows_error(
    searches: Sequence[_StepOutcome], enumerations: Sequence[_StepOutcome]
) -> StageError:
    """Build the error for searches and enumerations that returned no row at all.

    Args:
        searches: The outcomes of the searches.
        enumerations: The outcomes of the enumerations.

    Returns:
        The error, which gives the counts of each stage.
    """
    counts = "; ".join(
        (_step_counts("searches", searches), _step_counts("enumerations", enumerations))
    )
    return StageError(
        f"No candidates: the searches and enumerations returned no rows ({counts}).",
        stage=_STAGE_ASSEMBLE,
        fix=(
            "Lower the search threshold or check the core, and call again with a "
            "new run id: the same run id refuses a search or an enumeration "
            "whose inputs changed."
        ),
    )


def _rows_of(outcome: _StepOutcome) -> pd.DataFrame:
    """Return the rows a completed step produced.

    Args:
        outcome: The outcome of a step that completed.

    Returns:
        Its results; empty for a step that has none.
    """
    result = outcome.result
    return result.frame if result is not None else pd.DataFrame()


def _filtered_warning(stage: StageCount) -> str | None:
    """Say so when the assembly's checks removed most of the rows that entered it.

    Rows that repeat another row, and rows cut to the budget, are not counted:
    they leave in every run. What is counted is what the checks rejected.

    Args:
        stage: The assembly stage count.

    Returns:
        The warning text, or ``None`` when the checks removed no more than the
        share ``_FILTERED_WARNING_FRACTION`` of the rows.
    """
    rejected = {
        reason: number
        for reason, number in stage.reasons.items()
        if reason not in _NOT_A_REJECTION
    }
    total = sum(rejected.values())
    if stage.n_in == 0 or total <= _FILTERED_WARNING_FRACTION * stage.n_in:
        return None
    listing = ", ".join(f"{reason}: {number}" for reason, number in rejected.items())
    return (
        f"the checks removed {total} of {stage.n_in} candidate rows ({listing}): "
        "look at dropped for each one"
    )


def _prescreen_warning(stage: StageCount) -> str:
    """Describe what the local docking-input screen removed.

    Args:
        stage: The prescreen stage count.

    Returns:
        The warning text.
    """
    return (
        f"the local docking-input screen removed {stage.n_dropped} of "
        f"{stage.n_in} candidates ({', '.join(stage.notes)}): the number of "
        "candidates is below the budget"
    )


def _empty_after_prescreen(stage: StageCount) -> StageError:
    """Build the error for a screen that left no candidate.

    Args:
        stage: The prescreen stage count.

    Returns:
        The error.
    """
    return StageError(
        f"No candidates are left after the local docking-input screen: all "
        f"{stage.n_in} were removed ({', '.join(stage.notes)}).",
        stage=_STAGE_PRESCREEN,
        fix="Check the structures of the pool, or set docking.prescreen to False.",
    )
