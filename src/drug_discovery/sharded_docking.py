"""Plan docking batches, read scores back by ligand, and keep a cost ledger.

Docking a large candidate set is done in batches (shards), each its own platform
execution. Three small pieces decide whether that is safe. The planner and the
read-back hold no state of their own; the ledger holds a little, in memory, on
top of what the platform already holds:

- :func:`plan_shards` splits the ligands into balanced batches.
- :func:`read_scores` reads what the batches produced, by ligand and only from
  the executions of the run. An execution that failed is not read as "no
  results": whether a ligand has a score is decided by the rows found for it,
  never by the status of the execution that was meant to produce them. Another
  run's results for the same ligand never count.
- :class:`CostLedger` is the running total of quotes that were confirmed. It is
  re-derived from the executions the platform lists, so a run that is resumed
  cannot spend its cap twice. On top of that listing it keeps, in memory, the
  quotes of the shards about to be confirmed and a floor under the total: what
  it confirmed itself, which a listing that is blind to those cannot undo.

Scores here are ``pose_score``: higher is better. They must not be mixed with
``binding_energy``, which the same rows carry and where lower is better.

:func:`dock_in_shards` puts the three together into the driver that spends money,
and its rules are the reason this module exists:

- Every shard is first created as a quote (no money moves). Nothing is confirmed
  until the quotes of the whole round are known and, together with what the run
  has already committed, fit under the spending cap the caller gave.
- A confirm must show that the execution left the quoted state; a confirm that
  did nothing stops the round instead of reading as a run that never happens.
- The platform is the only memory. Executions carry a name derived from their
  inputs, so a run that is called again adopts what exists and creates only what
  is missing, and the cost ledger is re-derived from the executions before every
  wave. Two executions can still carry one name (nothing on the platform stops
  it): the oldest one that was confirmed proceeds, else the oldest quote, else
  the oldest one the platform has not quoted yet, and a quote of this driver's
  that does not proceed is cancelled before any confirm.
- Results are read by ligand after ingestion has finished. A ligand has a score
  or it does not; the status of the execution never decides it.
- The docking tool checks its inputs when an execution is created and rejects
  the whole request if one ligand fails a check. The platform keeps such an
  execution as failed and never quotes it, so nothing is spent. When the checks
  that failed can be caused by a single ligand, the shard is split in halves to
  find the ligands at fault, which costs only creates, and the rest is docked;
  when the rejection could be about anything else, the call stops. The ligands
  found are counted and reported, never dropped silently.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from concurrent import futures
from dataclasses import dataclass, field
import functools
import hashlib
import inspect
import logging
import math
import numbers
import re
import threading
import time
from typing import TYPE_CHECKING, Any, Literal

import httpx
import numpy as np
import pandas as pd

from deeporigin.drug_discovery.candidate_pool import StageCount
from deeporigin.drug_discovery.constrained_docking import ConstrainedDocking
from deeporigin.drug_discovery.docking_common import resolve_docking_box_geometry
from deeporigin.drug_discovery.docking_prescreen import checked_elements
from deeporigin.drug_discovery.run_identity import (
    EXECUTION_STEP_DOCK,
    _awaiting_quote,
    _never_quoted,
    _proceeding_rank,
    cancelled_after_an_unfinished_confirm,
    committed_cost,
    counts_toward_cost,
    execution_name,
    is_create_rejection,
    list_run_executions,
    order_executions,
    param_hash,
    rejection_check_names,
    select_execution,
    validate_run_id,
)
from deeporigin.drug_discovery.structures.ligand import Ligand, LigandSet
from deeporigin.exceptions import (
    ApprovalError,
    DeepOriginException,
    PlatformRestrictionError,
    RunMismatchError,
    StageError,
    WorkflowError,
)
from deeporigin.platform.constants import TERMINAL_STATES
from deeporigin.platform.errors import raise_for_platform_restriction
from deeporigin.platform.executions import quotation_total
from deeporigin.utils.constants import (
    CANDIDATE_BINDING_ENERGY_COLUMN,
    CANDIDATE_DOCK_CONSTRAINED_COLUMN,
    CANDIDATE_DOCK_EXECUTION_COLUMN,
    CANDIDATE_DOCK_REASON_COLUMN,
    CANDIDATE_DOCK_ROUND_COLUMN,
    CANDIDATE_DOCK_STATUS_COLUMN,
    CANDIDATE_DOCK_STATUS_FAILED,
    CANDIDATE_DOCK_STATUS_PENDING,
    CANDIDATE_DOCK_STATUS_SCORED,
    CANDIDATE_DOCK_STATUS_SKIPPED,
    CANDIDATE_DOCK_TABLE_DTYPES,
    CANDIDATE_DOCK_TOOL_VERSION_COLUMN,
    CANDIDATE_POSE_ID_COLUMN,
    CANDIDATE_POSE_SCORE_COLUMN,
    CANDIDATE_REASON_COST_CAP,
    CANDIDATE_REASON_DOCK_PREFLIGHT_REJECTED,
    CANDIDATE_REASON_INGESTION_PENDING,
    CANDIDATE_REASON_NO_POSE,
    CANDIDATE_REASON_REGISTRATION_UNRESOLVED,
    CANDIDATE_STRUCTURE_KEY_COLUMN,
    DATA_PLATFORM_INGESTION_TIMEOUT_SECONDS,
    DOCKING_COST_TOLERANCE,
    DOCKING_ENTITY_RESOLUTION_CHECK,
    DOCKING_FILE_DOWNLOAD_CHECK,
    DOCKING_PER_LIGAND_CHECKS,
    DOCKING_REJECTED_TOLERATED,
    DOCKING_SHARED_INPUT_CHECKS,
    DOCKING_TRANSIENT_CHECKS,
    DOCKING_UNREADABLE_STRUCTURE_CHECK,
    DOCKING_UNSAFE_PATH_CHECK,
    EXECUTION_ID_QUERY_BATCH_SIZE,
    LIGAND_ID_QUERY_BATCH_SIZE,
)

if TYPE_CHECKING:
    from deeporigin.platform.client import DeepOriginClient

__all__ = [
    "MIN_SHARD_SIZE",
    "CostLedger",
    "DockOutcome",
    "DockingSettings",
    "dock_in_shards",
    "plan_shards",
    "read_scores",
    "sync_inputs",
]

logger = logging.getLogger(__name__)

MIN_SHARD_SIZE = 4
"""The smallest shard size :func:`plan_shards` accepts.

With it, every shard of a round that has more than one ligand holds at least two
ligands, which is what a docking execution needs to be started normally.
"""

_RESULT_TYPE_POSE = "pose"
_PAGE_SIZE = 1000
_REFUSED_FILTER_STATUSES = frozenset((400, 422))
_AMOUNT = "amount"

_LIGAND_ID = "ligand_id"
_PROTEIN_ID = "protein_id"
_COMPUTE_JOB_ID = "compute_job_id"
_BEST_POSE = "best_pose"
_POSE_SCORE = "pose_score"
_BINDING_ENERGY = "binding_energy"
_POSE_ID = "pose_id"
_CONSTRAINED = "constrained"
_TOOL_VERSION = "tool_version"
_MEASURED_AT = "measured_at"
_STAMP = "_stamp"
_POSITION = "_position"
_RECORD_ID = "id"
_EQ = "eq"
_IN = "in"
_DATA = "data"
_OBJECT = "object"
_FLOAT = "float64"

_SELECT = [
    _RECORD_ID,
    _COMPUTE_JOB_ID,
    _TOOL_VERSION,
    _MEASURED_AT,
    _DATA,
]
"""Fields every result row is asked for. The ligand id is read from ``data``,
which is where the docking tool writes it and where the recorded answers of the
platform carry it."""
_SCORE_DTYPES: dict[str, str] = {
    _LIGAND_ID: _OBJECT,
    _POSE_SCORE: _FLOAT,
    _BINDING_ENERGY: _FLOAT,
    _POSE_ID: _OBJECT,
    _CONSTRAINED: "boolean",
    _COMPUTE_JOB_ID: _OBJECT,
    _TOOL_VERSION: _OBJECT,
    _MEASURED_AT: _OBJECT,
}
"""Columns of the frame :func:`read_scores` returns, with their pandas dtypes."""

_STEP = "step"
_STATUS = "status"
_QUOTE = "quote"
_EFFORT = "effort"
_CONSTRAINT_ENERGY = "constraint_energy"
_MCS_SMARTS = "mcs_smarts"
_MCS_SMILES = "mcs_smiles"
_POSE_RESULT_ID = "pose_result_id"
_HTTP_STATUS = "http_status"
_DTO_STATUS_REASON = "statusReason"
_CREATED = "Created"
_LEDGER_COLUMNS = (_STEP, _STATUS, _QUOTE, "started_known", "started_at")
_INTEGER_SETTINGS: tuple[tuple[str, int, int | None, bool], ...] = (
    (_EFFORT, 1, 5, True),
    ("batch_size", 1, None, True),
    ("shard_size", MIN_SHARD_SIZE, None, False),
    ("max_parallel_shards", 1, None, False),
    ("max_gap_rounds", 0, None, False),
    ("max_isolation_creates", 0, None, False),
)
"""Integer settings: name, smallest value, largest value, and whether ``None`` is allowed."""
_TEXT_SETTINGS = (_TOOL_VERSION, _MCS_SMARTS, _MCS_SMILES)


def _is_number(value: Any, kind: type) -> bool:
    """Tell whether ``value`` is a number of ``kind`` that can be read as one.

    A ``bool`` is not a number here. Neither is a NumPy time span: it counts as
    an integer and as a real number, but ``int`` and ``float`` refuse it in most
    of its units and read a bare count from the rest.

    Args:
        value: Any value.
        kind: ``numbers.Integral`` or ``numbers.Real``.

    Returns:
        ``True`` for a number of that kind.
    """
    return isinstance(value, kind) and not isinstance(value, (bool, np.timedelta64))


def _require_integer(
    name: str, value: Any, *, minimum: int, maximum: int | None = None
) -> int:
    """Check that ``value`` is an integer (not a ``bool``) inside ``[minimum, maximum]``.

    A NumPy integer is accepted and returned as a plain ``int``.

    Args:
        name: The setting's name, used in the message.
        value: The value to check.
        minimum: The smallest value allowed.
        maximum: The largest value allowed, or ``None`` for no upper bound.

    Returns:
        The value as an ``int``.

    Raises:
        ValueError: If the value is not an integer or is out of range.
    """
    if not _is_number(value, numbers.Integral):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    number = int(value)
    if number < minimum or (maximum is not None and number > maximum):
        bound = f"at least {minimum}" if maximum is None else f"{minimum} to {maximum}"
        raise ValueError(f"{name} must be {bound}, got {number}")
    return number


_NOT_A_FINITE_NUMBER = "{name} must be a finite number{what}, got {value!r}"
_AT_LEAST_0 = " of at least 0"


def _number_error(name: str, value: Any, what: str = "") -> ValueError:
    """Build the error for a value that is not the finite number it must be.

    Args:
        name: The setting's or argument's name, used in the message.
        value: The value that was given.
        what: What else the number must be, such as ``" of at least 0"``.

    Returns:
        The error to raise.
    """
    return ValueError(_NOT_A_FINITE_NUMBER.format(name=name, what=what, value=value))


def _as_finite_float(name: str, value: Any) -> float:
    """Return ``value`` as a plain ``float``, or raise.

    A NumPy float or any other real number is converted, so that what is stored
    can be put in a request body. A whole number too large for a float is not a
    finite number here and is refused like any other out-of-range value.

    Args:
        name: The setting's name, used in the message.
        value: The value to convert.

    Returns:
        The value as a ``float``.

    Raises:
        ValueError: If the value is a ``bool``, not a real number, or not finite.
    """
    if not _is_number(value, numbers.Real):
        raise _number_error(name, value)
    try:
        number = float(value)
    except (OverflowError, ValueError) as error:
        raise _number_error(name, value) from error
    if not math.isfinite(number):
        raise _number_error(name, value)
    return number


def _require_number(name: str, value: Any, *, positive: bool = False) -> float:
    """Check that ``value`` is a finite real number (not a ``bool``) and return it.

    Args:
        name: The setting's name, used in the message.
        value: The value to check.
        positive: Whether the value must also be greater than zero.

    Returns:
        The value as a plain ``float``.

    Raises:
        ValueError: If the value is not a finite number, or not positive when
            ``positive`` is set.
    """
    number = _as_finite_float(name, value)
    if positive and number <= 0:
        raise ValueError(f"{name} must be greater than zero, got {number}")
    return number


def _require_text(name: str, value: Any) -> None:
    """Check that ``value`` is a ``str``.

    Args:
        name: The setting's name, used in the message.
        value: The value to check.

    Raises:
        ValueError: If the value is not a string.
    """
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string, got {value!r}")


def _check_isolation_settings(max_rejected_fraction: Any, prescreen: Any) -> float:
    """Check the settings that govern the tool's input checks.

    Args:
        max_rejected_fraction: The share of a round's ligands that may be rejected.
        prescreen: Whether to screen the candidates locally.

    Returns:
        The fraction as a plain ``float``.

    Raises:
        ValueError: If the fraction is not a finite number from 0 to 1, or
            ``prescreen`` is not a ``bool``.
    """
    fraction = _require_number("max_rejected_fraction", max_rejected_fraction)
    if not 0 <= fraction <= 1:
        raise ValueError(
            f"max_rejected_fraction must be from 0 to 1, got {max_rejected_fraction}"
        )
    if not isinstance(prescreen, bool):
        raise ValueError(f"prescreen must be True or False, got {prescreen!r}")
    return fraction


@dataclass(frozen=True, kw_only=True)
class DockingSettings:
    """How the candidates are docked.

    ``None`` for ``effort``, ``constraint_energy``, ``batch_size`` and
    ``tool_version`` leaves the choice to the docking tool class, which then uses
    its own default.

    Attributes:
        effort: Docking effort, 1 to 5, or ``None`` for the tool's default.
        constraint_energy: Weight of the harmonic constraint, or ``None`` for the
            tool's default.
        batch_size: Number of ligands the tool works on at a time inside one
            execution, or ``None`` for the tool's default. It is the only
            passed setting that is not part of a shard's identity, because it
            changes how an execution works through its ligands and not what it
            docks: a call that resumes a run with another value adopts the
            executions that exist, which keep the value they were created with,
            and only the shards this call creates get the new one.
        tool_version: The tool version to run, or ``None`` for the SDK's pin.
        mcs_smarts: A SMARTS pattern that replaces the maximum common
            substructure derived from the reference. Exclusive with
            ``mcs_smiles``.
        mcs_smiles: A SMILES pattern that replaces the maximum common
            substructure derived from the reference. Exclusive with
            ``mcs_smarts``.
        shard_size: The most ligands in one execution. At least
            :data:`MIN_SHARD_SIZE`.
        max_parallel_shards: How many confirmed executions run at once. At least 1.
        max_gap_rounds: How many times ligands without a score are docked
            again. 0 means never. A round whose executions all completed and
            which leaves not one ligand of the run with a score is not followed
            by another: the results may be unreadable rather than missing.
        shard_timeout_seconds: How long to wait for one execution to finish,
            greater than zero.
        max_isolation_creates: How many executions a round may plan to find out
            which of its ligands the tool rejected. The round's budget is this
            number for each of its shards, and it is pooled: a shard may use
            more than its own share while another shard uses less. Each create
            is rejected or quoted without cost, but a fault that hits every
            shard must not turn into one create per ligand. What is counted is
            the splits a round plans, so a call that finds the splits an earlier
            call made counts them again. 0 allows no splitting; a shard of one
            ligand that the tool rejects is still set aside, which takes no
            create.
        max_rejected_fraction: The largest share of a round's ligands that may
            end rejected by the tool's input checks, from 0 to 1. A round with
            more is stopped before anything is confirmed, because that many
            rejections point at a fault and not at a few molecules. A round
            may always have up to
            :data:`~deeporigin.utils.constants.DOCKING_REJECTED_TOLERATED`
            rejected ligands, whatever the share, unless this is 0.
        prescreen: Whether the candidates are screened locally for the tool's
            input checks (:func:`~deeporigin.drug_discovery.docking_prescreen.screen_for_docking`)
            before they are registered. It is read by the code that prepares
            the candidates, not by :func:`dock_in_shards`.
        allowed_elements: The element symbols that the local screen accepts, or
            ``None`` for the list of the docking tool that the SDK carries
            (:data:`~deeporigin.utils.constants.DOCKING_SUPPORTED_ELEMENTS`).
            Give it when the tool accepts more elements than that list. Read by
            the code that prepares the candidates, like ``prescreen``.
    """

    effort: int | None = None
    constraint_energy: float | None = None
    batch_size: int | None = None
    tool_version: str | None = None
    mcs_smarts: str | None = None
    mcs_smiles: str | None = None
    shard_size: int = 500
    max_parallel_shards: int = 2
    max_gap_rounds: int = 2
    shard_timeout_seconds: float = 21_600.0
    max_isolation_creates: int = 400
    max_rejected_fraction: float = 0.05
    prescreen: bool = True
    allowed_elements: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        """Check every field and name the first one that is not valid.

        A NumPy integer in an integer field is stored as a plain ``int``, and a
        number in a float field as a plain ``float``.

        Raises:
            ValueError: If an integer field holds a ``bool`` or another type, a
                field is out of range, a text field is not a string,
                ``max_rejected_fraction`` is not a number from 0 to 1,
                ``prescreen`` is not a ``bool``, ``allowed_elements`` is not
                ``None`` or a collection of element symbols, or both
                ``mcs_smarts`` and ``mcs_smiles`` are set.
        """
        for name, minimum, maximum, optional in _INTEGER_SETTINGS:
            value = getattr(self, name)
            if value is None and optional:
                continue
            checked = _require_integer(name, value, minimum=minimum, maximum=maximum)
            object.__setattr__(self, name, checked)
        if self.constraint_energy is not None:
            object.__setattr__(
                self,
                "constraint_energy",
                _require_number(_CONSTRAINT_ENERGY, self.constraint_energy),
            )
        object.__setattr__(
            self,
            "shard_timeout_seconds",
            _require_number(
                "shard_timeout_seconds", self.shard_timeout_seconds, positive=True
            ),
        )
        for name in _TEXT_SETTINGS:
            value = getattr(self, name)
            if value is not None:
                _require_text(name, value)
        if self.mcs_smarts is not None and self.mcs_smiles is not None:
            raise ValueError("mcs_smarts and mcs_smiles are mutually exclusive")
        object.__setattr__(
            self,
            "max_rejected_fraction",
            _check_isolation_settings(self.max_rejected_fraction, self.prescreen),
        )
        object.__setattr__(
            self, "allowed_elements", checked_elements(self.allowed_elements)
        )


def _unique_ids(values: Sequence[str], name: str) -> list[str]:
    """Return the ids of ``values`` once each, in the order they first appear.

    Args:
        values: Ligand or execution ids.
        name: The argument's name, used in the message.

    Returns:
        The distinct ids.

    Raises:
        ValueError: If ``values`` is a single string, or any element is not a
            non-empty string.
    """
    if isinstance(values, str):
        raise ValueError(f"{name} must be a sequence of ids, not one string")
    seen: set[str] = set()
    unique: list[str] = []
    for position, value in enumerate(values):
        if not isinstance(value, str) or not value:
            raise ValueError(
                f"{name}[{position}] must be a non-empty string, got {value!r}"
            )
        if value not in seen:
            seen.add(value)
            unique.append(value)
    return unique


def plan_shards(ligand_ids: Sequence[str], shard_size: int) -> list[list[str]]:
    """Split ligands into balanced, contiguous shards that keep their order.

    The number of shards is the fewest that keeps each within ``shard_size``;
    the ligands are then spread so that shard sizes differ by at most one (the
    first shards are the larger ones). Every shard of a round with more than one
    ligand holds at least two ligands, because ``shard_size`` is at least
    :data:`MIN_SHARD_SIZE`: with ``k`` shards, ``n > shard_size * (k - 1)``, so
    ``n // k >= 2``. A ligand that appears more than once is planned once, at
    its first position, so that it is docked (and billed) once per round.

    Args:
        ligand_ids: Platform ligand ids, most important first.
        shard_size: The most ligands in one shard, at least :data:`MIN_SHARD_SIZE`.

    Returns:
        The shards, whose concatenation is the distinct ligand ids in the order
        given. An empty list for no ligands; one shard of one ligand for a
        single ligand.

    Raises:
        ValueError: If ``shard_size`` is not an integer of at least
            :data:`MIN_SHARD_SIZE`, or an id is not a non-empty string.
    """
    shard_size = _require_integer("shard_size", shard_size, minimum=MIN_SHARD_SIZE)
    ids = _unique_ids(ligand_ids, "ligand_ids")
    count = -(-len(ids) // shard_size)
    if count == 0:
        return []
    base, extra = divmod(len(ids), count)
    shards: list[list[str]] = []
    start = 0
    for index in range(count):
        size = base + (1 if index < extra else 0)
        shards.append(ids[start : start + size])
        start += size
    return shards


# -- cost ledger ---------------------------------------------------------------


def _require_amount(name: str, value: Any) -> float:
    """Check that ``value`` is a finite, non-negative real number and return it.

    Args:
        name: The argument's name, used in the message.
        value: The value to check.

    Returns:
        The value as a ``float``.

    Raises:
        ValueError: If the value is a ``bool``, not a real number, not finite, or
            negative.
    """
    if not _is_number(value, numbers.Real):
        raise _number_error(name, value, _AT_LEAST_0)
    try:
        number = float(value)
    except (OverflowError, ValueError) as error:
        raise _number_error(name, value, _AT_LEAST_0) from error
    if not math.isfinite(number) or number < 0:
        raise _number_error(name, value, _AT_LEAST_0)
    return number


def _reservation_name(amount: float, key: Hashable | None) -> str:
    """Name a reservation the way a caller presented it, for a log line.

    Args:
        amount: The amount the caller presented.
        key: The key the caller presented, or ``None`` when it presented none.

    Returns:
        The amount on its own, or the amount and the key it was given under.
    """
    return f"{amount}" if key is None else f"{amount} under {key!r}"


class CostLedger:
    """The total of confirmed quotes of a run, and what is set aside for the next ones.

    ``committed`` is what the platform's executions show as confirmed. It is a
    lifetime total for the run, replaced by :meth:`rederive` from a fresh listing
    of the executions, so a run that is resumed starts from what was already
    confirmed and cannot spend its cap twice. ``reserved`` is the quotes of
    shards that are about to be confirmed: :meth:`reserve` sets one aside
    before the confirm call, and :meth:`release` gives it back when the call
    did not take effect. Each reservation is kept on its own, and a shard that
    gives :meth:`reserve` a ``key`` of its own (its execution id, say) is told
    apart from every other shard by it: a release or a confirm under a key that
    is not outstanding (the room of a shard given back twice, say) frees
    nothing, so it cannot spend the room of a shard that is still live, and it
    is reported in the log. Reservations made without a key are told apart only
    by their amount, so a release or a confirm of an amount that another
    keyless reservation also holds frees that one; a keyless call never takes a
    reservation that was made under a key.
    A quote that the ledger's owner has confirmed itself is
    recorded with :meth:`confirm`, and :meth:`rederive` never sets the committed
    total below the sum of those: a listing that does not show them cannot free
    their room under the cap. All methods are safe to call from several threads.
    """

    def __init__(self, cap: float | None = None) -> None:
        """Create a ledger with nothing committed.

        Args:
            cap: The most that may be committed and reserved together, or
                ``None`` for no limit.

        Raises:
            ValueError: If ``cap`` is a ``bool``, not finite, or negative.
        """
        self._cap = None if cap is None else _require_amount("cap", cap)
        self._lock = threading.Lock()
        self._committed = 0.0
        self._outstanding: list[tuple[Hashable | None, float]] = []
        self._confirmed = 0.0

    def _reserved_total(self) -> float:
        """Return the sum of the live reservations. The lock must be held.

        Returns:
            The total set aside, 0.0 when nothing is.
        """
        return math.fsum(amount for _, amount in self._outstanding)

    def _is_live(self, key: Hashable) -> bool:
        """Say whether a reservation under ``key`` is outstanding. The lock must be held.

        Args:
            key: The key a caller presented.

        Returns:
            ``True`` when a reservation was made under that key and has neither
            been given back nor been confirmed.
        """
        return any(held == key for held, _ in self._outstanding)

    def _fits(self, amount: float) -> bool:
        """Say whether ``amount`` still fits under the cap. The lock must be held.

        Args:
            amount: The amount a caller wants to set aside.

        Returns:
            ``True`` when there is no cap, or when committed, reserved and
            ``amount`` together stay within
            :data:`~deeporigin.utils.constants.DOCKING_COST_TOLERANCE` of it.
        """
        if self._cap is None:
            return True
        total = self._committed + self._reserved_total() + amount
        return total <= self._cap + DOCKING_COST_TOLERANCE

    def _take(self, amount: float, key: Hashable | None) -> bool:
        """Remove the live reservation a caller named. The lock must be held.

        With a key the reservation made under that key is removed, whatever
        amount it holds. Without one, the first reservation that was made
        without a key and holds ``amount`` within
        :data:`~deeporigin.utils.constants.DOCKING_COST_TOLERANCE` is removed:
        a keyless call never takes a reservation that named itself.

        Args:
            amount: The amount a caller is giving back or confirming.
            key: The key that reservation was made under, or ``None``.

        Returns:
            ``True`` when such a reservation was outstanding and has been
            removed, ``False`` when none was.
        """
        for position, (held, outstanding) in enumerate(self._outstanding):
            if key is not None:
                matched = held == key
            else:
                matched = (
                    held is None and abs(outstanding - amount) <= DOCKING_COST_TOLERANCE
                )
            if matched:
                del self._outstanding[position]
                return True
        return False

    @property
    def cap(self) -> float | None:
        """The limit, or ``None`` when there is none."""
        return self._cap

    @property
    def committed(self) -> float:
        """The total of confirmed quotes.

        It is what the last :meth:`rederive` derived from the platform's
        listing, raised by every amount recorded with :meth:`confirm` since.
        """
        with self._lock:
            return self._committed

    @property
    def reserved(self) -> float:
        """The total set aside for shards about to be confirmed."""
        with self._lock:
            return self._reserved_total()

    @property
    def remaining(self) -> float | None:
        """What is left under the cap, or ``None`` when there is no cap.

        It is ``cap - committed - reserved``, snapped to 0.0 when it is within
        :data:`~deeporigin.utils.constants.DOCKING_COST_TOLERANCE` of it, which
        is the room :meth:`reserve` still admits. It is negative when the
        confirmed quotes of the run already exceed the cap (for example when a
        resumed run is given a lower cap).
        """
        if self._cap is None:
            return None
        with self._lock:
            left = self._cap - self._committed - self._reserved_total()
        return 0.0 if abs(left) <= DOCKING_COST_TOLERANCE else left

    def reserve(self, amount: float, *, key: Hashable | None = None) -> bool:
        """Set an amount aside, unless it would take the total over the cap.

        The check and the change happen under one lock, so two threads never
        both fit into the last of the cap.

        Args:
            amount: The quote of the shard that is about to be confirmed.
            key: Something that names the shard this room is for, its execution
                id for example, so that only a release or a confirm under the
                same key can give it back. Without one the reservation is told
                apart from the others only by its amount.

        Returns:
            ``True`` when the amount was set aside. ``False`` when
            ``committed + reserved + amount`` would exceed the cap, or when
            ``key`` already has room set aside; nothing changes in either case.
            Always ``True`` when there is no cap and the key is free.

        Raises:
            ValueError: If ``amount`` is a ``bool``, not finite, or negative.
        """
        amount = _require_amount(_AMOUNT, amount)
        with self._lock:
            live = key is not None and self._is_live(key)
            admitted = not live and self._fits(amount)
            if admitted:
                self._outstanding.append((key, amount))
        if live:
            logger.error(
                "%r already has room set aside, so %s was not set aside again; "
                "give the first reservation back or confirm it before asking "
                "for room under the same name",
                key,
                amount,
            )
        return admitted

    def release(self, amount: float, *, key: Hashable | None = None) -> None:
        """Give back one reservation that was set aside, and only that one.

        A release that no live reservation matches (room already given back, or
        room that was never set aside) frees nothing: the room of the shards
        still waiting to be confirmed is theirs. It is reported in the log,
        because it is a mistake in the calling code. With a key the room of
        that shard is given back and no other, so a shard released twice cannot
        take the room of a shard that quoted the same amount.

        Args:
            amount: The amount passed to the matching :meth:`reserve`.
            key: The key passed to the matching :meth:`reserve`, when it was
                given one.

        Raises:
            ValueError: If ``amount`` is a ``bool``, not finite, or negative.
        """
        amount = _require_amount(_AMOUNT, amount)
        with self._lock:
            taken = self._take(amount, key)
        if not taken:
            logger.error(
                "%s was given back although no such reservation is outstanding; "
                "nothing was freed, so the room of the shards still waiting is kept",
                _reservation_name(amount, key),
            )

    def confirm(self, amount: float, *, key: Hashable | None = None) -> None:
        """Record a quote that the ledger's owner confirmed, after it was set aside.

        The amount moves from the reserved total to the committed total, so what
        is left under the cap does not change. It also joins the floor that
        :meth:`rederive` keeps: the committed total is never set below the sum of
        the amounts confirmed here, however little the platform's listing shows.
        The floor may count a quote that the platform does not bill in the end
        (one cancelled before it started); it errs towards stopping early.
        Only the room of the shard the caller names is taken back, and a
        confirm that matches no live reservation still joins the committed
        total: spending is never hidden, and no other shard pays for it.

        Args:
            amount: The quote of the shard that was confirmed.
            key: The key passed to the matching :meth:`reserve`, when it was
                given one. The room the reservation holds is freed whatever
                amount it was made for; the committed total rises by ``amount``.

        Raises:
            ValueError: If ``amount`` is a ``bool``, not finite, or negative.
        """
        amount = _require_amount(_AMOUNT, amount)
        with self._lock:
            taken = self._take(amount, key)
            self._committed += amount
            self._confirmed += amount
        if not taken:
            logger.error(
                "%s was confirmed although no such reservation is outstanding; "
                "it is added to the committed total and the room of the shards "
                "still waiting is kept",
                _reservation_name(amount, key),
            )

    def rederive(self, rows: pd.DataFrame) -> float:
        """Replace the committed total with what the platform's executions show.

        The total is the sum of the quotes of the run's docking executions that
        count as confirmed: every status except ``Quoted``, ``FailedQuotation``
        and ``InsufficientFunds``, and a ``Cancelled`` execution only when it may
        have started (see
        :func:`~deeporigin.drug_discovery.run_identity.list_run_executions`).
        A quote that a stop on the cap cancelled before it started therefore
        does not count, and a run resumed with a higher cap quotes that shard
        again without paying for it twice. Every reservation is cleared, and one
        that was still outstanding is reported in the log: call this between
        waves, or after releasing the reservations of a wave. The
        total is never below the sum of the amounts recorded with
        :meth:`confirm`, so a listing that is blind to them does not lower it.

        Args:
            rows: The run's executions, as
                :func:`~deeporigin.drug_discovery.run_identity.list_run_executions`
                returns them. Only rows of the docking step are summed.

        Returns:
            The new committed total.

        Raises:
            ValueError: If ``rows`` has rows but lacks one of the columns the
                total is derived from.
        """
        derived = _committed_from(rows)
        with self._lock:
            committed = max(derived, self._confirmed)
            self._committed = committed
            cleared = len(self._outstanding)
            self._outstanding.clear()
        if cleared:
            logger.warning(
                "%d reservation(s) were still outstanding when the committed cost "
                "was re-derived and have been cleared; a shard confirmed after "
                "this holds no room under the cap until it is reserved again",
                cleared,
            )
        return committed

    @classmethod
    def from_executions(cls, rows: pd.DataFrame, cap: float | None) -> CostLedger:
        """Create a ledger whose committed total is derived from executions.

        Args:
            rows: The run's executions (see :meth:`rederive`).
            cap: The limit, or ``None`` for none.

        Returns:
            The ledger, with nothing reserved. The committed total that the
            executions show is also its floor, as if each of those quotes had
            been recorded with :meth:`confirm`: a later listing that shows less
            (one that is blind to executions this listing showed) cannot lower
            it.

        Raises:
            ValueError: If ``cap`` is invalid or ``rows`` lacks a needed column.
        """
        ledger = cls(cap)
        derived = ledger.rederive(rows)
        with ledger._lock:
            ledger._confirmed = derived
        return ledger


def _unquoted_confirmed(rows: pd.DataFrame) -> int:
    """Count the docking executions that count as confirmed but have no readable quote.

    An execution that was never quoted (see :func:`_never_quoted`) is not one of
    them: nothing was confirmed for it.

    Args:
        rows: Executions with the ledger columns.

    Returns:
        How many add nothing to the committed total for want of a quote.
    """
    docking = rows[rows[_STEP] == EXECUTION_STEP_DOCK]
    return sum(
        1
        for _, row in docking.iterrows()
        if counts_toward_cost(row)
        and not _never_quoted(row)
        and bool(pd.isna(row[_QUOTE]))
    )


def _committed_from(rows: pd.DataFrame) -> float:
    """Sum the confirmed quotes of the docking executions in ``rows``.

    A confirmed execution whose quote cannot be read adds nothing, which can
    hide spending, so it is reported in the log. So is an execution the
    platform cancelled because its confirmation never finished: it is counted as
    charged, because nothing shows that it was not.

    Args:
        rows: Executions with the columns of
            :func:`~deeporigin.drug_discovery.run_identity.list_run_executions`.

    Returns:
        The total (0.0 for no rows).

    Raises:
        ValueError: If there are rows and a column of ``_LEDGER_COLUMNS`` is
            missing.
    """
    if rows.empty:
        return 0.0
    missing = [column for column in _LEDGER_COLUMNS if column not in rows.columns]
    if missing:
        raise ValueError(f"the executions lack the column(s) {', '.join(missing)}")
    unquoted = _unquoted_confirmed(rows)
    if unquoted:
        logger.warning(
            "%d confirmed docking execution(s) have no readable quote and add "
            "nothing to the committed cost, so the total may be too low",
            unquoted,
        )
    unfinished = [
        str(row[_EXECUTION_ID])
        for _, row in _docking_rows(rows).iterrows()
        if cancelled_after_an_unfinished_confirm(row)
    ]
    if unfinished:
        logger.warning(
            "%d docking execution(s) were cancelled after a confirmation that "
            "never finished (%s): the platform cannot say whether the "
            "organization was charged for them, so each counts as committed "
            "until billing has been checked; raise max_cost to go on if it was "
            "not charged",
            len(unfinished),
            ", ".join(unfinished),
        )
    return committed_cost(rows)


# -- read-back by ligand -----------------------------------------------------


def _finite_number(value: Any) -> float | None:
    """Return ``value`` as a float when it is a finite real number, else ``None``.

    A ``bool`` is not a number here. Zero is a number. An integer too large for
    any float is not a finite number either.

    Args:
        value: Any value read from a result row.

    Returns:
        The number, or ``None``.
    """
    if not _is_number(value, numbers.Real):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _pose_row(
    record: Mapping[str, Any],
    *,
    ligands: set[str],
    executions: set[str],
    protein_id: str,
) -> dict[str, Any] | None:
    """Turn one result row into a scored pose, or ``None`` when it does not count.

    A row counts when it has a finite ``pose_score`` (a reference pose has
    none), belongs to one of the wanted ligands and to one of the run's own
    executions, and is not recorded against another protein. The server filters
    for all of this already; checking again here means a server that ignored a
    filter cannot let another run's result in.

    Args:
        record: One row of the result search.
        ligands: The ligand ids asked for.
        executions: The execution ids of the run.
        protein_id: The protein the poses must belong to.

    Returns:
        The pose with the columns of :data:`_SCORE_DTYPES`, or ``None``.
    """
    data = record.get(_DATA)
    if not isinstance(data, Mapping):
        return None
    score = _finite_number(data.get(_POSE_SCORE))
    ligand_id = record.get(_LIGAND_ID)
    if not isinstance(ligand_id, str):
        ligand_id = data.get(_LIGAND_ID)
    execution_id = record.get(_COMPUTE_JOB_ID)
    row_protein = data.get(_PROTEIN_ID)
    if (
        score is None
        or not isinstance(ligand_id, str)
        or ligand_id not in ligands
        or not isinstance(execution_id, str)
        or execution_id not in executions
        or (row_protein is not None and row_protein != protein_id)
    ):
        return None
    energy = _finite_number(data.get(_BINDING_ENERGY))
    flag = data.get(_CONSTRAINED)
    return {
        _LIGAND_ID: ligand_id,
        _POSE_SCORE: score,
        _BINDING_ENERGY: math.nan if energy is None else energy,
        _POSE_ID: record.get(_RECORD_ID),
        _CONSTRAINED: flag if isinstance(flag, bool) else None,
        _COMPUTE_JOB_ID: execution_id,
        _TOOL_VERSION: record.get(_TOOL_VERSION),
        _MEASURED_AT: record.get(_MEASURED_AT),
    }


def _is_refused_filter(error: DeepOriginException) -> bool:
    """Return whether an error is the platform refusing a search filter.

    A platform restriction is never one, whatever its status.

    Args:
        error: An error raised by a result search.

    Returns:
        ``True`` for HTTP 400 and 422.
    """
    if isinstance(error, PlatformRestrictionError):
        return False
    return getattr(error, _HTTP_STATUS, None) in _REFUSED_FILTER_STATUSES


class _PoseReader:
    """Reads the scored poses of some ligands from the executions of one run.

    The result search is asked for the run's execution ids with the ``in``
    operator, in chunks of
    :data:`~deeporigin.utils.constants.EXECUTION_ID_QUERY_BATCH_SIZE`, so that
    the filter does not grow with the number of shards. When the platform
    refuses a filter it was sent, the reader asks for one execution at a time
    instead, for this and every later read, and the answer is the same: it then
    reads each execution whole, once for each way of reading (the best pose of
    each ligand, or every pose), so at most twice for the whole call, and keeps
    the rows of the ligands it was asked for, rather than asking every
    execution again for every batch of ligands.
    """

    def __init__(
        self,
        client: DeepOriginClient,
        *,
        execution_ids: list[str],
        protein_id: str,
    ) -> None:
        """Store what every read has in common.

        Args:
            client: A client of the platform.
            execution_ids: The execution ids of the run.
            protein_id: The protein the poses belong to.
        """
        self._results = client.results
        self._executions = execution_ids
        self._execution_set = set(execution_ids)
        self._protein_id = protein_id
        self._use_in = True
        self._whole_executions: dict[bool, list[Mapping[str, Any]]] = {}

    def read(self, ligand_ids: list[str], *, best_only: bool) -> list[dict[str, Any]]:
        """Read the scored poses of ``ligand_ids``.

        Args:
            ligand_ids: The ligands to read, at most one batch.
            best_only: Whether to ask for the poses flagged as the best of their
                ligand only.

        Returns:
            Every scored pose found (several per ligand are possible).
        """
        ligands = set(ligand_ids)
        poses: list[dict[str, Any]] = []
        for record in self._records(ligand_ids, best_only=best_only):
            pose = _pose_row(
                record,
                ligands=ligands,
                executions=self._execution_set,
                protein_id=self._protein_id,
            )
            if pose is not None:
                poses.append(pose)
        return poses

    def _base(self, *, best_only: bool, ligand_ids: list[str] | None) -> dict[str, Any]:
        """Build the filter every search of one read has in common.

        Args:
            best_only: Whether to ask for the poses flagged as the best of their
                ligand only.
            ligand_ids: The ligands to name in the filter, or ``None`` to name
                none and keep the wanted ones from the answer instead.

        Returns:
            The filter without the execution ids.
        """
        base: dict[str, Any] = {_PROTEIN_ID: {_EQ: self._protein_id}}
        if ligand_ids is not None:
            base[_LIGAND_ID] = {_IN: ligand_ids}
        if best_only:
            base[_BEST_POSE] = {_EQ: True}
        return base

    def _records(
        self, ligand_ids: list[str], *, best_only: bool
    ) -> list[Mapping[str, Any]]:
        """Run the search for the run's executions, with the fallback.

        Args:
            ligand_ids: The ligands to read.
            best_only: Whether to ask for the flagged poses only.

        Returns:
            The result rows, which in the fallback also hold other ligands.

        Raises:
            DeepOriginException: Whatever the search raised, when it is not a
                refused filter or the fallback is refused as well.
        """
        if not self._use_in:
            return self._whole(best_only=best_only)
        base = self._base(best_only=best_only, ligand_ids=ligand_ids)
        try:
            return self._by_chunks(base)
        except DeepOriginException as error:
            if not _is_refused_filter(error):
                raise
            records = self._whole(best_only=best_only)
            self._use_in = False
            logger.warning(
                "the result search refused a filter it was sent (HTTP %s: %s); "
                "reading one execution at a time from now on",
                getattr(error, _HTTP_STATUS, None),
                getattr(error, "user_message", "") or error,
            )
            return records

    def _by_chunks(self, base: dict[str, Any]) -> list[Mapping[str, Any]]:
        """Read the executions in chunks, naming each chunk with the ``in`` operator.

        Args:
            base: The filter without the execution ids.

        Returns:
            The rows of every chunk. A row belongs to one execution, so the
            chunks cannot answer with the same row twice.
        """
        records: list[Mapping[str, Any]] = []
        for start in range(0, len(self._executions), EXECUTION_ID_QUERY_BATCH_SIZE):
            chunk = self._executions[start : start + EXECUTION_ID_QUERY_BATCH_SIZE]
            records.extend(self._page({**base, _COMPUTE_JOB_ID: {_IN: chunk}}))
        return records

    def _whole(self, *, best_only: bool) -> list[Mapping[str, Any]]:
        """Read every execution of the run once, without naming the ligands.

        The rows are kept for the rest of the call, so that a second batch of
        ligands does not ask every execution again. Which ligand a row belongs
        to is decided from the row itself.

        Args:
            best_only: Whether to ask for the flagged poses only.

        Returns:
            Every row of the run's executions in that flag's answer.
        """
        kept = self._whole_executions.get(best_only)
        if kept is not None:
            return kept
        base = self._base(best_only=best_only, ligand_ids=None)
        records: list[Mapping[str, Any]] = []
        for execution_id in self._executions:
            records.extend(self._page({**base, _COMPUTE_JOB_ID: {_EQ: execution_id}}))
        self._whole_executions[best_only] = records
        return records

    def _page(self, filter_dict: dict[str, Any]) -> list[Mapping[str, Any]]:
        """Run one search, paged until every row is read.

        Args:
            filter_dict: The complete filter.

        Returns:
            The rows of the response.

        Raises:
            StageError: If the response does not hold a list of rows. Reading
                it as "no rows" would make every ligand look unscored.
        """
        response = self._results.get(
            filter_dict=filter_dict,
            result_type=_RESULT_TYPE_POSE,
            limit=None,
            page_size=_PAGE_SIZE,
            select=_SELECT,
        )
        data = response.get(_DATA) if isinstance(response, Mapping) else None
        if not isinstance(data, list):
            raise StageError(
                "The result search answered without a list of rows, so the scores "
                "cannot be read.",
                stage=EXECUTION_STEP_DOCK,
                fix="Run the call again; nothing was changed on the platform.",
            )
        return [row for row in data if isinstance(row, Mapping)]


def _scores_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Build a frame with the dtypes of :data:`_SCORE_DTYPES`, empty or not.

    Args:
        rows: One mapping per row with every column of :data:`_SCORE_DTYPES`.

    Returns:
        The frame, with a fresh integer index.
    """
    columns = {
        name: pd.Series([row[name] for row in rows], dtype=dtype)
        for name, dtype in _SCORE_DTYPES.items()
    }
    return pd.DataFrame(columns, columns=list(_SCORE_DTYPES))


def _best_per_ligand(poses: list[dict[str, Any]], order: list[str]) -> pd.DataFrame:
    """Keep the best scored pose of every ligand.

    The best has the highest ``pose_score``. Equal scores are settled by the
    lowest binding energy (a pose without one comes after those that have one),
    then the newest ``measured_at``, then the smallest pose id.

    Args:
        poses: Scored poses, possibly several per ligand.
        order: The ligand ids asked for, which fixes the order of the result.

    Returns:
        One row per ligand that has a scored pose, in the order of ``order``.
    """
    if not poses:
        return _scores_frame([])
    frame = _scores_frame(poses)
    frame[_STAMP] = pd.to_datetime(
        frame[_MEASURED_AT], utc=True, errors="coerce", format="ISO8601"
    )
    frame[_POSITION] = frame[_LIGAND_ID].map(
        {ligand: i for i, ligand in enumerate(order)}
    )
    chosen = (
        frame.sort_values(
            [_POSE_SCORE, _BINDING_ENERGY, _STAMP, _POSE_ID],
            ascending=[False, True, False, True],
            na_position="last",
            kind="stable",
        )
        .drop_duplicates(_LIGAND_ID, keep="first")
        .sort_values(_POSITION, kind="stable")
    )
    return chosen[list(_SCORE_DTYPES)].reset_index(drop=True)


def read_scores(
    client: DeepOriginClient,
    *,
    ligand_ids: Sequence[str],
    execution_ids: Sequence[str],
    protein_id: str,
) -> pd.DataFrame:
    """Read the best scored pose of each ligand from the executions of a run.

    Rows are looked up by ligand, in the given executions only, so a ligand that
    another run (or an earlier unrelated execution) also docked is scored from
    this run's own results. The status of an execution is never consulted: an
    execution that failed after publishing poses still yields scores, and a ligand
    that has none is simply absent from the result.

    Call it once the results of those executions are in the data platform (for
    example after
    :meth:`~deeporigin.platform.executions.Executions.wait_for_ingestion`): rows
    of an execution that has only just finished may not be readable yet, and a
    ligand whose rows are not there reads as unscored, which a caller that docks
    the ligands without a score would pay for a second time.

    Ligands are read in batches of
    :data:`~deeporigin.utils.constants.LIGAND_ID_QUERY_BATCH_SIZE`. Each batch is
    first asked for the poses flagged as the best of their ligand; the ligands
    without a score in that answer are asked again without the flag, because an
    execution that failed can publish poses without it. A ligand that does have
    a flagged pose is therefore scored from its flagged poses alone: if another
    execution of the same run also docked it and published a higher score
    without the flag, that pose is not read. Rows without a finite
    ``pose_score`` (the reference pose a run publishes has none) are not scores;
    a ``pose_score`` of 0.0 is one. ``pose_score`` is higher-is-better and must
    not be mixed with ``binding_energy``, where lower is better.

    The executions are named in chunks of
    :data:`~deeporigin.utils.constants.EXECUTION_ID_QUERY_BATCH_SIZE`. If the
    platform refuses a filter, one search is made per execution instead, each
    execution is read whole, once for each way of reading (the best pose of
    each ligand, or every pose), so at most twice for the whole call, and the
    result is the same.

    Args:
        client: A client of the platform.
        ligand_ids: Platform ligand ids to read. Repeats count once.
        execution_ids: The ids of the run's own docking executions. Nothing is
            read for other executions.
        protein_id: The protein the ligands were docked against.

    Returns:
        One row per ligand that has a score, in the order of ``ligand_ids``, with
        the columns ``ligand_id``, ``pose_score`` (float), ``binding_energy``
        (float, lower is better, NaN when absent), ``pose_id``, ``constrained``
        (``boolean``: whether the chosen pose was docked with the constraint,
        ``<NA>`` when the row does not say), ``compute_job_id`` (the execution),
        ``tool_version`` and ``measured_at``. An empty frame with these columns
        when there is nothing to read; no request is made then.

    Raises:
        ValueError: If an id is not a non-empty string or ``protein_id`` is
            empty.
        StageError: If the platform answers a search without a list of rows.
    """
    ligands = _unique_ids(ligand_ids, "ligand_ids")
    executions = _unique_ids(execution_ids, "execution_ids")
    if not isinstance(protein_id, str) or not protein_id:
        raise ValueError(f"protein_id must be a non-empty string, got {protein_id!r}")
    if not ligands or not executions:
        return _scores_frame([])
    reader = _PoseReader(client, execution_ids=executions, protein_id=protein_id)
    poses: list[dict[str, Any]] = []
    for start in range(0, len(ligands), LIGAND_ID_QUERY_BATCH_SIZE):
        batch = ligands[start : start + LIGAND_ID_QUERY_BATCH_SIZE]
        found = reader.read(batch, best_only=True)
        scored = {pose[_LIGAND_ID] for pose in found}
        missing = [ligand for ligand in batch if ligand not in scored]
        if missing:
            found.extend(reader.read(missing, best_only=False))
        poses.extend(found)
    return _best_per_ligand(poses, ligands)


# -- docking in shards: names, plans and the result -----------------------------

_NAME = "name"
_EXECUTION_ID = "execution_id"
_INDEX = "index"
_STATUS_REASON = "status_reason"
_STARTED_AT = "started_at"
_STARTED_KNOWN = "started_known"
_HASH = "hash"
_LAYOUT_NAMES_LISTED = 5
_COUNT_EPSILON = 1e-9
"""Room allowed on the ligand count a share gives, for the error of the product.

It is about counts, not about money, so it is not the cost tolerance: retuning
that one must not change how many rejected ligands a round tolerates."""

_QUOTED = "Quoted"
_COMPLETED = "Completed"
_FAILED = "Failed"
_CANCELLED = "Cancelled"
_FAILED_QUOTATION = "FailedQuotation"
_INSUFFICIENT_FUNDS = "InsufficientFunds"
_REFUSED_STATUSES = frozenset((_FAILED_QUOTATION, _INSUFFICIENT_FUNDS))
"""Statuses of an execution that could not be quoted or paid for: the round stops."""
_DEAD_STATUSES = frozenset(
    (_FAILED, _CANCELLED, _FAILED_QUOTATION, _INSUFFICIENT_FUNDS)
)
"""Statuses of an execution that is never the live one of its name."""
_FINISHED_STATUSES = frozenset(TERMINAL_STATES) - {_QUOTED}
"""Statuses after which an execution has nothing more to do (a quote is not one)."""

_DEFAULTED_SETTINGS = (_EFFORT, _CONSTRAINT_ENERGY, _TOOL_VERSION)
"""Settings that a name records as the tool class's default when they are left unset."""
_PASSED_SETTINGS = (
    _EFFORT,
    _CONSTRAINT_ENERGY,
    "batch_size",
    _TOOL_VERSION,
    _MCS_SMARTS,
    _MCS_SMILES,
)
"""Settings handed to the docking object when they are set."""

_WAIT_SLICE_SECONDS = 60.0
_COLLECT_SLICE_SECONDS = 0.2
_CONFIRM_TIMEOUT_SECONDS = 600.0
_CONFIRM_ATTEMPTS = 2
_QUOTE_WAIT_SECONDS = 900.0
_LARGE_SHARD_LIGANDS = 100
_HTTP_TOO_LARGE = 413
_HTTP_TIMEOUT_STATUSES = frozenset((408, 504))
_INGESTION_POLICIES = ("stop", "read_partial")
_ROUND_OF_INDEX = re.compile(r"^r(\d+)(?:-|$)")
_SHARD_OF_INDEX = re.compile(r"^r\d+-(.+)$")

_ROUND = "round"
_SHARD = "shard"
_DETAIL = "detail"
"""Column of the dropped table that says why a candidate is in it."""
_PROBLEM_DETAIL = "detail"
"""Key of one problem of a rejection that holds the message the tool wrote."""
_TITLE = "title"
_LIGAND_MESSAGE_PREFIXES: dict[str, str] = {
    DOCKING_ENTITY_RESOLUTION_CHECK: "Failed to resolve ligand",
    DOCKING_FILE_DOWNLOAD_CHECK: "Could not access the structure file for ligand ",
    DOCKING_UNSAFE_PATH_CHECK: "The workspace file for ligand ",
}
"""Start of the message of each check that is made for the other inputs too.

These checks are made for the protein, the pocket and the reference pose as well
as for every ligand, and the problem does not say which input it is about except
in its message. One of them counts as a ligand's only when its message starts
this way."""
_SOURCE = "source"
_SMILES = "smiles"
_CANDIDATE_ID = "candidate_id"
_EXECUTION_COLUMNS = (_NAME, _EXECUTION_ID, _STATUS, _QUOTE, _ROUND, _SHARD)
_DROPPED_COLUMNS = (_SMILES, _SOURCE, "stage", "reason", _DETAIL)
_DOCK_STAGE = "dock"
_MISSING_LISTED = 5
_SCORE_FIELDS = (
    (CANDIDATE_POSE_SCORE_COLUMN, _POSE_SCORE),
    (CANDIDATE_BINDING_ENERGY_COLUMN, _BINDING_ENERGY),
    (CANDIDATE_POSE_ID_COLUMN, _POSE_ID),
    (CANDIDATE_DOCK_CONSTRAINED_COLUMN, _CONSTRAINED),
    (CANDIDATE_DOCK_EXECUTION_COLUMN, _COMPUTE_JOB_ID),
    (CANDIDATE_DOCK_TOOL_VERSION_COLUMN, _TOOL_VERSION),
)
"""Result column of the candidate table, and the column of the score frame that fills it."""

_DETAIL_NOT_RETRIED = (
    "no pose came back for this ligand, and it was not docked again because the "
    "spending cap was reached: raise max_cost and call again to dock it again"
)
_DETAIL_REJECTED = (
    "the docking input checks rejected this ligand ({checks}), so it was not docked"
)
_LAYOUT_FIX = (
    "Call again with the inputs, the candidates and the shard_size of the first "
    "call: its executions are then adopted and nothing is paid twice. Or use a "
    "new run id, which docks every ligand again and pays for all of them a "
    "second time, the ones this run has scored included."
)
_DETAIL_HELD_BY_UNREAD = (
    "no pose came back for this ligand, and it was not docked again because a "
    "shard of its round could not be read yet: call again with the same run id"
)
_DETAIL_NONE_READ = (
    "no pose came back for this ligand or for any other ligand of the run, "
    "although every execution of its round completed, so it was not docked "
    "again: the results may be unreadable rather than missing, so look at them "
    "before docking again"
)
_DETAIL_BY_REASON = {
    CANDIDATE_REASON_NO_POSE: "no pose came back for this ligand after every round",
    CANDIDATE_REASON_COST_CAP: "not docked: it would have taken the run over the spending cap",
    CANDIDATE_REASON_INGESTION_PENDING: "its result was not readable yet; call again to read it",
}


@dataclass(frozen=True, eq=False)
class DockOutcome:
    """What docking a set of candidates produced.

    Two outcomes are equal only when they are one object: an outcome holds
    tables, which cannot be compared with ``==``, so neither comparing nor
    hashing an outcome looks inside them.

    Attributes:
        table: The candidates that were passed in, in the same order, with the
            columns of
            :data:`~deeporigin.utils.constants.CANDIDATE_DOCK_TABLE_DTYPES`:
            ``dock_status`` (``scored``, ``failed``, ``skipped`` or ``pending``),
            ``dock_reason``, ``pose_score`` (higher is better), ``binding_energy``,
            ``pose_id``, ``dock_constrained`` (``False`` for a pose the tool docked
            without the constraint, missing when the pose row does not say),
            ``dock_execution_id``, ``dock_tool_version`` and ``dock_round``
            (0 for the first pass, later rounds dock again the ligands that had no
            pose). A candidate without a ``ligand_id`` is never docked: it keeps
            the status it came with, or is ``skipped`` with the reason
            ``registration_unresolved``.
        dropped: The candidates that have a ligand id and ended ``failed``,
            ``skipped`` or ``pending`` with a reason, with the columns
            ``smiles``, ``source``, ``stage``, ``reason`` and ``detail`` (all of
            ``object`` dtype). A candidate whose registration left it without a
            ligand id is not here, although ``table`` marks it ``skipped``: the
            registration stage reports it. The detail of a ``failed`` candidate
            says when a further round was held back, and by what, and names the
            checks when the tool's input checks rejected the ligand (reason
            ``dock_preflight_rejected``).
        stages: One :class:`~deeporigin.drug_discovery.candidate_pool.StageCount`
            for the docking stage. Its rows in are the candidates that have a
            ligand id; ``n_failed`` counts those without a pose after every round
            and those the tool's input checks rejected, and ``n_skipped`` those
            that were not docked because of the spending cap or are only not
            readable yet (``ingestion_pending``). The notes are ``rounds``,
            ``shards``, ``free_docked``, ``shard_split``, ``duplicates`` and
            ``isolation_creates`` (the creates that splitting the rejected
            shards plans; ``shard_split`` does not count those, and a call that
            finds the splits an earlier call made counts them again), then
            ``rejected_check:<name>=<count>`` for every check that
            rejected a ligand. One of those names,
            :data:`~deeporigin.utils.constants.DOCKING_UNREADABLE_STRUCTURE_CHECK`,
            is not the tool's: it counts the candidates whose structure this
            package could not read, which no request can carry.
        committed_cost: What the run has committed in total, from the platform's
            executions after docking.
        executions: The docking executions of the run, with the columns ``name``,
            ``execution_id``, ``status``, ``quote``, ``round`` and ``shard``.
        has_gaps: Whether any candidate ended ``failed`` or ``skipped``, a
            candidate without a ligand id included. A candidate that is only
            ``pending`` (its result not readable yet) is not a gap, and nothing
            is docked again on its account.
        free_docked: Scored candidates whose pose was docked without the
            constraint. They are scored rows, not dropped ones.
    """

    table: pd.DataFrame
    dropped: pd.DataFrame
    stages: tuple[StageCount, ...]
    committed_cost: float
    executions: pd.DataFrame
    has_gaps: bool
    free_docked: int


@dataclass
class _Shard:
    """One docking execution of a round, as the driver follows it.

    A shard that had to be split has ``children`` and no execution of its own. A
    shard of one ligand that the tool's input checks rejected has neither: it
    keeps the names of the checks in ``rejected``.
    """

    round: int
    base: str
    ligand_ids: list[str]
    path: str = ""
    name: str = ""
    digest: str = ""
    execution_id: str | None = None
    status: str | None = None
    quote: float | None = None
    status_reason: Any = None
    started: bool = False
    capped: bool = False
    unread: bool = False
    hold: bool = False
    rejected: tuple[str, ...] = ()
    children: list[_Shard] = field(default_factory=list)

    @property
    def index(self) -> str:
        """The position in the execution name: ``r<round>-s<n>`` plus the split path."""
        return f"{self.base}-{self.path}" if self.path else self.base

    @property
    def label(self) -> str:
        """The shard as a message names it: its name and, when there is one, its id."""
        if self.execution_id is None:
            return self.name or self.index
        return f"{self.name} ({self.execution_id})"

    def could_be_a_part(self, index: Any) -> bool:
        """Return whether an execution position could be that of a part of this shard.

        A part's position is this shard's position with one more digit, and a
        part of a part has two more, so a position that does not begin like this
        shard's own and go on cannot be one; the shard's own position is not a
        part of it. This is a quick test that leaves the hash to the caller.

        Args:
            index: The position part of an execution name, such as ``r0-s0-01``.

        Returns:
            ``False`` for a position that cannot belong to a part of this shard.
        """
        prefix = f"{self.base}-{self.path}"
        return (
            isinstance(index, str)
            and index.startswith(prefix)
            and len(index) > len(prefix)
        )


def _leaves(shards: Sequence[_Shard]) -> list[_Shard]:
    """Return the shards that have an execution of their own, in order.

    Args:
        shards: Shards, some of which may have been split into children or
            rejected by the tool's input checks.

    Returns:
        The shards without children, found depth first, without the ligands that
        the tool rejected (they have no execution to confirm).
    """
    leaves: list[_Shard] = []
    for shard in shards:
        if shard.children:
            leaves.extend(_leaves(shard.children))
        elif not shard.rejected:
            leaves.append(shard)
    return leaves


def _ids_digest(ligand_ids: Sequence[str]) -> str:
    """Return a full-length hash of a set of ligand ids, whatever their order.

    Args:
        ligand_ids: Platform ligand ids.

    Returns:
        The SHA-1 of the sorted ids, as 40 hexadecimal characters.
    """
    joined = "\n".join(sorted(ligand_ids)).encode("utf-8")
    return hashlib.sha1(joined, usedforsecurity=False).hexdigest()


@functools.cache
def _tool_defaults() -> dict[str, Any]:
    """Read the defaults the docking tool class uses for the settings left unset.

    Returns:
        ``effort``, ``constraint_energy`` and ``tool_version`` as the tool class
        would use them, so that a name records what an execution really ran with.
    """
    parameters = inspect.signature(ConstrainedDocking.__init__).parameters
    return {name: parameters[name].default for name in _DEFAULTED_SETTINGS}


def _pose_result_id(pose: Any) -> Any:
    """Return the platform pose-result id the docking input carries for the reference pose.

    Args:
        pose: The reference pose.

    Returns:
        The ``pose_result_id`` property, or ``None`` when there is none.
    """
    properties = getattr(pose, "properties", None)
    return properties.get(_POSE_RESULT_ID) if isinstance(properties, Mapping) else None


def _fixed_params(
    protein: Any,
    pocket: Any,
    reference_ligand: Any,
    reference_pose: Any,
    settings: DockingSettings,
) -> dict[str, Any]:
    """Collect what every shard of a run has in common and a name must record.

    Args:
        protein: The target protein, with a platform id.
        pocket: The binding pocket.
        reference_ligand: The reference ligand, with a platform id.
        reference_pose: The reference pose, already on the platform.
        settings: The docking settings.

    Returns:
        The parameters shared by all shards: protein, pocket geometry, reference
        ligand (its id and file), reference pose (its file and result id),
        effort, constraint energy, tool version and the constraint override. A
        setting left unset is recorded as the tool class's default.
        ``batch_size`` is deliberately not here: it is passed to the tool but
        does not decide what a shard docks, so changing it does not refuse a
        resume (see :class:`DockingSettings`).
    """
    center, box = resolve_docking_box_geometry(pocket, use_inferred_obb=False)
    defaults = _tool_defaults()
    chosen = {
        name: defaults[name]
        if getattr(settings, name) is None
        else getattr(settings, name)
        for name in defaults
    }
    return {
        "protein": protein.id,
        "pocket": {"center": center, "box": box},
        "reference_ligand": reference_ligand.id,
        "reference_ligand_file": reference_ligand.remote_path,
        "reference_pose": {
            "file": reference_pose.remote_path,
            "id": _pose_result_id(reference_pose),
        },
        **chosen,
        _MCS_SMARTS: settings.mcs_smarts,
        _MCS_SMILES: settings.mcs_smiles,
    }


def _round_of(index: Any) -> int | None:
    """Read the round out of the position part of an execution name.

    Args:
        index: The ``index`` of an execution, such as ``r1-s0``.

    Returns:
        The round number, or ``None`` when ``index`` is not of that form.
    """
    match = _ROUND_OF_INDEX.match(index) if isinstance(index, str) else None
    return int(match.group(1)) if match else None


def _docking_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """Return the docking executions of a listing.

    Args:
        rows: The run's executions, as
            :func:`~deeporigin.drug_discovery.run_identity.list_run_executions`
            returns them.

    Returns:
        The rows of the docking step, in the order given.
    """
    return rows[rows[_STEP] == EXECUTION_STEP_DOCK]


def _listed_ids(rows: pd.DataFrame) -> set[str]:
    """Return the execution ids a listing shows.

    Args:
        rows: The run's executions, possibly with no rows.

    Returns:
        The ids that are text.
    """
    if rows.empty:
        return set()
    return {i for i in rows[_EXECUTION_ID] if isinstance(i, str)}


def _execution_ids_upto(rows: pd.DataFrame, last_round: int) -> list[str]:
    """List the ids of the run's docking executions of the rounds up to ``last_round``.

    Reading only the executions of the rounds that exist at that point makes a
    call that resumes a finished run see what the original call saw, so it plans
    the same later rounds and gives them the same names.

    An execution that was never quoted never ran, so it can hold no pose. Its id
    is left out: it would only pad the filter, and the fallback that reads one
    execution at a time when the platform refuses the filter would search for it
    on every read.

    Args:
        rows: The run's executions.
        last_round: The last round to include.

    Returns:
        The execution ids, each once, oldest first.
    """
    ids: list[str] = []
    for _, row in _docking_rows(rows).iterrows():
        round_no = _round_of(row[_INDEX])
        execution_id = row[_EXECUTION_ID]
        if (
            isinstance(execution_id, str)
            and execution_id not in ids
            and round_no is not None
            and round_no <= last_round
            and not _never_quoted(row)
        ):
            ids.append(execution_id)
    return ids


def _stands(row: pd.Series) -> bool:
    """Return whether an execution of a shard is the shard's own, whatever else exists for it.

    One that was confirmed, is running or has ended stands: it is adopted, also
    next to the parts of the shard. A quote, and an execution the platform has
    not quoted yet, do not: nothing was confirmed for them, so parts that an
    earlier call made and paid for replace them, and the shard is not paid for
    twice.

    Args:
        row: An execution row of the run's listing.

    Returns:
        ``True`` when the execution was confirmed, is running or has ended.
    """
    return _proceeding_rank(row) == 0


def _nearer(moved: pd.Series, row: pd.Series | None) -> bool:
    """Return whether an execution at another position is nearer to being paid for than the shard's own.

    Nearer is confirmed or running or ended, then a quote, then an execution
    the platform has not quoted yet. On a tie the shard's own position goes on.

    Args:
        moved: An execution of the shard's ligands that another layout made.
        row: The execution at the shard's own position, or ``None`` when there
            is none.

    Returns:
        ``True`` when there is no execution at the shard's own position, or
        when ``moved`` is nearer to being paid for than it.
    """
    return row is None or _proceeding_rank(moved) < _proceeding_rank(row)


def _live_groups(rows: pd.DataFrame) -> dict[str, list[tuple[str, str]]]:
    """Group the live docking executions by name, the one that proceeds first.

    Args:
        rows: The run's executions.

    Returns:
        For each docking name, the ``(execution_id, status)`` of the executions
        that are not failed, cancelled or refused. The ones whose quote was
        confirmed come first, then the ones that are still only a quote, then
        the ones the platform has not quoted yet, each kind ordered by creation
        time and id, so the first is the oldest execution that is already paid
        for, else the oldest quote, else the oldest one still being checked.
    """
    docking = _docking_rows(rows)
    live = docking[~docking[_STATUS].isin(_DEAD_STATUSES)]
    ranked: dict[str, list[tuple[int, str, str]]] = {}
    for _, row in order_executions(live).iterrows():
        ranked.setdefault(row[_NAME], []).append(
            (_proceeding_rank(row), row[_EXECUTION_ID], row[_STATUS])
        )
    return {
        name: [
            (execution_id, status)
            for _, execution_id, status in sorted(group, key=lambda item: item[0])
        ]
        for name, group in ranked.items()
    }


def _settle_duplicates(
    rows: pd.DataFrame, own_ids: set[str]
) -> tuple[dict[str, str], list[str]]:
    """Decide which execution of each name proceeds and which of ours to cancel.

    Names are not unique on the platform, so two executions can carry one name.
    Only one live execution proceeds: the oldest (by creation time, then id)
    whose quote was confirmed, because it is already paid for, or the oldest
    quote when none was. One the platform has not quoted yet comes last: it has
    no quote to confirm, so it does not take the place of one that has. Any other
    one that this driver created and that is still only a quote is cancelled,
    whether it is older or younger; one that is already confirmed or running, or
    that another driver created, is not touched.

    Args:
        rows: The run's executions, as
            :func:`~deeporigin.drug_discovery.run_identity.list_run_executions`
            returns them.
        own_ids: The ids of the executions this driver created.

    Returns:
        A mapping from each docking name with a live execution to the id of the
        one that proceeds, and the ids of this driver's other quotes to cancel.
    """
    keep: dict[str, str] = {}
    cancel: list[str] = []
    for name, group in _live_groups(rows).items():
        keep[name] = group[0][0]
        cancel.extend(
            execution_id
            for execution_id, status in group[1:]
            if status == _QUOTED and execution_id in own_ids
        )
    return keep, cancel


def _set_aside_ids(rows: pd.DataFrame) -> set[str]:
    """Return the live docking executions that another live one of their name replaces.

    Args:
        rows: The run's executions.

    Returns:
        The ids of the duplicates that do not proceed, whoever created them.
    """
    return {
        execution_id
        for group in _live_groups(rows).values()
        for execution_id, _ in group[1:]
    }


# -- docking in shards: the call's fixed inputs ----------------------------------


@dataclass(frozen=True)
class _Context:
    """What stays the same for the whole of one :func:`dock_in_shards` call."""

    client: Any
    protein: Any
    reference_ligand: Any
    reference_pose: Any
    pocket: Any
    run_id: str
    project_id: str
    max_cost: float
    settings: DockingSettings
    token_check: Callable[[], None] | None
    cancel_quoted_on_stop: bool
    on_ingestion_timeout: str
    poll_interval: float
    ingestion_timeout: float
    docking_factory: Callable[..., Any]
    fixed_params: dict[str, Any]
    structures: dict[str, str]

    @property
    def protein_id(self) -> str:
        """The platform id of the protein."""
        return self.protein.id


def _is_blank(value: Any) -> bool:
    """Return whether a table cell is empty: missing, or an empty string.

    Args:
        value: Any value of a candidate table.

    Returns:
        ``True`` for ``None``, NaN, ``NA`` and ``""``.
    """
    if isinstance(value, str):
        return value == ""
    return bool(pd.api.types.is_scalar(value) and pd.isna(value))


def _candidate_ids(candidates: pd.DataFrame) -> tuple[list[str], dict[str, str]]:
    """Read the ligands to dock out of a candidate table.

    Args:
        candidates: The candidates, with a ``ligand_id`` column and a
            ``structure_key`` (else ``smiles``) column.

    Returns:
        The distinct ligand ids in the order of the table, and for each the
        structure of its first row.

    Raises:
        ValueError: If ``candidates`` is not a table with a ``ligand_id`` column,
            an id is not text, or a candidate with an id has no structure to dock.
    """
    if not isinstance(candidates, pd.DataFrame) or _LIGAND_ID not in candidates:
        raise ValueError("candidates must be a DataFrame with a ligand_id column")
    structure_column = next(
        (c for c in (CANDIDATE_STRUCTURE_KEY_COLUMN, _SMILES) if c in candidates),
        None,
    )
    structures = (
        candidates[structure_column].tolist()
        if structure_column is not None
        else [None] * len(candidates)
    )
    ids: list[str] = []
    found: dict[str, str] = {}
    for position, ligand_id in enumerate(candidates[_LIGAND_ID].tolist()):
        if _is_blank(ligand_id) or ligand_id in found:
            continue
        structure = structures[position]
        if not isinstance(ligand_id, str):
            raise ValueError(f"ligand_id in row {position} must be text")
        if not isinstance(structure, str) or not structure:
            raise ValueError(
                f"row {position} has a ligand id but no structure_key or smiles to dock"
            )
        ids.append(ligand_id)
        found[ligand_id] = structure
    return ids, found


def _unreadable_structures(
    ids: list[str], structures: dict[str, str]
) -> dict[str, tuple[str, ...]]:
    """Find the candidates whose structure this package cannot turn into a ligand.

    Every request carries ligands built from the structure text, so a structure
    that cannot be read here can be in no request: it is reported like a
    rejected ligand instead of ending the call when its shard is built. The
    local screen reads a structure the way the docking tool does, which is
    looser than this, so a structure can pass the screen and fail here.

    Args:
        ids: The ligands to dock, in order.
        structures: The structure text of each of them.

    Returns:
        The checks of each ligand that could not be read, keyed by ligand id,
        in the order given.
    """
    found: dict[str, tuple[str, ...]] = {}
    for ligand_id in ids:
        try:
            Ligand.from_smiles(structures[ligand_id])
        except (DeepOriginException, ValueError) as error:
            found[ligand_id] = (DOCKING_UNREADABLE_STRUCTURE_CHECK,)
            logger.warning(
                "dock: the structure of ligand %s cannot be read (%s); it is not "
                "docked",
                ligand_id,
                error,
            )
    return found


def _is_finite(value: Any) -> bool:
    """Tell whether a real number is finite; an integer too large for a float is not.

    Args:
        value: A real number.

    Returns:
        ``True`` for a finite number.
    """
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _check_amount(max_cost: Any) -> float:
    """Check the spending cap.

    Args:
        max_cost: The cap given by the caller.

    Returns:
        The cap as a ``float``.

    Raises:
        ValueError: If it is not a finite number greater than zero (an integer
            too large for a float is not finite).
    """
    if (
        not _is_number(max_cost, numbers.Real)
        or not _is_finite(max_cost)
        or max_cost <= 0
    ):
        raise _number_error("max_cost", max_cost, " above 0")
    return float(max_cost)


def _check_waiting(
    on_ingestion_timeout: str, poll_interval: float, ingestion_timeout: float
) -> None:
    """Check the arguments that govern how long a call waits.

    Args:
        on_ingestion_timeout: What to do when ingestion does not finish.
        poll_interval: Seconds between two polls of an execution.
        ingestion_timeout: Seconds to wait for ingestion.

    Raises:
        ValueError: If the policy is not ``"stop"`` or ``"read_partial"``, or a
            time is not a finite number above zero.
    """
    if on_ingestion_timeout not in _INGESTION_POLICIES:
        raise ValueError(
            f"on_ingestion_timeout must be one of {list(_INGESTION_POLICIES)}, "
            f"got {on_ingestion_timeout!r}"
        )
    for name, value in (
        ("poll_interval", poll_interval),
        ("ingestion_timeout", ingestion_timeout),
    ):
        _require_number(name, value, positive=True)


def _check_run(client: Any, run_id: str, project_id: str) -> None:
    """Check that the client belongs to the run and its project.

    Executions are found again by their session and project, so a client that
    stamps another session or project would create executions that a later call
    could not see, and would quote and confirm the same work twice.

    Args:
        client: The client the run uses.
        run_id: The run id.
        project_id: The project the run works in.

    Raises:
        ValueError: If the run id is malformed, the project id is empty, or the
            client's session or project is not the run's.
    """
    validate_run_id(run_id)
    if not isinstance(project_id, str) or not project_id:
        raise ValueError("project_id must be a non-empty string")
    if getattr(client, "_session", run_id) != run_id:
        raise ValueError(
            "the client's session must be the run id, because executions are found "
            "again by their session; build the client with the run id as its session"
        )
    if getattr(client, "project_id", project_id) != project_id:
        raise ValueError("the client's project is not project_id")


def sync_inputs(client: Any, protein: Any, reference_ligand: Any, pose: Any) -> None:
    """Register the protein and the reference structures on the platform, once.

    Done in the calling thread before any shard is made, so that the threads
    that create shards only read them.

    Args:
        client: The client the run uses.
        protein: The target protein.
        reference_ligand: The reference ligand.
        pose: The reference pose.

    Raises:
        ValueError: If the protein or the reference ligand has no platform id.
    """
    protein.sync(lazy=True, client=client)
    reference_ligand.sync(lazy=True, client=client)
    if pose.remote_path is None:
        pose.sync(lazy=True, client=client)
    for name, entity in (("protein", protein), ("reference_ligand", reference_ligand)):
        if not isinstance(entity.id, str) or not entity.id:
            raise ValueError(f"{name} must have a platform id")


class _Stopped(Exception):
    """A worker saw the stop flag and left: not an error."""


def _status_of(dto: Any) -> str | None:
    """Return the status an execution answer shows.

    Args:
        dto: An execution as the platform answers it.

    Returns:
        Its ``status``, or ``None`` when there is none.
    """
    status = dto.get(_STATUS) if isinstance(dto, Mapping) else None
    return status if isinstance(status, str) else None


def _is_open(status: str | None) -> bool:
    """Return whether a status means the execution is still only a quote.

    Args:
        status: The status an answer showed, or ``None`` when it showed none.

    Returns:
        ``True`` for no status and for ``Quoted``.
    """
    return status is None or status == _QUOTED


def _quote_of_dto(dto: Mapping[str, Any]) -> float | None:
    """Read the quoted total of an execution answer.

    Args:
        dto: An execution as the platform answers it.

    Returns:
        The summed price of its quotations, or ``None`` when it has none or they
        cannot be read.
    """
    try:
        return quotation_total(dict(dto))
    except (AttributeError, TypeError, ValueError):
        return None


def _reason_text(status_reason: Any) -> str:
    """Read the message out of an execution's status reason.

    Args:
        status_reason: The ``statusReason`` of an execution, as given.

    Returns:
        Its ``message`` when it is a mapping that has one, the text itself when
        it is a string, else ``"no reason was given"``.
    """
    if isinstance(status_reason, Mapping):
        message = status_reason.get("message")
        if isinstance(message, str) and message:
            return message
    if isinstance(status_reason, str) and status_reason:
        return status_reason
    return "no reason was given"


def _adopt(shard: _Shard, row: pd.Series) -> None:
    """Point a shard at an execution that already exists.

    Args:
        shard: The shard.
        row: The execution's row of the run's listing.
    """
    quote = row[_QUOTE]
    shard.execution_id = row[_EXECUTION_ID]
    shard.status = row[_STATUS]
    if not pd.isna(quote):
        shard.quote = float(quote)
    shard.status_reason = row[_STATUS_REASON]
    shard.started = bool(row[_STARTED_KNOWN]) and not pd.isna(row[_STARTED_AT])


def _problems(status_reason: Any) -> list[tuple[str, Mapping[str, Any]]]:
    """Pair each problem of a create-time rejection with the check it names.

    Args:
        status_reason: The ``statusReason`` of an execution, as given.

    Returns:
        ``(check name, problem)`` for each problem in its ``detail`` list that is
        a mapping. Empty when there is no such list.
    """
    detail = (
        status_reason.get(_PROBLEM_DETAIL)
        if isinstance(status_reason, Mapping)
        else None
    )
    listed = detail if isinstance(detail, list) else []
    found = [problem for problem in listed if isinstance(problem, Mapping)]
    return list(zip(rejection_check_names(status_reason), found, strict=True))


def _is_ligand_problem(check: str, problem: Mapping[str, Any]) -> bool:
    """Return whether one problem of a rejection can be caused by a single ligand.

    Args:
        check: The name of the check that failed.
        problem: The problem, as the platform stores it.

    Returns:
        ``True`` for a check that is on the list of per-ligand checks. A check
        that is made for the other inputs as well counts only when its message
        names a ligand (see :data:`_LIGAND_MESSAGE_PREFIXES`).
    """
    if check not in DOCKING_PER_LIGAND_CHECKS:
        return False
    prefix = _LIGAND_MESSAGE_PREFIXES.get(check)
    if prefix is None:
        return True
    text = problem.get(_PROBLEM_DETAIL)
    return isinstance(text, str) and text.startswith(prefix)


def _ligand_checks(status_reason: Any) -> tuple[str, ...] | None:
    """Return the checks of a rejection that every problem of is about ligands.

    Anything that cannot be identified is not taken for a ligand's: a rejection
    without a readable problem, with an unknown check, or with a problem about
    something other than a ligand is a rejection of the request itself.

    Args:
        status_reason: The ``statusReason`` of a create-time rejection.

    Returns:
        The distinct names of the failed checks in order, or ``None`` when the
        rejection is not specific to ligands.
    """
    problems = _problems(status_reason)
    if not problems or not all(_is_ligand_problem(c, p) for c, p in problems):
        return None
    return tuple(dict.fromkeys(check for check, _ in problems))


def _stored_rejection(shard: _Shard, rows: pd.DataFrame) -> Any:
    """Find the rejection of a shard that an earlier call stored, if it was about ligands.

    The platform keeps the shard's execution as ``Failed``, so a call that is
    made again finds it by name and splits the shard the same way, without
    creating it again. Two kinds of rejection are not returned, because their
    cause may be gone and creating the shard again costs nothing: one that was
    not about ligands, and one of a shard of a single ligand whose problems are
    all checks that read the platform rather than the molecule
    (:data:`~deeporigin.utils.constants.DOCKING_TRANSIENT_CHECKS`). A shard of
    several ligands is split from the stored rejection whatever its checks, so
    the parts that were paid for are adopted and only the lone ligand at the end
    of the split is sent again.

    Args:
        shard: The shard, with its name and hash set.
        rows: The run's executions.

    Returns:
        The ``statusReason`` of the oldest stored rejection, or ``None``.
    """
    if rows.empty:
        return None
    docking = _docking_rows(rows)
    same = docking[
        (docking[_INDEX] == shard.index)
        & (docking[_HASH] == shard.digest)
        & (docking[_STATUS] == _FAILED)
    ]
    for _, row in order_executions(same).iterrows():
        reason = row[_STATUS_REASON]
        if not is_create_rejection(reason):
            continue
        checks = _ligand_checks(reason)
        if checks is None:
            continue
        if len(shard.ligand_ids) > 1 or not set(checks) <= DOCKING_TRANSIENT_CHECKS:
            return reason
    return None


def _problem_text(check: str, problem: Mapping[str, Any]) -> str:
    """Say in words what one problem of a rejection reports.

    Args:
        check: The name of the check that failed.
        problem: The problem, as the platform stores it.

    Returns:
        The check with its title and the problem's message, whichever it has.
    """
    title = problem.get(_TITLE)
    label = f"{title} ({check})" if isinstance(title, str) and title else check
    text = problem.get(_PROBLEM_DETAIL)
    return f"{label}: {text}" if isinstance(text, str) and text else label


def _rejection_error(shard: _Shard, status_reason: Any) -> StageError:
    """Build the error for a rejection that is not specific to single ligands.

    The execution was stored as failed before it was quoted, so nothing was spent.

    Args:
        shard: The shard.
        status_reason: The ``statusReason`` of the rejected execution.

    Returns:
        The error to raise, which names the execution and gives the title and
        message of every problem the platform reported.
    """
    problems = _problems(status_reason)
    said = "; ".join(_problem_text(c, p) for c, p in problems) or _reason_text(
        status_reason
    )
    return StageError(
        f"The docking tool rejected {shard.label} for a reason that is not "
        f"specific to single ligands, so splitting it would not help: {said}. "
        "The rejected request was never quoted, so it cost nothing; what the "
        "run had committed before it stands.",
        stage=_DOCK_STAGE,
        fix=(
            "Correct the input the message names, or leave the ligand it names "
            "out of the candidates, and call again with the same run id: this "
            "request was never quoted, so it is made again at no cost. A shorter "
            "candidate list is only refused once a round of this run has been "
            "paid for; a new run id then creates and pays for every shard again."
        ),
    )


def _check_counts(failed: Iterable[tuple[str, ...]]) -> dict[str, int]:
    """Count the rejected ligands that failed each check.

    Args:
        failed: The checks that each rejected ligand failed, one entry per ligand.

    Returns:
        The number of ligands per check name, ordered by name.
    """
    counts = Counter(check for checks in failed for check in checks)
    return dict(sorted(counts.items()))


def _listed(names: list[str]) -> str:
    """Join names for a message, saying how many are left out.

    Args:
        names: The names, in the order to show them.

    Returns:
        The first few, then ``" and N more"`` when there are more.
    """
    shown = ", ".join(names[:_LAYOUT_NAMES_LISTED])
    if len(names) <= _LAYOUT_NAMES_LISTED:
        return shown
    return f"{shown} and {len(names) - _LAYOUT_NAMES_LISTED} more"


def _checks_summary(rejected: Mapping[str, tuple[str, ...]]) -> str:
    """Name the rejected ligands and the checks they failed, for an error message.

    The checks' own messages do not name the ligand they are about, which is why
    the ligands the bisection found are named here.

    Args:
        rejected: For each rejected ligand, the checks it failed.

    Returns:
        ``" (ligands: a, b and N more; checks: name=count, ...)"``, or an empty
        string when no check is known.
    """
    counts = _check_counts(rejected.values())
    if not counts:
        return ""
    checks = ", ".join(f"{k}={v}" for k, v in counts.items())
    return f" (ligands: {_listed(list(rejected))}; checks: {checks})"


def _shared_input_advice(failed: Iterable[tuple[str, ...]]) -> str:
    """Say where else to look when checks that the reference pose goes through too were failed.

    The tool makes three of the checks for the reference pose as well as for each
    ligand, and the problem says the same whichever input it is about. When many
    ligands fail one of them, the pose is the likelier cause.

    Args:
        failed: The checks that each rejection failed, one entry per rejected
            ligand or shard.

    Returns:
        The sentence to add to the advice of a stop, or an empty string when none
        of the failed checks is one that the reference pose goes through too.
    """
    names = {check for checks in failed for check in checks}
    shared = sorted(names & DOCKING_SHARED_INPUT_CHECKS)
    if not shared:
        return ""
    return (
        f" {', '.join(shared)} also run on the reference pose, and the tool's "
        "message does not say which input it is about: if many of the ligands "
        "fail it, look at the reference pose first (it needs 3D coordinates and "
        "elements the tool supports), correct it, and call again with a new run "
        "id, because this run keeps the rejections it found and does not make "
        "those requests again."
    )


# -- docking in shards: the driver -----------------------------------------------


class _Driver:
    """Runs the rounds of one call: quote, gate, confirm, wait, read, and dock the gap again.

    It follows the rules in the module docstring. All of its state is either this
    call's own (what it has created, what it has read) or re-derived from the
    platform's executions before it is used.
    """

    def __init__(self, ctx: _Context, ledger: CostLedger) -> None:
        """Set up a driver with its worker threads not yet started.

        Args:
            ctx: The call's fixed inputs.
            ledger: The cost ledger, already derived from the platform.
        """
        self._ctx = ctx
        self._client = ctx.client
        self._ledger = ledger
        self._stop = threading.Event()
        self._pool = futures.ThreadPoolExecutor(
            max_workers=ctx.settings.max_parallel_shards,
            thread_name_prefix="dock-shard",
        )
        self._lock = threading.Lock()
        self._own_ids: set[str] = set()
        self._seen: set[str] = set()
        self._seen_lock = threading.Lock()
        self._zero_fail: dict[str, list[tuple[str | None, str]]] = {}
        self._zero_fail_size: dict[str, int] = {}
        self._cap_reached = False
        self._round_mark = 0
        self._round_shards = 1
        self._round_ligands: set[str] = set()
        self._round_read_nothing = False
        self.scores: dict[str, dict[str, Any]] = {}
        self.unread: set[str] = set()
        self.capped: set[str] = set()
        self.refused: set[str] = set()
        self.unretried: set[str] = set()
        self.quarantined: dict[str, tuple[str, ...]] = {}
        self.unread_blocked: set[str] = set()
        self.none_read: set[str] = set()
        self.n_rounds = 0
        self.n_shards = 0
        self.n_splits = 0
        self.n_duplicates = 0
        self.n_isolation = 0
        self._duplicate_ids: set[str] = set()

    # plumbing

    def close(self) -> None:
        """Shut the worker threads down without waiting for them."""
        self._pool.shutdown(wait=False, cancel_futures=True)

    def interrupt(self) -> None:
        """Tell the workers to leave at their next slice and shut the pool down."""
        self._stop.set()
        self.close()

    def _token(self) -> None:
        """Run the caller's token check, when there is one."""
        if self._ctx.token_check is not None:
            self._ctx.token_check()

    def _list(self) -> pd.DataFrame:
        """List the run's executions from the platform, and check that the list is whole.

        The ledger and the choice of what to create or adopt come from this
        list, so a list that does not show an execution this call created, or
        one that an earlier list of this call showed, is not used: the call
        stops before anything more is confirmed.

        Returns:
            The run's executions, as
            :func:`~deeporigin.drug_discovery.run_identity.list_run_executions`
            returns them.

        Raises:
            StageError: If the list does not show an execution that this call
                created or has seen listed before, or cannot be read.
        """
        with self._seen_lock:
            expected = self._seen | self._own_ids
        try:
            rows = list_run_executions(
                self._client,
                run_id=self._ctx.run_id,
                project_id=self._ctx.project_id,
            )
        except (PlatformRestrictionError, WorkflowError):
            raise
        except (DeepOriginException, httpx.TransportError) as error:
            raise self._read_failed(
                "The list of the run's executions", error
            ) from error
        self._require_visible(rows, expected)
        return rows

    def listing(self) -> pd.DataFrame:
        """List the run's executions, checked as the driver checks every list.

        Returns:
            The run's executions.

        Raises:
            StageError: If the list does not show an execution that this call
                created or has seen listed before.
        """
        return self._list()

    def remember(self, rows: pd.DataFrame) -> None:
        """Note the executions a list showed, so that every later list must show them too.

        Args:
            rows: A listing of the run's executions.
        """
        with self._seen_lock:
            self._seen.update(_listed_ids(rows))

    def _require_visible(self, rows: pd.DataFrame, expected: set[str]) -> None:
        """Check that a listing shows every execution this call created or saw listed.

        Executions are not removed while a run goes on, so one that is missing
        means the listing is blind or lagging, not that it is gone. Whatever the
        reason, the cost ledger would count too little and a round would be
        docked again, so the call stops here, before any confirm.

        The expected set is taken before the listing is read: a worker thread of
        this call may create an execution while the read is in flight, and a
        listing that was read before that create cannot show it.

        Args:
            rows: A fresh listing of the run's executions.
            expected: The ids this call had created or seen listed before the
                listing was read.

        Raises:
            StageError: If an execution that was created or seen before is not in
                ``rows``; the message names the run id and the missing ids.
        """
        shown = _listed_ids(rows)
        missing = sorted(expected - shown)
        with self._seen_lock:
            self._seen |= shown
        if not missing:
            return
        listed = ", ".join(missing[:_MISSING_LISTED])
        more = (
            f" and {len(missing) - _MISSING_LISTED} more"
            if len(missing) > _MISSING_LISTED
            else ""
        )
        raise StageError(
            f"The listing of run {self._ctx.run_id} does not show {len(missing)} "
            f"execution(s) that this call created or saw before: {listed}{more}. A "
            "run that cannot see its own executions cannot count what it spends, "
            "so nothing more was confirmed.",
            stage=_DOCK_STAGE,
            fix=(
                "Wait a moment and call again with the same run id: quotes that "
                "are still parked are adopted or cancelled, and an execution "
                "that was confirmed is counted once the listing shows it."
            ),
        )

    def _collect(self, pending: list[futures.Future]) -> None:
        """Wait for the workers, in short slices so that an interrupt is seen within one slice.

        If any worker raises, or the caller is interrupted, the stop flag is set
        and the work that has not started is cancelled before the error goes on.
        When several workers fail in the same wait, the error that goes on is a
        platform restriction if there is one, and otherwise the error of the
        worker that was submitted first, except that an error that only says
        the driver was stopped goes last; the others are logged.

        Args:
            pending: The futures to wait for, in the order they were submitted.
        """
        order = {future: number for number, future in enumerate(pending)}
        waiting = set(pending)
        try:
            while waiting:
                done, waiting = futures.wait(
                    waiting,
                    timeout=_COLLECT_SLICE_SECONDS,
                    return_when=futures.FIRST_COMPLETED,
                )
                failed = [
                    error
                    for future in sorted(done, key=order.__getitem__)
                    if (error := future.exception()) is not None
                ]
                if failed:
                    # Re-raises the error that a worker raised, whatever its class.
                    raise _reported(failed)  # NOSONAR
        except BaseException:
            self._stop.set()
            for future in waiting:
                future.cancel()
            raise

    def _poll(self, attempt: Callable[[float], Any], limit: float) -> Any:
        """Call a waiting function in slices until it returns or the limit passes.

        Between slices the stop flag and the caller's token check are looked at.

        Args:
            attempt: Called with the seconds it may block (at most one slice).
                It raises :class:`TimeoutError` when they pass.
            limit: The total seconds to wait.

        Returns:
            What ``attempt`` returned.

        Raises:
            TimeoutError: If ``limit`` seconds pass without a result.
            _Stopped: If the stop flag is set.
        """
        deadline = time.monotonic() + limit
        while True:
            if self._stop.is_set():
                raise _Stopped
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError
            try:
                return attempt(min(remaining, _WAIT_SLICE_SECONDS))
            except TimeoutError:
                self._token()

    # rounds

    def run(self, ligand_ids: list[str]) -> None:
        """Dock the ligands, and dock again the ones that come back without a pose.

        What the rounds found is left in the driver: the scores in ``scores``,
        the ligands the cap held back in ``capped`` and the ligands the tool's
        input checks rejected in ``quarantined``, which no round docks again
        because they would be rejected again. If the cap was reached before the
        last round, the ligands that a further round would have docked again are
        kept in ``unretried``; if a shard of the round could not be read, they
        are kept in ``unread_blocked``; if every execution of the round
        completed and not one ligand of the run has a score, they are kept in
        ``none_read``.

        Args:
            ligand_ids: The ligands to dock, most important first.
        """
        pending = list(ligand_ids)
        for round_no in range(self._ctx.settings.max_gap_rounds + 1):
            if not pending:
                break
            self.n_rounds = round_no + 1
            self._run_round(round_no, pending)
            docked, pending = pending, self._gaps(pending)
            if self._stop_after(round_no, docked, pending):
                break

    def _gaps(self, docked: list[str]) -> list[str]:
        """Return the ligands a further round would dock again.

        Args:
            docked: The ligands of the round that was just read.

        Returns:
            Those of them that have no score, were not left unread, were not
            held back by the cap and were not quarantined by the tool's input
            checks, in the order given. A ligand left unread is also what ends
            the rounds in ``_stop_after``, which is the rule that keeps it from
            being docked again; it is left out here as well so that this answer
            does not depend on that one.
        """
        return [
            ligand
            for ligand in docked
            if ligand not in self.scores
            and ligand not in self.unread
            and ligand not in self.capped
            and ligand not in self.quarantined
        ]

    def _stop_after(self, round_no: int, docked: list[str], gaps: list[str]) -> bool:
        """Say whether the rounds end here, and note the ligands a further round would have docked.

        A round whose shards could not all be read ends the rounds: which
        ligands a further round would dock is not yet known, and a later call
        that can read those shards would plan a different round under the same
        name. Waiting for the read costs nothing, while planning now can both
        dock a ligand whose result merely was not ingested and leave the run
        unable to continue under its own run id.

        A round whose executions all completed and were read, and after which not
        one ligand of the run has a score, also ends the rounds. Docking the same
        ligands again would repeat the work that was paid for, and what is more
        likely wrong is the reading of the results than the docking. A failed
        shard with no result is another case, handled by ``_note_zero_result``.

        Args:
            round_no: The round that was just read.
            docked: The ligands of that round.
            gaps: The ligands of that round a further round would dock again.

        Returns:
            Whether to stop.
        """
        last = round_no >= self._ctx.settings.max_gap_rounds
        if self._cap_reached:
            if not last:
                self.unretried = set(gaps)
            return True
        if any(ligand in self.unread for ligand in docked):
            if not last:
                self.unread_blocked = set(gaps)
            return True
        if self._round_read_nothing and gaps:
            logger.warning(
                "dock: every execution of round %d completed and was read, and not "
                "one ligand of the run has a score. The results may be unreadable "
                "rather than missing: look at them before docking again.",
                round_no,
            )
            if not last:
                self.none_read = set(gaps)
            return True
        return False

    def _run_round(self, round_no: int, ligand_ids: list[str]) -> None:
        """Quote, confirm, wait for and read one round.

        Args:
            round_no: The round, 0 for the first pass.
            ligand_ids: The ligands of the round.
        """
        self._round_mark = self.n_isolation
        shards = self._plan(round_no, ligand_ids)
        self._round_shards = max(1, len(shards))
        try:
            leaves = self._quote_all(shards)
            self._confirm_and_wait(round_no, leaves)
        except Exception as error:
            self._stop.set()
            self._pool.shutdown(wait=True, cancel_futures=True)
            left = self._cancel_parked(_leaves(shards))
            if left:
                _name_parked(error, left)
            raise
        self._read_round(round_no, ligand_ids, leaves)
        logger.info(
            "dock: round %d read: %d of %d ligands scored, %d without a pose or not "
            "docked; committed %.2f, remaining %.2f",
            round_no,
            sum(1 for ligand in ligand_ids if ligand in self.scores),
            len(ligand_ids),
            sum(1 for ligand in ligand_ids if ligand not in self.scores),
            self._ledger.committed,
            self._ctx.max_cost - self._ledger.committed,
        )

    def _plan(self, round_no: int, ligand_ids: list[str]) -> list[_Shard]:
        """Plan the shards of a round.

        Ligands whose last shard failed with no result at all are planned with
        half the size of the shard that failed them, the others at the full
        size. Half is never below the smallest shard size, so a shard that
        failed at that size or below it is docked again at that size, as it
        was. The shard that failed can be smaller than the setting, because
        there were fewer ligands than the setting holds or because the platform
        made this call split it, so it is half of what failed that is used, not
        half of the setting. The others come first, in the order given, and the
        ligands that failed that way come after them, also in the order given. The shards are numbered in that order and confirmed in it,
        so a cap that runs out leaves undocked first the ligands that have
        already failed outright.

        Args:
            round_no: The round.
            ligand_ids: The ligands of the round, most important first.

        Returns:
            The shards, named in order.
        """
        size = self._ctx.settings.shard_size
        failed_before = [x for x in ligand_ids if x in self._zero_fail]
        fresh = [x for x in ligand_ids if x not in self._zero_fail]
        shards: list[_Shard] = []
        for ids, shard_size in (
            (fresh, size),
            (failed_before, self._retry_size(failed_before)),
        ):
            for chunk in plan_shards(ids, shard_size):
                base = f"r{round_no}-s{len(shards)}"
                shards.append(_Shard(round=round_no, base=base, ligand_ids=chunk))
        return shards

    def _retry_size(self, ligand_ids: list[str]) -> int:
        """Return the shard size for ligands whose shard failed with no result.

        It is half of the smallest shard that failed them, so that every one of
        them is docked again in a smaller shard than the one that failed
        wherever a smaller one is possible, and never above half the shard size
        the caller asked for. It is never below :data:`MIN_SHARD_SIZE`, so a
        shard that failed at that size or below it is docked again at that
        size: the retry then repeats the shape that failed, once.

        Args:
            ligand_ids: The ligands that failed that way, which may come from
                shards of different sizes.

        Returns:
            The size to plan them with.
        """
        size = self._ctx.settings.shard_size
        failed = [
            self._zero_fail_size[x] for x in ligand_ids if x in self._zero_fail_size
        ]
        return max(MIN_SHARD_SIZE, min([size, *failed]) // 2)

    # creating and quoting

    def _quote_all(self, shards: list[_Shard]) -> list[_Shard]:
        """Create or adopt the executions of a round and quote them; spend nothing.

        Then the duplicates are settled, the ledger is derived again and the
        total is checked against the cap.

        Args:
            shards: The planned shards.

        Returns:
            The shards that have an execution of their own (a shard that had to
            be split is replaced by its parts).

        Raises:
            ApprovalError: If what is committed plus the quotes that are still
                parked is above the cap.
            StageError: If a shard cannot be quoted, or the tool's input checks
                rejected too much of the round.
        """
        rows = self._list()
        self._ledger.rederive(rows)
        self._require_known_layout(shards, rows)
        self._round_ligands = {
            ligand for shard in shards for ligand in shard.ligand_ids
        }
        self._collect(
            [self._pool.submit(self._prepare, shard, rows) for shard in shards]
        )
        self._check_rejected_fraction()
        leaves = _leaves(shards)
        self.n_shards += len(leaves)
        rows = self._list()
        self._settle(leaves, rows)
        self._ledger.rederive(rows)
        self._gate(leaves)
        return leaves

    def _prepare(self, shard: _Shard, rows: pd.DataFrame) -> None:
        """Adopt the execution of a shard if there is one, else create and quote it.

        A shard that the tool's input checks rejected when an earlier call created
        it has its rejection stored on the platform: it is found by name and
        split again the same way, never created or quoted a second time.

        An execution of the whole shard that stands (it was confirmed, is running
        or has ended) is adopted, also when an earlier call split the shard and
        paid for its parts. One that is only a quote, or that the platform has
        not quoted yet, gives way to those parts: confirming it would pay for the
        shard a second time. It gives way as well to an execution of the same
        ligands at another position that is nearer to being paid for (see
        :func:`_nearer`), so a quote is not confirmed beside one that stands,
        and is not waited for beside one that is quoted.

        Runs in a worker thread.

        Args:
            shard: The shard.
            rows: The run's executions as listed at the start of the round.
        """
        if self._stop.is_set():
            return
        self._identify(shard)
        row = self._find_here(shard, rows)
        standing = row is not None and _stands(row)
        rejection = _stored_rejection(shard, rows) if row is None else None
        moved = (
            None if standing or rejection is not None else self._find_moved(shard, rows)
        )
        if standing:
            self._take(shard, row, rows)
        elif rejection is not None:
            self._isolate(shard, rejection, rows)
        elif moved is not None and _nearer(moved, row):
            logger.info(
                "dock: %s is for the same ligands as %s, which an earlier shard "
                "layout made; adopting it",
                shard.name,
                moved[_NAME],
            )
            self._take(shard, moved, rows)
        elif self._has_parts(shard, rows):
            self._adopt_parts(shard, row, rows)
        elif row is not None:
            self._take(shard, row, rows)
        else:
            self._create(shard, rows)

    def _find_moved(self, shard: _Shard, rows: pd.DataFrame) -> pd.Series | None:
        """Find an execution of exactly this shard's ligands that another layout made.

        The hash in a name holds the ligands, the round and the inputs every shard
        shares, but not the shard's position or the shard size. So an execution
        with this hash at another position was made for the same ligands, for
        instance a part of a larger shard that an earlier call had to split.

        Args:
            shard: The shard, with its name and hash set.
            rows: The run's executions.

        Returns:
            The execution of these ligands that is nearest to being paid for (the
            oldest when several are as near), or ``None``.
        """
        docking = _docking_rows(rows)
        same = docking[docking[_HASH] == shard.digest]
        found = [
            row
            for index in same[_INDEX].drop_duplicates()
            if (
                row := select_execution(
                    same,
                    step=EXECUTION_STEP_DOCK,
                    index=index,
                    hash=shard.digest,
                    adopt_failed=True,
                )
            )
            is not None
        ]
        if not found:
            return None
        ordered = order_executions(pd.DataFrame(found))
        ranks = [_proceeding_rank(row) for _, row in ordered.iterrows()]
        return ordered.iloc[ranks.index(min(ranks))]

    def _layout_hashes(self, shard: _Shard) -> set[str]:
        """Return the hashes of a shard and of every part it could be split into.

        A shard is split in halves when the platform finds it too large and when
        the tool's input checks reject it, so the halves go down to one ligand.

        Args:
            shard: A planned shard or one of its parts.

        Returns:
            The hash of the shard, and of its two halves, and so on.
        """
        self._identify(shard)
        hashes = {shard.digest}
        if len(shard.ligand_ids) >= 2:
            for part in self._parts(shard):
                hashes |= self._layout_hashes(part)
        return hashes

    def _needs_create(self, shard: _Shard, rows: pd.DataFrame) -> bool:
        """Tell whether preparing a shard would create an execution, without doing it.

        Mirrors the choices of :meth:`_prepare`.

        Args:
            shard: The shard.
            rows: The run's executions.

        Returns:
            ``True`` if a create would be sent for the shard or for one of its parts.

        Raises:
            RunMismatchError: If the shard's position or one of its parts' exists
                in the run under other inputs.
        """
        self._identify(shard)
        row = self._find_here(shard, rows)
        if row is not None and _stands(row):
            return False
        if row is None and _stored_rejection(shard, rows) is not None:
            return len(shard.ligand_ids) > 1 and any(
                self._needs_create(part, rows) for part in self._parts(shard)
            )
        moved = self._find_moved(shard, rows)
        if moved is not None and _nearer(moved, row):
            return False
        if self._has_parts(shard, rows):
            return any(self._needs_create(part, rows) for part in self._parts(shard))
        return row is None

    def _require_known_layout(self, shards: list[_Shard], rows: pd.DataFrame) -> None:
        """Refuse a shard layout that would dock again what another layout paid for.

        Executions are named by position and by the hash of their ligands. A call
        with another shard size can plan shards at positions that do not exist yet
        (an earlier call may have split its shards into parts), so the names alone
        would not tell that the ligands were docked already. If the round holds a
        paid execution that no shard of this call's plan, or part of one, accounts
        for, and this call would create an execution, nothing is created.

        Args:
            shards: The planned shards of the round.
            rows: The run's executions.

        Raises:
            RunMismatchError: If the round has paid executions that this layout
                does not contain and would create one of its own.
        """
        if rows.empty or not shards:
            return
        round_no = shards[0].round
        for shard in shards:
            self._identify(shard)
        shown = {shard.digest for shard in shards}
        unknown = [
            row
            for _, row in _docking_rows(rows).iterrows()
            if _round_of(row[_INDEX]) == round_no
            and counts_toward_cost(row)
            and not _never_quoted(row)
            and row[_HASH] not in shown
        ]
        if not unknown:
            return
        planned: set[str] = set()
        for shard in shards:
            planned |= self._layout_hashes(shard)
        unknown = [row for row in unknown if row[_HASH] not in planned]
        if not unknown or not any(self._needs_create(s, rows) for s in shards):
            return
        names = [str(row[_NAME]) for row in unknown]
        raise RunMismatchError(
            f"Round {round_no} of run {self._ctx.run_id} already has {len(names)} "
            f"paid docking execution(s) that the shards of this call do not "
            f"contain: {_listed(names)}. This call plans shards of up to "
            f"{self._ctx.settings.shard_size} ligands, and the ligands of those "
            "executions may be docked again in a shard that does not exist yet. "
            "Nothing of this round was created or confirmed.",
            step=EXECUTION_STEP_DOCK,
            index=str(unknown[0][_INDEX]),
            fix=_LAYOUT_FIX,
        )

    def _identify(self, shard: _Shard) -> None:
        """Give a shard its name and the hash of its inputs.

        Args:
            shard: The shard, with its round, position and ligands set.
        """
        params = {
            **self._ctx.fixed_params,
            "ligands": _ids_digest(shard.ligand_ids),
            "round": shard.round,
        }
        shard.digest = param_hash(params)
        shard.name = execution_name(
            self._ctx.run_id, EXECUTION_STEP_DOCK, shard.index, params
        )

    def _find_here(self, shard: _Shard, rows: pd.DataFrame) -> pd.Series | None:
        """Find the execution of a shard, and name the setting to restore when one is in the way.

        A position holds the inputs and the ligands of the call that planned
        it, so a call that passes other inputs, other candidates or another
        ``shard_size`` finds another shard at it. The generic advice (a new run
        id) pays for every shard again, while restoring what the first call
        passed pays nothing, so the advice here names ``shard_size`` too, which
        the generic one never mentions.

        Args:
            shard: The shard, with its name and hash set.
            rows: The run's executions.

        Returns:
            The row, or ``None`` when there is none.

        Raises:
            RunMismatchError: If the position exists in the run under other inputs.
        """
        try:
            return self._find(shard, rows)
        except RunMismatchError as error:
            raise RunMismatchError(
                error.user_message,
                step=EXECUTION_STEP_DOCK,
                index=shard.index,
                stage=_DOCK_STAGE,
                fix=_LAYOUT_FIX,
            ) from error

    @staticmethod
    def _find(shard: _Shard, rows: pd.DataFrame) -> pd.Series | None:
        """Find the execution that a shard may adopt.

        Args:
            shard: The shard, with its name and hash set.
            rows: The run's executions.

        Returns:
            The row, or ``None`` when there is none.

        Raises:
            RunMismatchError: If the position exists in the run under other inputs.
        """
        return select_execution(
            rows,
            step=EXECUTION_STEP_DOCK,
            index=shard.index,
            hash=shard.digest,
            adopt_failed=True,
        )

    def _take(self, shard: _Shard, row: pd.Series, rows: pd.DataFrame) -> None:
        """Point a shard at the execution that exists for it.

        An execution the platform has not quoted yet is waited for and then read
        as the answer to a create is (see :meth:`_await_quote`), not taken for a
        running one.

        Args:
            shard: The shard.
            row: The execution's row of the run's listing.
            rows: The run's executions as listed at the start of the round.

        Raises:
            PlatformRestrictionError: If the platform refuses a read.
            StageError: If an execution that has no quote yet is not quoted, or
                is not a quote when it leaves that state.
        """
        _adopt(shard, row)
        logger.debug("dock: adopted %s as %s", shard.label, shard.status)
        if _awaiting_quote(row):
            self._await_quote(shard, rows)

    def _await_quote(self, shard: _Shard, rows: pd.DataFrame) -> None:
        """Wait for an execution the platform is still checking, then read it as a new quote.

        A create whose answer was lost, or a call that stopped while the tool's
        input checks were running, leaves an execution stored as ``Created``
        with no quote. It is not running and nothing was confirmed for it, so it
        is waited for until it is quoted or rejected, and then read the way the
        answer to a create is.

        Runs in a worker thread.

        A rejection by the tool's input checks is not an error when it can be caused
        by single ligands: the shard is split to find them (see :meth:`_isolate`).

        Args:
            shard: The shard, already pointed at that execution.
            rows: The run's executions as listed at the start of the round.

        Raises:
            PlatformRestrictionError: If the platform refuses a read.
            StageError: If the platform has not quoted it after the wait, a read
                fails, or it is not a quote once it leaves the created state. The
                message says what the run has committed, which an earlier round
                of the call may have paid for.
        """
        logger.warning(
            "dock: %s exists but the platform has not quoted it yet; waiting for its quote",
            shard.label,
        )
        try:
            self._poll(
                lambda seconds: self._leave_created(shard, seconds),
                _QUOTE_WAIT_SECONDS,
            )
        except TimeoutError:
            raise StageError(
                f"{shard.label} has not been quoted after {_QUOTE_WAIT_SECONDS:g} "
                "seconds: the platform is still checking it."
                f"{self._spent_so_far()}",
                stage=_DOCK_STAGE,
                fix=(
                    "Call again with the same run id once it is quoted: the "
                    "execution is adopted. If the platform never quotes it, "
                    "cancel it with client.executions.cancel and the id above, "
                    "then call again with the same run id: a new execution is "
                    "made for the shard. A new run id pays for every shard again."
                ),
            ) from None
        except (PlatformRestrictionError, WorkflowError):
            raise
        except (DeepOriginException, httpx.TransportError) as error:
            raise StageError(
                f"The wait for {shard.label} to be quoted was cut short: {error}."
                f"{self._spent_so_far()}",
                stage=_DOCK_STAGE,
                fix="Call again with the same run id.",
            ) from error
        self._read_created(shard, rows)

    def _leave_created(self, shard: _Shard, seconds: float) -> None:
        """Return once an execution is no longer ``Created``.

        Args:
            shard: The shard, with its execution id set.
            seconds: The most seconds to wait.

        Raises:
            TimeoutError: If the execution is still ``Created`` after ``seconds``.
            _Stopped: If the stop flag is set.
        """
        deadline = time.monotonic() + seconds
        while True:
            if self._stop.is_set():
                raise _Stopped
            if _status_of(self._client.executions.get(shard.execution_id)) != _CREATED:
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError
            time.sleep(min(self._ctx.poll_interval, remaining))

    def _has_parts(self, shard: _Shard, rows: pd.DataFrame) -> bool:
        """Return whether an earlier call already split this shard into parts.

        A shard is split in two halves at fixed positions, so the executions of
        its parts, or of their parts, are found by name. A shard that is too small
        to split has none.

        Args:
            shard: The shard, with its name and hash set.
            rows: The run's executions.

        Returns:
            ``True`` if an execution of a part exists that the shard may adopt.

        Raises:
            RunMismatchError: If a part exists in the run under other inputs.
        """
        if rows.empty or len(shard.ligand_ids) < 2 * MIN_SHARD_SIZE:
            return False
        if not _docking_rows(rows)[_INDEX].map(shard.could_be_a_part).any():
            return False
        for part in self._parts(shard):
            self._identify(part)
            if self._find_here(part, rows) is not None or self._has_parts(part, rows):
                return True
        return False

    def _adopt_parts(
        self, shard: _Shard, parent: pd.Series | None, rows: pd.DataFrame
    ) -> None:
        """Use the parts an earlier call made of a shard, and drop a late parent.

        An execution of the whole shard that is still only a quote, or that the
        platform has not quoted yet, can exist next to its parts when its create
        landed after the split. It is never confirmed, and it is cancelled unless
        quotes are to be kept. One that has not been quoted is not waited for.

        Args:
            shard: The shard.
            parent: The row of the whole shard's execution that does not stand,
                or ``None``.
            rows: The run's executions.
        """
        logger.info(
            "dock: %s was split by an earlier call; adopting its parts", shard.name
        )
        if parent is not None:
            logger.warning(
                "dock: %s also exists as an execution of the whole shard that "
                "nothing confirmed; it is not used",
                shard.label,
            )
            if self._ctx.cancel_quoted_on_stop:
                self._cancel_id(parent[_EXECUTION_ID])
        self._split(shard, rows)

    def _make_docking(self, shard: _Shard) -> Any:
        """Build the docking object for a shard.

        Args:
            shard: The shard.

        Returns:
            The object made by the docking factory, with the settings that were
            given (a setting left unset keeps the tool class's default).
        """
        ligands = []
        for ligand_id in shard.ligand_ids:
            ligand = Ligand.from_smiles(self._ctx.structures[ligand_id])
            ligand.id = ligand_id
            ligands.append(ligand)
        settings = self._ctx.settings
        chosen = {
            name: getattr(settings, name)
            for name in _PASSED_SETTINGS
            if getattr(settings, name) is not None
        }
        return self._ctx.docking_factory(
            protein=self._ctx.protein,
            pocket=self._ctx.pocket,
            reference_ligand=self._ctx.reference_ligand,
            reference_pose=self._ctx.reference_pose,
            ligands=LigandSet(ligands=ligands),
            client=self._client,
            name=shard.name,
            **chosen,
        )

    def _create(self, shard: _Shard, rows: pd.DataFrame) -> None:
        """Create the execution of a shard as a quote and read its quote.

        Runs in a worker thread. Whatever the shard's size, the execution is
        created with the quote flag, so nothing can start running by itself.

        Args:
            shard: The shard.
            rows: The run's executions as listed at the start of the round.

        Raises:
            PlatformRestrictionError: If the platform refuses the request.
            StageError: If the execution cannot be created or quoted.
        """
        docking = self._make_docking(shard)
        self._token()
        try:
            docking.start(quote=True)
        except PlatformRestrictionError:
            raise
        except (DeepOriginException, httpx.TransportError) as error:
            self._recover_create(shard, error)
            return
        shard.execution_id = docking.id
        self._own_ids.add(shard.execution_id)
        self._read_created(shard, rows)

    def _recover_create(self, shard: _Shard, error: Exception) -> None:
        """Deal with a create that raised: adopt it if it landed, split it, or stop.

        The client already finds an execution whose answer was lost by the
        request's correlation id; listing again by name is the second net. One
        that landed and is not quoted yet is waited for before it is adopted.

        Args:
            shard: The shard.
            error: What the create raised.

        Raises:
            StageError: If the execution did not land and the shard is not too
                large, or cannot be made smaller.
        """
        rows = self._list()
        row = self._find(shard, rows)
        rejection = _stored_rejection(shard, rows) if row is None else None
        if row is not None:
            logger.warning(
                "creating %s raised an error, but the execution exists: adopting it",
                shard.label,
            )
            self._take(shard, row, rows)
        elif rejection is not None:
            logger.warning(
                "creating %s raised an error, but the tool's input checks rejected it",
                shard.label,
            )
            self._isolate(shard, rejection, rows)
        elif _too_large(error, len(shard.ligand_ids)):
            logger.warning(
                "dock: %s with %d ligands is too large; splitting it in two",
                shard.name,
                len(shard.ligand_ids),
            )
            self._split(shard, rows)
        else:
            raise StageError(
                f"Creating {shard.name} failed: {error}", stage=_DOCK_STAGE
            ) from error

    def _split(self, shard: _Shard, rows: pd.DataFrame) -> None:
        """Replace a shard that is too large by two of half the size.

        Args:
            shard: The shard.
            rows: The run's executions, for adopting parts that already exist.

        Raises:
            StageError: If the shard is already too small to split.
        """
        count = len(shard.ligand_ids)
        if count < 2 * MIN_SHARD_SIZE:
            raise StageError(
                f"{shard.name} with {count} ligands is still too large for the "
                "platform and is too small to split further.",
                stage=_DOCK_STAGE,
            )
        with self._lock:
            self.n_splits += 1
        self._divide(shard, rows)

    def _divide(self, shard: _Shard, rows: pd.DataFrame) -> None:
        """Replace a shard by its two halves and prepare each, depth first.

        Args:
            shard: The shard, of at least two ligands.
            rows: The run's executions, for adopting parts that already exist.
        """
        shard.children.extend(self._parts(shard))
        for child in shard.children:
            self._prepare(child, rows)

    @staticmethod
    def _parts(shard: _Shard) -> list[_Shard]:
        """Make the two halves a shard is split into.

        The first half gets the extra ligand of an odd count. The halves are
        always the same for the same ligands, so an execution that an earlier
        call made for one is found by its name.

        Args:
            shard: The shard to split.

        Returns:
            The two parts, at the positions ``<path>0`` and ``<path>1``, not yet
            named.
        """
        half = (len(shard.ligand_ids) + 1) // 2
        return [
            _Shard(
                round=shard.round,
                base=shard.base,
                ligand_ids=part,
                path=shard.path + suffix,
            )
            for suffix, part in (
                ("0", shard.ligand_ids[:half]),
                ("1", shard.ligand_ids[half:]),
            )
        ]

    def _read_created(self, shard: _Shard, rows: pd.DataFrame) -> None:
        """Read the execution that was just created and check that it is a quote.

        An execution that the tool's input checks rejected is not an error when
        the rejection can be caused by single ligands: the shard is split to
        find them (see :meth:`_isolate`).

        Args:
            shard: The shard, with its execution id set.
            rows: The run's executions as listed at the start of the round.

        Raises:
            PlatformRestrictionError: If the answer carries a platform restriction.
            StageError: If the execution is not a quote: the tool's checks rejected
                it for a reason that is not about single ligands, it could not be
                quoted, or it is in a state that was never asked for; or the read
                fails.
        """
        try:
            dto = self._client.executions.get(shard.execution_id)
        except (PlatformRestrictionError, WorkflowError):
            raise
        except (DeepOriginException, httpx.TransportError) as error:
            raise self._read_failed(f"The read of {shard.label}", error) from error
        shard.status = _status_of(dto)
        shard.status_reason = dto.get(_DTO_STATUS_REASON)
        if shard.status == _QUOTED:
            shard.quote = _quote_of_dto(dto)
            return
        raise_for_platform_restriction(dto)
        if shard.status == _FAILED and is_create_rejection(shard.status_reason):
            self._isolate(shard, shard.status_reason, rows)
            return
        raise StageError(
            f"{shard.label} was created as a quote but the platform reports it as "
            f"{shard.status}: {_reason_text(shard.status_reason)}."
            f"{self._spent_so_far()}",
            stage=_DOCK_STAGE,
            fix="Call again with the same run id once the cause is cleared.",
        )

    # shards the tool's input checks rejected

    def _isolate(self, shard: _Shard, status_reason: Any, rows: pd.DataFrame) -> None:
        """Deal with a shard that the tool's input checks rejected at create time.

        The tool rejects a whole request when any one ligand fails a check, and
        the platform stores the execution as failed before it is quoted, so
        nothing was spent. If the rejection is not about ligands, splitting would
        not help and the call stops. Otherwise a lone ligand is quarantined, and a
        shard of several is split in two halves that are created (or, when an
        earlier call made them, adopted) in turn, so the ligands at fault are found
        by bisection with creates that cost nothing. Not every message names the
        ligand, which is why the shard is split instead of read.

        Args:
            shard: The rejected shard.
            status_reason: The ``statusReason`` of its rejected execution.
            rows: The run's executions as listed at the start of the round.

        Raises:
            StageError: If the rejection is not specific to ligands, or finding
                the ligands takes more creates than the settings allow.
        """
        checks = _ligand_checks(status_reason)
        if checks is None:
            raise _rejection_error(shard, status_reason)
        if len(shard.ligand_ids) == 1:
            self._quarantine(shard, checks)
            return
        self._count_isolation(shard, checks)
        logger.debug(
            "dock: %s with %d ligands was rejected by the tool's input checks (%s); "
            "splitting it to find the ligands at fault",
            shard.name,
            len(shard.ligand_ids),
            ", ".join(checks),
        )
        self._divide(shard, rows)

    def _quarantine(self, shard: _Shard, checks: tuple[str, ...]) -> None:
        """Set a ligand aside because the tool's input checks reject it.

        Args:
            shard: The shard of that one ligand.
            checks: The names of the checks it failed.
        """
        shard.rejected = checks
        ligand = shard.ligand_ids[0]
        with self._lock:
            self.quarantined[ligand] = checks
        logger.warning(
            "dock: the tool's input checks reject ligand %s (%s); it is not docked",
            ligand,
            ", ".join(checks),
        )
        self._check_rejected_fraction()

    def _count_isolation(self, shard: _Shard, checks: tuple[str, ...]) -> None:
        """Count the two creates that splitting a rejected shard takes, against the round's limit.

        The halves are counted when they are planned, so a call that finds the
        splits of an earlier call counts them again: the limit bounds the work of
        a round whichever call does it.

        Args:
            shard: The shard about to be split.
            checks: The checks its rejection named.

        Raises:
            StageError: If the round has used more creates than
                ``max_isolation_creates`` allows.
        """
        with self._lock:
            self.n_isolation += 2
            used = self.n_isolation - self._round_mark
            found = dict(self.quarantined)
        per_shard = self._ctx.settings.max_isolation_creates
        limit = per_shard * self._round_shards
        if used <= limit:
            return
        raise StageError(
            f"Finding which ligands the docking tool rejects needs more than the "
            f"{limit} creates that max_isolation_creates allows in this round "
            f"({per_shard} for each of its {self._round_shards} shard(s); stopped "
            f"at {shard.label}); {len(found)} ligand(s) are found so far"
            f"{_checks_summary(found)}.{self._spent_so_far()}",
            stage=_DOCK_STAGE,
            fix=(
                "Raise max_isolation_creates and call again with the same run "
                "id: the limit counts the splits found from earlier calls too, "
                "and shards that were rejected are not created again. If many "
                "ligands fail the same check, leaving them out of the candidates "
                "needs fewer creates, and the same run id takes the shorter list "
                "as long as no round of this run has been paid for; after that a "
                "new run id pays for every ligand again, this run's scored ones "
                "included." + _shared_input_advice([*found.values(), checks])
            ),
        )

    def _spent_so_far(self) -> str:
        """Say what the run has committed, to end a stop message with.

        A stop that no request of the round was confirmed for spends nothing of
        its own, but a round this call ran before it, or an earlier call under
        the same run id, may have been paid for.

        Returns:
            The sentence to append to the message.
        """
        committed = self._ledger.committed
        if committed <= DOCKING_COST_TOLERANCE:
            return " Nothing was confirmed and nothing has been spent."
        return (
            f" Nothing was confirmed in this round; the run has committed "
            f"{committed:.2f} so far, which stands."
        )

    def _check_rejected_fraction(self) -> None:
        """Stop the round if the tool's input checks rejected more of it than allowed.

        Made as soon as a ligand is set aside, and again once every shard of the
        round is created, so that a fault which hits the whole round stops it
        after a few splits rather than after every shard has been bisected to
        its single ligands. Nothing of the round is confirmed before this, so a
        stop here spends nothing of its own. That many rejections point at a
        fault, not at a few molecules.

        Raises:
            StageError: If the rejected ligands are more than
                ``max_rejected_fraction`` of the round's ligands.
        """
        in_round = self._round_ligands
        if not in_round:
            return
        with self._lock:
            found = {
                ligand: checks
                for ligand, checks in self.quarantined.items()
                if ligand in in_round
            }
        if not found:
            return
        allowed = self._ctx.settings.max_rejected_fraction
        logger.info(
            "dock: the tool's input checks reject %d of %d ligands of the round "
            "(%d creates to find them)",
            len(found),
            len(in_round),
            self.n_isolation - self._round_mark,
        )
        tolerated = DOCKING_REJECTED_TOLERATED if allowed > 0 else 0
        if len(found) <= max(allowed * len(in_round) + _COUNT_EPSILON, tolerated):
            return
        always = (
            f" and than the {tolerated} that are always allowed" if tolerated else ""
        )
        raise StageError(
            f"The docking tool's input checks reject {len(found)} of the "
            f"{len(in_round)} ligands of this round ({len(found) / len(in_round):.1%}),"
            f" more than the {allowed:.1%} that max_rejected_fraction allows"
            f"{always}{_checks_summary(found)}.{self._spent_so_far()}",
            stage=_DOCK_STAGE,
            fix=(
                "That many rejections point at a fault. If they are only a few "
                "molecules, raise max_rejected_fraction and call again with the "
                "same run id: rejected shards are found by name and are not "
                "created again. Leaving the named ligands out of the candidates "
                "needs fewer creates still, and the same run id takes the shorter "
                "list as long as no round of this run has been paid for; after "
                "that a new run id pays for every ligand again, this run's scored "
                "ones included." + _shared_input_advice(found.values())
            ),
        )

    # duplicates and the gate

    def _settle(self, shards: list[_Shard], rows: pd.DataFrame) -> None:
        """Let only one execution of each name proceed, and refresh the shards.

        The one that proceeds is the oldest whose quote was confirmed, or the
        oldest quote when none was, and an execution not quoted yet only when
        there is nothing else. This driver's other quotes of a name that has one
        are cancelled now, before any confirm. Every twin that was
        seen is kept in the count, which a later round cannot lower: one that
        this driver cancelled is dead by the next listing, and a round that
        meets none does not undo a round that met one. Each shard is then
        pointed at the execution that proceeds and takes its status from the
        listing, so a quote that another driver confirmed in the meantime is no
        longer taken for one that is still parked. A shard that follows an
        execution of its ligands made at another position follows it, not the
        quote that may be parked under the shard's own name.

        Args:
            shards: The shards to refresh.
            rows: A fresh listing of the run's executions.
        """
        keep, cancel = _settle_duplicates(rows, self._own_ids)
        for execution_id in cancel:
            self._cancel_id(execution_id)
        self._duplicate_ids |= _set_aside_ids(rows)
        self.n_duplicates = len(self._duplicate_ids)
        by_id = rows.set_index(_EXECUTION_ID, drop=False)
        for shard in shards:
            held = shard.execution_id in by_id.index
            name = by_id.loc[shard.execution_id, _NAME] if held else shard.name
            chosen = keep.get(name, shard.execution_id)
            if chosen in by_id.index:
                _adopt(shard, by_id.loc[chosen])

    def _gate(self, leaves: list[_Shard]) -> None:
        """Check the quotes of the round against the cap; confirm nothing here.

        A round that has nothing parked (every shard already runs or has run,
        for instance on a resume) has nothing to confirm, so it cannot spend and
        is not stopped, even when the run's committed cost is above a lower cap
        than the one it was started with.

        Args:
            leaves: The shards of the round.

        Raises:
            ApprovalError: If the committed cost plus the quotes still parked is
                above the cap.
            StageError: If a parked shard has no readable quote.
        """
        parked = [shard for shard in leaves if shard.status == _QUOTED]
        unquoted = [shard.label for shard in parked if shard.quote is None]
        if unquoted:
            raise StageError(
                "No readable quote for " + ", ".join(unquoted) + ": a shard "
                "without a quote cannot be checked against the cap. Nothing was "
                "confirmed in this round.",
                stage=_DOCK_STAGE,
            )
        total = sum(shard.quote for shard in parked if shard.quote is not None)
        committed = self._ledger.committed
        cap = self._ctx.max_cost
        logger.info(
            "dock: %d shard(s), %d parked as quotes totalling %.2f; committed %.2f, cap %.2f",
            len(leaves),
            len(parked),
            total,
            committed,
            cap,
        )
        if parked and committed + total > cap + DOCKING_COST_TOLERANCE:
            paid = [shard for shard in leaves if _is_paid(shard)]
            self.refused = {
                ligand
                for shard in leaves
                if shard not in paid
                for ligand in shard.ligand_ids
            }
            self._read_paid(paid)
            stands = (
                ", and what the run has already committed stands"
                if committed > DOCKING_COST_TOLERANCE
                else ""
            )
            raise ApprovalError(
                f"The quotes for docking come to {total:.2f}, the run has already "
                f"committed {committed:.2f} and the cap is {cap:.2f}. Nothing was "
                f"confirmed in this round{stands}.",
                quoted=total,
                committed=committed,
                cap=cap,
                stage=_DOCK_STAGE,
                fix=(
                    "Raise max_cost and call again with the same run id: the quotes "
                    "are made again at no cost. Docking other candidates changes the "
                    "shards that this run id already names, so it needs a new run id."
                ),
            )

    def _read_paid(self, paid: list[_Shard]) -> None:
        """Read the scores of the shards of a refused round that are already paid for.

        A round that the cap refuses can hold shards that an earlier call
        confirmed and this call adopted. Their ligands have scores on the
        platform, so a shard that is still running is waited for, as it would be
        under a higher cap, and all of them are read here; they are not reported
        as left undocked. Nothing is created or confirmed. A shard that does not
        finish in time, or whose results cannot be read, does not hide the
        refusal: its ligands without a score are pending. A ligand of a shard
        that was read and that has no pose is one the cap kept a further round
        from docking again, not one that every round left without a pose.

        Args:
            paid: The shards of the round whose execution was confirmed.
        """
        if not paid:
            return
        self._collect([self._pool.submit(self._await_paid, shard) for shard in paid])
        readable = [shard for shard in paid if shard.status in _FINISHED_STATUSES]
        ligand_ids = [ligand for shard in readable for ligand in shard.ligand_ids]
        for shard in paid:
            if shard not in readable:
                self.unread.update(shard.ligand_ids)
        if not readable:
            return
        try:
            frame = read_scores(
                self._client,
                ligand_ids=ligand_ids,
                execution_ids=[shard.execution_id for shard in readable],
                protein_id=self._ctx.protein_id,
            )
        except Exception as error:
            logger.warning(
                "dock: could not read the results of %d shard(s) that are already "
                "paid for; their ligands stay pending: %s",
                len(readable),
                error,
            )
            self.unread.update(ligand_ids)
            return
        for record in frame.to_dict("records"):
            self.scores[record[_LIGAND_ID]] = record
        for shard in readable:
            missing = [x for x in shard.ligand_ids if x not in self.scores]
            if shard.unread:
                self.unread.update(missing)
            else:
                self.unretried.update(missing)

    def _await_paid(self, shard: _Shard) -> None:
        """Wait for a paid shard of a refused round, and leave a late one unread.

        Runs in a worker thread.

        Args:
            shard: A shard whose execution was confirmed.
        """
        try:
            self._await(shard)
        except StageError as error:
            logger.warning("dock: %s", error.user_message)
            shard.unread = True

    # cancelling

    def _cancel_id(self, execution_id: str) -> bool:
        """Cancel a quote, without letting a failure hide the error being handled.

        Args:
            execution_id: The execution to cancel.

        Returns:
            Whether the platform accepted the cancel.
        """
        try:
            self._client.executions.cancel(execution_id)
        except Exception as error:
            logger.warning("could not cancel %s: %s", execution_id, error)
            return False
        logger.debug("dock: cancelled quote %s", execution_id)
        return True

    def _cancel_parked(self, shards: list[_Shard]) -> list[str]:
        """Cancel the quotes of the shards that were never confirmed.

        Does nothing when the caller asked for the quotes to be kept. A shard
        whose confirm was sent, and not seen to be refused, is left as it is:
        the platform may be running it.

        Args:
            shards: The shards of the round.

        Returns:
            The ids of the quotes that the platform did not let go, so that the
            error of the stop can name them.
        """
        if not self._ctx.cancel_quoted_on_stop:
            return []
        left: list[str] = []
        for shard in shards:
            if shard.status == _QUOTED and shard.execution_id and not shard.hold:
                if self._cancel_id(shard.execution_id):
                    shard.status = _CANCELLED
                else:
                    left.append(shard.execution_id)
        return left

    # confirming in waves

    def _confirm_and_wait(self, round_no: int, leaves: list[_Shard]) -> None:
        """Confirm the shards in waves, waiting for each wave before the next.

        Before every wave the run's executions are listed again, duplicates are
        settled and the ledger is derived again; after every wave the ledger is
        derived again, which clears what was set aside for the wave.

        Args:
            round_no: The round.
            leaves: The shards of the round.
        """
        size = self._ctx.settings.max_parallel_shards
        total = -(-len(leaves) // size)
        for number, start in enumerate(range(0, len(leaves), size), start=1):
            wave = leaves[start : start + size]
            self._token()
            rows = self._list()
            self._settle(wave, rows)
            self._ledger.rederive(rows)
            runnable = self._confirm_wave(wave)
            self._collect([self._pool.submit(self._await, shard) for shard in runnable])
            self._ledger.rederive(self._list())
            logger.info(
                "dock: round %d wave %d of %d: %d running or finished, %d skipped for "
                "the cap; committed %.2f, remaining %.2f",
                round_no,
                number,
                total,
                len(runnable),
                sum(1 for shard in wave if shard.capped),
                self._ledger.committed,
                self._ctx.max_cost - self._ledger.committed,
            )

    def _confirm_wave(self, wave: list[_Shard]) -> list[_Shard]:
        """Confirm the parked shards of a wave that fit under the cap.

        A shard that no longer fits, and every shard after it, is skipped and its
        quote cancelled.

        Args:
            wave: The shards of the wave.

        Returns:
            The shards to wait for: the ones confirmed now and the ones that
            already exist as running or finished executions.
        """
        runnable: list[_Shard] = []
        for shard in wave:
            if shard.status != _QUOTED:
                runnable.append(shard)
            elif self._cap_reached or not self._reserve(shard):
                self._cap_reached = True
                self._skip_for_cap(shard)
            else:
                self._confirm_shard(shard)
                runnable.append(shard)
        return runnable

    def _reserve(self, shard: _Shard) -> bool:
        """Set a shard's quote aside in the ledger.

        The gate has already refused a round that has a parked shard without a
        readable quote, so none gets here. Were one to, the ledger would refuse
        the missing amount before anything is confirmed.

        The room is set aside under the shard's execution id, so that it can be
        given back or confirmed only under that id.

        Args:
            shard: A parked shard.

        Returns:
            Whether the quote fits under the cap together with what is committed
            and already set aside.

        Raises:
            ValueError: If the shard has no quote, which the ledger does not take
                as an amount.
        """
        return self._ledger.reserve(shard.quote, key=shard.execution_id)

    def _skip_for_cap(self, shard: _Shard) -> None:
        """Leave a shard undocked because the cap is reached.

        Args:
            shard: A parked shard that does not fit.
        """
        shard.capped = True
        logger.warning(
            "dock: the cap of %.2f is reached; %s is not confirmed",
            self._ctx.max_cost,
            shard.label,
        )
        if self._ctx.cancel_quoted_on_stop and self._cancel_id(shard.execution_id):
            shard.status = _CANCELLED

    def _send_confirm(self, shard: _Shard) -> tuple[str | None, bool]:
        """Send one confirm, once, without the client's retries.

        From the moment the confirm is sent the shard is held: the platform may
        act on it whatever comes back, so a stop must not cancel it unless the
        platform is seen to have refused it.

        Args:
            shard: A parked shard.

        Returns:
            The status the answer shows (``None`` when it shows none or the call
            raised) and whether the call raised.

        Raises:
            PlatformRestrictionError: If the platform refuses the confirm.
        """
        self._token()
        shard.hold = True
        try:
            answer = self._client.executions.confirm(
                shard.execution_id, retry=False, timeout=_CONFIRM_TIMEOUT_SECONDS
            )
        except PlatformRestrictionError:
            shard.hold = False
            raise
        except (DeepOriginException, httpx.TransportError) as error:
            logger.warning("confirming %s raised an error: %s", shard.label, error)
            return None, True
        return _status_of(answer), False

    def _read_status(self, shard: _Shard) -> str | None:
        """Read an execution's status from the platform.

        Args:
            shard: The shard, whose confirm was sent.

        Returns:
            The status, or ``None`` when the answer shows none.

        Raises:
            PlatformRestrictionError: If the platform refuses the read.
            StageError: If the status cannot be read: the confirm may have taken
                effect, so the execution is to be checked before anything is
                done with it.
        """
        try:
            dto = self._client.executions.get(shard.execution_id)
        except PlatformRestrictionError:
            raise
        except (DeepOriginException, httpx.TransportError) as error:
            raise StageError(
                f"The confirm of {shard.label} was sent, but its outcome could not "
                f"be read back ({error}). It may be running and billed.",
                stage=_DOCK_STAGE,
                fix=(
                    f"Check the status of execution {shard.execution_id} on the "
                    "platform before doing anything else with it, then call again "
                    "with the same run id: it is adopted whatever its state."
                ),
            ) from error
        shard.status_reason = dto.get(_DTO_STATUS_REASON)
        return _status_of(dto)

    def _confirmed_status(self, shard: _Shard) -> tuple[str, bool]:
        """Confirm a shard and make sure that the confirm took effect.

        The answer must show a status other than ``Quoted``. An answer that does
        not is read again once from the platform. If the call raised and the
        execution is still only a quote, the confirm is sent once more. The
        resend reads the execution first, so it is sent only while nothing has
        started; that a platform would in any case refuse a confirm of an
        execution past ``Quoted`` is what the mock does, and is assumed here
        rather than checked against a running platform.

        Args:
            shard: A parked shard.

        Returns:
            The status past ``Quoted`` and whether the confirm's own answer
            showed it (``False`` when it was found by reading the execution: the
            confirm landed with a lost answer, or another driver's did).

        Raises:
            StageError: If the execution is still only a quote, in which case the
                shard stays held, or if its status cannot be read after the
                confirm was sent.
        """
        for _ in range(_CONFIRM_ATTEMPTS):
            status, raised = self._send_confirm(shard)
            if not _is_open(status):
                return str(status), True
            status = self._read_status(shard)
            if not _is_open(status):
                return str(status), False
            if not raised:
                break
        raise StageError(
            f"The confirm of {shard.label} did not take effect: the platform still "
            "reports it as quoted, so it was not treated as running. It stays "
            "quoted.",
            stage=_DOCK_STAGE,
            fix=(
                "Call again with the same run id: the quote is adopted and confirmed."
            ),
        )

    def _confirm_shard(self, shard: _Shard) -> None:
        """Confirm one parked shard whose quote is already set aside in the ledger.

        The set-aside is given back if the confirm does not go through. If the
        confirm was found to have landed by reading the execution, it is given
        back too and the ledger is derived again from the platform, which counts
        the quote once whoever confirmed it. The ledger is told the shard's
        execution id, the name the room was set aside under, when the room is
        given back and when it is confirmed.

        Args:
            shard: A parked shard.

        Raises:
            PlatformRestrictionError: If the platform refuses the confirm.
            StageError: If the confirm did not take effect, or the platform
                reports the shard as refused.
        """
        try:
            status, direct = self._confirmed_status(shard)
            if status in _REFUSED_STATUSES:
                raise StageError(
                    f"The platform reports {status} for {shard.label}, so it will "
                    "not run.",
                    stage=_DOCK_STAGE,
                    fix="Call again with the same run id once the cause is cleared.",
                )
        except BaseException:
            self._ledger.release(shard.quote or 0.0, key=shard.execution_id)
            raise
        shard.status = status
        self._ledger.confirm(shard.quote or 0.0, key=shard.execution_id)
        if not direct:
            self._ledger.rederive(self._list())

    # waiting and ingestion

    def _await(self, shard: _Shard) -> None:
        """Wait for a shard to finish and for its results to be ingested.

        Runs in a worker thread. A worker that sees the stop flag leaves.

        Args:
            shard: A confirmed or adopted shard.
        """
        try:
            self._wait_finished(shard)
            self._ingest(shard)
        except _Stopped:
            return

    def _wait_finished(self, shard: _Shard) -> None:
        """Wait until the execution is in a final state, and remember which.

        A failed or cancelled state is remembered and never an early return:
        poses may exist for a shard that failed.

        Args:
            shard: The shard.

        Raises:
            PlatformRestrictionError: If the platform refuses the read.
            StageError: If the shard does not finish within the settings' time, or
                is back to being only a quote, or the wait is cut short by an
                error of the platform or the network. The shard was confirmed, so
                it keeps running and is billed in every case.
        """
        if shard.status in _FINISHED_STATUSES:
            return
        limit = self._ctx.settings.shard_timeout_seconds
        try:
            dto = self._poll(
                lambda seconds: self._client.executions.wait(
                    [shard.execution_id],
                    poll_interval=self._ctx.poll_interval,
                    timeout=seconds,
                )[0],
                limit,
            )
        except TimeoutError:
            raise StageError(
                f"{shard.label} did not finish within {limit:g} seconds. It keeps "
                "running on the platform.",
                stage=_DOCK_STAGE,
                fix="Call again with the same run id: the execution is adopted.",
            ) from None
        except (PlatformRestrictionError, WorkflowError):
            raise
        except (DeepOriginException, httpx.TransportError) as error:
            raise self._wait_failed(
                f"The wait for {shard.label} to finish", shard, error
            ) from error
        shard.status = _status_of(dto)
        shard.status_reason = dto.get(_DTO_STATUS_REASON)
        shard.started = bool(dto.get("startedAt"))
        logger.debug("dock: %s finished as %s", shard.label, shard.status)
        if shard.status == _QUOTED:
            raise StageError(
                f"{shard.label} reads as quoted after it was confirmed.",
                stage=_DOCK_STAGE,
                fix="Call again with the same run id.",
            )

    def _ingest(self, shard: _Shard) -> None:
        """Wait until the platform has ingested the results of a finished shard.

        Args:
            shard: A finished shard.

        Raises:
            PlatformRestrictionError: If the platform refuses the read.
            StageError: If ingestion does not finish and the call was asked to
                stop in that case, or the wait is cut short by an error of the
                platform or the network. The shard was confirmed, so it is billed
                in every case.
        """
        try:
            self._poll(
                lambda seconds: self._client.executions.wait_for_ingestion(
                    shard.execution_id,
                    project_id=self._ctx.project_id,
                    timeout=seconds,
                ),
                self._ctx.ingestion_timeout,
            )
        except TimeoutError:
            if self._ctx.on_ingestion_timeout == "stop":
                raise StageError(
                    f"ingestion not finished for {shard.label} after "
                    f"{self._ctx.ingestion_timeout:g} seconds, so its results cannot "
                    "be read yet. Nothing was inferred from their absence.",
                    stage=_DOCK_STAGE,
                    fix="Call again with the same run id: the results are waited for and read.",
                ) from None
            shard.unread = True
            logger.warning(
                "dock: ingestion of %s has not finished; reading what is visible. "
                "Ligands without a result stay pending and are not docked again.",
                shard.label,
            )
        except (PlatformRestrictionError, WorkflowError):
            raise
        except (DeepOriginException, httpx.TransportError) as error:
            raise self._wait_failed(
                f"The wait for the results of {shard.label} to be ingested",
                shard,
                error,
            ) from error

    def _wait_failed(self, what: str, shard: _Shard, error: Exception) -> StageError:
        """Build the error for a wait that an error of the platform or the network cut short.

        A shard is confirmed before anyone waits for it, so it keeps running and is
        billed whatever happened to the wait, and the next call adopts it.

        Args:
            what: What was being waited for, as the subject of a sentence.
            shard: The confirmed shard.
            error: What the wait raised.

        Returns:
            The error to raise. It says that the execution is billed and how to
            resume.
        """
        run_id = self._ctx.run_id
        return StageError(
            f"{what} failed ({error}). The execution was confirmed, so it keeps "
            f"running on the platform and is billed. Run id: {run_id}.",
            stage=_DOCK_STAGE,
            fix=(
                f"Call again with the same run id ({run_id}): execution "
                f"{shard.execution_id} is adopted and waited for, and nothing is "
                "paid for twice."
            ),
        )

    def _read_failed(self, what: str, error: Exception) -> StageError:
        """Build the error for a read that an error of the platform or the network cut short.

        The reads of a run come after executions that this call or an earlier
        one confirmed, and such an execution keeps running and is billed
        whatever happens to a read, so the error says that and how to go on.

        Args:
            what: What was being read, as the subject of a sentence.
            error: What the read raised.

        Returns:
            The error to raise. It names the run and says how to resume.
        """
        run_id = self._ctx.run_id
        return StageError(
            f"{what} failed ({error}). An execution of run {run_id} that was "
            "confirmed keeps running on the platform and is billed, and nothing "
            "more is confirmed.",
            stage=_DOCK_STAGE,
            fix=(
                f"Call again with the same run id, {run_id}: what exists is "
                "adopted and read, and nothing is paid for twice."
            ),
        )

    # reading the round

    def _read_round(
        self, round_no: int, ligand_ids: list[str], leaves: list[_Shard]
    ) -> None:
        """Read the scores of the round's ligands and note how each shard ended.

        Args:
            round_no: The round.
            ligand_ids: The ligands of the round.
            leaves: The shards of the round.

        Raises:
            StageError: If a shard failed with no result for any of its ligands
                after those ligands had already failed that way once.
        """
        try:
            frame = read_scores(
                self._client,
                ligand_ids=ligand_ids,
                execution_ids=_execution_ids_upto(self._list(), round_no),
                protein_id=self._ctx.protein_id,
            )
        except (PlatformRestrictionError, WorkflowError):
            raise
        except (DeepOriginException, httpx.TransportError) as error:
            raise self._read_failed(
                f"The read of the scores of round {round_no}", error
            ) from error
        for record in frame.to_dict("records"):
            self.scores[record[_LIGAND_ID]] = record
        for shard in leaves:
            self._note_shard(shard)
        # A shard that was not read or was held back by the cap has ended the rounds
        # before this is looked at (see ``_stop_after``); only the status is checked.
        self._round_read_nothing = not self.scores and all(
            shard.status == _COMPLETED for shard in leaves
        )

    def _note_shard(self, shard: _Shard) -> None:
        """Note what a shard's ligands came to after the read.

        Args:
            shard: A shard of the round just read.

        Raises:
            StageError: If it is the second time its ligands failed with no result.
        """
        unscored = [ligand for ligand in shard.ligand_ids if ligand not in self.scores]
        if shard.capped:
            self.capped.update(shard.ligand_ids)
        if shard.unread:
            self.unread.update(unscored)
        if len(unscored) != len(shard.ligand_ids):
            return
        if shard.status == _INSUFFICIENT_FUNDS:
            raise StageError(
                f"The platform reports {shard.label} as {_INSUFFICIENT_FUNDS} and no "
                "ligand of it has a result: the shard could not be paid for.",
                stage=_DOCK_STAGE,
                fix="Check the account's balance, then call again with the same run id.",
            )
        if shard.status == _FAILED or (shard.status == _CANCELLED and shard.started):
            self._note_zero_result(shard)

    def _note_zero_result(self, shard: _Shard) -> None:
        """Record a shard that failed with no result for any ligand.

        This is a failure of the run as a whole, not of a few molecules, so the
        ligands are docked again once, in shards of half the size of the one
        that failed them (a shard that was at the smallest size is docked again
        at that size), and not a second time.

        Args:
            shard: The failed shard.

        Raises:
            StageError: If its ligands had already failed this way once.
        """
        reason = _reason_text(shard.status_reason)
        failed_size = len(shard.ligand_ids)
        for ligand in shard.ligand_ids:
            self._zero_fail.setdefault(ligand, []).append((shard.execution_id, reason))
            # A retry is planned at half the smallest size that failed, so a later
            # failure is never larger; the smallest is kept so that this stays true
            # if the planning of a retry changes.
            self._zero_fail_size[ligand] = min(
                self._zero_fail_size.get(ligand, failed_size), failed_size
            )
        again = [x for x in shard.ligand_ids if len(self._zero_fail[x]) >= 2]
        if again:
            history = sorted({str(i) for i, _ in self._zero_fail[again[0]]})
            raise StageError(
                f"Docking failed with no result for any ligand of {shard.label}, "
                "after the same ligands had already failed this way in an earlier "
                f"shard. Executions: {', '.join(history)}. The platform says: {reason}",
                stage=_DOCK_STAGE,
                fix="Look at the executions' status reason before docking again.",
            )


def _is_paid(shard: _Shard) -> bool:
    """Tell whether a shard's execution was confirmed, so that it has been paid for.

    Args:
        shard: A shard.

    Returns:
        ``True`` for an execution that is running or has ended after it started;
        a quote that was never confirmed, a refused one and a cancelled one that
        never started are not.
    """
    if shard.execution_id is None or shard.status is None:
        return False
    if shard.status == _CANCELLED:
        return shard.started
    return shard.status != _QUOTED and shard.status not in _REFUSED_STATUSES


def _too_large(error: Exception, count: int) -> bool:
    """Return whether a create error means that the request was too large.

    Args:
        error: What the create raised.
        count: The number of ligands in the shard.

    Returns:
        ``True`` for an HTTP 413, and for a timeout when the shard holds more
        than 100 ligands (a request that takes that long is too large).
    """
    status = getattr(error, _HTTP_STATUS, None)
    if status == _HTTP_TOO_LARGE:
        return True
    timed_out = (
        isinstance(error, httpx.TimeoutException) or status in _HTTP_TIMEOUT_STATUSES
    )
    return timed_out and count > _LARGE_SHARD_LIGANDS


# -- docking in shards: the result -----------------------------------------------


@dataclass(frozen=True)
class _Verdicts:
    """What became of every ligand: the scores, and the ligands that have none."""

    scores: dict[str, dict[str, Any]]
    skipped: frozenset[str]
    pending: frozenset[str]
    unretried: frozenset[str]
    unread_blocked: frozenset[str]
    none_read: frozenset[str]
    exec_round: dict[str, int]
    rejected: Mapping[str, tuple[str, ...]]


@dataclass(frozen=True)
class _Tally:
    """Counts of what a call did, for the notes of the stage."""

    rounds: int
    shards: int
    splits: int
    duplicates: int
    isolations: int


def _verdict(ligand_id: str, verdicts: _Verdicts) -> tuple[str, str | None]:
    """Say how docking ended for one ligand.

    Args:
        ligand_id: A ligand that was docked.
        verdicts: What is known of every ligand.

    Returns:
        The ``dock_status`` and ``dock_reason``. A ligand with a score is
        ``scored`` whatever else is known about it; one that is not scored is
        ``failed`` when the tool's input checks rejected it, else ``skipped`` for
        the cap, else ``pending`` for ingestion, else ``failed`` for want of a
        pose.
    """
    if ligand_id in verdicts.scores:
        return CANDIDATE_DOCK_STATUS_SCORED, None
    if ligand_id in verdicts.rejected:
        return CANDIDATE_DOCK_STATUS_FAILED, CANDIDATE_REASON_DOCK_PREFLIGHT_REJECTED
    if ligand_id in verdicts.skipped:
        return CANDIDATE_DOCK_STATUS_SKIPPED, CANDIDATE_REASON_COST_CAP
    if ligand_id in verdicts.pending:
        return CANDIDATE_DOCK_STATUS_PENDING, CANDIDATE_REASON_INGESTION_PENDING
    return CANDIDATE_DOCK_STATUS_FAILED, CANDIDATE_REASON_NO_POSE


def _fill_row(
    columns: dict[str, list[Any]], position: int, ligand_id: str, verdicts: _Verdicts
) -> None:
    """Write the docking columns of one candidate that was docked.

    Args:
        columns: The column lists being built, by column name.
        position: The row's position.
        ligand_id: The row's ligand id.
        verdicts: What is known of every ligand.
    """
    status, reason = _verdict(ligand_id, verdicts)
    columns[CANDIDATE_DOCK_STATUS_COLUMN][position] = status
    columns[CANDIDATE_DOCK_REASON_COLUMN][position] = reason
    if status != CANDIDATE_DOCK_STATUS_SCORED:
        return
    record = verdicts.scores[ligand_id]
    for column, source in _SCORE_FIELDS:
        columns[column][position] = record[source]
    columns[CANDIDATE_DOCK_ROUND_COLUMN][position] = verdicts.exec_round.get(
        record[_COMPUTE_JOB_ID]
    )


def _dock_columns(candidates: pd.DataFrame, verdicts: _Verdicts) -> pd.DataFrame:
    """Build the docking columns of the candidate table.

    Args:
        candidates: The candidates.
        verdicts: What is known of every ligand.

    Returns:
        A frame on the candidates' index with the columns and dtypes of
        :data:`~deeporigin.utils.constants.CANDIDATE_DOCK_TABLE_DTYPES`, in
        that mapping's order. A
        candidate without a ligand id keeps what the table already held in those
        columns; when it held no status it is ``skipped`` with the reason
        ``registration_unresolved``, because it has no ligand to dock.
    """
    names = list(CANDIDATE_DOCK_TABLE_DTYPES)
    columns: dict[str, list[Any]] = {name: [None] * len(candidates) for name in names}
    earlier = {name: candidates[name].tolist() for name in names if name in candidates}
    for position, ligand_id in enumerate(candidates[_LIGAND_ID].tolist()):
        if not _is_blank(ligand_id):
            _fill_row(columns, position, ligand_id, verdicts)
            continue
        for name, values in earlier.items():
            columns[name][position] = values[position]
        if _is_blank(columns[CANDIDATE_DOCK_STATUS_COLUMN][position]):
            columns[CANDIDATE_DOCK_STATUS_COLUMN][position] = (
                CANDIDATE_DOCK_STATUS_SKIPPED
            )
            if _is_blank(columns[CANDIDATE_DOCK_REASON_COLUMN][position]):
                columns[CANDIDATE_DOCK_REASON_COLUMN][position] = (
                    CANDIDATE_REASON_REGISTRATION_UNRESOLVED
                )
    return pd.DataFrame(
        {
            name: pd.Series(
                columns[name],
                index=candidates.index,
                dtype=CANDIDATE_DOCK_TABLE_DTYPES[name],
            )
            for name in names
        }
    )


def _column_or_none(frame: pd.DataFrame, *names: str) -> list[Any]:
    """Return the first of some columns that a frame has, as a list.

    Args:
        frame: Any frame.
        *names: Column names, in order of preference.

    Returns:
        The column's values, or ``None`` for every row when it has none of them.
    """
    for name in names:
        if name in frame:
            return frame[name].tolist()
    return [None] * len(frame)


def _detail_of(reason: str, ligand_id: Any, verdicts: _Verdicts) -> str:
    """Say in words why a candidate ended without a score.

    Args:
        reason: The ``dock_reason`` of the candidate.
        ligand_id: The candidate's ligand id.
        verdicts: What became of every ligand: whether a further round was held
            back and why, and the checks that rejected a ligand.

    Returns:
        The text for the ``detail`` column. For a ligand the tool rejected it
        names the checks it failed.
    """
    if reason == CANDIDATE_REASON_DOCK_PREFLIGHT_REJECTED:
        return _DETAIL_REJECTED.format(checks=", ".join(verdicts.rejected[ligand_id]))
    if reason != CANDIDATE_REASON_NO_POSE:
        return _DETAIL_BY_REASON[reason]
    if ligand_id in verdicts.unretried:
        return _DETAIL_NOT_RETRIED
    if ligand_id in verdicts.unread_blocked:
        return _DETAIL_HELD_BY_UNREAD
    if ligand_id in verdicts.none_read:
        return _DETAIL_NONE_READ
    return _DETAIL_BY_REASON[reason]


def _dropped_frame(
    candidates: pd.DataFrame, table: pd.DataFrame, verdicts: _Verdicts
) -> pd.DataFrame:
    """List the candidates that were docked and ended without a score.

    Args:
        candidates: The candidates that were passed in.
        table: The candidates with their docking columns.
        verdicts: What became of every ligand, which the detail text reads.

    Returns:
        One row per candidate that has a ligand id and a reason (``failed``,
        ``skipped`` or ``pending``), with the columns ``smiles``, ``source``,
        ``stage``, ``reason`` and ``detail``.
    """
    has_id = _has_ligand_id(candidates)
    mask = has_id & table[CANDIDATE_DOCK_REASON_COLUMN].notna()
    rows = table[mask]
    who = _column_or_none(rows, _CANDIDATE_ID, _LIGAND_ID)
    ligands = rows[_LIGAND_ID].tolist()
    reasons = rows[CANDIDATE_DOCK_REASON_COLUMN].tolist()
    return pd.DataFrame(
        {
            _SMILES: _column_or_none(rows, CANDIDATE_STRUCTURE_KEY_COLUMN, _SMILES),
            _SOURCE: _column_or_none(rows, _SOURCE),
            "stage": _DOCK_STAGE,
            "reason": reasons,
            _DETAIL: [
                f"{identity}: {_detail_of(reason, ligand, verdicts)}"
                for identity, reason, ligand in zip(who, reasons, ligands, strict=True)
            ],
        },
        columns=list(_DROPPED_COLUMNS),
    ).astype(object)


def _has_ligand_id(candidates: pd.DataFrame) -> pd.Series:
    """Return which candidates carry a ligand id, as a boolean mask.

    ``Series.map`` over an empty column keeps that column's dtype, so the mask
    of a table with no rows would not be a boolean one, and a frame indexed
    with it reads it as a list of column names instead of a mask.

    Args:
        candidates: The candidates that were passed in.

    Returns:
        A boolean mask over the candidates, ``True`` where the ligand id is set.
    """
    return ~candidates[_LIGAND_ID].map(_is_blank).astype(bool)


def _free_docked(candidates: pd.DataFrame, table: pd.DataFrame) -> int:
    """Count the scored candidates whose pose was docked without the constraint.

    Args:
        candidates: The candidates that were passed in.
        table: The candidates with their docking columns.

    Returns:
        The number of scored rows whose ``dock_constrained`` is ``False``. A row
        whose flag is missing is not counted.
    """
    docked = table[_has_ligand_id(candidates)]
    scored = docked[CANDIDATE_DOCK_STATUS_COLUMN] == CANDIDATE_DOCK_STATUS_SCORED
    return int(docked[CANDIDATE_DOCK_CONSTRAINED_COLUMN][scored].eq(False).sum())


def _stage_count(
    candidates: pd.DataFrame,
    table: pd.DataFrame,
    tally: _Tally,
    verdicts: _Verdicts,
) -> StageCount:
    """Count what docking did to the candidates that have a ligand id.

    Args:
        candidates: The candidates that were passed in.
        table: The candidates with their docking columns.
        tally: Counts of what the call did.
        verdicts: What is known of every ligand.

    Returns:
        The stage count. Rows in are the candidates with a ligand id. Rows out
        are the scored ones, free-docked ones included (they are noted, not
        dropped). Failed rows have no pose or were rejected by the tool's input
        checks (the reason says which), skipped rows were left undocked for the
        cap or are pending only because their result is not readable yet. The
        notes also give the creates that finding the rejected ligands took and
        how many ligands each check rejected.
    """
    docked = table[_has_ligand_id(candidates)]
    reasons = docked[CANDIDATE_DOCK_REASON_COLUMN].value_counts()
    by_reason = {
        reason: int(reasons.get(reason, 0))
        for reason in (
            CANDIDATE_REASON_NO_POSE,
            CANDIDATE_REASON_DOCK_PREFLIGHT_REJECTED,
            CANDIDATE_REASON_COST_CAP,
            CANDIDATE_REASON_INGESTION_PENDING,
        )
    }
    scored = docked[CANDIDATE_DOCK_STATUS_COLUMN] == CANDIDATE_DOCK_STATUS_SCORED
    rejected = docked[CANDIDATE_DOCK_REASON_COLUMN] == (
        CANDIDATE_REASON_DOCK_PREFLIGHT_REJECTED
    )
    by_check = _check_counts(
        verdicts.rejected[ligand] for ligand in docked.loc[rejected, _LIGAND_ID]
    )
    return StageCount(
        _DOCK_STAGE,
        n_in=len(docked),
        n_out=int(scored.sum()),
        n_dropped=0,
        n_failed=by_reason[CANDIDATE_REASON_NO_POSE]
        + by_reason[CANDIDATE_REASON_DOCK_PREFLIGHT_REJECTED],
        n_skipped=by_reason[CANDIDATE_REASON_COST_CAP]
        + by_reason[CANDIDATE_REASON_INGESTION_PENDING],
        reasons={reason: count for reason, count in by_reason.items() if count},
        notes=(
            f"rounds:{tally.rounds}",
            f"shards:{tally.shards}",
            f"free_docked:{_free_docked(candidates, table)}",
            f"shard_split:{tally.splits}",
            f"duplicates:{tally.duplicates}",
            f"isolation_creates:{tally.isolations}",
            *(f"rejected_check:{name}={count}" for name, count in by_check.items()),
        ),
    )


def _executions_frame(rows: pd.DataFrame) -> pd.DataFrame:
    """Describe the run's docking executions.

    Args:
        rows: The run's executions.

    Returns:
        One row per docking execution with the columns ``name``,
        ``execution_id``, ``status``, ``quote``, ``round`` (``Int64``) and
        ``shard`` (the position within the round, such as ``s3`` or ``s3-01``).
    """
    docking = _docking_rows(rows)
    shards = [
        match.group(1) if (match := _SHARD_OF_INDEX.match(index)) else None
        for index in docking[_INDEX]
    ]
    return pd.DataFrame(
        {
            _NAME: docking[_NAME].tolist(),
            _EXECUTION_ID: docking[_EXECUTION_ID].tolist(),
            _STATUS: docking[_STATUS].tolist(),
            _QUOTE: docking[_QUOTE].astype("float64").tolist(),
            _ROUND: pd.Series([_round_of(i) for i in docking[_INDEX]], dtype="Int64"),
            _SHARD: shards,
        },
        columns=list(_EXECUTION_COLUMNS),
    )


def _execution_rounds(rows: pd.DataFrame) -> dict[str, int]:
    """Map each docking execution id to its round.

    Args:
        rows: The run's executions.

    Returns:
        The round of every docking execution whose name says one.
    """
    rounds: dict[str, int] = {}
    for _, row in _docking_rows(rows).iterrows():
        round_no = _round_of(row[_INDEX])
        if round_no is not None and isinstance(row[_EXECUTION_ID], str):
            rounds[row[_EXECUTION_ID]] = round_no
    return rounds


def _build_outcome(
    candidates: pd.DataFrame,
    verdicts: _Verdicts,
    rows: pd.DataFrame,
    committed: float,
    tally: _Tally,
) -> DockOutcome:
    """Put the result of a call together.

    Args:
        candidates: The candidates that were passed in.
        verdicts: What became of every ligand.
        rows: The run's executions as last listed.
        committed: The committed cost.
        tally: Counts of what the call did.

    Returns:
        The outcome.
    """
    table = candidates.copy()
    columns = _dock_columns(candidates, verdicts)
    for name in columns:
        table[name] = columns[name]
    return DockOutcome(
        table=table,
        dropped=_dropped_frame(candidates, table, verdicts),
        stages=(_stage_count(candidates, table, tally, verdicts),),
        committed_cost=committed,
        executions=_executions_frame(rows),
        has_gaps=bool(
            table[CANDIDATE_DOCK_STATUS_COLUMN]
            .isin((CANDIDATE_DOCK_STATUS_FAILED, CANDIDATE_DOCK_STATUS_SKIPPED))
            .any()
        ),
        free_docked=_free_docked(candidates, table),
    )


# -- docking in shards: the public function ----------------------------------------


def _reported(failed: list[BaseException]) -> BaseException:
    """Choose the error that a wait reports when several workers failed in it.

    A platform restriction goes first, because it names a limit that the caller
    has to change and that another call would meet again. An error that only
    says the driver was stopped goes last. Among the rest the worker that was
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


def _interrupted(run_id: str) -> StageError:
    """Build the error that ends a call the user interrupted.

    Args:
        run_id: The run id.

    Returns:
        The error to raise. It says what continues on the platform and how to
        resume.
    """
    return StageError(
        "Docking was interrupted. Executions that were already confirmed keep "
        f"running on the platform and are billed. Quotes that were not confirmed "
        "stay quoted and cost nothing, except that a confirmation that was being "
        "sent when the call stopped may have been accepted, and then its "
        f"execution runs and is billed. Run id: {run_id}.",
        stage=_DOCK_STAGE,
        fix=(
            f"Call again with the same run id ({run_id}): finished and running "
            "executions are adopted, including one whose confirmation was "
            "accepted as the call stopped, quotes are confirmed, and only missing "
            "work is created."
        ),
    )


def _verdicts(driver: _Driver, rows: pd.DataFrame) -> _Verdicts:
    """Collect what the driver learned about every ligand.

    Args:
        driver: The driver after its rounds, or after the round that stopped.
        rows: The run's executions as last listed.

    Returns:
        The scores, the ligands skipped for the cap, the ligands whose result is
        not readable yet, the ligands that were left without a pose because the
        cap, a shard that could not be read or a round that scored nothing ended
        the rounds, the round of every execution and the ligands the tool's input
        checks rejected, with the checks.
    """
    return _Verdicts(
        scores=driver.scores,
        skipped=frozenset(driver.capped | driver.refused),
        pending=frozenset(driver.unread),
        unretried=frozenset(driver.unretried),
        unread_blocked=frozenset(driver.unread_blocked),
        none_read=frozenset(driver.none_read),
        exec_round=_execution_rounds(rows),
        rejected=dict(driver.quarantined),
    )


def _name_parked(error: Exception, execution_ids: list[str]) -> None:
    """Say in the error of a stop which quotes could not be cancelled.

    A quote that could not be cancelled is not known to be parked: the platform
    may have confirmed it in the meantime. The text that the caller sees names
    it and says what either case means.

    Args:
        error: The error the call is stopping with.
        execution_ids: The ids of the quotes that are still parked.
    """
    text = (
        "These quotes could not be cancelled: "
        + ", ".join(execution_ids)
        + ". One that is still parked costs nothing, and the next call with the "
        "same run id adopts it; the platform did not say whether one was "
        "confirmed in the meantime, and one that was is billed."
    )
    logger.warning("dock: %s", text)
    if isinstance(error, DeepOriginException):
        error.body = f"{error.body} {text}".strip()
        error.args = (error.body,)


def _partial_outcome(error: ApprovalError, outcome: DockOutcome) -> ApprovalError:
    """Attach what was known when the round was stopped to the error.

    Args:
        error: The error raised when the quotes did not fit under the cap.
        outcome: The partial outcome: ligands of the stopped round are skipped
            for the cap.

    Returns:
        The same error, with ``outcome`` set and the counts added to its message.
    """
    stage = outcome.stages[0]
    error.outcome = outcome
    error.body = (
        f"{error.body} At the point of the stop: {stage.n_out} of {stage.n_in} "
        f"scored, {stage.n_skipped} not docked for the cap, {stage.n_failed} "
        "without a pose."
    )
    error.args = (error.body,)
    return error


def dock_in_shards(
    client: Any,  # NOSONAR the settings of one call, all but this one by keyword
    *,
    protein: Any,
    pocket: Any,
    reference_ligand: Any,
    reference_pose: Any,
    candidates: pd.DataFrame,
    run_id: str,
    project_id: str,
    max_cost: float,
    settings: DockingSettings | None = None,
    token_check: Callable[[], None] | None = None,
    ledger: CostLedger | None = None,
    cancel_quoted_on_stop: bool = True,
    on_ingestion_timeout: Literal["stop", "read_partial"] = "stop",
    poll_interval: float = 5.0,
    ingestion_timeout: float = DATA_PLATFORM_INGESTION_TIMEOUT_SECONDS,
    docking_factory: Callable[..., Any] = ConstrainedDocking,
) -> DockOutcome:
    """Dock candidates against a protein in shards, with a quote check before any spend.

    Docking is the only step that costs money, and every shard is created as a
    quote first (a single ligand included): nothing runs until the call
    confirms it. The rules, in order:

    1. The shards of a round are created, or adopted if a call with the same run
       id already made them, and quoted. If what the run has committed plus the
       quotes that are still parked is above ``max_cost``, nothing is confirmed,
       the parked quotes are cancelled (unless ``cancel_quoted_on_stop`` is
       false) and :class:`~deeporigin.exceptions.ApprovalError` is raised.
    2. Shards are confirmed in waves of ``settings.max_parallel_shards``. Each is
       set aside in the ledger first; the first one that no longer fits, and
       every one after it, is left undocked and its ligands are skipped.
    3. A confirm counts only if the execution is seen to have left the quoted
       state. A response that does not show it is checked against the platform,
       and an execution that is still only a quote stops the call.
    4. Each shard is waited for in slices and its results are waited for until
       ingested. A failed shard is read like any other: ligands that have a
       pose keep it.
    5. Results are read by ligand. The ligands of a round that have no score are
       docked again in the next round, up to ``settings.max_gap_rounds`` times,
       unless the cost cap was reached, a shard of the round could not be read,
       or every execution of the round completed and not one ligand of the run
       has a score (the results may be unreadable rather than missing); the
       ligands that a further round would have docked are then reported, not
       docked. A shard that failed with no result for any ligand is docked again once at
       half the size (not below the smallest shard size), and a second time of
       the same is an error. Those ligands are planned after the others of the
       round, so that a cap that runs out leaves them undocked first.
    6. A shard that the tool's input checks reject when it is created is
       stored as failed, never quoted, so finding the cause costs nothing. If
       every check that failed is about single ligands, the shard is split in
       halves, each created in turn, until the ligands at fault are alone; they
       are set aside (``dock_preflight_rejected``) and never docked again, and
       the rest is quoted and docked as usual. Any other rejection stops the
       call at once, with the text the platform gave, because splitting would
       not help. The search is limited by ``settings.max_isolation_creates`` for
       a round, and a round in which more than ``settings.max_rejected_fraction``
       of the ligands are rejected stops before anything is confirmed.

    The platform is the only memory. Names are derived from the inputs and the
    round, so calling again with the same run id adopts what exists and creates
    only what is missing; the ledger is derived again from the executions before
    each wave, so a resumed call cannot spend the cap twice. One live call per
    run id is the supported mode: two calls running together can both create the
    same shard in the milliseconds between listing and creating. The oldest
    execution of a name whose quote was confirmed proceeds; when none was, the
    oldest quote, and only when there is none the oldest one the platform has not
    quoted yet. A quote of this call's that does not proceed is cancelled before
    any confirm, but a second execution that is already confirmed is left to run
    and billed (it is counted in the stage notes as ``duplicates``).

    The cost cap is only as good as the listing. A listing that is not a list,
    that holds fewer rows than it counts, or that does not show an execution this
    call created or saw listed earlier, stops the call before anything more is
    confirmed: the ledger could not count what it spends. A quote that this call
    confirmed is also kept in the committed total whatever the listing shows.

    Args:
        client: The client of the run, whose session is the run id and whose
            project is ``project_id``.
        protein: The target protein.
        pocket: The binding pocket that defines the docking box.
        reference_ligand: The reference ligand the constraint is taken from.
        reference_pose: The 3D reference pose of that ligand.
        candidates: The candidates to dock, most important first. Needs a
            ``ligand_id`` column and a ``structure_key`` (else ``smiles``)
            column. A row without a ligand id is never docked; it ends
            ``skipped`` with the reason ``registration_unresolved`` unless the
            table already gives it a status.
        run_id: The run id.
        project_id: The project the run works in.
        max_cost: The most the run may commit in total, quotes of earlier calls
            included. A finite number above zero.
        settings: Docking settings. Defaults to :class:`DockingSettings`.
        token_check: Called before every create and confirm and between wait
            slices; it should raise to stop the call. Creates and wait slices
            run in worker threads, so the check may be called from several
            threads at once.
        ledger: The cost ledger, whose cap must equal ``max_cost``. A new one is
            derived from the platform when not given.
        cancel_quoted_on_stop: Whether quotes that are parked when the call
            stops on the cap or on an error are cancelled. A quote whose confirm
            was sent is left alone, because it may be running.
        on_ingestion_timeout: ``"stop"`` raises when ingestion does not finish.
            ``"read_partial"`` reads what is visible and marks the other
            candidates ``pending``. A round that leaves a shard unread docks no
            gap round, because which ligands it would hold is not yet known:
            calling again once the shard can be read docks them.
        poll_interval: Seconds between two polls of an execution.
        ingestion_timeout: Seconds to wait for the results of a shard.
        docking_factory: Builds the docking object of a shard. A seam for
            tests; leave it alone.

    Returns:
        The outcome: the candidate table with its docking columns, the dropped
        rows, the stage count, the committed cost and the executions.

    Raises:
        ValueError: If an argument is invalid.
        ApprovalError: If the quotes do not fit under ``max_cost``. Nothing was
            confirmed by that round.
        PlatformRestrictionError: If the platform refuses the request for a
            reason of the account.
        StageError: If a shard cannot be created, quoted, confirmed or waited
            for, or ingestion does not finish, or the call was interrupted. Also
            if the tool rejects a request for a reason that is not about single
            ligands, if finding the rejected ligands takes more creates than
            ``max_isolation_creates`` allows, or if more than
            ``max_rejected_fraction`` of a round's ligands are rejected. Also if
            the listing of the run's executions is not a list, is short, or does
            not show an execution this call created or saw before.
    """
    cap = _check_amount(max_cost)
    _check_waiting(on_ingestion_timeout, poll_interval, ingestion_timeout)
    _check_run(client, run_id, project_id)
    settings = settings if settings is not None else DockingSettings()
    if ledger is not None and ledger.cap != cap:
        raise ValueError("the ledger's cap must equal max_cost")
    ids, structures = _candidate_ids(candidates)
    unreadable = _unreadable_structures(ids, structures)
    ids = [ligand_id for ligand_id in ids if ligand_id not in unreadable]
    if ids:
        sync_inputs(client, protein, reference_ligand, reference_pose)
    ctx = _Context(
        client=client,
        protein=protein,
        reference_ligand=reference_ligand,
        reference_pose=reference_pose,
        pocket=pocket,
        run_id=run_id,
        project_id=project_id,
        max_cost=cap,
        settings=settings,
        token_check=token_check,
        cancel_quoted_on_stop=cancel_quoted_on_stop,
        on_ingestion_timeout=on_ingestion_timeout,
        poll_interval=float(poll_interval),
        ingestion_timeout=float(ingestion_timeout),
        docking_factory=docking_factory,
        fixed_params=_fixed_params(
            protein, pocket, reference_ligand, reference_pose, settings
        )
        if ids
        else {},
        structures=structures,
    )
    rows = list_run_executions(client, run_id=run_id, project_id=project_id)
    ledger = ledger if ledger is not None else CostLedger.from_executions(rows, cap)
    ledger.rederive(rows)
    driver = _Driver(ctx, ledger)
    driver.quarantined.update(unreadable)
    driver.remember(rows)
    approval: ApprovalError | None = None
    try:
        driver.run(ids)
    except KeyboardInterrupt:
        driver.interrupt()
        raise _interrupted(run_id) from None
    except ApprovalError as error:
        approval = error
    finally:
        driver.close()
    rows = driver.listing()
    committed = ledger.rederive(rows)
    outcome = _build_outcome(
        candidates,
        _verdicts(driver, rows),
        rows,
        committed,
        _Tally(
            driver.n_rounds,
            driver.n_shards,
            driver.n_splits,
            driver.n_duplicates,
            driver.n_isolation,
        ),
    )
    if approval is not None:
        raise _partial_outcome(approval, outcome)
    return outcome
