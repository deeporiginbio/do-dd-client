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
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
import logging
import math
import numbers
import threading
from typing import TYPE_CHECKING, Any

import pandas as pd

from deeporigin.drug_discovery.run_identity import (
    EXECUTION_STEP_DOCK,
    committed_cost,
    counts_toward_cost,
    is_create_rejection,
)
from deeporigin.exceptions import (
    DeepOriginException,
    PlatformRestrictionError,
    StageError,
)
from deeporigin.utils.constants import (
    DOCKING_COST_TOLERANCE,
    EXECUTION_ID_QUERY_BATCH_SIZE,
    LIGAND_ID_QUERY_BATCH_SIZE,
)

if TYPE_CHECKING:
    from deeporigin.platform.client import DeepOriginClient

__all__ = [
    "MIN_SHARD_SIZE",
    "CostLedger",
    "DockingSettings",
    "plan_shards",
    "read_scores",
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
_QUOTE = "quote"
_STATUS = "status"
_STATUS_REASON = "status_reason"
_CONFIRMED = "confirmed"
_CREATED = "Created"
_LEDGER_COLUMNS = (_STEP, _STATUS, _QUOTE, "started_known", "started_at")
_INTEGER_SETTINGS: tuple[tuple[str, int, int | None, bool], ...] = (
    ("effort", 1, 5, True),
    ("batch_size", 1, None, True),
    ("shard_size", MIN_SHARD_SIZE, None, False),
    ("max_parallel_shards", 1, None, False),
    ("max_gap_rounds", 0, None, False),
)
"""Integer settings: name, smallest value, largest value, and whether ``None`` is allowed."""
_TEXT_SETTINGS = ("tool_version", "mcs_smarts", "mcs_smiles")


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
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    number = int(value)
    if number < minimum or (maximum is not None and number > maximum):
        bound = f"at least {minimum}" if maximum is None else f"{minimum} to {maximum}"
        raise ValueError(f"{name} must be {bound}, got {number}")
    return number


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
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    try:
        number = float(value)
    except (OverflowError, ValueError) as error:
        raise ValueError(f"{name} must be a finite number, got {value!r}") from error
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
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
            execution, or ``None`` for the tool's default.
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
            again. 0 means never.
        shard_timeout_seconds: How long to wait for one execution to finish,
            greater than zero.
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

    def __post_init__(self) -> None:
        """Check every field and name the first one that is not valid.

        A NumPy integer in an integer field is stored as a plain ``int``, and a
        number in a float field as a plain ``float``.

        Raises:
            ValueError: If an integer field holds a ``bool`` or another type, a
                field is out of range, a text field is not a string, or both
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
                _require_number("constraint_energy", self.constraint_energy),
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
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a finite number of at least 0, got {value!r}")
    try:
        number = float(value)
    except (OverflowError, ValueError) as error:
        raise ValueError(
            f"{name} must be a finite number of at least 0, got {value!r}"
        ) from error
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{name} must be a finite number of at least 0, got {value!r}")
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
        amount = _require_amount("amount", amount)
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
        amount = _require_amount("amount", amount)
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
        amount = _require_amount("amount", amount)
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


def _never_quoted(row: pd.Series) -> bool:
    """Return whether an execution was never quoted, so it can hide no spending.

    Two kinds are: one the platform rejected when it was created, which is
    stored as ``Failed`` before any quote exists, and one that is still
    ``Created`` with no billing transaction shown, which is taken not to have
    been quoted yet (a confirm that is in flight looks the same for a moment).
    Both cost nothing, so a missing quote on them is no sign of hidden spending.

    Args:
        row: An execution row, with or without the ``status_reason`` and
            ``confirmed`` columns.

    Returns:
        ``True`` when the execution has no quote to read because it never had one.
    """
    if _STATUS_REASON in row.index and is_create_rejection(row[_STATUS_REASON]):
        return True
    if row[_STATUS] != _CREATED:
        return False
    confirmed = row[_CONFIRMED] if _CONFIRMED in row.index else False
    return not (bool(confirmed) and not bool(pd.isna(confirmed)))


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
    hide spending, so it is reported in the log.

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
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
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
    return getattr(error, "http_status", None) in _REFUSED_FILTER_STATUSES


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
                getattr(error, "http_status", None),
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
    execution is read whole once for the call, and the result is the same.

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
