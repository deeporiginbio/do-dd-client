"""Name, find and adopt the platform executions of one candidate run.

A candidate run keeps no state file. Every platform step it takes (a search, an
enumeration, a docking batch) is an execution that carries a readable name, and
the run is the session of the client that created them. Calling the run again
with the same run id and the same inputs finds those executions again and
carries on from them. This module is the pure core of that idea:

- how a name is built (``cw:<run8>:<step>:<index>:<hash>``) and read back,
  where the hash covers the inputs that define the step, so a call with other
  inputs never adopts an execution made with the earlier ones;
- how the executions of one run are listed, and why a listed row is only
  believed when its own session and name both say it belongs to the run;
- which of the executions found under one name a resumed call may adopt;
- how a create-time rejection (an execution that failed before it was quoted
  because the tool refused its inputs) is recognised, so that it is never read
  as a result.

Names are not unique on the platform and nothing locks them, so two executions
can carry one name. The rules here order them (oldest first) and leave the
handling of the younger twin to the caller.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from datetime import datetime
import hashlib
import json
import logging
import re
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from deeporigin.exceptions import RunMismatchError, StageError
from deeporigin.platform.executions import quotation_total
from deeporigin.utils.constants import EXECUTION_NAME_PREFIX, RUN_ID_PATTERN

if TYPE_CHECKING:
    from deeporigin.platform.client import DeepOriginClient

__all__ = [
    "EXECUTION_STEPS",
    "EXECUTION_STEP_DOCK",
    "EXECUTION_STEP_ENUM",
    "EXECUTION_STEP_SEARCH",
    "committed_cost",
    "counts_toward_cost",
    "execution_name",
    "is_create_rejection",
    "list_run_executions",
    "list_runs",
    "order_executions",
    "param_hash",
    "parse_execution_name",
    "rejection_check_names",
    "select_execution",
    "validate_run_id",
]

logger = logging.getLogger(__name__)

EXECUTION_STEP_SEARCH = "search"
"""Step of a library search execution."""

EXECUTION_STEP_ENUM = "enum"
"""Step of an analogue enumeration execution."""

EXECUTION_STEP_DOCK = "dock"
"""Step of a docking execution (one batch of the candidates)."""

EXECUTION_STEPS: tuple[str, ...] = (
    EXECUTION_STEP_SEARCH,
    EXECUTION_STEP_ENUM,
    EXECUTION_STEP_DOCK,
)
"""Every step that may appear in the name of an execution of a candidate run."""

_RUN_ID = re.compile(RUN_ID_PATTERN)
_RUN8_LENGTH = 8
_RUN8 = re.compile(r"[A-Za-z0-9]{8}")
_HASH_LENGTH = 6
_HASH = re.compile(r"[0-9a-f]{6}")
_SEPARATOR = ":"
_NAME_FIELDS = 5
_FORBIDDEN_IN_INDEX = re.compile(r"[\s:]")
_PAGE_SIZE = 1000
_COUNT = "count"

_QUOTED = "Quoted"
_FAILED = "Failed"
_CANCELLED = "Cancelled"
_FAILED_QUOTATION = "FailedQuotation"
_INSUFFICIENT_FUNDS = "InsufficientFunds"
_NEVER_ADOPTED = frozenset(
    (_FAILED, _CANCELLED, _FAILED_QUOTATION, _INSUFFICIENT_FUNDS)
)
"""Statuses of an execution that a resumed call never adopts as live work."""
_NOT_COMMITTED = frozenset((_QUOTED, _FAILED_QUOTATION, _INSUFFICIENT_FUNDS))
"""Statuses of an execution whose quote was never confirmed, so it costs nothing."""

_CREATE_REJECTION_CODE = "SubmissionFailed"
_UNNAMED_CHECK = "unknown"
_UNKNOWN_STATE = "unknown"

_TEXT = "object"
_NAME = "name"
_EXECUTION_ID = "execution_id"
_STATUS = "status"
_CREATED_AT = "created_at"
_STARTED_AT = "started_at"
_STARTED_KNOWN = "started_known"
_QUOTE = "quote"
_STEP = "step"
_INDEX = "index"
_HASH_COLUMN = "hash"
_STATUS_REASON = "status_reason"
_TOOL_KEY = "tool_key"
_SESSION = "session"
_COMMITTED_COST_COLUMN = "committed_cost"
_RUN8_COLUMN = "run8"
_PROJECT_ID = "project_id"
_RUN_ID_COLUMN = "run_id"

_EXECUTION_DTYPES: dict[str, str] = {
    _NAME: _TEXT,
    _EXECUTION_ID: _TEXT,
    _STATUS: _TEXT,
    _CREATED_AT: _TEXT,
    _STARTED_AT: _TEXT,
    _STARTED_KNOWN: "bool",
    _QUOTE: "float64",
    _STEP: _TEXT,
    _INDEX: _TEXT,
    _HASH_COLUMN: _TEXT,
    _STATUS_REASON: _TEXT,
    _TOOL_KEY: _TEXT,
}
"""Columns of the executions of one run, with their pandas dtypes."""
_RECORD_DTYPES: dict[str, str] = {
    **_EXECUTION_DTYPES,
    _SESSION: _TEXT,
    _RUN8_COLUMN: _TEXT,
    _PROJECT_ID: _TEXT,
}
"""The same columns plus the three a listing is checked against."""
_RUN_DTYPES: dict[str, str] = {
    _RUN_ID_COLUMN: _TEXT,
    _RUN8_COLUMN: _TEXT,
    "n_executions": "int64",
    "first_created": _TEXT,
    "states": _TEXT,
    _COMMITTED_COST_COLUMN: "float64",
    "n_docking": "int64",
}
"""Columns of the runs found in a project, with their pandas dtypes."""


def validate_run_id(run_id: str) -> str:
    """Check the format of a run id.

    Args:
        run_id: The run id: 8 to 64 characters, letters, digits and hyphens,
            the first 8 letters or digits (a ``str(uuid.uuid4())`` qualifies).

    Returns:
        ``run_id``, unchanged.

    Raises:
        ValueError: If ``run_id`` is not a string of that format.
    """
    if not isinstance(run_id, str) or _RUN_ID.fullmatch(run_id) is None:
        raise ValueError(
            "run_id must be 8 to 64 characters: letters, digits and hyphens, "
            f"the first 8 letters or digits (pattern {RUN_ID_PATTERN}); got {run_id!r}."
        )
    return run_id


def _json_default(value: Any) -> Any:
    """Turn a value the JSON encoder cannot write into a stable one.

    Args:
        value: A value of a parameter mapping that is not JSON native.

    Returns:
        A dictionary for a mapping, a sorted list for a set, the plain Python
        value for a NumPy scalar or array (so ``numpy.int64(3)`` hashes as ``3``),
        and the text of the value for anything else.
    """
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, set | frozenset):
        return sorted(value, key=str)
    return str(value)


def param_hash(params: Mapping[str, Any]) -> str:
    """Return a short hash of the inputs that define a step.

    The hash is the first 6 hex characters of the SHA-1 of the parameters as
    JSON with sorted keys and no spaces, so the same mapping in another key
    order gives the same hash and any changed value gives another one. Values
    that JSON cannot hold are written as text, except sets (sorted lists),
    mappings and NumPy values (their plain Python equivalents).

    Args:
        params: The inputs that define the step.

    Returns:
        Six lower-case hexadecimal characters.
    """
    canonical = json.dumps(
        dict(params),
        sort_keys=True,
        default=_json_default,
        separators=(",", ":"),
    )
    digest = hashlib.sha1(canonical.encode("utf-8"), usedforsecurity=False)
    return digest.hexdigest()[:_HASH_LENGTH]


def _is_valid_index(index: Any) -> bool:
    """Return whether ``index`` can stand in an execution name.

    Args:
        index: A candidate position within a step.

    Returns:
        ``True`` for a non-empty string without a colon or whitespace.
    """
    return (
        isinstance(index, str)
        and bool(index)
        and _FORBIDDEN_IN_INDEX.search(index) is None
    )


def execution_name(
    run_id: str, step: str, index: str, params: Mapping[str, Any]
) -> str:
    """Build the name of one execution of a run.

    The name reads ``cw:<run8>:<step>:<index>:<hash>``, where ``run8`` is the
    first 8 characters of the run id and ``hash`` is :func:`param_hash` of
    ``params``. It stays short for the documented indexes (a search mode, a
    site label, or a docking batch such as ``r0-s3`` and ``r0-s3-01``).

    Args:
        run_id: The run id (see :func:`validate_run_id`).
        step: One of ``search``, ``enum`` and ``dock``.
        index: The position within the step: not empty, with no colon and no
            whitespace.
        params: The inputs that define the step.

    Returns:
        The execution name.

    Raises:
        ValueError: If ``run_id`` has the wrong format, ``step`` is not one of
            the three steps, or ``index`` is empty or holds a colon or
            whitespace.
    """
    validate_run_id(run_id)
    if step not in EXECUTION_STEPS:
        raise ValueError(f"step must be one of {list(EXECUTION_STEPS)}; got {step!r}.")
    if not _is_valid_index(index):
        raise ValueError(
            "index must not be empty and must not contain a colon or whitespace; "
            f"got {index!r}."
        )
    return _SEPARATOR.join(
        (EXECUTION_NAME_PREFIX, run_id[:_RUN8_LENGTH], step, index, param_hash(params))
    )


def parse_execution_name(name: str | None) -> tuple[str, str, str, str] | None:
    """Read the parts of an execution name built by :func:`execution_name`.

    Args:
        name: The name of an execution, or ``None``.

    Returns:
        ``(run8, step, index, hash)``, or ``None`` when the name is missing or is
        not one of ours: another prefix, not exactly five fields, a first field
        that is not 8 letters or digits, an unknown step, an index with whitespace
        or one that is empty, or a hash that is not 6 lower-case hex characters.
    """
    if not isinstance(name, str):
        return None
    fields = name.split(_SEPARATOR)
    if len(fields) != _NAME_FIELDS or fields[0] != EXECUTION_NAME_PREFIX:
        return None
    _, run8, step, index, digest = fields
    if (
        _RUN8.fullmatch(run8) is None
        or step not in EXECUTION_STEPS
        or not _is_valid_index(index)
        or _HASH.fullmatch(digest) is None
    ):
        return None
    return run8, step, index, digest


def _is_missing(value: Any) -> bool:
    """Return whether ``value`` is ``None`` or a missing-value marker.

    Args:
        value: Any value read from a listing or a frame.

    Returns:
        ``True`` for ``None``, NaN and ``NaT``.
    """
    return value is None or (pd.api.types.is_scalar(value) and bool(pd.isna(value)))


def _quote_of(dto: Mapping[str, Any]) -> float:
    """Return the quoted total of an execution, NaN when it has none.

    Args:
        dto: The execution as the platform lists it.

    Returns:
        The summed price of its successful quotations, or NaN when there is none
        or the quotation cannot be read.
    """
    try:
        total = quotation_total(dict(dto))
    except (AttributeError, TypeError, ValueError):
        logger.debug("unreadable quotation on execution %s", dto.get("executionId"))
        return float("nan")
    return float("nan") if total is None else total


def _record(dto: Mapping[str, Any]) -> dict[str, Any] | None:
    """Turn a listed execution into one row, when its name is one of ours.

    Args:
        dto: The execution as the platform lists it.

    Returns:
        The row (every column of :data:`_RECORD_DTYPES`), or ``None`` when the
        name does not parse.
    """
    name = dto.get(_NAME)
    parsed = parse_execution_name(name)
    if parsed is None:
        return None
    run8, step, index, digest = parsed
    tool = dto.get("tool")
    return {
        _NAME: name,
        _EXECUTION_ID: dto.get("executionId"),
        _STATUS: dto.get("status"),
        _CREATED_AT: dto.get("createdAt"),
        _STARTED_AT: dto.get("startedAt"),
        _STARTED_KNOWN: "startedAt" in dto,
        _QUOTE: _quote_of(dto),
        _STEP: step,
        _INDEX: index,
        _HASH_COLUMN: digest,
        _STATUS_REASON: dto.get("statusReason"),
        _TOOL_KEY: tool.get("key") if isinstance(tool, Mapping) else None,
        _SESSION: dto.get("session"),
        _RUN8_COLUMN: run8,
        _PROJECT_ID: dto.get("projectId"),
    }


def _frame(records: list[dict[str, Any]], dtypes: Mapping[str, str]) -> pd.DataFrame:
    """Build a frame whose columns have the given dtypes, even when it is empty.

    Text columns are built as ``object`` so that a missing value stays ``None``.

    Args:
        records: One mapping per row, holding at least every column in ``dtypes``.
        dtypes: Column name to pandas dtype, in column order.

    Returns:
        The frame, with a fresh integer index.
    """
    columns = {
        column: pd.Series([record[column] for record in records], dtype=object)
        for column in dtypes
    }
    frame = pd.DataFrame(columns, columns=list(dtypes))
    return frame.astype(dict(dtypes))


def order_executions(frame: pd.DataFrame) -> pd.DataFrame:
    """Sort executions by creation time, then id, oldest first.

    The creation time is an ISO string on the platform and is compared as a
    timestamp; a row without a readable one goes last.

    Args:
        frame: Executions with ``created_at`` and ``execution_id`` columns.

    Returns:
        The rows in order, with a fresh integer index.
    """
    stamps = pd.to_datetime(
        frame[_CREATED_AT], utc=True, errors="coerce", format="ISO8601"
    )
    order = (
        frame.assign(_stamp=stamps)
        .sort_values(["_stamp", _EXECUTION_ID], kind="stable", na_position="last")
        .index
    )
    return frame.loc[order].reset_index(drop=True)


def _listed(response: Any) -> list[Mapping[str, Any]]:
    """Return the execution rows of a list response, or stop when it cannot be trusted.

    An empty list is a listing: nothing exists. Anything that is not a mapping
    with a list as ``data`` is not, and neither is an answer that holds fewer
    rows than its own ``count`` says exist (a page smaller than the one asked
    for). Reading either as "nothing, or less, exists" would make a run miss its
    own executions and so miscount what it has spent.

    Args:
        response: What ``client.executions.list`` returned.

    Returns:
        The ``data`` rows that are mappings.

    Raises:
        StageError: If the answer is not a mapping with a list as ``data``, or
            has fewer rows than its ``count``.
    """
    data = response.get("data") if isinstance(response, Mapping) else None
    if not isinstance(data, list):
        raise StageError(
            "The platform's list of executions did not come back as a list "
            f"(it answered with {type(response).__name__}"
            f"{'' if data is None else ', data being ' + type(data).__name__}). "
            "A run that cannot see its executions cannot count what it has "
            "spent, so nothing was started or confirmed.",
            fix="Call again with the same run id once the listing answers.",
        )
    count = response.get(_COUNT)
    if isinstance(count, int) and not isinstance(count, bool) and len(data) < count:
        raise StageError(
            f"The platform's list of executions holds {len(data)} of the {count} "
            "executions it counts: it served a smaller page than the one asked "
            f"for ({_PAGE_SIZE}). A run that cannot see all of its executions "
            "cannot count what it has spent, so nothing was started or confirmed.",
            fix=(
                "Call again with the same run id; if this repeats, the platform's "
                "page size is below the one the client asks for."
            ),
        )
    return [row for row in data if isinstance(row, Mapping)]


def _belongs_to(record: Mapping[str, Any], *, run_id: str, project_id: str) -> bool:
    """Return whether a parsed execution row belongs to the run in the project.

    Args:
        record: A row from :func:`_record`.
        run_id: The run id.
        project_id: The project of the run.

    Returns:
        ``True`` when the row's own session is the run id, its name carries the
        run's first 8 characters, and it is not recorded under another project.
    """
    row_project = record[_PROJECT_ID]
    run8 = run_id[:_RUN8_LENGTH]
    return (
        record[_SESSION] == run_id
        and record[_RUN8_COLUMN] == run8
        and (_is_missing(row_project) or row_project == project_id)
    )


def list_run_executions(
    client: DeepOriginClient, *, run_id: str, project_id: str
) -> pd.DataFrame:
    """List the executions a run has created, oldest first.

    One request is made. The platform filters by session, but a row is only kept
    when it also says so itself: its own ``session`` is the run id, its name
    parses as one of ours with the run's first 8 characters, and it is not
    recorded under another project. An execution that merely looks like ours,
    or that has no session, is therefore never returned and never adopted. An
    execution that the paged listing returned twice is kept once. An answer that
    is not a list, or that holds fewer rows than it counts, stops the call
    instead of being read as a shorter listing.

    Args:
        client: A client of the platform.
        run_id: The run id (see :func:`validate_run_id`).
        project_id: The project the run works in.

    Returns:
        A frame sorted by ``(created_at, execution_id)`` with the columns
        ``name``, ``execution_id``, ``status``, ``created_at`` (the platform's
        ISO string), ``started_at`` (the platform's ``startedAt``, or ``None``),
        ``started_known`` (``True`` when the listing carries the ``startedAt``
        key at all, whatever its value), ``quote`` (the quoted total as a float,
        NaN when there is none), ``step``, ``index``, ``hash``, ``status_reason``
        (the platform's value as given: a dictionary or ``None``) and
        ``tool_key``.

    Raises:
        ValueError: If ``run_id`` has the wrong format.
        StageError: If the platform's answer is not a list of executions, or
            holds fewer rows than it counts.
    """
    validate_run_id(run_id)
    response = client.executions.list(
        session=run_id,
        project_id=project_id,
        fetch_all_pages=True,
        page_size=_PAGE_SIZE,
    )
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for dto in _listed(response):
        record = _record(dto)
        if record is None or not _belongs_to(
            record, run_id=run_id, project_id=project_id
        ):
            continue
        execution_id = record[_EXECUTION_ID]
        if execution_id is not None:
            if execution_id in seen:
                continue
            seen.add(execution_id)
        records.append(record)
    logger.debug("run %s: %d executions of the run listed", run_id[:8], len(records))
    return order_executions(_frame(records, _RECORD_DTYPES))[list(_EXECUTION_DTYPES)]


def _started(row: Mapping[str, Any]) -> bool:
    """Return whether the platform shows that an execution started.

    Args:
        row: An execution row with ``started_known`` and ``started_at``.

    Returns:
        ``True`` when the listing carried ``startedAt`` and it is not empty.
    """
    return bool(row[_STARTED_KNOWN]) and not _is_missing(row[_STARTED_AT])


def counts_toward_cost(row: Mapping[str, Any] | pd.Series) -> bool:
    """Return whether the quote of a docking execution counts as committed cost.

    A quote counts once it was confirmed, so a status that never left the quote
    (``Quoted``, ``FailedQuotation`` or ``InsufficientFunds``) does not. A
    ``Cancelled`` execution counts only when it may have started: when the
    listing shows ``startedAt`` set, or does not carry the key at all (unknown,
    counted to stay on the safe side). One whose ``startedAt`` is present and
    empty was cancelled before it ran, so it did not cost anything.

    Args:
        row: An execution row with ``status``, ``started_known`` and
            ``started_at``.

    Returns:
        ``True`` when the quote is part of the committed cost.
    """
    status = row[_STATUS]
    if status in _NOT_COMMITTED:
        return False
    if status == _CANCELLED:
        return not bool(row[_STARTED_KNOWN]) or not _is_missing(row[_STARTED_AT])
    return True


def committed_cost(rows: pd.DataFrame) -> float:
    """Sum the quotes of the docking executions that count as committed.

    Args:
        rows: Executions of one run with the columns of :func:`list_run_executions`.

    Returns:
        The total (0.0 when no docking execution counts).
    """
    total = 0.0
    for _, row in rows[rows[_STEP] == EXECUTION_STEP_DOCK].iterrows():
        if counts_toward_cost(row) and not _is_missing(row[_QUOTE]):
            total += float(row[_QUOTE])
    return total


def _run_summary(session: str, rows: pd.DataFrame) -> dict[str, Any]:
    """Summarise the executions of one session as one row of :func:`list_runs`.

    Args:
        session: The session (the run id).
        rows: The executions of that session, oldest first.

    Returns:
        The row, with every column of :data:`_RUN_DTYPES`.
    """
    states = Counter(
        _UNKNOWN_STATE if _is_missing(state) else str(state) for state in rows[_STATUS]
    )
    return {
        _RUN_ID_COLUMN: session,
        _RUN8_COLUMN: rows[_RUN8_COLUMN].iloc[0],
        "n_executions": len(rows),
        "first_created": rows[_CREATED_AT].iloc[0],
        "states": dict(sorted(states.items())),
        _COMMITTED_COST_COLUMN: committed_cost(rows),
        "n_docking": int((rows[_STEP] == EXECUTION_STEP_DOCK).sum()),
    }


def list_runs(
    client: DeepOriginClient,
    *,
    project_id: str,
    created_after: datetime | str | None = None,
) -> pd.DataFrame:
    """List the candidate runs found in a project.

    One request is made, with no session filter. Executions whose name is one of
    ours are grouped by their session, which is the run id: this is how a run id
    that was not written down can be found again. An execution that has no
    session cannot be assigned to a run and is left out. Nothing is created or
    cancelled.

    Args:
        client: A client of the platform.
        project_id: The project to look in.
        created_after: Only executions created after this instant, as a
            timezone-aware ``datetime`` or an ISO string. All of them when
            ``None``.

    Returns:
        One row per run, oldest first: ``run_id`` (the session), ``run8`` (the
        first 8 characters as the names carry them), ``n_executions``,
        ``first_created`` (the platform's ISO string of the oldest execution),
        ``states`` (a dictionary from status to number of executions),
        ``committed_cost`` (the quotes of the docking executions that were
        confirmed, see :func:`counts_toward_cost`) and ``n_docking``.

    Raises:
        StageError: If the platform's answer is not a list of executions, or
            holds fewer rows than it counts.
    """
    response = client.executions.list(
        project_id=project_id,
        created_after=created_after,
        fetch_all_pages=True,
        page_size=_PAGE_SIZE,
    )
    records = [
        record
        for record in map(_record, _listed(response))
        if record is not None and isinstance(record[_SESSION], str) and record[_SESSION]
    ]
    frame = order_executions(_frame(records, _RECORD_DTYPES))
    runs = [
        _run_summary(str(session), rows)
        for session, rows in frame.groupby(_SESSION, sort=False)
    ]
    logger.debug("%d runs found in the project", len(runs))
    return _frame(runs, _RUN_DTYPES)


def is_create_rejection(status_reason: Any) -> bool:
    """Return whether a status reason is a create-time rejection of the inputs.

    The platform stores an execution as ``Failed`` before it is quoted when the
    tool's input checks reject it. Its status reason is then a dictionary whose
    code is the platform's submission-failure code and whose ``detail`` is a
    non-empty list of problems. Such an execution was never quoted and holds no
    result.

    Args:
        status_reason: The ``statusReason`` of an execution, as given.

    Returns:
        ``True`` for such a dictionary; ``False`` for anything else (a string,
        ``None``, another code, a missing or empty ``detail``).
    """
    if not isinstance(status_reason, Mapping):
        return False
    detail = status_reason.get("detail")
    return (
        status_reason.get("code") == _CREATE_REJECTION_CODE
        and isinstance(detail, list)
        and len(detail) > 0
    )


def _problem_check_name(problem: Mapping[str, Any]) -> str:
    """Name the check a rejection problem reports.

    Args:
        problem: One problem of a rejection's ``detail`` list.

    Returns:
        Its ``check_name``; failing that its ``title`` in lower case with spaces
        turned to underscores; failing that ``"unknown"``.
    """
    check = problem.get("check_name")
    if isinstance(check, str) and check:
        return check
    title = problem.get("title")
    if isinstance(title, str) and title.strip():
        return title.strip().lower().replace(" ", "_")
    return _UNNAMED_CHECK


def rejection_check_names(status_reason: Any) -> list[str]:
    """List the checks that rejected an execution at create time.

    It does not look at the code: call :func:`is_create_rejection` first.

    Args:
        status_reason: The ``statusReason`` of an execution, as given.

    Returns:
        The check of each problem in ``detail``, in order: its ``check_name``, or
        failing that its ``title`` in lower case with spaces turned to
        underscores, or ``"unknown"`` when it has neither (so that a problem that
        cannot be identified is never taken for a known one). Entries that are
        not mappings are skipped. Empty when there is no ``detail`` list.
    """
    detail = status_reason.get("detail") if isinstance(status_reason, Mapping) else None
    if not isinstance(detail, list):
        return []
    return [
        _problem_check_name(problem)
        for problem in detail
        if isinstance(problem, Mapping)
    ]


def _adoptable_failure(row: Mapping[str, Any]) -> bool:
    """Return whether a failed or cancelled docking execution can be read back.

    Args:
        row: An execution row.

    Returns:
        ``True`` for a ``Failed`` execution that is not a create-time rejection,
        and for a ``Cancelled`` one whose listing proves that it started.
    """
    status = row[_STATUS]
    if status == _FAILED:
        return not is_create_rejection(row[_STATUS_REASON])
    return status == _CANCELLED and _started(row)


def select_execution(
    rows: pd.DataFrame,
    *,
    step: str,
    index: str,
    hash: str,
    adopt_failed: bool = False,
) -> pd.Series | None:
    """Pick the execution a resumed call may adopt for one step.

    The matches are the rows of ``rows`` with this ``step`` and ``index``.

    - If a match has another hash and none has this hash, the inputs changed
      since the run id was first used: :class:`RunMismatchError`.
    - Otherwise the OLDEST match with this hash whose status is not ``Failed``,
      ``Cancelled``, ``FailedQuotation`` or ``InsufficientFunds`` is adopted.
    - With ``adopt_failed`` and no such match, a ``Failed`` match is returned
      for reading back (never re-creating it), except one that is a create-time
      rejection, which holds no result. A ``Cancelled`` match is returned only
      when the listing proves that it started (``started_known`` and a
      ``started_at``); one that never started (for example a quote that was
      cancelled), one whose start is unknown, ``FailedQuotation`` and
      ``InsufficientFunds`` are ignored.
    - Otherwise ``None``. Without ``adopt_failed`` a failed or cancelled match
      is ignored too, and the caller creates the step again.

    Args:
        rows: The executions of ONE run, as returned by
            :func:`list_run_executions`.
        step: The step to look for.
        index: The position within the step.
        hash: The hash of the inputs the step has now (see :func:`param_hash`).
        adopt_failed: Whether a failed or started-and-cancelled execution may be
            adopted for reading back (the paid steps).

    Returns:
        The chosen row, or ``None``.

    Raises:
        RunMismatchError: If the step exists under another hash only.
    """
    if rows.empty:
        return None
    matches = rows[(rows[_STEP] == step) & (rows[_INDEX] == index)]
    if matches.empty:
        return None
    same = order_executions(matches[matches[_HASH_COLUMN] == hash])
    if same.empty:
        raise RunMismatchError(
            f"step {step!r} ({index!r}) already exists in this run with other "
            "inputs: the inputs changed since this run id was first used.",
            step=step,
            index=index,
        )
    live = same[~same[_STATUS].isin(_NEVER_ADOPTED)]
    if not live.empty:
        return live.iloc[0]
    if adopt_failed:
        for _, row in same.iterrows():
            if _adoptable_failure(row):
                return row
    return None
