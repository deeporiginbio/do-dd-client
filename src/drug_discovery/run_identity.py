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
can carry one name. The rules here order them (oldest first), and the one a
resumed call adopts is the oldest whose quote was confirmed, because that one is
already paid for; when none was, the oldest quote; and only when there is none
of those either, the oldest one the platform has not quoted yet, which has
nothing to confirm. A caller that has to do something about the others reads the
ordered rows itself, because the selection hands back one row.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping
from datetime import date, datetime, time
from enum import Enum
import hashlib
import json
import logging
from pathlib import PurePath
import re
from typing import TYPE_CHECKING, Any
from uuid import UUID

import numpy as np
import pandas as pd

from deeporigin.exceptions import RunMismatchError, StageError
from deeporigin.platform.executions import quotation_total
from deeporigin.utils.constants import (
    EXECUTION_LIST_ORDER_CREATED_DESC,
    EXECUTION_NAME_PREFIX,
    RUN_ID_PATTERN,
)

if TYPE_CHECKING:
    from deeporigin.platform.client import DeepOriginClient

__all__ = [
    "EXECUTION_STEPS",
    "EXECUTION_STEP_DOCK",
    "EXECUTION_STEP_ENUM",
    "EXECUTION_STEP_SEARCH",
    "cancelled_after_an_unfinished_confirm",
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
_MAX_PAGES = 1000

# What a stop of the listing says about the money. The listing is read at the
# start of a call, between the rounds of a run that docks, and after a round was
# confirmed, so the stop can come after executions of the run were confirmed:
# those are not undone, and saying that nothing was confirmed would be false.
_LISTING_BLIND = (
    "so nothing more is started or confirmed. Executions confirmed before this "
    "point keep running and are billed."
)
_LIST_ORDER = EXECUTION_LIST_ORDER_CREATED_DESC
"""The order every page of a listing is asked for, so that rows cannot move."""
_COUNT = "count"
_EXECUTION_ID_FIELD = "executionId"
_BILLING_FIELD = "billingTransaction"

_CREATED = "Created"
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
_UNFINISHED_CONFIRM_CODE = "CancelledStaleClaim"
_UNNAMED_CHECK = "unknown"
_UNKNOWN_STATE = "unknown"

_TEXT = "object"
_NAME = "name"
_EXECUTION_ID = "execution_id"
_STATUS = "status"
_CREATED_AT = "created_at"
_STARTED_AT = "started_at"
_STARTED_KNOWN = "started_known"
_CONFIRMED = "confirmed"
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
    _CONFIRMED: "bool",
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

    Only the first 8 characters of a run id are carried by what the user sees:
    the execution names, the names of the ligands a run registers and the tag
    of the run. Two run ids of one project must therefore differ within those
    8 characters, or the runs are told apart by their own bookkeeping but not
    by anything a person or a name lookup reads. A ``str(uuid.uuid4())`` per
    run gives that; a shared prefix such as ``analogue-a`` and ``analogue-b``
    does not.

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
        value for a NumPy scalar or array (so ``numpy.int64(3)`` hashes as
        ``3``), the value of an enum member, the ISO form of a date or a time,
        a path in its POSIX form (so one path hashes alike on every system)
        and the text of a UUID.

    Raises:
        TypeError: For anything else, because its text is not its content: an
            object with the default representation carries the address it
            happened to have, and one with a summary representation hides the
            content that tells two of them apart. Either would make a step
            adopt an execution built with other inputs, or never find its own.
    """
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, set | frozenset):
        return sorted(value, key=str)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, datetime | date | time):
        return value.isoformat()
    if isinstance(value, PurePath):
        return value.as_posix()
    if isinstance(value, UUID):
        return str(value)
    raise TypeError(
        f"a step's inputs cannot hold a value of type {type(value).__name__!r}: "
        "its text is not its content, so two different values could be given "
        "the same name and one value two names. Pass what defines the step as "
        "text, numbers, booleans, None, lists, mappings, sets, NumPy values, "
        "enum members, dates, paths or UUIDs."
    )


def param_hash(params: Mapping[str, Any]) -> str:
    """Return a short hash of the inputs that define a step.

    The hash is the first 6 hex characters of the SHA-1 of the parameters as
    JSON with sorted keys and no spaces, so the same mapping in another key
    order gives the same hash and any changed value gives another one. Besides
    the JSON types it holds sets (as sorted lists), mappings, NumPy values (as
    their plain Python equivalents), enum members (as their values), dates and
    times (ISO), paths (in their POSIX form) and UUIDs (as text). A value of
    any other type is refused rather than written as text,
    because the text of an object is not its content.

    Args:
        params: The inputs that define the step.

    Returns:
        Six lower-case hexadecimal characters.

    Raises:
        TypeError: If a value is of a type whose text does not stand for its
            content (a structure object, a frame, a series, an arbitrary
            object).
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
    site label, or a docking batch such as ``r0-s3`` and ``r0-s3-01``). Two run
    ids that share their first 8 characters build the same names, which is why
    the ids of one project must differ there (see :func:`validate_run_id`).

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
        _CONFIRMED: bool(dto.get(_BILLING_FIELD)),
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
    timestamp; a row without a readable one goes last. The rows are taken by
    position, so a frame whose index labels repeat (one built by concatenating
    frames, or from rows that each kept their own label) is ordered and not
    multiplied.

    Args:
        frame: Executions with ``created_at`` and ``execution_id`` columns.

    Returns:
        The rows in order, with a fresh integer index.
    """
    rows = frame.reset_index(drop=True)
    stamps = pd.to_datetime(
        rows[_CREATED_AT], utc=True, errors="coerce", format="ISO8601"
    )
    order = (
        rows.assign(_stamp=stamps)
        .sort_values(["_stamp", _EXECUTION_ID], kind="stable", na_position="last")
        .index
    )
    return rows.loc[order].reset_index(drop=True)


def _page_rows(response: Any) -> tuple[list[Mapping[str, Any]], int | None]:
    """Read one page of a listing, or stop when the page cannot be trusted.

    An empty list is a page: nothing more exists. Anything that is not a mapping
    with a list as ``data`` is not a page at all, and reading it as "nothing
    exists" would make a run miss its own executions and so miscount what it
    has spent.

    Args:
        response: What one ``client.executions.list`` call returned.

    Returns:
        The rows of the page that are mappings, and the number of executions the
        platform counts for the filter (``None`` when it gave no usable count:
        a missing one, a boolean, or text).

    Raises:
        StageError: If the answer is not a mapping with a list as ``data``.
    """
    data = response.get("data") if isinstance(response, Mapping) else None
    if not isinstance(data, list):
        raise StageError(
            "The platform's list of executions did not come back as a list "
            f"(it answered with {type(response).__name__}"
            f"{'' if data is None else ', data being ' + type(data).__name__}). "
            "A run that cannot see its executions cannot count what it has "
            "spent, " + _LISTING_BLIND,
            fix="Call again with the same run id once the listing answers.",
        )
    count = response.get(_COUNT)
    known = isinstance(count, int) and not isinstance(count, bool)
    return [row for row in data if isinstance(row, Mapping)], (count if known else None)


def _distinct(rows: list[Mapping[str, Any]]) -> int:
    """Count the executions of a merged listing, a repeated row once.

    Args:
        rows: The rows read so far, pages merged.

    Returns:
        The number of distinct execution ids, plus one for every row that
        carries no id (such a row cannot be told from a repeat of another, so
        dropping it would be reading a listing as shorter than it is).
    """
    ids = {
        row.get(_EXECUTION_ID_FIELD)
        for row in rows
        if row.get(_EXECUTION_ID_FIELD) is not None
    }
    return len(ids) + sum(1 for row in rows if row.get(_EXECUTION_ID_FIELD) is None)


def _short_listing(seen: int, count: int) -> StageError:
    """Build the error for a listing that ends before the platform's own count.

    Args:
        seen: The executions the listing served, a repeated row counted once.
        count: The executions the platform says exist for the filter.

    Returns:
        The error to raise.
    """
    return StageError(
        f"The platform's list of executions holds {seen} of the {count} "
        "executions it counts: its pages ran out before its own count was "
        "reached. A run that cannot see all of its executions cannot count "
        "what it has spent, " + _LISTING_BLIND,
        fix=(
            "Call again with the same run id; if this repeats, the platform is "
            "serving fewer executions than it counts."
        ),
    )


def _list_pages(client: DeepOriginClient, **filters: Any) -> list[Mapping[str, Any]]:
    """Read every page of an executions listing.

    The pages are asked for in an explicit order, so that a row whose data
    changes between two requests does not move from one page to another. A row
    created in the meantime still shifts the later pages by one, and two rows
    created in the same millisecond have no fixed order between them: either
    shows as a listing that falls short of the platform's count, which stops the
    call. What came back is counted by distinct execution id, so that a row
    served twice can no longer stand in for one that was never served, and a
    listing that ends before the platform's own count is refused instead of
    being read as a shorter one.

    Args:
        client: A client of the platform.
        **filters: The filters of the listing (``session``, ``project_id`` and
            ``created_after``), as :meth:`executions.list` takes them.

    Returns:
        The rows of every page, in the order they were served.

    Raises:
        StageError: If a page is not a mapping with a list as ``data``, if the
            pages end before the platform's own count is reached, or if the
            listing does not end within :data:`_MAX_PAGES` pages.
    """
    rows: list[Mapping[str, Any]] = []
    seen = 0
    for page in range(_MAX_PAGES):
        data, count = _page_rows(
            client.executions.list(
                page=page, page_size=_PAGE_SIZE, order=_LIST_ORDER, **filters
            )
        )
        rows.extend(data)
        before, seen = seen, _distinct(rows)
        if count is not None and seen >= count:
            return rows
        if seen == before:  # the page brought nothing the earlier pages had not
            if count is None:
                return rows
            raise _short_listing(seen, count)
        if count is None and len(data) < _PAGE_SIZE:
            return rows
    raise StageError(
        f"The platform's list of executions did not end within {_MAX_PAGES} "
        f"pages of {_PAGE_SIZE} ({seen} executions so far). A run that cannot "
        "see all of its executions cannot count what it has spent, " + _LISTING_BLIND,
        fix=(
            "Call again with the same run id; if this repeats, the run holds "
            "more executions than one listing can read."
        ),
    )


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


def _is_a_run_of_its_own(record: Mapping[str, Any], project_id: str) -> bool:
    """Return whether a parsed row can stand for a run of the project on its own.

    Args:
        record: A row from :func:`_record`.
        project_id: The project that was listed.

    Returns:
        ``True`` when the row carries a session that its own name agrees with,
        under the rules :func:`_belongs_to` applies to a known run id. A row
        with no session, or one wearing another run's name, belongs to no run.
    """
    session = record[_SESSION]
    if not isinstance(session, str) or not session:
        return False
    return _belongs_to(record, run_id=session, project_id=project_id)


def _own_rows(
    rows: list[Mapping[str, Any]], keep: Callable[[dict[str, Any]], bool]
) -> list[dict[str, Any]]:
    """Parse the rows of a listing, keep the wanted ones and drop the repeats.

    Args:
        rows: The listed executions, pages merged.
        keep: Whether a parsed row is wanted.

    Returns:
        One record per wanted execution, in the order of the listing. An
        execution the listing served twice is kept once; a row that carries no
        execution id cannot be told from a repeat and is always kept.
    """
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for dto in rows:
        record = _record(dto)
        if record is None or not keep(record):
            continue
        execution_id = record[_EXECUTION_ID]
        if execution_id is not None:
            if execution_id in seen:
                continue
            seen.add(execution_id)
        records.append(record)
    return records


def list_run_executions(
    client: DeepOriginClient, *, run_id: str, project_id: str
) -> pd.DataFrame:
    """List the executions a run has created, oldest first.

    The listing is read page by page, in an explicit order, until the platform
    has served every execution it counts for the run (one request per 1000
    executions). The platform filters by session, but a row is only kept when it
    also says so itself: its own ``session`` is the run id, its name parses as
    one of ours with the run's first 8 characters, and it is not recorded under
    another project. A row that carries no project at all is kept, since the
    platform filtered the listing by project itself. An execution that merely
    looks like ours, or that has no session, is therefore never returned and
    never adopted. An execution that the paged listing served twice is kept
    once. A page that is not a list, or a listing that ends before the
    platform's own count, stops the call instead of being read as a shorter
    listing.

    Args:
        client: A client of the platform.
        run_id: The run id (see :func:`validate_run_id`).
        project_id: The project the run works in.

    Returns:
        A frame sorted by ``(created_at, execution_id)`` with the columns
        ``name``, ``execution_id``, ``status``, ``created_at`` (the platform's
        ISO string), ``started_at`` (the platform's ``startedAt``, or ``None``),
        ``started_known`` (``True`` when the listing carries the ``startedAt``
        key at all, whatever its value), ``confirmed`` (``True`` when the
        listing carries a billing transaction, so the quote was confirmed),
        ``quote`` (the quoted total as a float, NaN when there is none),
        ``step``, ``index``, ``hash``, ``status_reason`` (the platform's value
        as given: a dictionary, a string or ``None``) and ``tool_key``.

    Raises:
        ValueError: If ``run_id`` has the wrong format.
        StageError: If a page of the platform's answer is not a list of
            executions, or the listing ends before the platform's own count.
    """
    validate_run_id(run_id)
    rows = _list_pages(client, session=run_id, project_id=project_id)
    records = _own_rows(
        rows, lambda record: _belongs_to(record, run_id=run_id, project_id=project_id)
    )
    logger.debug("run %s: %d executions of the run listed", run_id[:8], len(records))
    return order_executions(_frame(records, _RECORD_DTYPES))[list(_EXECUTION_DTYPES)]


def _started(row: Mapping[str, Any]) -> bool:
    """Return whether the platform shows that an execution started.

    Args:
        row: An execution row with ``started_at``.

    Returns:
        ``True`` when the listing carried a ``startedAt`` that is not empty. A
        listing may carry no ``startedAt`` key (as the recorded quote captures
        do) or a null one; either way the row did not start, and a missing key
        is read as a null.
    """
    return not _is_missing(row[_STARTED_AT])


def _flag(row: Mapping[str, Any] | pd.Series, column: str) -> bool:
    """Read a boolean column of a row that may have been built by hand.

    Args:
        row: An execution row, as a mapping or a frame row.
        column: The column to read.

    Returns:
        The value as a boolean, ``False`` when the row does not carry it.
    """
    value = row[column] if column in row else False
    return not _is_missing(value) and bool(value)


def cancelled_after_an_unfinished_confirm(row: Mapping[str, Any] | pd.Series) -> bool:
    """Return whether the platform cancelled an execution whose confirmation never finished.

    When the process that was confirming an execution dies, the execution is
    left claimed and never starts. The platform closes such an execution when it
    is cancelled, and says so in its status reason, because it cannot tell
    whether the organization was charged before the process died: the
    execution shows no billing transaction either way, so the listing cannot
    prove that nothing was billed.

    Args:
        row: An execution row with ``status``, as a mapping or a frame row. Its
            ``status_reason`` is read when it carries one.

    Returns:
        ``True`` for a ``Cancelled`` execution whose status reason is that one;
        ``False`` for anything else, including a row with no status reason.
    """
    if row[_STATUS] != _CANCELLED or _STATUS_REASON not in row:
        return False
    reason = row[_STATUS_REASON]
    return (
        isinstance(reason, Mapping) and reason.get("code") == _UNFINISHED_CONFIRM_CODE
    )


def counts_toward_cost(row: Mapping[str, Any] | pd.Series) -> bool:
    """Return whether the quote of a docking execution counts as committed cost.

    A quote counts once it was confirmed, so a status that never left the quote
    (``Quoted``, ``FailedQuotation`` or ``InsufficientFunds``) does not. A
    ``Cancelled`` execution counts only when the listing shows that it ran (a
    ``startedAt``) or that it was confirmed (a billing transaction), or when the
    platform cancelled it because its confirmation never finished (see
    :func:`cancelled_after_an_unfinished_confirm`): nothing shows whether the
    organization was charged then, so it is counted as charged. One that shows
    none of these is a quote that was cancelled before it ran, which costs
    nothing: a listing may carry no ``startedAt`` key (as the recorded quote
    captures do) or a null one, and either way the row did not start.

    Args:
        row: An execution row with ``status``, ``started_at`` and, when it was
            built from a listing, ``confirmed``.

    Returns:
        ``True`` when the quote is part of the committed cost.
    """
    status = row[_STATUS]
    if status in _NOT_COMMITTED:
        return False
    if status == _CANCELLED:
        return (
            _started(row)
            or _flag(row, _CONFIRMED)
            or cancelled_after_an_unfinished_confirm(row)
        )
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
        _RUN8_COLUMN: session[:_RUN8_LENGTH],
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

    The listing is read page by page, with no session filter. Executions whose
    name is one of ours are grouped by their session, which is the run id: this
    is how a run id that was not written down can be found again. A row is kept
    under the same rules as :func:`list_run_executions` applies to one run: its
    session must be the run id its name carries the first 8 characters of, and
    it must not be recorded under another project; an execution the listing
    served twice is counted once. An execution that has no session, or that
    wears another run's name, cannot be assigned to a run and is left out.
    Nothing is created or cancelled.

    Args:
        client: A client of the platform.
        project_id: The project to look in.
        created_after: Only executions created after this instant, as a
            timezone-aware ``datetime`` or an ISO string. All of them when
            ``None``. Every figure of a run is then that of the executions
            inside the window only: a run that began before the bound reports
            fewer executions, a later ``first_created`` and a committed cost
            below what it has really spent.

    Returns:
        One row per run, oldest first: ``run_id`` (the session), ``run8`` (the
        first 8 characters of the run id, as the names carry them),
        ``n_executions``, ``first_created`` (the platform's ISO string of the
        oldest execution), ``states`` (a dictionary from status to number of
        executions), ``committed_cost`` (the quotes of the docking executions
        that were confirmed, see :func:`counts_toward_cost`) and ``n_docking``.

    Raises:
        ValueError: If ``created_after`` is neither a ``datetime``, a string nor
            ``None`` (a plain date is refused: say at which time of the day it
            starts). Nothing was requested.
        StageError: If a page of the platform's answer is not a list of
            executions, or the listing ends before the platform's own count.
    """
    if created_after is not None and not isinstance(created_after, str | datetime):
        raise ValueError(
            "created_after must be a datetime, an ISO string or None, got "
            f"{created_after!r}"
        )
    rows = _list_pages(client, project_id=project_id, created_after=created_after)
    records = _own_rows(rows, lambda record: _is_a_run_of_its_own(record, project_id))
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


def _is_dead_attempt(row: Mapping[str, Any]) -> bool:
    """Return whether an execution is an attempt that left nothing behind.

    Args:
        row: An execution row.

    Returns:
        ``True`` for an execution that no call can adopt and that cost nothing:
        one the tool rejected at create time, one whose quote failed or could
        not be paid for, and one that was cancelled without ever running or
        being confirmed. A ``Quoted`` execution is not one of them: its quote is
        still there to confirm. Nor is one the platform cancelled because its
        confirmation never finished: it may have been charged.
    """
    status = row[_STATUS]
    if status == _FAILED:
        return is_create_rejection(row[_STATUS_REASON])
    if status == _CANCELLED:
        return (
            not _started(row)
            and not _flag(row, _CONFIRMED)
            and not cancelled_after_an_unfinished_confirm(row)
        )
    return status in (_FAILED_QUOTATION, _INSUFFICIENT_FUNDS)


def _never_quoted(row: pd.Series) -> bool:
    """Return whether an execution was never quoted, so it can hide no spending.

    Two kinds are: one the platform rejected when it was created, which is
    stored as ``Failed`` before any quote exists, and one that is still
    ``Created`` with no billing transaction shown, which is taken not to have
    been quoted yet (a confirm that is in flight looks the same for a moment).
    Both cost nothing, so a missing quote on them is no sign of hidden spending.

    The rejection reason alone is not enough: how the platform stores a
    rejected execution has not been seen in a run against it, so a row that
    carries that reason but is not failed, or has a quote, is treated as quoted
    rather than as free.

    Args:
        row: An execution row, with or without the ``status_reason`` and
            ``confirmed`` columns.

    Returns:
        ``True`` when the execution has no quote to read because it never had one.
    """
    if (
        _STATUS_REASON in row.index
        and is_create_rejection(row[_STATUS_REASON])
        and row[_STATUS] == _FAILED
        and bool(pd.isna(row[_QUOTE]) if _QUOTE in row.index else True)
    ):
        return True
    if row[_STATUS] != _CREATED:
        return False
    confirmed = row[_CONFIRMED] if _CONFIRMED in row.index else False
    return not (bool(confirmed) and not bool(pd.isna(confirmed)))


def _awaiting_quote(row: pd.Series) -> bool:
    """Return whether the platform has not quoted an execution yet.

    An execution is stored as ``Created`` before the tool's input checks run and
    the quote is made, so a listing made right after a create whose answer was
    lost can show one with no quote yet. An execution that was confirmed shows
    ``Created`` too while its confirmation is carried out, but it has its quote.

    Args:
        row: An execution row of the run's listing, with the ``quote`` column
            and, when it has them, the ``status_reason`` and ``confirmed`` columns.

    Returns:
        ``True`` for a ``Created`` execution with no quote and no billing
        transaction: nothing was confirmed for it and it is not running.
    """
    return (
        row[_STATUS] == _CREATED and bool(pd.isna(row[_QUOTE])) and _never_quoted(row)
    )


def _proceeding_rank(row: pd.Series) -> int:
    """Rank an execution by how near it is to being paid for.

    ``Created`` does not say whether anything was paid: a confirmed execution
    shows it while its confirmation is carried out, and so does one that the
    platform has not quoted yet.

    Args:
        row: An execution row of the run's listing.

    Returns:
        ``0`` for an execution whose quote was confirmed, ``1`` for one that is
        only a quote, ``2`` for one the platform has not quoted yet, which has
        nothing to confirm.
    """
    if row[_STATUS] == _QUOTED:
        return 1
    return 2 if _awaiting_quote(row) else 0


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

    - Of the matches with this hash whose status is not ``Failed``,
      ``Cancelled``, ``FailedQuotation`` or ``InsufficientFunds``, the OLDEST
      one whose quote was confirmed is adopted; when none was confirmed, the
      OLDEST one that is a quote (``Quoted``); and when there is none of those
      either, the OLDEST one the platform has not quoted yet (``Created`` with
      no quote and no billing transaction), which has nothing to confirm and may
      never be quoted. A quote that is only parked is never preferred to a twin
      that is already paid for, whatever else the position holds, so that a call
      that meets a twin another call confirmed does not confirm its own older
      quote and pay for the position twice; and an execution that was not quoted
      yet is never preferred to a quote that can be confirmed.
    - With ``adopt_failed`` and no such match, a ``Failed`` match is returned
      for reading back (never re-creating it), except one that is a create-time
      rejection, which holds no result. A ``Cancelled`` match is returned only
      when the listing proves that it started (a ``started_at``); one that
      never started (for example a quote that was cancelled),
      ``FailedQuotation`` and ``InsufficientFunds`` are ignored.
    - If nothing is adopted and at least one match with another hash is still
      worth something to the run (it can be adopted, or its quote was
      confirmed), the inputs changed since the run id was first used:
      :class:`RunMismatchError`. A dead attempt of this very hash does not
      excuse it: a run that docked under other inputs, was called again with
      the ones it has now and found only cancelled quotes of its own, would
      otherwise create the step again and pay a second time for what the other
      inputs already paid for.
    - If every match with another hash is a dead attempt (one the tool
      rejected at create time, a quote that failed or could not be paid for, or
      one cancelled before it ran and not because its confirmation never
      finished), there is nothing to protect: ``None``, and
      the caller creates the step with the inputs it has now. This is how a
      step whose inputs the tool refused is corrected without a new run id.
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
        RunMismatchError: If nothing of this hash can be adopted and at least
            one execution of the step under another hash is still worth
            something to the run.
    """
    if rows.empty:
        return None
    matches = rows[(rows[_STEP] == step) & (rows[_INDEX] == index)]
    if matches.empty:
        return None
    same = order_executions(matches[matches[_HASH_COLUMN] == hash])
    live = same[~same[_STATUS].isin(_NEVER_ADOPTED)]
    if not live.empty:
        ranks = [_proceeding_rank(row) for _, row in live.iterrows()]
        return live.iloc[ranks.index(min(ranks))]
    if adopt_failed:
        for _, row in same.iterrows():
            if _adoptable_failure(row):
                return row
    other = matches[matches[_HASH_COLUMN] != hash]
    if not all(_is_dead_attempt(row) for _, row in other.iterrows()):
        raise RunMismatchError(
            f"step {step!r} ({index!r}) already exists in this run with other "
            "inputs: the inputs changed since this run id was first used.",
            stage=step,
            step=step,
            index=index,
        )
    if same.empty:
        logger.debug(
            "step %s (%s): %d dead attempt(s) under other inputs, creating it again",
            step,
            index,
            len(other),
        )
    return None
