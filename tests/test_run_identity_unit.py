"""Unit tests for the names, listing and adoption rules of a candidate run's executions."""

from __future__ import annotations

import datetime
import enum
import hashlib
import inspect
import itertools
import json
import logging
import pathlib
import random
import re
from types import MappingProxyType, SimpleNamespace
from typing import Any
import uuid

import numpy as np
import pandas as pd
import pytest

from deeporigin.drug_discovery import run_identity
from deeporigin.drug_discovery.run_identity import (
    EXECUTION_STEP_DOCK,
    EXECUTION_STEP_ENUM,
    EXECUTION_STEP_SEARCH,
    EXECUTION_STEPS,
    cancelled_after_an_unfinished_confirm,
    committed_cost,
    counts_toward_cost,
    execution_name,
    is_create_rejection,
    list_run_executions,
    list_runs,
    order_executions,
    param_hash,
    parse_execution_name,
    rejection_check_names,
    select_execution,
    validate_run_id,
)
from deeporigin.exceptions import RunMismatchError, StageError, WorkflowError
from deeporigin.platform.executions import Executions
from deeporigin.utils.constants import EXECUTION_NAME_PREFIX, RUN_ID_PATTERN

RUN_ID = "abcd1234-5678-4abc-8def-000000000001"
OTHER_RUN_ID = "wxyz9876-5432-4abc-8def-000000000002"
PROJECT = "09PROJECTXXXX"
OTHER_PROJECT = "09OTHERPROJEC"
INDEX = "r0-s1"
PARAMS = {"ligands": ["a", "b"], "round": 0}
HASH = param_hash(PARAMS)

COMPLETED = "Completed"
RUNNING = "Running"
QUOTED = "Quoted"
FAILED = "Failed"
CANCELLED = "Cancelled"
FAILED_QUOTATION = "FailedQuotation"
INSUFFICIENT_FUNDS = "InsufficientFunds"
NEVER_ADOPTED = (FAILED, CANCELLED, FAILED_QUOTATION, INSUFFICIENT_FUNDS)

T0 = "2026-01-01T10:00:00.000Z"
T1 = "2026-01-01T10:00:01.000Z"
T2 = "2026-01-01T10:00:02.000Z"
STARTED = "2026-01-01T10:05:00.000Z"

UNFINISHED_CONFIRM = {
    "code": "CancelledStaleClaim",
    "message": "Cancelled a Created execution whose confirm claim went stale.",
    "detail": {
        "confirmClaimedAt": "2026-01-01T10:00:00.000Z",
        "billingTransactionRecorded": False,
    },
}
"""The status reason of an execution the platform cancelled because its confirmation never finished."""

REJECTION = {
    "code": "SubmissionFailed",
    "message": "the inputs were rejected",
    "detail": [{"title": "Ligand Smiles Embed", "check_name": "ligand_smiles_embed"}],
}


class Flavour(enum.Enum):
    """An enumeration a caller might pass as a step input."""

    ONE = "one"
    TWO = "two"


ABSENT = object()
"""Marks a field the listing does not carry at all (as opposed to one that is null)."""
_IDS = itertools.count(1)


def make_dto(
    *,
    run_id: str = RUN_ID,
    step: str = EXECUTION_STEP_DOCK,
    index: str = INDEX,
    params: dict[str, Any] | None = None,
    status: str = COMPLETED,
    created: str = T0,
    execution_id: str | None = None,
    session: Any = RUN_ID,
    started: Any = ABSENT,
    reason: Any = None,
    quote: float | None = None,
    project: Any = PROJECT,
    name: Any = ABSENT,
    billing: Any = ABSENT,
) -> dict[str, Any]:
    """Return an execution as the platform lists it (fields are left out on request)."""
    dto: dict[str, Any] = {
        "name": execution_name(
            run_id, step, index, PARAMS if params is None else params
        )
        if name is ABSENT
        else name,
        "executionId": execution_id or f"exec-{next(_IDS):04d}",
        "status": status,
        "createdAt": created,
        "statusReason": reason,
        "tool": {"key": "deeporigin.example-tool", "version": "1.0.0"},
    }
    if quote is not None:
        dto["quotationResult"] = {
            "successfulQuotations": [{"priceTotal": quote}],
            "failedQuotations": [],
        }
    for key, value in (
        ("session", session),
        ("startedAt", started),
        ("projectId", project),
        ("billingTransaction", billing),
    ):
        if value is not ABSENT:
            dto[key] = value
    return dto


def distinct_executions(rows: list[Any]) -> int:
    """Count the executions a listing holds, as the platform counts them.

    A row the listing serves twice is one execution, and a row without an id
    cannot be told from a repeat, so it counts on its own.
    """
    with_id = {
        row["executionId"]
        for row in rows
        if isinstance(row, dict) and row.get("executionId") is not None
    }
    without_id = [
        row for row in rows if isinstance(row, dict) and row.get("executionId") is None
    ]
    return len(with_id) + len(without_id)


class FakeExecutions:
    """Records every list call and answers with the rows it was given."""

    def __init__(self, rows: list[Any]) -> None:
        """Keep ``rows`` for the answers."""
        self.rows = rows
        self.calls: list[dict[str, Any]] = []

    def list(self, **kwargs: Any) -> dict[str, Any]:
        """Record the call and return the rows in the shape of the SDK."""
        self.calls.append(kwargs)
        return {"data": list(self.rows), "count": distinct_executions(self.rows)}


class FakeClient:
    """A client that can list executions and nothing else."""

    def __init__(self, rows: list[Any]) -> None:
        """Build the executions endpoint over ``rows``."""
        self.executions = FakeExecutions(rows)


def frame(*dtos: dict[str, Any]) -> pd.DataFrame:
    """List the executions of the run from a fake platform that holds ``dtos``."""
    return list_run_executions(
        FakeClient(list(dtos)), run_id=RUN_ID, project_id=PROJECT
    )


def pick(rows: pd.DataFrame, **kwargs: Any) -> pd.Series | None:
    """Select the execution of the default step, index and hash."""
    return select_execution(
        rows, step=EXECUTION_STEP_DOCK, index=INDEX, hash=HASH, **kwargs
    )


def ids_of(rows: pd.DataFrame) -> list[str]:
    """Return the execution ids of ``rows`` in order."""
    return rows["execution_id"].tolist()


# -- run id ---------------------------------------------------------------------


def test_run_id_format() -> None:
    """Eight to 64 characters with an alphanumeric start are accepted unchanged."""
    for good in (
        str(uuid.uuid4()),
        "abc12345",
        "ABCdef99-a-b-c",
        "a1b2c3d4" + "-" * 56,
        "a1b2c3d4" + "x" * 56,
    ):
        assert validate_run_id(good) == good


@pytest.mark.parametrize(
    "bad",
    [
        "abc1234",
        "",
        "-bcd12345",
        "abc-1234",
        "abc 12345",
        "abcd1234 ",
        "abcd1234\n",
        "abcd1234_5678",
        "abcd1234" + "x" * 57,
        "abcd123é",
        None,
        12345678,
    ],
)
def test_run_id_format_refusals(bad: Any) -> None:
    """A short id, one that starts with a separator, with spaces, too long or not text is refused."""
    with pytest.raises(ValueError, match="run_id"):
        validate_run_id(bad)


def test_the_run_id_pattern_refuses_a_trailing_newline_when_used_on_its_own() -> None:
    """The pattern is public: matched or searched without ``fullmatch`` it still ends at the end of the text."""
    assert re.match(RUN_ID_PATTERN, "abcd1234") is not None
    assert re.match(RUN_ID_PATTERN, "abcd1234\n") is None
    assert re.search(RUN_ID_PATTERN, "abcd1234\n") is None


# -- names, hashes, parsing -----------------------------------------------------


def test_name_round_trips_through_parse() -> None:
    """A built name reads back as the run's first 8 characters, step, index and hash."""
    for step, index in (
        (EXECUTION_STEP_SEARCH, "ecfp4"),
        (EXECUTION_STEP_SEARCH, "mcs"),
        (EXECUTION_STEP_ENUM, "s2"),
        (EXECUTION_STEP_DOCK, "r0-s3"),
        (EXECUTION_STEP_DOCK, "r0-s3-01"),
    ):
        name = execution_name(RUN_ID, step, index, PARAMS)

        assert name == f"{EXECUTION_NAME_PREFIX}:abcd1234:{step}:{index}:{HASH}"
        assert parse_execution_name(name) == ("abcd1234", step, index, HASH)


def test_name_stays_under_48_characters() -> None:
    """Even with the longest run id the documented indexes give short names."""
    longest = "a1b2c3d4" + "-" * 56
    for step, index in (
        (EXECUTION_STEP_SEARCH, "ecfp4"),
        (EXECUTION_STEP_ENUM, "s16"),
        (EXECUTION_STEP_DOCK, "r12-s999"),
        (EXECUTION_STEP_DOCK, "r3-s250-0101"),
    ):
        assert len(execution_name(longest, step, index, PARAMS)) < 48


@pytest.mark.parametrize(
    ("step", "index"),
    [
        ("annotate", INDEX),
        ("", INDEX),
        (EXECUTION_STEP_DOCK, ""),
        (EXECUTION_STEP_DOCK, "r0:s1"),
        (EXECUTION_STEP_DOCK, "r0 s1"),
        (EXECUTION_STEP_DOCK, "r0\ts1"),
        (EXECUTION_STEP_DOCK, " r0-s1"),
        (EXECUTION_STEP_DOCK, None),
    ],
)
def test_execution_name_refuses_a_bad_step_or_index(step: str, index: Any) -> None:
    """The step must be one of the three; the index not empty, with no colon or whitespace."""
    with pytest.raises(ValueError):
        execution_name(RUN_ID, step, index, PARAMS)


def test_execution_name_refuses_a_bad_run_id() -> None:
    """The run id is validated before a name is built."""
    with pytest.raises(ValueError, match="run_id"):
        execution_name("short", EXECUTION_STEP_DOCK, INDEX, PARAMS)


def test_name_is_deterministic_and_run_scoped() -> None:
    """The same inputs give one name; another run id or other inputs give another."""
    first = execution_name(RUN_ID, EXECUTION_STEP_DOCK, INDEX, PARAMS)

    assert first == execution_name(RUN_ID, EXECUTION_STEP_DOCK, INDEX, dict(PARAMS))
    assert first != execution_name(OTHER_RUN_ID, EXECUTION_STEP_DOCK, INDEX, PARAMS)
    assert first != execution_name(RUN_ID, EXECUTION_STEP_DOCK, "r0-s2", PARAMS)
    assert first != execution_name(RUN_ID, EXECUTION_STEP_DOCK, INDEX, {"round": 1})
    # Only the first 8 characters of the id are in the name.
    assert first == execution_name(
        RUN_ID[:8] + "-other-tail", EXECUTION_STEP_DOCK, INDEX, PARAMS
    )


def test_hash_changes_with_parameters_and_ignores_key_order() -> None:
    """The hash is the first 6 hex characters of the SHA-1 of canonical JSON."""
    base = {"hit": "CCO", "limit": 10, "nested": {"b": [1, 2], "a": None}}
    reordered = {"nested": {"a": None, "b": [1, 2]}, "limit": 10, "hit": "CCO"}
    canonical = json.dumps(base, sort_keys=True, default=str, separators=(",", ":"))

    assert param_hash(base) == param_hash(reordered)
    assert param_hash(base) == hashlib.sha1(canonical.encode()).hexdigest()[:6]
    assert len(param_hash(base)) == 6
    assert param_hash(base) == param_hash(base).lower()
    assert param_hash(base) != param_hash({**base, "limit": 11})
    assert param_hash(base) != param_hash({**base, "hit": "CCN"})
    assert param_hash(base) != param_hash({**base, "extra": 1})
    assert param_hash(base) != param_hash({**base, "nested": {"b": [2, 1], "a": None}})


def test_hash_and_name_are_pinned_across_versions() -> None:
    """Fixed inputs give fixed values, so a run resumed after an upgrade finds its executions."""
    assert param_hash({}) == "bf21a9"
    assert param_hash({"a": 1}) == "9f89c7"
    params = {"mode": "ecfp4", "limit": 10, "hit": "CCO"}
    assert param_hash(params) == "76022f"
    assert (
        execution_name(
            "0123abcd-ffff-4000-8000-0123456789ab", "search", "ecfp4", params
        )
        == "cw:0123abcd:search:ecfp4:76022f"
    )


def test_hash_is_stable_for_values_json_cannot_hold() -> None:
    """Sets are hashed as sorted lists and other mappings as dictionaries, whatever their order."""
    tags_a = {"tags": {"x", "y", "z"}, "frozen": frozenset({"q", "p"})}
    tags_b = {"frozen": frozenset({"p", "q"}), "tags": {"z", "y", "x"}}

    assert param_hash(tags_a) == param_hash(tags_b)
    assert param_hash({"inner": MappingProxyType({"b": 1, "a": 2})}) == param_hash(
        {"inner": MappingProxyType({"a": 2, "b": 1})}
    )
    assert param_hash(MappingProxyType({"b": 1, "a": 2})) == param_hash(
        {"a": 2, "b": 1}
    )
    assert param_hash(
        {"n": np.int64(3), "x": np.float64(1.5), "b": np.bool_(True)}
    ) == (param_hash({"n": 3, "x": 1.5, "b": True}))
    assert param_hash({"v": np.array([1, 2])}) == param_hash({"v": [1, 2]})
    assert param_hash({"v": np.int64(3)}) != param_hash({"v": 4})
    assert param_hash({"v": 1.5}) != param_hash({"v": 2.5})
    assert param_hash({"v": uuid.UUID(int=1)}) == param_hash(
        {"v": "00000000-0000-0000-0000-000000000001"}
    )
    assert param_hash({"v": pathlib.PurePosixPath("a/b")}) == param_hash({"v": "a/b"})
    assert param_hash({"v": pathlib.PureWindowsPath("a\\b")}) == param_hash(
        {"v": "a/b"}
    )
    assert param_hash({"v": datetime.date(2026, 1, 2)}) == param_hash(
        {"v": "2026-01-02"}
    )
    assert param_hash({"v": Flavour.ONE}) == param_hash({"v": "one"})


def test_parse_rejects_foreign_names() -> None:
    """A name is ours only if every field has the shape :func:`execution_name` gives."""
    good = execution_name(RUN_ID, EXECUTION_STEP_DOCK, INDEX, PARAMS)

    assert parse_execution_name(good) is not None
    for foreign in (
        None,
        123,
        "",
        "dock",
        "my own run",
        f"xx:abcd1234:dock:{INDEX}:{HASH}",
        f"CW:abcd1234:dock:{INDEX}:{HASH}",
        good + ":extra",
        f"cw:abcd1234:dock:{INDEX}",
        f"cw:abcd123:dock:{INDEX}:{HASH}",
        f"cw:abcd-234:dock:{INDEX}:{HASH}",
        f"cw:abcd1234:annotate:{INDEX}:{HASH}",
        f"cw:abcd1234:dock::{HASH}",
        f"cw:abcd1234:dock:r0 s1:{HASH}",
        f"cw:abcd1234:dock:{INDEX}:ABCDEF",
        f"cw:abcd1234:dock:{INDEX}:abcde",
        f"cw:abcd1234:dock:{INDEX}:abcdeg",
        f"cw:abcd12345:dock:{INDEX}:{HASH}",
        f"cw:abcd1234:dock:{INDEX}:{HASH}0",
        f"cw:abcd1234:dock:{INDEX}:{HASH}f",
    ):
        assert parse_execution_name(foreign) is None, foreign


# -- listing the executions of a run --------------------------------------------


def test_list_run_executions_filters_by_session_project_and_prefix() -> None:
    """One request, and only rows that say they belong to the run in the project are kept."""
    ours = make_dto(execution_id="ours")
    rows = [
        ours,
        make_dto(execution_id="other-session", session="another-session-id"),
        make_dto(execution_id="other-run", run_id=OTHER_RUN_ID, session=RUN_ID),
        make_dto(execution_id="plain-name", name="my own run"),
        make_dto(execution_id="no-name", name=None),
        make_dto(execution_id="other-project", project=OTHER_PROJECT),
        make_dto(execution_id="no-project-field", project=ABSENT),
        make_dto(execution_id="null-project", project=None),
        "not a mapping",
        None,
    ]
    client = FakeClient(rows)

    listed = list_run_executions(client, run_id=RUN_ID, project_id=PROJECT)

    assert client.executions.calls == [
        {
            "page": 0,
            "page_size": 1000,
            "order": "createdAt desc",
            "session": RUN_ID,
            "project_id": PROJECT,
        }
    ]
    assert sorted(ids_of(listed)) == ["no-project-field", "null-project", "ours"]


def test_foreign_execution_with_our_name_but_no_session_is_ignored() -> None:
    """An execution with the run's name but no session of its own is never returned."""
    rows = frame(
        make_dto(execution_id="unstamped", session=None),
        make_dto(execution_id="no-session-key", session=ABSENT),
        make_dto(execution_id="empty-session", session=""),
        make_dto(execution_id="stamped"),
    )

    assert ids_of(rows) == ["stamped"]


def test_list_run_executions_reports_started_known_and_started_at() -> None:
    """The start is reported apart from whether the listing carried it at all."""
    rows = frame(
        make_dto(execution_id="absent", created=T0, started=ABSENT),
        make_dto(execution_id="null", created=T1, started=None),
        make_dto(execution_id="set", created=T2, started=STARTED),
    ).set_index("execution_id")

    assert rows["started_known"].to_dict() == {
        "absent": False,
        "null": True,
        "set": True,
    }
    assert rows.loc["absent", "started_at"] is None
    assert rows.loc["null", "started_at"] is None
    assert rows.loc["set", "started_at"] == STARTED
    assert rows["started_known"].dtype == bool


def test_list_run_executions_orders_by_created_at_then_id() -> None:
    """Rows are ordered by the instant, not by the text of the timestamp."""
    rows = frame(
        make_dto(execution_id="e-b-tie", created="2026-01-01T10:00:05Z"),
        make_dto(execution_id="e-a-tie", created="2026-01-01T10:00:05Z"),
        make_dto(execution_id="e-offset", created="2026-01-01T12:00:03+02:00"),
        make_dto(execution_id="e-late-ms", created="2026-01-01T10:00:00.500Z"),
        make_dto(execution_id="e-whole", created="2026-01-01T10:00:00Z"),
        make_dto(execution_id="e-unreadable", created="not a time"),
        make_dto(execution_id="e-none", created=None),
    )

    # As text, ``...00.500Z`` sorts before ``...00Z``; as instants it is later.
    assert ids_of(rows)[:5] == [
        "e-whole",
        "e-late-ms",
        "e-offset",
        "e-a-tie",
        "e-b-tie",
    ]
    assert set(ids_of(rows)[5:]) == {"e-unreadable", "e-none"}
    assert list(rows.index) == list(range(len(rows)))


def test_list_run_executions_keeps_a_repeated_execution_once() -> None:
    """A row a paged listing returned twice is not counted twice."""
    once = make_dto(execution_id="dup", quote=100.0)

    rows = frame(once, dict(once), make_dto(execution_id="other"))

    assert sorted(ids_of(rows)) == ["dup", "other"]


def test_list_run_executions_keeps_rows_without_an_execution_id_last() -> None:
    """A row that carries no id cannot be told from a repeat, so none is dropped, and it sorts last."""
    anonymous = make_dto(execution_id="x", created=T0)
    del anonymous["executionId"]

    rows = frame(
        make_dto(execution_id="b", created=T0),
        anonymous,
        dict(anonymous),
        make_dto(execution_id="a", created=T0),
    )

    assert ids_of(rows) == ["a", "b", None, None]


def test_list_run_executions_columns_values_and_dtypes() -> None:
    """The documented columns carry the platform's values as given."""
    reason = dict(REJECTION)
    rows = frame(
        make_dto(
            execution_id="one",
            step=EXECUTION_STEP_SEARCH,
            index="ecfp4",
            status=FAILED,
            quote=250.0,
            reason=reason,
        ),
        make_dto(execution_id="two", created=T1),
    )

    assert list(rows.columns) == [
        "name",
        "execution_id",
        "status",
        "created_at",
        "started_at",
        "started_known",
        "confirmed",
        "quote",
        "step",
        "index",
        "hash",
        "status_reason",
        "tool_key",
    ]
    first, second = rows.iloc[0], rows.iloc[1]
    assert first["name"] == execution_name(
        RUN_ID, EXECUTION_STEP_SEARCH, "ecfp4", PARAMS
    )
    assert (first["step"], first["index"], first["hash"]) == (
        EXECUTION_STEP_SEARCH,
        "ecfp4",
        HASH,
    )
    assert first["status"] == FAILED
    assert first["created_at"] == T0
    assert first["quote"] == 250.0
    assert first["status_reason"] == reason
    assert first["tool_key"] == "deeporigin.example-tool"
    assert pd.isna(second["quote"])
    assert second["status_reason"] is None
    assert rows["quote"].dtype == "float64"
    assert rows["started_known"].dtype == bool
    for column in (
        "name",
        "execution_id",
        "status",
        "created_at",
        "started_at",
        "step",
    ):
        assert rows[column].dtype == object, column


def test_list_run_executions_reads_the_quote_defensively() -> None:
    """A quotation that cannot be read is NaN and does not stop the listing."""
    broken = make_dto(execution_id="broken")
    broken["quotationResult"] = "not a mapping"
    garbled = make_dto(execution_id="garbled", created=T1)
    garbled["quotationResult"] = {"successfulQuotations": [{"priceTotal": "n/a"}]}
    summed = make_dto(execution_id="summed", created=T2)
    summed["quotationResult"] = {
        "successfulQuotations": [{"priceTotal": 100.0}, {"priceTotal": 50.0}, "skip"]
    }

    rows = frame(broken, garbled, summed).set_index("execution_id")

    assert pd.isna(rows.loc["broken", "quote"])
    assert pd.isna(rows.loc["garbled", "quote"])
    assert rows.loc["summed", "quote"] == 150.0


def test_list_run_executions_empty_listing_keeps_the_columns() -> None:
    """With nothing to return the frame is empty but typed."""
    rows = list_run_executions(FakeClient([]), run_id=RUN_ID, project_id=PROJECT)

    assert rows.empty
    assert rows["quote"].dtype == "float64"
    assert rows["started_known"].dtype == bool
    assert "status_reason" in rows.columns
    assert pick(rows) is None


def test_list_run_executions_refuses_a_bad_run_id_before_any_request() -> None:
    """A malformed run id fails fast and nothing is requested."""
    client = FakeClient([])

    with pytest.raises(ValueError, match="run_id"):
        list_run_executions(client, run_id="short", project_id=PROJECT)

    assert client.executions.calls == []


def test_listing_never_logs_above_debug_and_needs_only_the_list_call(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Listing is read-only: the fake client has no other method, and nothing is logged above debug."""
    client = FakeClient([make_dto(), make_dto(name="my own run")])
    caplog.set_level(logging.DEBUG)

    list_run_executions(client, run_id=RUN_ID, project_id=PROJECT)
    list_runs(client, project_id=PROJECT)

    assert len(client.executions.calls) == 2
    assert [r for r in caplog.records if r.levelno > logging.DEBUG] == []
    assert [name for name in dir(client) if not name.startswith("_")] == ["executions"]
    assert [name for name in dir(client.executions) if not name.startswith("_")] == [
        "calls",
        "list",
        "rows",
    ]


# -- a listing that cannot be trusted ---------------------------------------------

UNUSABLE_ANSWERS = [
    pytest.param({}, id="empty-object"),
    pytest.param({"data": None}, id="data-none"),
    pytest.param({"data": "no"}, id="data-not-a-list"),
    pytest.param([], id="a-bare-list"),
    pytest.param(None, id="nothing"),
    pytest.param("no", id="text"),
]


class ScriptedExecutions:
    """A listing that answers whatever it was told to, whatever it is asked."""

    def __init__(self, answer: Any) -> None:
        """Keep the ``answer`` to give."""
        self.answer = answer

    def list(self, **kwargs: Any) -> Any:
        """Return the answer."""
        return self.answer


class ScriptedClient:
    """A client whose executions listing is a :class:`ScriptedExecutions`."""

    def __init__(self, answer: Any) -> None:
        """Build the endpoint over ``answer``."""
        self.executions = ScriptedExecutions(answer)


class CappedPlatform:
    """The transport of the real executions endpoint, with a page cap of its own.

    It serves at most ``cap`` rows of a page whatever page size is asked for, and
    reports how many executions exist in all, as the platform's list does.
    """

    org_key = "org"

    def __init__(self, rows: list[Any], cap: int, count: int | None = None) -> None:
        """Keep the rows, the cap and the count to report, and record requests."""
        self.rows = rows
        self.cap = cap
        self.count = len(rows) if count is None else count
        self.requests: list[dict[str, Any]] = []

    def get_json(
        self, path: str, params: dict[str, Any] | None = None, **_: Any
    ) -> Any:
        """Answer one page of the listing."""
        params = params or {}
        self.requests.append(dict(params))
        size = min(int(params.get("pageSize", self.cap)), self.cap)
        start = int(params.get("page", 0)) * size
        return {"data": self.rows[start : start + size], "count": self.count}


class PagingPlatform:
    """The transport of the real executions endpoint that serves scripted pages."""

    org_key = "org"

    def __init__(self, pages: list[list[Any]], count: int) -> None:
        """Keep the pages to serve and the count the platform reports."""
        self.pages = pages
        self.count = count
        self.requests: list[dict[str, Any]] = []

    def get_json(
        self, path: str, params: dict[str, Any] | None = None, **_: Any
    ) -> Any:
        """Answer the page that was asked for, empty past the last one."""
        params = params or {}
        self.requests.append(dict(params))
        page = int(params.get("page", 0))
        rows = self.pages[page] if page < len(self.pages) else []
        return {"data": rows, "count": self.count}


class PagesWithoutACount:
    """A listing that serves scripted pages and does not say how many executions exist."""

    def __init__(self, pages: list[list[Any]]) -> None:
        """Keep the pages to serve and a record of the pages asked for."""
        self.pages = pages
        self.asked: list[int] = []

    def list(self, **kwargs: Any) -> dict[str, Any]:
        """Serve the page that was asked for, empty past the last one."""
        page = int(kwargs.get("page", 0))
        self.asked.append(page)
        return {"data": self.pages[page] if page < len(self.pages) else []}


@pytest.mark.parametrize("answer", UNUSABLE_ANSWERS)
def test_an_unusable_listing_answer_stops_the_run_listing(answer: Any) -> None:
    """An answer that is not a list of executions is not read as "no executions"."""
    with pytest.raises(StageError, match="did not come back as a list") as caught:
        list_run_executions(ScriptedClient(answer), run_id=RUN_ID, project_id=PROJECT)

    assert "nothing more is started or confirmed" in str(caught.value)
    assert "nothing was started or confirmed" not in str(caught.value)
    assert "keep running and are billed" in str(caught.value)
    assert "same run id" in (caught.value.footer or "")


@pytest.mark.parametrize("answer", UNUSABLE_ANSWERS)
def test_an_unusable_listing_answer_stops_the_listing_of_runs(answer: Any) -> None:
    """Finding runs refuses such an answer too, instead of reporting a project with none."""
    with pytest.raises(StageError, match="did not come back as a list"):
        list_runs(ScriptedClient(answer), project_id=PROJECT)


def test_an_empty_list_is_a_listing() -> None:
    """``data`` as an empty list means there is nothing: no error, an empty frame."""
    client = ScriptedClient({"data": [], "count": 0})

    assert list_run_executions(client, run_id=RUN_ID, project_id=PROJECT).empty
    assert list_runs(client, project_id=PROJECT).empty


@pytest.mark.parametrize(
    "count", [None, 2, 1, True, "7"], ids=["absent", "equal", "smaller", "bool", "text"]
)
def test_a_count_that_the_rows_reach_or_that_says_nothing_is_accepted(
    count: Any,
) -> None:
    """Only a count above the number of rows received is a short listing."""
    answer: dict[str, Any] = {"data": [make_dto(), make_dto(execution_id="e-2")]}
    if count is not None:
        answer["count"] = count

    rows = list_run_executions(
        ScriptedClient(answer), run_id=RUN_ID, project_id=PROJECT
    )

    assert len(rows) == 2


def test_a_short_listing_stops_the_run_listing_and_the_listing_of_runs() -> None:
    """Fewer rows than the count is a platform that served a smaller page."""
    answer = {"data": [make_dto()], "count": 5}

    with pytest.raises(StageError, match=r"holds 1 of the 5 executions"):
        list_run_executions(ScriptedClient(answer), run_id=RUN_ID, project_id=PROJECT)
    with pytest.raises(StageError, match=r"holds 1 of the 5 executions"):
        list_runs(ScriptedClient(answer), project_id=PROJECT)


def test_a_platform_that_caps_the_page_below_the_page_size_asked_for_is_read_whole() -> (
    None
):
    """Five executions exist and the platform serves two a page: all five are read.

    The page size asked for is not a promise: the listing asks for the next page
    until the platform has served every execution it counts.
    """
    rows = [make_dto(execution_id=f"e-{i}", created=T0) for i in range(5)]
    platform = CappedPlatform(rows, cap=2)
    client = SimpleNamespace(executions=Executions(platform))  # type: ignore[arg-type]

    listed = list_run_executions(client, run_id=RUN_ID, project_id=PROJECT)

    assert sorted(ids_of(listed)) == [f"e-{i}" for i in range(5)]
    assert [request["page"] for request in platform.requests] == [0, 1, 2]
    assert platform.requests[0]["pageSize"] == 1000
    assert platform.requests[0]["order"] == "createdAt desc"


def test_a_platform_whose_pages_run_out_before_its_count_stops_the_listing() -> None:
    """Two executions are served for the three the platform counts: the run stops.

    A run that cannot see all of its executions cannot count what it has spent,
    so the missing one must not be read as "it does not exist".
    """
    rows = [make_dto(execution_id=f"e-{i}", created=T0) for i in range(2)]
    platform = CappedPlatform(rows, cap=2, count=3)
    client = SimpleNamespace(executions=Executions(platform))  # type: ignore[arg-type]

    with pytest.raises(StageError, match=r"holds 2 of the 3 executions") as caught:
        list_run_executions(client, run_id=RUN_ID, project_id=PROJECT)

    assert "nothing more is started or confirmed" in str(caught.value)
    assert "nothing was started or confirmed" not in str(caught.value)
    assert "keep running and are billed" in str(caught.value)
    assert "same run id" in (caught.value.footer or "")


def test_a_platform_that_serves_every_row_is_read_whole_through_the_real_helper() -> (
    None
):
    """With no cap below the page size, the real helper and the listing agree."""
    rows = [make_dto(execution_id=f"e-{i}", created=T0) for i in range(5)]
    platform = CappedPlatform(rows, cap=1000)
    client = SimpleNamespace(executions=Executions(platform))  # type: ignore[arg-type]

    listed = list_run_executions(client, run_id=RUN_ID, project_id=PROJECT)

    assert sorted(ids_of(listed)) == [f"e-{i}" for i in range(5)]


def test_a_listing_without_a_count_goes_on_past_a_page_that_is_full(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no count to reach, only a short page says the listing has ended.

    A page that holds exactly as many rows as were asked for may be followed by
    more, so it is not taken for the last one.
    """
    monkeypatch.setattr(run_identity, "_PAGE_SIZE", 3)
    rows = [make_dto(execution_id=f"e-{i}", created=T0) for i in range(7)]
    endpoint = PagesWithoutACount([rows[0:3], rows[3:6], rows[6:7]])
    client = SimpleNamespace(executions=endpoint)

    listed = list_run_executions(client, run_id=RUN_ID, project_id=PROJECT)

    assert sorted(ids_of(listed)) == sorted(f"e-{i}" for i in range(7))
    assert endpoint.asked == [0, 1, 2]


def test_a_listing_without_a_count_ends_on_the_page_that_brings_nothing_new(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the rows end exactly on a full page, the next page comes back empty.

    That empty page is what ends the listing, and it is the last page asked for.
    """
    monkeypatch.setattr(run_identity, "_PAGE_SIZE", 3)
    rows = [make_dto(execution_id=f"e-{i}", created=T0) for i in range(6)]
    endpoint = PagesWithoutACount([rows[0:3], rows[3:6]])
    client = SimpleNamespace(executions=endpoint)

    listed = list_run_executions(client, run_id=RUN_ID, project_id=PROJECT)

    assert len(listed) == 6
    assert endpoint.asked == [0, 1, 2]


def test_every_row_without_an_id_counts_once_towards_the_platforms_count() -> None:
    """Four rows are served for six counted, two of them without an id: that is short.

    A row with no id cannot be told from a repeat of another, so each is counted
    on its own, and only once: counting it twice would make the listing look as
    long as the count and hide the two executions that were not served.
    """
    rows: list[Any] = [
        make_dto(execution_id="e-1", created=T0),
        make_dto(execution_id="e-2", created=T0),
        {"name": "first without an id"},
        {"name": "second without an id"},
    ]
    platform = PagingPlatform([rows], count=6)
    client = SimpleNamespace(executions=Executions(platform))  # type: ignore[arg-type]

    with pytest.raises(StageError, match=r"holds 4 of the 6 executions"):
        list_run_executions(client, run_id=RUN_ID, project_id=PROJECT)


@pytest.mark.parametrize("session", [None, "", 7, ["a-list"], ABSENT])
def test_a_row_without_a_usable_session_is_no_run_of_its_own(session: Any) -> None:
    """No session, an empty one or one that is not text: the row belongs to no run.

    Its name is a run's name and everything else about it fits, so only the
    session keeps it out of the list of runs, and out of that run's cost.
    """
    stray = make_dto(
        execution_id="stray",
        session=session,
        status=COMPLETED,
        started=STARTED,
        quote=500.0,
        created=T0,
    )
    ours = make_dto(
        execution_id="ours", status=COMPLETED, started=STARTED, quote=100.0, created=T1
    )

    runs = list_runs(FakeClient([stray, ours]), project_id=PROJECT)

    assert runs["run_id"].tolist() == [RUN_ID]
    assert runs["n_executions"].tolist() == [1]
    assert runs["committed_cost"].tolist() == [100.0]


# -- choosing the execution to adopt --------------------------------------------


def test_select_adopts_oldest_live_match() -> None:
    """Of several live matches the oldest wins, whatever order the frame is in."""
    rows = frame(
        make_dto(execution_id="young", status=RUNNING, created=T2),
        make_dto(execution_id="failed-older", status=FAILED, created=T0),
        make_dto(execution_id="oldest", status=QUOTED, created=T1),
        make_dto(execution_id="middle", status=COMPLETED, created=T1),
    )

    chosen = pick(rows)

    assert isinstance(chosen, pd.Series)
    assert chosen["execution_id"] == "middle"  # same instant as "oldest": the lower id
    shuffled = rows.sample(frac=1.0, random_state=3).reset_index(drop=True)
    assert pick(shuffled)["execution_id"] == "middle"
    assert pick(rows.iloc[::-1])["execution_id"] == "middle"


def test_select_prefers_a_twin_that_was_confirmed_to_an_older_parked_quote() -> None:
    """A twin that is already paid for is adopted, so a parked quote is not confirmed beside it."""
    rows = frame(
        make_dto(execution_id="parked-older", status=QUOTED, created=T0),
        make_dto(execution_id="paid-younger", status=RUNNING, created=T2),
        make_dto(execution_id="parked-middle", status=QUOTED, created=T1),
    )

    for shuffled in (rows, rows.iloc[::-1], rows.sample(frac=1.0, random_state=5)):
        assert pick(shuffled)["execution_id"] == "paid-younger"


def test_select_takes_the_oldest_of_several_twins_that_were_confirmed() -> None:
    """Among twins that are all paid for the oldest is adopted, as before."""
    rows = frame(
        make_dto(execution_id="paid-later", status=COMPLETED, created=T2),
        make_dto(execution_id="parked", status=QUOTED, created=T0),
        make_dto(execution_id="paid-first", status=RUNNING, created=T1),
    )

    assert pick(rows)["execution_id"] == "paid-first"


def test_select_takes_the_oldest_of_several_parked_quotes_when_none_was_confirmed() -> (
    None
):
    """With no twin confirmed the oldest quote is the one, so every caller picks the same."""
    rows = frame(
        make_dto(execution_id="parked-later", status=QUOTED, created=T2),
        make_dto(execution_id="parked-first", status=QUOTED, created=T0),
        make_dto(execution_id="cancelled-older", status=CANCELLED, created=T0),
    )

    assert pick(rows)["execution_id"] == "parked-first"


@pytest.mark.parametrize(
    ("row", "never_quoted", "awaiting", "rank"),
    [
        ({"status": "Created", "quote": None}, True, True, 2),
        ({"status": "Created", "quote": None, "confirmed": False}, True, True, 2),
        (
            {"status": "Created", "quote": None, "confirmed": float("nan")},
            True,
            True,
            2,
        ),
        ({"status": "Created", "quote": None, "confirmed": True}, False, False, 0),
        ({"status": "Created", "quote": 4.0, "confirmed": True}, False, False, 0),
        ({"status": "Created", "quote": 4.0, "confirmed": False}, True, False, 0),
        ({"status": "Quoted", "quote": 4.0}, False, False, 1),
        ({"status": "Running", "quote": None, "confirmed": True}, False, False, 0),
        (
            {"status": "Failed", "quote": None, "status_reason": REJECTION},
            True,
            False,
            None,
        ),
    ],
    ids=[
        "created-without-a-quote",
        "created-without-a-quote-and-not-confirmed",
        "created-without-a-quote-with-an-empty-confirmed",
        "created-without-a-quote-but-confirmed",
        "created-with-a-quote-and-confirmed",
        "created-with-a-quote-and-not-confirmed",
        "quoted",
        "running",
        "rejected-at-create",
    ],
)
def test_the_states_of_a_row_that_are_not_paid_for_are_told_apart(
    row: dict, never_quoted: bool, awaiting: bool, rank: int | None
) -> None:
    """A row that was never quoted, one the platform has not quoted yet and the rank of a live row follow from its status, quote and confirmation."""
    series = pd.Series(row)

    assert run_identity._never_quoted(series) is never_quoted
    assert run_identity._awaiting_quote(series) is awaiting
    if rank is not None:
        assert run_identity._proceeding_rank(series) == rank


@pytest.mark.parametrize(
    ("row", "never_quoted"),
    [
        ({"status": "Failed", "quote": None, "status_reason": REJECTION}, True),
        ({"status": "Failed", "status_reason": REJECTION}, True),
        ({"status": "Failed", "quote": 4.0, "status_reason": REJECTION}, False),
        ({"status": "Running", "quote": None, "status_reason": REJECTION}, False),
        (
            {"status": "Failed", "quote": None, "status_reason": UNFINISHED_CONFIRM},
            False,
        ),
        ({"status": "Failed", "quote": None}, False),
    ],
    ids=[
        "failed-without-a-quote",
        "failed-without-the-quote-column",
        "failed-with-a-quote",
        "running",
        "failed-for-another-reason",
        "failed-without-a-reason",
    ],
)
def test_the_reason_of_a_rejection_alone_does_not_make_a_row_free(
    row: dict, never_quoted: bool
) -> None:
    """A row that carries the reason of a rejection is never quoted only when it is failed and has no quote."""
    assert run_identity._never_quoted(pd.Series(row)) is never_quoted


_TWIN_STATES: dict[str, dict[str, Any]] = {
    "confirmed": {"status": RUNNING, "quote": 5.0, "billing": {"id": "tx-1"}},
    "confirming": {"status": "Created", "quote": 5.0, "billing": {"id": "tx-2"}},
    "billed": {"status": "Created", "quote": None, "billing": {"id": "tx-3"}},
    "quote": {"status": QUOTED, "quote": 5.0},
    "unquoted": {"status": "Created", "quote": None},
}
"""Twins of one name in the states a listing can show: paid for, being confirmed (with its quote or without a readable one), only a quote, not quoted yet."""
_TWIN_RANK = {"confirmed": 0, "confirming": 0, "billed": 0, "quote": 1, "unquoted": 2}


@pytest.mark.parametrize("younger", _TWIN_STATES)
@pytest.mark.parametrize("older", _TWIN_STATES)
def test_select_adopts_the_twin_nearest_to_being_paid_for_and_the_oldest_of_equals(
    older: str, younger: str
) -> None:
    """``Created`` does not say whether anything was confirmed, so a row that has a quote or a billing transaction is told from one that has neither."""
    rows = frame(
        make_dto(execution_id="older", created=T0, **_TWIN_STATES[older]),
        make_dto(execution_id="younger", created=T1, **_TWIN_STATES[younger]),
    )
    want = "older" if _TWIN_RANK[older] <= _TWIN_RANK[younger] else "younger"

    assert pick(rows)["execution_id"] == want
    assert pick(rows, adopt_failed=True)["execution_id"] == want


def test_select_prefers_a_paid_twin_to_a_quote_to_one_not_quoted_yet_among_three() -> (
    None
):
    """The oldest of the three is the one the platform has not quoted yet, and it comes last."""
    rows = frame(
        make_dto(execution_id="unquoted", created=T0, **_TWIN_STATES["unquoted"]),
        make_dto(execution_id="quote", created=T1, **_TWIN_STATES["quote"]),
        make_dto(execution_id="paid", created=T2, **_TWIN_STATES["confirmed"]),
    )
    assert pick(rows)["execution_id"] == "paid"
    assert pick(rows.iloc[[0, 1]])["execution_id"] == "quote"
    assert pick(rows.iloc[[0]])["execution_id"] == "unquoted"


@pytest.mark.parametrize(
    "status", ["Quoted", "Created", "Queued", "Running", "Completed", "Succeeded"]
)
def test_select_adopts_every_status_that_is_not_a_failure(status: str) -> None:
    """Live and finished matches are adopted; only the four failure statuses are not."""
    rows = frame(make_dto(execution_id="only", status=status))

    assert pick(rows)["execution_id"] == "only"
    assert pick(rows, adopt_failed=True)["execution_id"] == "only"


def test_select_ignores_failed_and_cancelled_matches_for_free_steps() -> None:
    """Without ``adopt_failed`` a failed, cancelled or unquoted match is never returned."""
    rows = frame(
        *(
            make_dto(
                execution_id=f"e-{status}", status=status, created=T0, started=STARTED
            )
            for status in NEVER_ADOPTED
        )
    )

    assert pick(rows) is None
    assert pick(rows, adopt_failed=False) is None


def test_select_adopts_failed_docking_shard_read_only() -> None:
    """With ``adopt_failed`` a failed match is returned, behind any live one."""
    failed = make_dto(
        execution_id="failed", status=FAILED, reason="a pod died", created=T0
    )
    rows = frame(failed)

    assert pick(rows, adopt_failed=True)["execution_id"] == "failed"
    live = frame(failed, make_dto(execution_id="live", status=RUNNING, created=T2))
    assert pick(live, adopt_failed=True)["execution_id"] == "live"
    # A reason that only looks like a rejection is still a failure to read back.
    for odd in (
        None,
        {"code": "SubmissionFailed", "detail": []},
        {"code": "SubmissionFailed"},
        {"code": "SubmissionFailed", "detail": "text"},
        {"code": "Other", "detail": [{"check_name": "x"}]},
    ):
        odd_rows = frame(make_dto(execution_id="odd", status=FAILED, reason=odd))
        assert pick(odd_rows, adopt_failed=True)["execution_id"] == "odd", odd


def test_select_does_not_adopt_a_create_time_rejection() -> None:
    """A shard the tool refused before quoting holds no result and is not adopted."""
    rejected = make_dto(
        execution_id="rejected", status=FAILED, reason=REJECTION, created=T0
    )

    assert pick(frame(rejected), adopt_failed=True) is None
    # Another failure of the same shard is still adopted.
    both = frame(
        rejected,
        make_dto(execution_id="failed", status=FAILED, reason="a pod died", created=T1),
    )
    assert pick(both, adopt_failed=True)["execution_id"] == "failed"


def test_select_adopts_failed_and_started_cancelled_matches_oldest_first() -> None:
    """Among adoptable failures the oldest is returned."""
    cancelled_started = make_dto(
        execution_id="cancelled", status=CANCELLED, started=STARTED, created=T0
    )
    failed = make_dto(execution_id="failed", status=FAILED, created=T1)

    assert pick(frame(failed, cancelled_started), adopt_failed=True)[
        "execution_id"
    ] == ("cancelled")
    assert pick(frame(cancelled_started, failed), adopt_failed=True)[
        "execution_id"
    ] == ("cancelled")


def test_select_adopts_cancelled_match_only_when_it_started() -> None:
    """A cancelled match whose listing carries a start is read back, never re-created."""
    started = frame(make_dto(execution_id="ran", status=CANCELLED, started=STARTED))

    assert pick(started, adopt_failed=True)["execution_id"] == "ran"
    assert pick(started) is None


def test_select_ignores_cancelled_quote_with_null_started_at() -> None:
    """A quote that was cancelled before it ran (start present and null) is ignored."""
    rows = frame(make_dto(execution_id="never-ran", status=CANCELLED, started=None))

    assert pick(rows, adopt_failed=True) is None
    assert pick(rows) is None


def test_select_ignores_a_cancelled_match_whose_listing_shows_no_start() -> None:
    """A listing without the start key is a cancelled quote: not adopted, and free.

    A listing without a ``startedAt`` key is read as a start that never
    happened, so a cancelled execution that carries neither a start nor a
    billing transaction never ran and never cost anything.
    """
    rows = frame(make_dto(execution_id="no-start", status=CANCELLED, started=ABSENT))

    assert pick(rows, adopt_failed=True) is None
    assert counts_toward_cost(rows.iloc[0]) is False


def test_a_cancelled_execution_that_was_confirmed_counts_even_without_a_start() -> None:
    """A cancelled execution with a billing transaction was paid for, so it counts.

    It is still not adopted: nothing proves that it ran, so its result cannot be
    read back.
    """
    rows = frame(
        make_dto(
            execution_id="paid",
            status=CANCELLED,
            started=ABSENT,
            billing={"transactionId": "t-1", "totalCost": 7.0},
            quote=7.0,
        )
    )

    assert counts_toward_cost(rows.iloc[0]) is True
    assert bool(rows.iloc[0]["confirmed"]) is True
    assert pick(rows, adopt_failed=True) is None
    assert committed_cost(rows) == 7.0


def test_a_cancelled_execution_left_by_an_unfinished_confirm_counts_as_charged() -> (
    None
):
    """The platform cannot say whether the confirmation charged before it died, so the listing is not proof of a free cancel.

    The execution shows no start and no billing transaction, and it still counts:
    a call that took it for a quote cancelled before it ran would confirm the same
    shard again and could pay for it twice. It is not adopted, because nothing
    proves that it ran.
    """
    rows = frame(
        make_dto(
            execution_id="stale",
            status=CANCELLED,
            started=ABSENT,
            reason=UNFINISHED_CONFIRM,
            quote=7.0,
        )
    )
    row = rows.iloc[0]

    assert cancelled_after_an_unfinished_confirm(row) is True
    assert bool(row["confirmed"]) is False
    assert counts_toward_cost(row) is True
    assert counts_toward_cost(row.to_dict()) is True
    assert pick(rows, adopt_failed=True) is None
    assert committed_cost(rows) == 7.0


@pytest.mark.parametrize(
    "reason",
    [
        None,
        "CancelledStaleClaim",
        {"code": "SomethingElse", "detail": {"billingTransactionRecorded": False}},
        {"detail": {"billingTransactionRecorded": False}},
        {"code": None},
        ["CancelledStaleClaim"],
    ],
)
def test_a_cancelled_quote_with_any_other_reason_still_costs_nothing(
    reason: Any,
) -> None:
    """Only the platform's own reason for the unfinished confirmation makes a cancel count."""
    rows = frame(
        make_dto(
            execution_id="quote",
            status=CANCELLED,
            started=ABSENT,
            reason=reason,
            quote=7.0,
        )
    )

    assert cancelled_after_an_unfinished_confirm(rows.iloc[0]) is False
    assert counts_toward_cost(rows.iloc[0]) is False
    assert committed_cost(rows) == 0.0


def test_the_unfinished_confirm_reason_is_not_read_from_a_status_other_than_cancelled() -> (
    None
):
    """A reason code on an execution that was not cancelled is not this case."""
    row = {"status": FAILED, "status_reason": UNFINISHED_CONFIRM}

    assert cancelled_after_an_unfinished_confirm(row) is False
    assert cancelled_after_an_unfinished_confirm({"status": CANCELLED}) is False


def test_a_cancelled_quote_of_a_run_that_paid_for_one_batch_costs_what_it_paid() -> (
    None
):
    """Quotes cancelled before they ran leave the ledger at what was really spent.

    A run that paid for one batch and cancelled three quotes to stay under a cap
    must not read those quotes back as spending: it would stop again at every
    call, with nothing left to reserve.
    """
    rows = frame(
        make_dto(
            execution_id="paid",
            index="r0-s0",
            status=COMPLETED,
            started=STARTED,
            quote=0.1,
        ),
        *(
            make_dto(
                execution_id=f"cancelled-{position}",
                index=f"r0-s{position}",
                status=CANCELLED,
                started=ABSENT,
                quote=0.1,
            )
            for position in (1, 2, 3)
        ),
    )

    assert committed_cost(rows) == pytest.approx(0.1)
    # The next call lists the same executions again and reads the same ledger.
    assert committed_cost(rows.sample(frac=1.0, random_state=11)) == pytest.approx(0.1)


@pytest.mark.parametrize("status", [FAILED_QUOTATION, INSUFFICIENT_FUNDS])
def test_select_ignores_unquoted_statuses_even_when_failures_are_adopted(
    status: str,
) -> None:
    """A quote that failed or lacked funds is never adopted and its shard is created again."""
    rows = frame(make_dto(execution_id="unquoted", status=status, started=STARTED))

    assert pick(rows, adopt_failed=True) is None


def test_select_refuses_same_step_with_other_hash() -> None:
    """The step exists only under other inputs: the run id was used with something else."""
    other = make_dto(execution_id="other", params={"ligands": ["z"]}, status=COMPLETED)

    with pytest.raises(RunMismatchError) as caught:
        pick(frame(other))

    assert isinstance(caught.value, WorkflowError)
    assert (caught.value.step, caught.value.index) == (EXECUTION_STEP_DOCK, INDEX)
    assert "new run id" in str(caught.value)
    # A failed match under other inputs counts as well, with or without adopt_failed.
    failed_other = frame(make_dto(params={"ligands": ["z"]}, status=FAILED))
    for adopt in (False, True):
        with pytest.raises(RunMismatchError):
            pick(failed_other, adopt_failed=adopt)


def test_select_does_not_mistake_a_neighbouring_step_for_a_mismatch() -> None:
    """Other hashes under other indexes or steps are not this step's business."""
    rows = frame(
        make_dto(execution_id="other-index", index="r0-s2", params={"x": 1}),
        make_dto(execution_id="other-step", step=EXECUTION_STEP_ENUM, params={"x": 1}),
        make_dto(execution_id="same", status=RUNNING),
    )

    assert pick(rows)["execution_id"] == "same"


def test_select_adopts_the_matching_hash_when_another_hash_exists_too() -> None:
    """An earlier attempt with other inputs does not block a step that has its own execution to adopt."""
    rows = frame(
        make_dto(execution_id="old-inputs", params={"ligands": ["z"]}, created=T0),
        make_dto(execution_id="current", created=T1, status=RUNNING),
    )

    assert pick(rows)["execution_id"] == "current"
    only_failed = frame(
        make_dto(execution_id="old-inputs", params={"ligands": ["z"]}, created=T0),
        make_dto(execution_id="current-failed", created=T1, status=FAILED),
    )
    assert pick(only_failed, adopt_failed=True)["execution_id"] == "current-failed"
    # With nothing of its own to adopt, the step cannot be created again beside an
    # attempt of other inputs that ran: that would pay for the work a second time.
    with pytest.raises(RunMismatchError):
        pick(only_failed)


def test_select_returns_none_without_a_match() -> None:
    """No execution of the step and position: nothing to adopt, nothing refused."""
    assert pick(frame()) is None
    assert pick(pd.DataFrame()) is None  # no column at all
    assert pick(frame(make_dto(index="r0-s2"))) is None
    assert pick(frame(make_dto(step=EXECUTION_STEP_ENUM))) is None


def test_select_returns_the_row_with_every_column() -> None:
    """The chosen row is a Series that carries the columns the caller needs."""
    rows = frame(make_dto(execution_id="x", status=QUOTED, quote=500.0))

    chosen = pick(rows)

    assert list(chosen.index) == list(rows.columns)
    assert chosen["status"] == QUOTED
    assert chosen["quote"] == 500.0
    assert bool(chosen["started_known"]) is False  # the listing carried no start
    assert bool(chosen["confirmed"]) is False


def test_every_step_constant_is_a_known_step() -> None:
    """The three steps are exactly the ones a name may carry."""
    assert set(EXECUTION_STEPS) == {"search", "enum", "dock"}


# -- create-time rejections -----------------------------------------------------


@pytest.mark.parametrize(
    ("status_reason", "expected"),
    [
        (REJECTION, True),
        ({"code": "SubmissionFailed", "detail": ["a plain string problem"]}, True),
        ({"code": "SubmissionFailed", "detail": []}, False),
        ({"code": "SubmissionFailed"}, False),
        ({"code": "SubmissionFailed", "detail": None}, False),
        ({"code": "SubmissionFailed", "detail": "text"}, False),
        ({"code": "SubmissionFailed", "detail": ({"check_name": "x"},)}, False),
        ({"code": "SomethingElse", "detail": [{"check_name": "x"}]}, False),
        ({"detail": [{"check_name": "x"}]}, False),
        ("SubmissionFailed", False),
        ("the pod died", False),
        (None, False),
        ([], False),
        ([REJECTION], False),
    ],
)
def test_is_create_rejection_shapes(status_reason: Any, expected: bool) -> None:
    """Only a dictionary with the submission code and a non-empty detail list qualifies."""
    assert is_create_rejection(status_reason) is expected


def test_the_export_list_names_every_public_function_of_the_module() -> None:
    """The modules that use the helpers import them by name, so a helper left out of the list is one that a reader of the list does not see."""
    public = {
        name
        for name, value in vars(run_identity).items()
        if inspect.isfunction(value)
        and value.__module__ == run_identity.__name__
        and not name.startswith("_")
    }

    assert public <= set(run_identity.__all__), public - set(run_identity.__all__)
    assert "cancelled_after_an_unfinished_confirm" in run_identity.__all__


def test_rejection_check_names_prefers_check_name_and_falls_back_to_title() -> None:
    """Each problem is named by its check, then by its title, then as unknown."""
    reason = {
        "code": "SubmissionFailed",
        "detail": [
            {
                "check_name": "ligand_pdbqt_unsupported_elements",
                "title": "Something else",
            },
            {"title": "Ligand Smiles Kekulize"},
            {"check_name": "", "title": "  Input Entity Resolution "},
            {"check_name": None, "title": ""},
            {"detail": "no name and no title"},
            "a plain string problem",
            7,
            None,
        ],
    }

    assert rejection_check_names(reason) == [
        "ligand_pdbqt_unsupported_elements",
        "ligand_smiles_kekulize",
        "input_entity_resolution",
        "unknown",
        "unknown",
    ]


def test_rejection_check_names_do_not_take_a_name_or_a_title_that_is_not_text() -> None:
    """Only text can name a check: a number or a list is not read as one, and a blank title names nothing."""
    reason = {
        "code": "SubmissionFailed",
        "detail": [
            {"check_name": 5, "title": "Ligand Smiles Embed"},
            {"check_name": ["ligand_smiles_embed"]},
            {"check_name": "ligand_smiles_embed", "title": 5},
            {"title": 5},
            {"title": "   "},
            {"check_name": {"name": "x"}, "title": ["Ligand Smiles Embed"]},
        ],
    }

    assert rejection_check_names(reason) == [
        "ligand_smiles_embed",
        "unknown",
        "ligand_smiles_embed",
        "unknown",
        "unknown",
        "unknown",
    ]


def test_rejection_check_names_is_empty_without_a_detail_list() -> None:
    """Nothing to read: an empty list, never an error."""
    for reason in (
        None,
        "text",
        {},
        {"detail": None},
        {"detail": "text"},
        {"detail": []},
        [1],
    ):
        assert rejection_check_names(reason) == []
    assert rejection_check_names(REJECTION) == ["ligand_smiles_embed"]


# -- the cost predicate and the listing of runs ---------------------------------


@pytest.mark.parametrize(
    ("status", "started", "expected"),
    [
        (COMPLETED, ABSENT, True),
        (RUNNING, None, True),
        (FAILED, None, True),
        ("Created", ABSENT, True),
        (QUOTED, STARTED, False),
        (QUOTED, ABSENT, False),
        (FAILED_QUOTATION, STARTED, False),
        (INSUFFICIENT_FUNDS, ABSENT, False),
        (CANCELLED, STARTED, True),
        (CANCELLED, ABSENT, False),
        (CANCELLED, None, False),
    ],
)
def test_counts_toward_cost_table(status: str, started: Any, expected: bool) -> None:
    """A quote counts once confirmed; a cancelled one only if it may have run."""
    row = frame(make_dto(status=status, started=started)).iloc[0]

    assert counts_toward_cost(row) is expected
    assert counts_toward_cost(row.to_dict()) is expected


def test_counts_toward_cost_treats_a_missing_marker_as_a_null_start() -> None:
    """A start that arrives as NaN (for example through a float column) is a null start."""
    row = {"status": CANCELLED, "started_known": True, "started_at": float("nan")}

    assert counts_toward_cost(row) is False


@pytest.mark.parametrize("marker", [pd.NA, float("nan"), None, pd.NaT])
def test_counts_toward_cost_reads_a_confirmed_flag_with_no_value_as_not_confirmed(
    marker: Any,
) -> None:
    """A confirmed flag that a hand-built row leaves with no value, whichever marker it uses, is not a confirmation."""
    row = {
        "status": CANCELLED,
        "started_known": True,
        "started_at": None,
        "confirmed": marker,
    }

    assert counts_toward_cost(row) is False
    assert counts_toward_cost({**row, "confirmed": True}) is True


def test_list_runs_groups_by_session_and_counts_cost() -> None:
    """Runs are told apart by session; committed cost follows the confirmed docking quotes."""
    first_run = [
        make_dto(
            execution_id="a-search",
            step=EXECUTION_STEP_SEARCH,
            index="ecfp4",
            quote=999.0,
            created=T0,
        ),
        make_dto(
            execution_id="a-enum", step=EXECUTION_STEP_ENUM, index="s1", created=T1
        ),
        make_dto(
            execution_id="a-done",
            index="r0-s1",
            status=COMPLETED,
            quote=100.0,
            created=T1,
        ),
        make_dto(
            execution_id="a-ran",
            index="r0-s2",
            status=CANCELLED,
            started=STARTED,
            quote=200.0,
            created=T1,
        ),
        make_dto(
            execution_id="a-unknown",
            index="r0-s3",
            status=CANCELLED,
            quote=400.0,
            created=T1,
        ),
        make_dto(
            execution_id="a-never",
            index="r0-s4",
            status=CANCELLED,
            started=None,
            quote=800.0,
            created=T1,
        ),
        make_dto(
            execution_id="a-quoted",
            index="r0-s5",
            status=QUOTED,
            quote=1600.0,
            created=T2,
        ),
        make_dto(
            execution_id="a-no-funds",
            index="r0-s6",
            status=INSUFFICIENT_FUNDS,
            quote=3200.0,
            created=T2,
        ),
        make_dto(
            execution_id="a-failed-q",
            index="r0-s7",
            status=FAILED_QUOTATION,
            quote=6400.0,
            created=T2,
        ),
        make_dto(
            execution_id="a-failed",
            index="r0-s8",
            status=FAILED,
            quote=12800.0,
            created=T2,
        ),
        make_dto(execution_id="a-no-quote", index="r0-s9", status=RUNNING, created=T2),
        make_dto(
            execution_id="a-paid-cancel",
            index="r0-s10",
            status=CANCELLED,
            billing={"transactionId": "t-1"},
            quote=25600.0,
            created=T2,
        ),
    ]
    second_run = [
        make_dto(
            execution_id="b-quoted",
            run_id=OTHER_RUN_ID,
            session=OTHER_RUN_ID,
            status=QUOTED,
            quote=50.0,
            created="2025-12-31T09:00:00Z",
        )
    ]
    noise = [
        make_dto(execution_id="plain", name="my own run", session=RUN_ID),
        make_dto(execution_id="unstamped", session=None),
        make_dto(execution_id="no-session-key", session=ABSENT),
    ]
    client = FakeClient(first_run + noise + second_run)

    runs = list_runs(client, project_id=PROJECT)

    assert client.executions.calls == [
        {
            "page": 0,
            "page_size": 1000,
            "order": "createdAt desc",
            "project_id": PROJECT,
            "created_after": None,
        }
    ]
    assert list(runs.columns) == [
        "run_id",
        "run8",
        "n_executions",
        "first_created",
        "states",
        "committed_cost",
        "n_docking",
    ]
    assert runs["run_id"].tolist() == [OTHER_RUN_ID, RUN_ID]  # oldest run first
    other, ours = runs.iloc[0], runs.iloc[1]
    assert other["run8"] == "wxyz9876"
    assert other["n_executions"] == 1
    assert other["first_created"] == "2025-12-31T09:00:00Z"
    assert other["states"] == {QUOTED: 1}
    assert other["committed_cost"] == 0.0
    assert other["n_docking"] == 1
    assert ours["run8"] == "abcd1234"
    assert ours["n_executions"] == len(first_run)
    assert ours["first_created"] == T0
    assert ours["states"] == {
        CANCELLED: 4,
        COMPLETED: 3,  # the search, the enumeration and one batch
        FAILED: 1,
        FAILED_QUOTATION: 1,
        INSUFFICIENT_FUNDS: 1,
        QUOTED: 1,
        RUNNING: 1,
    }
    assert ours["n_docking"] == 10
    # confirmed: done 100 + started 200 + failed 12800 + the cancelled one that was
    # billed 25600; the cancelled quotes that never ran cost nothing, and the
    # search quote is not docking
    assert ours["committed_cost"] == 100.0 + 200.0 + 12800.0 + 25600.0
    assert runs["n_executions"].dtype == "int64"
    assert runs["committed_cost"].dtype == "float64"
    assert runs["n_docking"].dtype == "int64"


def test_list_runs_passes_created_after_and_handles_nothing_found() -> None:
    """The lower bound goes to the platform; an empty listing gives an empty, typed frame."""
    client = FakeClient([make_dto(name="my own run")])

    runs = list_runs(client, project_id=PROJECT, created_after="2026-01-01T00:00:00Z")

    assert client.executions.calls[0]["created_after"] == "2026-01-01T00:00:00Z"
    assert runs.empty
    assert runs["n_executions"].dtype == "int64"
    assert runs["committed_cost"].dtype == "float64"
    assert "states" in runs.columns


@pytest.mark.parametrize(
    "bound", [datetime.date(2026, 1, 1), 12345, 1.5, True, ["2026-01-01"]]
)
def test_list_runs_refuses_a_lower_bound_that_is_not_an_instant_before_any_request(
    bound: object,
) -> None:
    """A date, a number or a bool is not an instant: the error names the argument and nothing is requested."""
    client = FakeClient([make_dto(name="my own run")])

    with pytest.raises(ValueError, match="created_after must be a datetime"):
        list_runs(client, project_id=PROJECT, created_after=bound)  # type: ignore[arg-type]

    assert client.executions.calls == []


def test_list_runs_accepts_a_datetime_lower_bound() -> None:
    """A timezone-aware datetime is passed on as it is."""
    client = FakeClient([make_dto(name="my own run")])
    bound = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)

    list_runs(client, project_id=PROJECT, created_after=bound)

    assert client.executions.calls[0]["created_after"] == bound


def test_list_runs_orders_runs_by_their_oldest_execution_and_ignores_input_order() -> (
    None
):
    """Runs come out oldest first however the platform ordered its page."""
    rows = [
        make_dto(
            run_id=rid, session=rid, execution_id=f"{rid[:4]}-{i}", created=created
        )
        for rid, created in (
            (RUN_ID, "2026-03-01T00:00:00Z"),
            (OTHER_RUN_ID, "2026-02-01T00:00:00Z"),
            ("mnop5555-0000-4000-8000-000000000003", "2026-04-01T00:00:00Z"),
        )
        for i in range(2)
    ]
    random.Random(7).shuffle(rows)

    runs = list_runs(FakeClient(rows), project_id=PROJECT)

    assert runs["run_id"].tolist() == [
        OTHER_RUN_ID,
        RUN_ID,
        "mnop5555-0000-4000-8000-000000000003",
    ]
    assert runs["n_executions"].tolist() == [2, 2, 2]


# -- reading the listing page by page -------------------------------------------


class FixedBodyPlatform:
    """The transport of the real executions endpoint, answering one body always."""

    org_key = "org"

    def __init__(self, body: Any) -> None:
        """Keep the body to answer with, and a record of the requests."""
        self.body = body
        self.requests: list[dict[str, Any]] = []

    def get_json(
        self, path: str, params: dict[str, Any] | None = None, **_: Any
    ) -> Any:
        """Answer the body, whatever was asked."""
        self.requests.append(dict(params or {}))
        return self.body


UNUSABLE_BODIES = [
    *UNUSABLE_ANSWERS,
    pytest.param({"statusCode": 500, "message": "boom"}, id="an-error-object"),
    pytest.param({"items": [{"a": 1}], "total": 7}, id="another-shape"),
]


@pytest.mark.parametrize("body", UNUSABLE_BODIES)
def test_an_unusable_answer_stops_the_listing_through_the_real_endpoint(
    body: Any,
) -> None:
    """The guard sits on the path the run really takes, not only on a scripted one.

    The platform endpoint merges pages and fills in defaults, so an answer that
    is not a listing has to be refused where the run reads it, or a run would
    take "the platform answered with something else" for "this run has no
    executions" and pay for its finished work again.
    """
    for read in (
        lambda client: list_run_executions(client, run_id=RUN_ID, project_id=PROJECT),
        lambda client: list_runs(client, project_id=PROJECT),
    ):
        platform = FixedBodyPlatform(body)
        client = SimpleNamespace(executions=Executions(platform))  # type: ignore[arg-type]

        with pytest.raises(StageError, match="did not come back as a list") as caught:
            read(client)

        assert "nothing more is started or confirmed" in str(caught.value)
        assert "nothing was started or confirmed" not in str(caught.value)
        assert "keep running and are billed" in str(caught.value)


def test_a_row_served_twice_cannot_stand_in_for_one_never_served(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pages that overlap hide a gap unless the rows are counted one id at a time.

    Three executions exist; the pages serve one of them twice and another never.
    Counting the rows as served would reach the platform's own count and read
    the listing as whole, and the missing docking batch would be created and
    confirmed a second time.
    """
    monkeypatch.setattr(run_identity, "_PAGE_SIZE", 2)
    first = [
        make_dto(execution_id="e-0", created=T0),
        make_dto(execution_id="e-1", created=T1),
    ]
    platform = PagingPlatform([first, [dict(first[1])]], count=3)
    client = SimpleNamespace(executions=Executions(platform))  # type: ignore[arg-type]

    with pytest.raises(StageError, match=r"holds 2 of the 3 executions") as caught:
        list_run_executions(client, run_id=RUN_ID, project_id=PROJECT)

    assert "nothing more is started or confirmed" in str(caught.value)
    assert "nothing was started or confirmed" not in str(caught.value)
    assert "keep running and are billed" in str(caught.value)
    assert [request["page"] for request in platform.requests] == [0, 1]


def test_executions_that_span_pages_are_all_listed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run whose executions do not fit one page is read to the end, in order."""
    monkeypatch.setattr(run_identity, "_PAGE_SIZE", 2)
    pages = [
        [
            make_dto(execution_id="e-0", created=T0),
            make_dto(execution_id="e-1", created=T1),
        ],
        [make_dto(execution_id="e-2", created=T2)],
    ]
    platform = PagingPlatform(pages, count=3)
    client = SimpleNamespace(executions=Executions(platform))  # type: ignore[arg-type]

    listed = list_run_executions(client, run_id=RUN_ID, project_id=PROJECT)

    assert ids_of(listed) == ["e-0", "e-1", "e-2"]
    assert [request["order"] for request in platform.requests] == [
        "createdAt desc",
        "createdAt desc",
    ]


def test_a_boolean_count_is_not_a_number_of_executions() -> None:
    """``count: true`` says nothing: an empty listing is still an empty listing."""
    client = ScriptedClient({"data": [], "count": True})

    assert list_run_executions(client, run_id=RUN_ID, project_id=PROJECT).empty
    assert list_runs(client, project_id=PROJECT).empty


# -- the listing of runs of a project -------------------------------------------


def test_list_runs_drops_rows_the_run_listing_would_drop_too() -> None:
    """A row wearing another run's name, or of another project, is no run of its own.

    Both listings answer for the same executions, so a run cannot be shown a
    committed cost that the executions of the run itself do not add up to.
    """
    ours = make_dto(
        execution_id="ours", status=COMPLETED, started=STARTED, quote=100.0, created=T1
    )
    foreign_name = make_dto(
        execution_id="foreign-name",
        run_id=OTHER_RUN_ID,
        session=RUN_ID,
        status=COMPLETED,
        started=STARTED,
        quote=500.0,
        created=T0,
    )
    foreign_project = make_dto(
        execution_id="foreign-project",
        project=OTHER_PROJECT,
        status=COMPLETED,
        started=STARTED,
        quote=900.0,
        created=T0,
    )
    client = FakeClient([foreign_name, foreign_project, ours])

    runs = list_runs(client, project_id=PROJECT)

    assert runs["run_id"].tolist() == [RUN_ID]
    assert runs["run8"].tolist() == [RUN_ID[:8]]
    assert runs["n_executions"].tolist() == [1]
    assert runs["committed_cost"].tolist() == [100.0]
    assert ids_of(list_run_executions(client, run_id=RUN_ID, project_id=PROJECT)) == [
        "ours"
    ]


def test_list_runs_counts_a_repeated_row_once() -> None:
    """A row the paged listing served twice is one execution, with one quote."""
    first = make_dto(
        execution_id="e1", status=COMPLETED, started=STARTED, quote=100.0, created=T0
    )
    second = make_dto(
        execution_id="e2",
        index="r0-s2",
        status=COMPLETED,
        started=STARTED,
        quote=200.0,
        created=T1,
    )

    runs = list_runs(FakeClient([first, second, dict(second)]), project_id=PROJECT)

    assert runs["n_executions"].tolist() == [2]
    assert runs["n_docking"].tolist() == [2]
    assert runs["committed_cost"].tolist() == [300.0]


def test_list_runs_counts_an_execution_with_no_status_as_unknown() -> None:
    """A row that carries no status is counted under "unknown", neither dropped nor named "None"."""
    known = make_dto(execution_id="e1", status=COMPLETED, created=T0)
    silent = make_dto(execution_id="e2", index="r0-s2", status=None, created=T1)

    runs = list_runs(FakeClient([known, silent]), project_id=PROJECT)

    assert runs["n_executions"].tolist() == [2]
    assert runs["states"].tolist() == [{COMPLETED: 1, "unknown": 1}]


# -- ordering, hashing and the cost of a frame ----------------------------------


def test_order_executions_orders_a_frame_whose_index_labels_repeat() -> None:
    """Rows are taken by position: a concatenated frame is ordered, not multiplied."""
    later = frame(make_dto(execution_id="later", created=T2))
    older = frame(make_dto(execution_id="older", created=T0))
    middle = frame(make_dto(execution_id="middle", created=T1))
    mixed = pd.concat([later, older, middle])
    assert list(mixed.index) == [0, 0, 0]

    ordered = order_executions(mixed)

    assert ids_of(ordered) == ["older", "middle", "later"]
    assert list(ordered.index) == [0, 1, 2]
    # Rows that each kept their own label behave the same way.
    from_rows = pd.DataFrame([later.iloc[0], older.iloc[0]])
    assert ids_of(order_executions(from_rows)) == ["older", "later"]
    # A frame with a fresh index is unchanged.
    assert ids_of(order_executions(ordered)) == ["older", "middle", "later"]


def test_committed_cost_sums_the_docking_quotes_that_count() -> None:
    """Only confirmed docking quotes that carry a number are added up."""
    rows = frame(
        make_dto(
            execution_id="search",
            step=EXECUTION_STEP_SEARCH,
            index="ecfp4",
            status=COMPLETED,
            started=STARTED,
            quote=999.0,
        ),
        make_dto(
            execution_id="done",
            index="r0-s1",
            status=COMPLETED,
            started=STARTED,
            quote=100.0,
            created=T1,
        ),
        make_dto(
            execution_id="quoted", index="r0-s2", status=QUOTED, quote=50.0, created=T1
        ),
        make_dto(execution_id="no-quote", index="r0-s3", status=COMPLETED, created=T2),
    )

    assert committed_cost(rows) == 100.0
    assert committed_cost(rows.iloc[0:0]) == 0.0
    assert (
        committed_cost(
            list_run_executions(FakeClient([]), run_id=RUN_ID, project_id=PROJECT)
        )
        == 0.0
    )


class Summarised:
    """A value whose text says how big it is, not what it holds."""

    def __init__(self, items: list[str]) -> None:
        """Keep the items the text does not show."""
        self.items = items

    def __str__(self) -> str:
        """Return a summary, as a structure collection of the library does."""
        return f"Summarised({len(self.items)} items)"


def test_param_hash_refuses_a_value_whose_text_is_not_its_content() -> None:
    """Two values that read alike must not be given one name, nor one value two.

    A step named after such a value would adopt an execution built from other
    inputs and read its results as its own, or never find its own execution
    again and pay for it a second time.
    """
    looks_the_same = (Summarised(["CCO", "CCN"]), Summarised(["c1ccccc1", "CC(=O)O"]))
    assert str(looks_the_same[0]) == str(looks_the_same[1])

    for value in looks_the_same:
        with pytest.raises(TypeError, match="Summarised"):
            param_hash({"ligands": value})
    with pytest.raises(TypeError, match="Series"):
        param_hash({"values": pd.Series(range(200))})
    with pytest.raises(TypeError, match="object"):
        param_hash({"v": object()})
    with pytest.raises(TypeError, match="enum members"):
        param_hash({"v": object()})
    # Nested values are refused too, wherever they sit.
    with pytest.raises(TypeError, match="Summarised"):
        param_hash({"outer": {"inner": [Summarised([])]}})


# -- a step that was only ever rejected -----------------------------------------


OTHER_PARAMS = {"ligands": ["z"], "round": 0}
OTHER_HASH = param_hash(OTHER_PARAMS)


def test_select_lets_a_corrected_input_through_a_step_that_was_only_rejected() -> None:
    """A create-time rejection holds no result and cost nothing: it blocks nothing.

    The user corrects the inputs the tool refused and calls again with the same
    run id. Refusing would leave no way on: the earlier inputs are the ones the
    tool rejected, so the run would have to be started again under a new id,
    abandoning the executions it has already paid for.
    """
    rejected = frame(
        make_dto(
            execution_id="rejected",
            params=OTHER_PARAMS,
            status=FAILED,
            reason=REJECTION,
        )
    )

    assert pick(rejected) is None
    assert pick(rejected, adopt_failed=True) is None


@pytest.mark.parametrize(
    ("status", "started", "billing"),
    [
        (FAILED_QUOTATION, ABSENT, ABSENT),
        (INSUFFICIENT_FUNDS, ABSENT, ABSENT),
        (CANCELLED, ABSENT, ABSENT),
        (CANCELLED, None, ABSENT),
    ],
)
def test_select_lets_a_corrected_input_through_other_dead_attempts(
    status: str, started: Any, billing: Any
) -> None:
    """A quote that failed, could not be paid for or was cancelled before it ran."""
    rows = frame(
        make_dto(
            execution_id="dead",
            params=OTHER_PARAMS,
            status=status,
            started=started,
            billing=billing,
            quote=100.0,
        )
    )

    assert pick(rows) is None
    assert pick(rows, adopt_failed=True) is None


@pytest.mark.parametrize(
    ("status", "started", "billing", "reason"),
    [
        (QUOTED, ABSENT, ABSENT, None),
        (RUNNING, STARTED, ABSENT, None),
        (COMPLETED, STARTED, ABSENT, None),
        (FAILED, STARTED, ABSENT, "a pod died"),
        (CANCELLED, STARTED, ABSENT, None),
        (CANCELLED, ABSENT, {"transactionId": "t-1"}, None),
        (CANCELLED, ABSENT, ABSENT, UNFINISHED_CONFIRM),
    ],
)
def test_select_still_refuses_a_step_whose_other_attempt_is_worth_something(
    status: str, started: Any, billing: Any, reason: Any
) -> None:
    """A match under other inputs that can be adopted, or was paid for, still stops the call."""
    rows = frame(
        make_dto(
            execution_id="other-inputs",
            params=OTHER_PARAMS,
            status=status,
            started=started,
            billing=billing,
            reason=reason,
            quote=100.0,
        )
    )

    with pytest.raises(RunMismatchError) as caught:
        pick(rows)

    assert (caught.value.step, caught.value.index) == (EXECUTION_STEP_DOCK, INDEX)
    assert caught.value.stage == EXECUTION_STEP_DOCK


def test_select_refuses_when_one_of_several_other_attempts_is_still_worth_something() -> (
    None
):
    """One dead attempt does not excuse the one beside it that the run could adopt."""
    rows = frame(
        make_dto(
            execution_id="rejected",
            params=OTHER_PARAMS,
            status=FAILED,
            reason=REJECTION,
            created=T0,
        ),
        make_dto(
            execution_id="running",
            params=OTHER_PARAMS,
            status=RUNNING,
            started=STARTED,
            created=T1,
        ),
    )

    with pytest.raises(RunMismatchError):
        pick(rows)


@pytest.mark.parametrize(
    "own_status", [CANCELLED, FAILED_QUOTATION, INSUFFICIENT_FUNDS]
)
@pytest.mark.parametrize(
    ("other_status", "other_started"),
    [(QUOTED, ABSENT), (RUNNING, STARTED), (COMPLETED, STARTED)],
)
@pytest.mark.parametrize("adopt_failed", [False, True])
def test_select_refuses_a_dead_attempt_of_its_own_hash_beside_other_inputs_worth_something(
    own_status: str,
    other_status: str,
    other_started: Any,
    adopt_failed: bool,
) -> None:
    """An attempt of these inputs that never ran must not hide an execution of other inputs that is paid for or can be adopted.

    The run is then back at inputs it used before: it docked and paid under
    the other ones, so creating this step again would pay a second time.
    """
    rows = frame(
        make_dto(execution_id="own-dead", status=own_status, created=T0),
        make_dto(
            execution_id="other",
            params=OTHER_PARAMS,
            status=other_status,
            started=other_started,
            created=T1,
        ),
    )

    with pytest.raises(RunMismatchError) as caught:
        pick(rows, adopt_failed=adopt_failed)

    assert (caught.value.step, caught.value.index) == (EXECUTION_STEP_DOCK, INDEX)


@pytest.mark.parametrize("adopt_failed", [False, True])
def test_select_creates_the_step_again_when_every_attempt_of_both_inputs_is_dead(
    adopt_failed: bool,
) -> None:
    """Dead attempts under this hash and under another leave nothing to protect."""
    rows = frame(
        make_dto(execution_id="own-dead", status=CANCELLED, created=T0),
        make_dto(
            execution_id="other-dead",
            params=OTHER_PARAMS,
            status=FAILED_QUOTATION,
            created=T1,
        ),
    )

    assert pick(rows, adopt_failed=adopt_failed) is None


def test_select_adopts_its_own_live_execution_beside_a_paid_one_of_other_inputs() -> (
    None
):
    """What the run can adopt under these inputs is taken, whatever else the position holds."""
    rows = frame(
        make_dto(execution_id="own-quote", status=QUOTED, created=T0, quote=10.0),
        make_dto(
            execution_id="other-paid",
            params=OTHER_PARAMS,
            status=COMPLETED,
            started=STARTED,
            created=T1,
        ),
    )

    assert pick(rows)["execution_id"] == "own-quote"


def test_select_reads_back_its_own_paid_failure_beside_a_paid_one_of_other_inputs() -> (
    None
):
    """A paid attempt of these inputs that failed is read back, never created again and never refused."""
    rows = frame(
        make_dto(
            execution_id="own-failed",
            status=FAILED,
            started=STARTED,
            reason="a pod died",
            created=T0,
        ),
        make_dto(
            execution_id="other-paid",
            params=OTHER_PARAMS,
            status=COMPLETED,
            started=STARTED,
            created=T1,
        ),
    )

    assert pick(rows, adopt_failed=True)["execution_id"] == "own-failed"


def test_select_adopts_its_own_hash_beside_a_rejected_attempt() -> None:
    """The corrected step adopts its own execution once it has one."""
    rows = frame(
        make_dto(
            execution_id="rejected",
            params=OTHER_PARAMS,
            status=FAILED,
            reason=REJECTION,
            created=T0,
        ),
        make_dto(execution_id="corrected", status=RUNNING, created=T1),
    )

    assert pick(rows)["execution_id"] == "corrected"


# -- what the first 8 characters of a run id decide -----------------------------


def test_two_run_ids_that_share_their_first_eight_characters_share_their_names() -> (
    None
):
    """Documented: run ids of one project must differ within their first 8 characters.

    The names are built from those 8 characters, so two ids that share them
    cannot be told apart by what a person reads; the run's own bookkeeping goes
    by the session and is not affected.
    """
    first = "9258ba96-0000-4000-8000-000000000001"
    second = "9258ba96-0000-4000-8000-000000000002"

    assert execution_name(first, EXECUTION_STEP_DOCK, INDEX, PARAMS) == execution_name(
        second, EXECUTION_STEP_DOCK, INDEX, PARAMS
    )
    client = FakeClient(
        [
            make_dto(run_id=second, session=second, execution_id="theirs", created=T0),
            make_dto(run_id=first, session=first, execution_id="ours", created=T1),
        ]
    )

    assert ids_of(list_run_executions(client, run_id=first, project_id=PROJECT)) == [
        "ours"
    ]


def test_a_listing_that_never_ends_stops_the_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A platform that keeps serving new pages is given up on, not followed forever."""
    monkeypatch.setattr(run_identity, "_PAGE_SIZE", 1)
    monkeypatch.setattr(run_identity, "_MAX_PAGES", 2)
    pages = [[make_dto(execution_id=f"e-{position}")] for position in range(3)]
    platform = PagingPlatform(pages, count=99)
    client = SimpleNamespace(executions=Executions(platform))  # type: ignore[arg-type]

    with pytest.raises(StageError, match="did not end within 2 pages") as caught:
        list_run_executions(client, run_id=RUN_ID, project_id=PROJECT)

    assert "nothing more is started or confirmed" in str(caught.value)
    assert "nothing was started or confirmed" not in str(caught.value)
    assert "keep running and are billed" in str(caught.value)
    assert len(platform.requests) == 2


def test_the_module_text_states_the_adoption_rule_as_it_is_applied() -> None:
    """The text that opens the module says what select_execution does, not the rule it replaced."""
    text = " ".join(run_identity.__doc__.split())

    assert "or the oldest when none was" not in text
    assert "the oldest quote" in text
    assert "the oldest one the platform has not quoted yet" in text
