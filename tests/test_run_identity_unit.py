"""Unit tests for the names, listing and adoption rules of a candidate run's executions."""

from __future__ import annotations

import hashlib
import itertools
import json
import logging
import random
from types import MappingProxyType, SimpleNamespace
from typing import Any
import uuid

import numpy as np
import pandas as pd
import pytest

from deeporigin.drug_discovery.run_identity import (
    EXECUTION_STEP_DOCK,
    EXECUTION_STEP_ENUM,
    EXECUTION_STEP_SEARCH,
    EXECUTION_STEPS,
    _counts_toward_cost,
    execution_name,
    is_create_rejection,
    list_run_executions,
    list_runs,
    param_hash,
    parse_execution_name,
    rejection_check_names,
    select_execution,
    validate_run_id,
)
from deeporigin.exceptions import RunMismatchError, StageError, WorkflowError
from deeporigin.platform.executions import Executions
from deeporigin.utils.constants import EXECUTION_NAME_PREFIX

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

REJECTION = {
    "code": "SubmissionFailed",
    "message": "the inputs were rejected",
    "detail": [{"title": "Ligand Smiles Embed", "check_name": "ligand_smiles_embed"}],
}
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
    ):
        if value is not ABSENT:
            dto[key] = value
    return dto


class FakeExecutions:
    """Records every list call and answers with the rows it was given."""

    def __init__(self, rows: list[Any]) -> None:
        """Keep ``rows`` for the answers."""
        self.rows = rows
        self.calls: list[dict[str, Any]] = []

    def list(self, **kwargs: Any) -> dict[str, Any]:
        """Record the call and return the rows in the shape of the SDK."""
        self.calls.append(kwargs)
        return {"data": list(self.rows), "count": len(self.rows)}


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
    assert param_hash({"v": range(3)}) == param_hash({"v": range(3)})
    assert param_hash({"v": 1.5}) != param_hash({"v": 2.5})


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
            "session": RUN_ID,
            "project_id": PROJECT,
            "fetch_all_pages": True,
            "page_size": 1000,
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
    reports how many rows exist in all, as the platform's list does.
    """

    org_key = "org"

    def __init__(self, rows: list[Any], cap: int) -> None:
        """Keep the rows and the cap, and a record of the requests."""
        self.rows = rows
        self.cap = cap
        self.requests: list[dict[str, Any]] = []

    def get_json(
        self, path: str, params: dict[str, Any] | None = None, **_: Any
    ) -> Any:
        """Answer one page of the listing."""
        params = params or {}
        self.requests.append(dict(params))
        size = min(int(params.get("pageSize", self.cap)), self.cap)
        start = int(params.get("page", 0)) * size
        return {"data": self.rows[start : start + size], "count": len(self.rows)}


@pytest.mark.parametrize("answer", UNUSABLE_ANSWERS)
def test_an_unusable_listing_answer_stops_the_run_listing(answer: Any) -> None:
    """An answer that is not a list of executions is not read as "no executions"."""
    with pytest.raises(StageError, match="did not come back as a list") as caught:
        list_run_executions(ScriptedClient(answer), run_id=RUN_ID, project_id=PROJECT)

    assert "nothing was started or confirmed" in str(caught.value)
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


def test_a_platform_that_caps_the_page_below_the_page_size_asked_for_is_caught() -> (
    None
):
    """The fetch-all helper stops after a short first page; the count says it was short.

    Five executions exist, the platform serves two a page whatever the page size
    asked for, and the helper takes a count below the page size for "all of it".
    Without the check the run would see two of its five executions.
    """
    rows = [make_dto(execution_id=f"e-{i}", created=T0) for i in range(5)]
    platform = CappedPlatform(rows, cap=2)
    client = SimpleNamespace(executions=Executions(platform))  # type: ignore[arg-type]

    with pytest.raises(StageError, match=r"holds 2 of the 5 executions") as caught:
        list_run_executions(client, run_id=RUN_ID, project_id=PROJECT)

    assert "page size" in (caught.value.footer or "")
    assert platform.requests[0]["pageSize"] == 1000


def test_a_platform_that_serves_every_row_is_read_whole_through_the_real_helper() -> (
    None
):
    """With no cap below the page size, the real helper and the listing agree."""
    rows = [make_dto(execution_id=f"e-{i}", created=T0) for i in range(5)]
    platform = CappedPlatform(rows, cap=1000)
    client = SimpleNamespace(executions=Executions(platform))  # type: ignore[arg-type]

    listed = list_run_executions(client, run_id=RUN_ID, project_id=PROJECT)

    assert sorted(ids_of(listed)) == [f"e-{i}" for i in range(5)]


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


def test_select_ignores_cancelled_match_with_unknown_started_at_but_counts_it_in_the_cost_predicate() -> (
    None
):
    """An unknown start is not proof of a run (not adopted) but is counted in the cost."""
    rows = frame(make_dto(execution_id="unknown", status=CANCELLED, started=ABSENT))

    assert pick(rows, adopt_failed=True) is None
    assert _counts_toward_cost(rows.iloc[0]) is True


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
    """An earlier attempt with other inputs does not block a step that has its own execution."""
    rows = frame(
        make_dto(execution_id="old-inputs", params={"ligands": ["z"]}, created=T0),
        make_dto(execution_id="current", created=T1, status=RUNNING),
    )

    assert pick(rows)["execution_id"] == "current"
    only_failed = frame(
        make_dto(execution_id="old-inputs", params={"ligands": ["z"]}, created=T0),
        make_dto(execution_id="current-failed", created=T1, status=FAILED),
    )
    assert pick(only_failed) is None
    assert pick(only_failed, adopt_failed=True)["execution_id"] == "current-failed"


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
    assert chosen["started_known"] in (False, True)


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
        (CANCELLED, ABSENT, True),
        (CANCELLED, None, False),
    ],
)
def test_counts_toward_cost_table(status: str, started: Any, expected: bool) -> None:
    """A quote counts once confirmed; a cancelled one only if it may have run."""
    row = frame(make_dto(status=status, started=started)).iloc[0]

    assert _counts_toward_cost(row) is expected
    assert _counts_toward_cost(row.to_dict()) is expected


def test_counts_toward_cost_treats_a_missing_marker_as_a_null_start() -> None:
    """A start that arrives as NaN (for example through a float column) is a null start."""
    row = {"status": CANCELLED, "started_known": True, "started_at": float("nan")}

    assert _counts_toward_cost(row) is False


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
            "project_id": PROJECT,
            "created_after": None,
            "fetch_all_pages": True,
            "page_size": 1000,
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
        CANCELLED: 3,
        COMPLETED: 3,  # the search, the enumeration and one batch
        FAILED: 1,
        FAILED_QUOTATION: 1,
        INSUFFICIENT_FUNDS: 1,
        QUOTED: 1,
        RUNNING: 1,
    }
    assert ours["n_docking"] == 9
    # confirmed: done 100 + started 200 + unknown start 400 + failed 12800; the search quote is not docking
    assert ours["committed_cost"] == 100.0 + 200.0 + 400.0 + 12800.0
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
