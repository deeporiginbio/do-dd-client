"""Unit tests for the candidate workflow: construction, the free steps, the plan, status and cancel.

The platform is a small fake that keeps executions and records every call, so a
test can say exactly what was created, waited for and cancelled. Nothing makes a
request and nothing sleeps for long. The free steps' results are scripted where a
test is about what is done with them.
"""

from __future__ import annotations

import _thread
import base64
from collections.abc import Callable, Iterator, Sequence
from concurrent import futures
import copy
from dataclasses import FrozenInstanceError, asdict, fields, replace
import inspect
import json
import logging
import operator
import os
import pickle
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any
import uuid
import warnings

import httpx
import numpy as np
import pandas as pd
import pytest

from deeporigin.drug_discovery import Ligand, candidate_workflow
from deeporigin.drug_discovery.candidate_pool import (
    assemble_candidates,
    attachment_sites,
    enumeration_to_candidates,
    search_hits_to_candidates,
)
from deeporigin.drug_discovery.candidate_workflow import (
    CandidateWorkflow,
    EnumerationSettings,
    RunLimits,
    SearchSettings,
    WorkflowStatus,
    _FreeState,
    _FreeStep,
    _Read,
    _StepFactory,
    _StepOutcome,
    _StepRunner,
    _Stopped,
    _TokenGuard,
)
from deeporigin.drug_discovery.enumerator import Enumerator
from deeporigin.drug_discovery.ligand_search import LigandSearch
from deeporigin.drug_discovery.run_identity import (
    EXECUTION_STEP_DOCK,
    EXECUTION_STEP_ENUM,
    EXECUTION_STEP_SEARCH,
    execution_name,
    parse_execution_name,
)
from deeporigin.drug_discovery.sharded_docking import DockingSettings
from deeporigin.exceptions import (
    ApprovalError,
    DeepOriginException,
    PlatformRestrictionError,
    RunMismatchError,
    StageError,
    TokenExpiryError,
)
from deeporigin.platform import DeepOriginClient
from deeporigin.utils.constants import (
    CANDIDATE_BUDGET_MAX,
    DOCKING_SUPPORTED_ELEMENTS,
    LIGAND_SEARCH_CAPPED_LIMIT_MAX,
)
from tests.test_run_identity_unit import (
    CANCELLED,
    COMPLETED,
    FAILED,
    FAILED_QUOTATION,
    INSUFFICIENT_FUNDS,
    QUOTED,
    RUNNING,
    make_dto,
)

RUN_ID = "abcd1234-5678-4abc-8def-000000000007"
PROJECT = "09PROJECTXXXX"
OTHER_PROJECT = "09OTHERPROJEC"
HIT = "CC(=O)Nc1ccc(O)cc1"
CORE = "c1ccccc1"
SEARCH_PARAMS = {"hit": HIT, "mode": "ECFP4"}
ENUM_PARAMS = {"hit": HIT, "replace_ix": [0, 1, 2, 3]}
OTHER_HIT = "CC(=O)Nc1ccc(N)cc1"
"""A hit that has the same groups outside the core as ``HIT``, so only the hit differs."""
BORON = "CC(=O)Nc1ccc(B(O)O)cc1"
"""A structure the docking tool cannot take: it has an element that is not allowed."""
TIMEOUT = 5.0
PAST = 0.0
CREATED = "Created"
QUEUED = "Queued"


# -- builders -------------------------------------------------------------------


def base_client(**kwargs: Any) -> DeepOriginClient:
    """Return a client no other test shares, with no project.

    A client is a singleton per credentials, application and session, so a new
    application name gives a client of its own, which a test may change freely.
    """
    return DeepOriginClient.from_local(
        _app=f"unit-{uuid.uuid4().hex[:8]}", retry_backoff_factor=0.0, **kwargs
    )


def hit_ligand(smiles: str = HIT) -> Ligand:
    """Return a ligand without a platform id."""
    return Ligand.from_smiles(smiles)


def make_workflow(**overrides: Any) -> CandidateWorkflow:
    """Build a workflow with valid arguments, changing the ones given.

    No property window is applied by default, so the structures a test hands in
    are the structures that are assembled.
    """
    kwargs: dict[str, Any] = {
        "protein": SimpleNamespace(id="protein-1"),
        "pocket": SimpleNamespace(),
        "reference_ligand": hit_ligand(),
        "reference_pose": SimpleNamespace(),
        "core": CORE,
        "core_format": "smiles",
        "budget": 20,
        "run_id": RUN_ID,
        "project_id": PROJECT,
        "client": base_client(),
        "property_filters": (),
    }
    kwargs.update(overrides)
    return CandidateWorkflow(**kwargs)


def step_of(kind: str, index: str, *, create: Callable | None = None) -> _FreeStep:
    """Build a free step whose name is the one a run of the test would give it."""
    params = SEARCH_PARAMS if kind == EXECUTION_STEP_SEARCH else ENUM_PARAMS
    name = execution_name(RUN_ID, kind, index, params)
    return _FreeStep(
        kind=kind,
        index=index,
        label=index.upper() if kind == EXECUTION_STEP_SEARCH else index,
        name=name,
        digest=name.rsplit(":", 1)[1],
        create=create or (lambda: pytest.fail("no execution should be created")),
        read=lambda dto: _Read(pd.DataFrame({"smiles": [dto["executionId"]]}), None),
    )


def dto_of(
    step: _FreeStep, *, status: str = COMPLETED, reason: Any = None, **kwargs: Any
) -> dict[str, Any]:
    """Return the execution a platform lists for a free step."""
    params = SEARCH_PARAMS if step.kind == EXECUTION_STEP_SEARCH else ENUM_PARAMS
    return make_dto(
        run_id=RUN_ID,
        step=step.kind,
        index=step.index,
        params=params,
        status=status,
        reason=reason,
        session=RUN_ID,
        project=PROJECT,
        **kwargs,
    )


class FakeExecutions:
    """An executions endpoint that keeps executions and records every call."""

    def __init__(self, rows: list[dict[str, Any]] | None = None) -> None:
        """Hold ``rows`` as the platform's executions."""
        self.rows: list[dict[str, Any]] = list(rows or [])
        self.calls: list[tuple[str, Any]] = []
        self.wait_status: Callable[[dict[str, Any]], str] | None = None
        self.wait_error: BaseException | None = None
        self.wait_errors: list[BaseException] = []
        """What the next waits raise, one entry each, before ``wait_error`` applies."""
        self.on_wait: Callable[[], None] | None = None
        """Called at the start of every wait, before it raises or answers."""
        self.cancel_errors: list[BaseException] = []
        self.get_status: str | None = None
        self.get_error: BaseException | None = None
        """What a read of one execution raises instead of answering."""

    def kinds(self) -> list[str]:
        """Return the names of the calls made, in order."""
        return [kind for kind, _ in self.calls]

    def list(self, **kwargs: Any) -> dict[str, Any]:
        """Record the call and answer with every execution."""
        self.calls.append(("list", kwargs))
        return {"data": [dict(row) for row in self.rows], "count": len(self.rows)}

    def find(self, execution_id: str) -> dict[str, Any]:
        """Return the stored execution with this id."""
        return next(row for row in self.rows if row["executionId"] == execution_id)

    def get(self, execution_id: str) -> dict[str, Any]:
        """Record the call, fail as scripted, or return a copy of the execution."""
        self.calls.append(("get", execution_id))
        if self.get_error is not None:
            raise self.get_error
        dto = dict(self.find(execution_id))
        if self.get_status is not None:
            dto["status"] = self.get_status
        return dto

    def cancel(self, execution_id: str) -> dict[str, Any]:
        """Record the call, fail as scripted, or mark the execution cancelled."""
        self.calls.append(("cancel", execution_id))
        if self.cancel_errors:
            raise self.cancel_errors.pop(0)
        row = self.find(execution_id)
        row["status"] = CANCELLED
        return dict(row)

    def wait(
        self, ids: list[str], poll_interval: float = 0.0, timeout: float = 0.0
    ) -> list[dict[str, Any]]:
        """Record the call and finish the execution as scripted."""
        self.calls.append(
            ("wait", {"ids": ids, "timeout": timeout, "poll_interval": poll_interval})
        )
        if self.on_wait is not None:
            self.on_wait()
        if self.wait_errors:
            raise self.wait_errors.pop(0)
        if self.wait_error is not None:
            raise self.wait_error
        row = self.find(ids[0])
        row["status"] = COMPLETED if self.wait_status is None else self.wait_status(row)
        return [dict(row)]


class FakePlatform:
    """A client that has an executions endpoint, a token and a project."""

    def __init__(self, rows: list[dict[str, Any]] | None = None) -> None:
        """Build the endpoint over ``rows``."""
        self.executions = FakeExecutions(rows)
        self.project_id = PROJECT
        self.token = unsigned_token(time.time() + 10**6)


def unsigned_token(expiry: float | None, **extra: Any) -> str:
    """Return a token of three base64 parts whose payload carries ``exp``."""

    def part(content: dict[str, Any]) -> str:
        raw = json.dumps(content).encode()
        return base64.urlsafe_b64encode(raw).decode().rstrip("=")

    payload = dict(extra)
    if expiry is not None:
        payload["exp"] = expiry
    return f"{part({'alg': 'HS256', 'typ': 'JWT'})}.{part(payload)}.c2lnbmF0dXJl"


def runner_of(
    platform: FakePlatform,
    *,
    limits: RunLimits | None = None,
    timeout: float = TIMEOUT,
    guard: Any = None,
    stop: threading.Event | None = None,
) -> _StepRunner:
    """Build a step runner over a fake platform."""
    return _StepRunner(
        client=platform,
        run_id=RUN_ID,
        project_id=PROJECT,
        limits=limits or RunLimits(poll_interval_seconds=0.01),
        timeout_seconds=timeout,
        guard=guard or SimpleNamespace(check=lambda required=0.0: None),
        stop=stop or threading.Event(),
    )


def outcome_of(
    step: _FreeStep,
    smiles: list[str] | None,
    *,
    cap_hit: bool | None = None,
    adopted: bool = False,
    failures: tuple[str, ...] = (),
) -> _StepOutcome:
    """Build the outcome of a step that returned ``smiles`` (``None`` means it failed)."""
    result = (
        None
        if smiles is None
        else _Read(pd.DataFrame({"smiles": pd.Series(smiles, dtype=object)}), cap_hit)
    )
    return _StepOutcome(step, result, adopted, failures)


def scripted_steps(
    monkeypatch: pytest.MonkeyPatch,
    searches: list[_StepOutcome],
    enumerations: list[_StepOutcome],
) -> list[int]:
    """Make ``plan`` use these outcomes instead of running steps. Returns a call log."""
    calls: list[int] = []

    def run(self: CandidateWorkflow) -> tuple[list[_StepOutcome], list[_StepOutcome]]:
        calls.append(1)
        return searches, enumerations

    monkeypatch.setattr(CandidateWorkflow, "_run_free_steps", run)
    return calls


def pool(prefix: str, n: int) -> list[str]:
    """Return ``n`` distinct analogues of the hit that share its core."""
    return [f"{'C' * (i + 2)}C(=O)Nc1ccc({prefix})cc1" for i in range(n)]


@pytest.fixture()
def interruptible() -> Iterator[None]:
    """Make sure a simulated Ctrl-C reaches the main thread, whatever started the process."""
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    yield
    signal.signal(signal.SIGINT, previous)


# -- construction ----------------------------------------------------------------


def test_run_id_is_required() -> None:
    """A workflow cannot be built without a run id."""
    kwargs: dict[str, Any] = {
        "protein": None,
        "pocket": None,
        "reference_ligand": hit_ligand(),
        "reference_pose": None,
        "core": CORE,
        "budget": 5,
        "project_id": PROJECT,
        "client": base_client(),
    }

    with pytest.raises(TypeError, match="run_id"):
        CandidateWorkflow(**kwargs)


@pytest.mark.parametrize("run_id", ["short", "", "has space in it", None, 12345678])
def test_run_id_format_is_validated(run_id: Any) -> None:
    """A run id of the wrong format is refused with the pattern in the message."""
    with pytest.raises(ValueError, match="run_id"):
        make_workflow(run_id=run_id)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"budget": 0}, "budget"),
        ({"budget": True}, "budget"),
        ({"budget": 2.5}, "budget"),
        ({"budget": CANDIDATE_BUDGET_MAX + 1}, "budget"),
        ({"final_size": 0}, "final_size"),
        ({"final_size": 21}, "final_size"),
        ({"seed": -1}, "seed"),
        ({"seed": 2**31}, "seed"),
        ({"shares": {"best": 1.0}}, "shares"),
        ({"shares": {"score": -1.0}}, "share"),
        ({"search": {"modes": ("ECFP4",)}}, "search"),
        ({"enumeration": "yes"}, "enumeration"),
        ({"docking": 5}, "docking"),
        ({"limits": object()}, "limits"),
        ({"core_format": "inchi"}, "core_format"),
        ({"fixed_core_scope": "some"}, "fixed_core_scope"),
        ({"run_name": " "}, "run_name"),
        ({"fixed_core": "not a core ("}, "core"),
        ({"property_filters": "logp"}, "filter"),
        ({"project_id": "   "}, "project id is required"),
    ],
)
def test_constructor_validates_arguments(
    overrides: dict[str, Any], message: str
) -> None:
    """Every argument is checked when the workflow is built, and the message names it."""
    with pytest.raises(ValueError, match=message):
        make_workflow(**overrides)


def test_the_budget_is_bounded_on_both_sides_and_the_bound_is_itself_accepted() -> None:
    """A run registers and docks one ligand per candidate, so the budget has a ceiling; the ceiling itself is a valid budget."""
    assert make_workflow(budget=CANDIDATE_BUDGET_MAX)._budget == CANDIDATE_BUDGET_MAX
    assert make_workflow(budget=1)._budget == 1

    with pytest.raises(ValueError, match="at most"):
        make_workflow(budget=CANDIDATE_BUDGET_MAX + 1)


@pytest.mark.parametrize(
    "ligand",
    [
        SimpleNamespace(smiles=None),
        SimpleNamespace(),
        SimpleNamespace(smiles="   "),
        SimpleNamespace(smiles=12),
    ],
)
def test_hit_without_smiles_is_refused(ligand: Any) -> None:
    """The hit needs a structure to search for and to enumerate: blank text is none."""
    with pytest.raises(ValueError, match="SMILES"):
        make_workflow(reference_ligand=ligand)


def test_constructor_requires_a_project() -> None:
    """With neither a project argument nor a client project there is nowhere to work."""
    with pytest.raises(ValueError, match="project id is required"):
        make_workflow(project_id=None)

    client = base_client()
    client.project_id = OTHER_PROJECT
    workflow = make_workflow(project_id=None, client=client)

    assert workflow.project_id == OTHER_PROJECT


def test_default_label_final_size_and_properties() -> None:
    """The label defaults to the start of the run id and the final size to the budget when small."""
    workflow = make_workflow(budget=30)

    assert workflow.run_id == RUN_ID
    assert workflow.run_name == "run-abcd1234"
    assert workflow.project_id == PROJECT
    assert workflow._final_size == 30
    assert make_workflow(budget=500)._final_size == 100
    assert make_workflow(run_name="my run").run_name == "my run"


def test_nothing_is_staged_before_a_stage_has_run() -> None:
    """Before any stage the candidate table is empty with the table's columns, and nothing is dropped."""
    workflow = make_workflow()

    assert workflow.candidates.empty
    assert "candidate_id" in workflow.candidates.columns
    assert workflow.dropped.empty
    assert [stage.stage for stage in workflow._stages] == ["decompose"]
    assert workflow._stages[0].notes == ("sites:2",)
    copy = workflow.candidates
    copy["extra"] = 1
    assert "extra" not in workflow.candidates.columns


def test_run_client_carries_session_and_project_not_the_base_clients() -> None:
    """Every step runs on a client of its own whose session is the run id."""
    base = base_client()

    workflow = make_workflow(client=base)

    assert workflow._client is not base
    assert workflow._client._session == RUN_ID
    assert workflow._client.project_id == PROJECT
    assert base._session != RUN_ID
    assert base.project_id is None


def test_run_client_copies_timeout_and_retry_settings() -> None:
    """The client of the run behaves like the caller's: timeout, retries and tags."""
    base = base_client()
    base._client.timeout = httpx.Timeout(37.0)
    base.max_retries = 7
    base.retry_backoff_factor = 0.25
    base.max_retry_delay = 9.0
    base.tag = "a-tag"
    base.billing_tag = "a-billing-tag"
    base.record = True

    run_client = make_workflow(client=base)._client

    assert run_client._client.timeout == httpx.Timeout(37.0)
    assert run_client.max_retries == 7
    assert run_client.retry_backoff_factor == 0.25
    assert run_client.max_retry_delay == 9.0
    assert run_client.record is True
    assert run_client.tag == "a-tag"
    assert run_client.billing_tag == "a-billing-tag"
    assert run_client.base_url == base.base_url
    assert run_client._org_key == base._org_key


def test_run_client_keeps_the_base_clients_url_credentials_application_and_visibility() -> (
    None
):
    """Nothing but the session and the project differs from the caller's client, and each of these differs from a default."""
    base = DeepOriginClient(
        base_url="http://run-client.invalid",
        token=unsigned_token(time.time() + 10**6),
        org_key="another-organisation",
        _app=f"unit-{uuid.uuid4().hex[:8]}",
        _visibility="hidden",
        retry_backoff_factor=0.0,
    )

    run_client = make_workflow(client=base)._client

    assert run_client is not base
    assert run_client.base_url == "http://run-client.invalid/"
    assert run_client.token == base.token
    assert run_client._org_key == "another-organisation"
    assert run_client._app == base._app
    assert run_client._app != "python-client"
    assert run_client._visibility == "hidden"
    assert run_client._session == RUN_ID


def test_run_client_is_shared_per_run_id_and_takes_the_callers_current_settings() -> (
    None
):
    """A client with this session may already exist and ignores what it is built with, so the settings are assigned."""
    base = base_client()
    first = make_workflow(client=base)._client
    base.max_retries = 9
    base.record = True
    base._client.timeout = httpx.Timeout(41.0)

    second = make_workflow(client=base)._client

    assert second is first
    assert second.max_retries == 9
    assert second.record is True
    assert second._client.timeout == httpx.Timeout(41.0)


def failed_future(error: BaseException) -> futures.Future:
    """Return a future that has already failed with an error."""
    future: futures.Future = futures.Future()
    future.set_exception(error)
    return future


def collect_failed(
    *errors: BaseException, caplog: pytest.LogCaptureFixture
) -> tuple[BaseException, str]:
    """Collect workers that all failed before the wait began, and return the error that is raised and the log."""
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=candidate_workflow.logger.name):
        with pytest.raises(BaseException) as raised:
            CandidateWorkflow._collect([failed_future(error) for error in errors])
    return raised.value, caplog.text


@pytest.mark.parametrize("restriction_first", [True, False])
def test_both_stages_failing_together_report_a_platform_restriction_first_and_log_the_other(
    restriction_first: bool, caplog: pytest.LogCaptureFixture
) -> None:
    """A restriction names a limit the caller must change, so it is the error that is raised whichever stage had it, and the other error is logged."""
    for _ in range(25):
        restriction = PlatformRestrictionError(
            "the account is over its limit", action="raise the limit"
        )
        other = StageError(
            "the enumeration failed", stage="enumerate", fix="call again"
        )
        errors = (restriction, other) if restriction_first else (other, restriction)

        raised, log = collect_failed(*errors, caplog=caplog)

        assert raised is restriction
        assert "the enumeration failed" in log


def test_of_two_errors_of_one_kind_the_stage_submitted_first_reports_and_the_other_is_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The error does not depend on the order in which a set happens to hold the finished workers."""
    for _ in range(25):
        first = StageError("the search failed", stage="search", fix="call again")
        second = StageError(
            "the enumeration failed", stage="enumerate", fix="call again"
        )

        raised, log = collect_failed(first, second, caplog=caplog)

        assert raised is first
        assert "the enumeration failed" in log


def test_an_error_that_only_says_the_workers_were_stopped_is_not_the_one_reported(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A worker that saw the stop flag gives way to the worker whose error set it, and is not logged as a failure."""
    for _ in range(25):
        other = StageError(
            "the enumeration failed", stage="enumerate", fix="call again"
        )

        raised, log = collect_failed(_Stopped(), other, caplog=caplog)

        assert raised is other
        assert "another worker failed" not in log


def test_run_id_bound_to_another_project_is_refused() -> None:
    """A client of this run id already exists for another project: the run is not moved."""
    base = base_client()
    make_workflow(client=base, project_id=PROJECT)

    with pytest.raises(RunMismatchError, match="another project"):
        make_workflow(client=base, project_id=OTHER_PROJECT)


def test_a_run_id_bound_to_another_project_is_refused_before_the_settings_of_its_client_change() -> (
    None
):
    """The refusal leaves the client of the first workflow as it was: no tag, retry or timeout of the refused caller is copied onto it."""
    base = base_client()
    base.billing_tag = "centre-a"
    first = make_workflow(client=base, project_id=PROJECT)._client
    base.billing_tag = "centre-b"
    base.max_retries = 9

    with pytest.raises(RunMismatchError, match="another project"):
        make_workflow(client=base, project_id=OTHER_PROJECT)

    assert first.billing_tag == "centre-a"
    assert first.max_retries != 9


def test_a_construction_the_tool_classes_refuse_builds_no_client_for_the_run() -> None:
    """The run's client is built once the settings are accepted, so a refused workflow adds nothing to the registry of clients and nobody is left without a workflow to close."""
    run_id = str(uuid.uuid4())

    with pytest.raises(ValueError):
        make_workflow(run_id=run_id, enumeration=EnumerationSettings(radius=0))

    assert [key for key in DeepOriginClient._instances if key[4] == run_id] == []


def test_workflows_of_one_run_id_built_in_many_threads_share_one_client() -> None:
    """The registry of clients looks a client up and stores a new one without a lock, so the build of the client of a run is guarded, and every workflow of one run id gets the same client."""
    for _ in range(5):
        run_id = str(uuid.uuid4())
        base = base_client()
        barrier = threading.Barrier(8)
        built: list[CandidateWorkflow] = []

        def build(
            run_id: str = run_id,
            base: DeepOriginClient = base,
            barrier: threading.Barrier = barrier,
            built: list[CandidateWorkflow] = built,
        ) -> None:
            barrier.wait()
            built.append(make_workflow(run_id=run_id, client=base))

        threads = [threading.Thread(target=build) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(60)

        assert len(built) == 8
        assert len({id(workflow._client) for workflow in built}) == 1
        assert [key for key in DeepOriginClient._instances if key[4] == run_id] == [
            built[0]._client._cache_key
        ]


_FORK_SCRIPT = """
import os, signal, threading
from deeporigin.drug_discovery import candidate_workflow as m

held, release = threading.Event(), threading.Event()

def hold():
    with m._RUN_CLIENTS:
        held.set()
        release.wait()

threading.Thread(target=hold, daemon=True).start()
held.wait()
pid = os.fork()
if pid == 0:
    signal.alarm(20)
    with m._RUN_CLIENTS:
        os._exit(0)
_, status = os.waitpid(pid, 0)
release.set()
print('child exit', os.waitstatus_to_exitcode(status))
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_a_forked_child_does_not_inherit_the_run_client_lock_another_thread_holds() -> (
    None
):
    """A thread holds the lock at fork time; the child must still be able to build a client instead of waiting for a release that never comes."""
    done = subprocess.run(
        [sys.executable, "-c", _FORK_SCRIPT],
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert "child exit 0" in done.stdout, done.stdout + done.stderr


def test_bad_core_or_hit_without_substituents_fails_at_construction() -> None:
    """A core the hit does not contain, or one that leaves nothing to vary, stops construction."""
    with pytest.raises(ValueError):
        make_workflow(core="C1CCCCC1N")
    with pytest.raises(ValueError):
        make_workflow(core=HIT)


def test_an_ambiguous_core_is_refused_without_offering_an_argument_the_workflow_lacks() -> (
    None
):
    """The helper offers allow_multiple_matches; the workflow has no such argument, so its message points at the helper instead."""
    hit = "Cc1ccc(NC(=O)c2ccc(NC(=O)c3ccc(C)cc3)cc2)cc1"

    with pytest.raises(ValueError, match="more than one place") as helper:
        attachment_sites(hit, CORE, core_format="smiles")
    with pytest.raises(ValueError, match="more than one place") as built:
        make_workflow(reference_ligand=hit_ligand(hit))

    assert "pass allow_multiple_matches=True" in str(helper.value)
    assert (
        "allow_multiple_matches" not in inspect.signature(CandidateWorkflow).parameters
    )
    assert "pass allow_multiple_matches" not in str(built.value)
    assert "make the core more specific" in str(built.value)
    assert "call attachment_sites yourself" in str(built.value)


def test_sites_are_the_groups_outside_the_core() -> None:
    """The workflow knows the sites before any request is made."""
    workflow = make_workflow()

    assert dict(workflow._sites) == {"s1": (0, 1, 2, 3), "s2": (8,)}


def test_exclude_is_read_once_so_a_generator_is_not_consumed() -> None:
    """An iterator of structures to exclude is kept, not exhausted by the first check."""
    workflow = make_workflow(exclude=(smiles for smiles in ("CCO", "CCN")))

    assert tuple(workflow._exclude) == ("CCO", "CCN")


@pytest.mark.parametrize(
    ("argument", "value"),
    [
        ("shares", 5),
        ("exclude", 5),
        ("shares", "score"),
        ("exclude", object()),
        ("property_filters", 5),
        ("property_filters", object()),
        ("fixed_core", 5),
        ("fixed_core", ""),
        ("client", 5),
        ("client", "a client"),
    ],
)
def test_an_argument_of_the_wrong_type_is_refused_as_a_value_error(
    argument: str, value: Any
) -> None:
    """Every plain-value or settings argument of the constructor is a ValueError naming it, not the type error of the first thing that tried to use it."""
    with pytest.raises(ValueError, match=rf"^{argument} "):
        make_workflow(**{argument: value})


def test_fixed_core_defaults_to_the_core() -> None:
    """Without a fixed core of its own, enumerated candidates must keep the core."""
    assert make_workflow()._fixed_core == CORE
    assert make_workflow(fixed_core="c1ccccc1N")._fixed_core == "c1ccccc1N"


def test_tool_classes_check_their_own_settings_at_construction() -> None:
    """A search limit or an enumeration count the tool would refuse stops construction."""
    with pytest.raises(ValueError):
        make_workflow(search=SearchSettings(limit=0))
    with pytest.raises(ValueError):
        make_workflow(enumeration=EnumerationSettings(target_count=10**6))
    with pytest.raises(ValueError):
        make_workflow(enumeration=EnumerationSettings(**{"radius": "two"}))


def test_every_site_is_checked_against_the_job_type_at_construction() -> None:
    """A scaffold takes one attachment atom: a later site of several atoms fails now, not after the searches were created."""
    two_kinds_of_site = hit_ligand("Cc1ccc(N(C)C)cc1")
    scaffold = EnumerationSettings(job_type="SCAFFOLD")

    workflow = make_workflow(
        reference_ligand=hit_ligand("Cc1ccc(O)cc1"), enumeration=scaffold
    )
    assert [len(atoms) for atoms in workflow._sites.values()] == [1, 1]
    with pytest.raises(ValueError, match="exactly one replace_ix"):
        make_workflow(reference_ligand=two_kinds_of_site, enumeration=scaffold)
    analogue = make_workflow(reference_ligand=two_kinds_of_site)
    assert [len(atoms) for atoms in analogue._sites.values()] == [1, 3]


def test_disabled_enumeration_needs_no_enumerator_check() -> None:
    """With enumeration off its settings are not sent anywhere, so they are not checked.

    The settings are the ones the check refuses for this hit: a scaffold takes
    one attachment atom and the second site has three.
    """
    scaffold_a_site_cannot_take = EnumerationSettings(
        enabled=False, job_type="SCAFFOLD"
    )

    workflow = make_workflow(
        reference_ligand=hit_ligand("Cc1ccc(N(C)C)cc1"),
        enumeration=scaffold_a_site_cannot_take,
    )

    assert workflow._enumeration.enabled is False
    assert [len(atoms) for atoms in workflow._sites.values()] == [1, 3]


def test_a_hit_that_is_not_a_ligand_is_refused_with_a_message_that_names_it() -> None:
    """The tool classes refuse a hit of another type, and the message says what was expected."""
    with pytest.raises(ValueError, match="must be a Ligand"):
        make_workflow(reference_ligand=SimpleNamespace(smiles=HIT))


def test_package_lazy_export_resolves_candidate_workflow() -> None:
    """The class is reachable from the package without importing the module first."""
    from deeporigin import drug_discovery

    assert drug_discovery.CandidateWorkflow is CandidateWorkflow
    assert "CandidateWorkflow" in drug_discovery.__all__
    assert set(drug_discovery._LAZY_IMPORTS) <= set(drug_discovery.__all__)


# -- settings -------------------------------------------------------------------


def test_search_settings_defaults_and_normalisation() -> None:
    """Lists become tuples and the defaults are the tool's."""
    settings = SearchSettings(modes=["MCS"], libraries=["onepot"])

    assert settings.modes == ("MCS",)
    assert settings.libraries == ("onepot",)
    assert SearchSettings().modes == ("ECFP4", "MCS")
    assert SearchSettings().tool_version is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"modes": ()},
        {"modes": ("ECFP9",)},
        {"modes": ("MCS", "MCS")},
        {"modes": "MCS"},
        {"modes": {"MCS"}},
        {"modes": 5},
        {"libraries": ()},
        {"libraries": []},
        {"libraries": "onepot"},
        {"libraries": {"onepot"}},
        {"libraries": (1,)},
        {"limit": True},
        {"limit": 1.5},
        {"threshold": float("nan")},
        {"threshold": -0.1},
        {"tool_version": ""},
        {"timeout_seconds": 0},
    ],
)
def test_search_settings_refuse_bad_values(kwargs: dict[str, Any]) -> None:
    """A field that cannot be right is refused when the settings are built."""
    with pytest.raises(ValueError, match="search"):
        SearchSettings(**kwargs)


@pytest.mark.parametrize(
    "record",
    [candidate_workflow.WorkflowPlan, WorkflowStatus, _FreeState],
    ids=["plan", "status", "free_state"],
)
def test_a_plan_a_status_and_the_free_state_are_equal_only_to_themselves(
    record: type,
) -> None:
    """They hold a table, so two with the same fields are not equal and one can be kept in a set."""
    first = record(**{field.name: None for field in fields(record)})
    second = replace(first)

    assert first == first
    assert first != second
    assert len({first, second}) == 2


@pytest.mark.parametrize(
    "record",
    [_Read, _FreeStep, _StepOutcome, _FreeState],
    ids=["read", "step", "outcome", "free_state"],
)
def test_what_a_free_step_is_made_of_cannot_be_reassigned(record: type) -> None:
    """A step, what it read, how it ended and what the free steps produced are built once: no field can be set again."""
    names = [field.name for field in fields(record)]
    built = record(**dict.fromkeys(names))

    for name in names:
        with pytest.raises(FrozenInstanceError):
            setattr(built, name, 1)


def test_each_search_mode_can_be_given_its_own_similarity_cutoff() -> None:
    """A mapping gives every mode its own cutoff; a plain number applies to all of them."""
    shared = SearchSettings()
    per_mode = SearchSettings(threshold={"ECFP4": 0.4, "MCS": 0.7})

    assert shared.threshold_for("ECFP4") == shared.threshold_for("MCS")
    assert per_mode.threshold_for("ECFP4") == 0.4
    assert per_mode.threshold_for("MCS") == 0.7
    assert dict(per_mode.threshold) == {"ECFP4": 0.4, "MCS": 0.7}


def test_settings_with_a_cutoff_per_mode_copy_pickle_and_hash_like_the_others() -> None:
    """A settings object can be copied, pickled and used as a key whether the cutoff is one number or one per mode, and the mapping stays read-only."""
    per_mode = SearchSettings(threshold={"ECFP4": 0.4, "MCS": 0.7})

    for clone in (
        copy.copy(per_mode),
        copy.deepcopy(per_mode),
        pickle.loads(pickle.dumps(per_mode)),
        replace(per_mode, limit=per_mode.limit),
    ):
        assert clone == per_mode
        assert hash(clone) == hash(per_mode)
        assert clone.threshold_for("ECFP4") == 0.4
        assert clone.threshold_for("MCS") == 0.7
    assert per_mode != SearchSettings(threshold={"ECFP4": 0.4, "MCS": 0.8})
    assert hash(SearchSettings()) == hash(pickle.loads(pickle.dumps(SearchSettings())))
    with pytest.raises(TypeError):
        per_mode.threshold["MCS"] = 0.9  # type: ignore[index]
    for write in (
        lambda numbers: numbers.update(MCS=0.1),
        lambda numbers: numbers.pop("MCS"),
        lambda numbers: numbers.popitem(),
        lambda numbers: numbers.setdefault("TANIMOTO", 0.5),
        lambda numbers: numbers.clear(),
        lambda numbers: numbers.__delitem__("MCS"),
        lambda numbers: operator.ior(numbers, {"TANIMOTO": 0.5}),
    ):
        with pytest.raises(TypeError):
            write(per_mode.threshold)
    assert dict(per_mode.threshold) == {"ECFP4": 0.4, "MCS": 0.7}
    assert json.loads(json.dumps(asdict(per_mode)))["threshold"] == {
        "ECFP4": 0.4,
        "MCS": 0.7,
    }
    assert list(per_mode.threshold) == ["ECFP4", "MCS"]
    assert repr(per_mode.threshold) == "{'ECFP4': 0.4, 'MCS': 0.7}"
    with pytest.raises(KeyError):
        per_mode.threshold["TANIMOTO"]


def test_settings_with_the_same_cutoffs_given_another_way_are_equal_and_hash_alike() -> (
    None
):
    """A cutoff given as a whole number or in another order of the modes is the same cutoff, so the settings and the mapping they hold hash alike."""
    first = SearchSettings(threshold={"ECFP4": 1, "MCS": 0.5})
    second = SearchSettings(threshold={"MCS": 0.5, "ECFP4": 1.0})

    assert first == second
    assert hash(first) == hash(second)
    assert {first: "kept"}[second] == "kept"
    assert first != SearchSettings(threshold={"MCS": 1, "ECFP4": 0.5})
    one = candidate_workflow._ModeNumbers({"ECFP4": 1.0, "MCS": 0.5})
    other = candidate_workflow._ModeNumbers({"MCS": 0.5, "ECFP4": 1.0})
    assert one == other
    assert hash(one) == hash(other)


def test_a_cutoff_per_mode_reaches_the_search_object_and_only_its_own_step() -> None:
    """Each search is built and named with its own cutoff, so one mode's change leaves the other's step alone."""
    client = base_client()
    client.project_id = PROJECT
    shared = SearchSettings(threshold=0.4)
    per_mode = SearchSettings(threshold={"ECFP4": 0.4, "MCS": 0.7})

    searches = {
        mode: factory_of(client, search=per_mode).make_search(mode)
        for mode in ("ECFP4", "MCS")
    }

    assert (searches["ECFP4"].threshold, searches["MCS"].threshold) == (0.4, 0.7)
    for mode, same in (("ECFP4", True), ("MCS", False)):
        changed = factory_of(client, search=per_mode).search_step(mode).digest
        assert (
            changed == factory_of(client, search=shared).search_step(mode).digest
        ) is same


@pytest.mark.parametrize(
    "threshold",
    [
        {"ECFP4": 0.4},
        {"ECFP4": 0.4, "MCS": 0.7, "TANIMOTO": 0.5},
        {"ECFP4": 0.4, "MCS": float("inf")},
        {"ECFP4": 0.4, "MCS": None},
        {1: 0.4, "MCS": 0.7},
    ],
)
def test_a_cutoff_mapping_must_name_every_mode_with_a_number(threshold: Any) -> None:
    """A mapping that leaves a mode out, names an unknown one or holds a value that is not a number is refused."""
    with pytest.raises(ValueError, match="search.threshold"):
        SearchSettings(threshold=threshold)


def test_numpy_whole_numbers_are_made_plain_ints() -> None:
    """The tool classes refuse NumPy integers, so the settings convert them."""
    search = SearchSettings(limit=np.int64(50))
    enumeration = EnumerationSettings(target_count=np.int32(20), seed=np.int64(9))

    assert type(search.limit) is int
    assert type(enumeration.target_count) is int
    assert type(enumeration.seed) is int
    make_workflow(search=search, enumeration=enumeration)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"enabled": 1},
        {"job_type": "ANALOGS"},
        {"job_type": ["SCAFFOLD"]},
        {"job_type": {"SCAFFOLD": 1}},
        {"job_type": None},
        {"target_count": True},
        {"seed": 1.5},
        {"radius": None},
        {"max_fragment_size": "ten"},
        {"max_parallel_sites": 0},
        {"tool_version": " "},
    ],
)
def test_enumeration_settings_refuse_bad_values(kwargs: dict[str, Any]) -> None:
    """A field that cannot be right is refused when the settings are built."""
    with pytest.raises(ValueError, match="enumeration"):
        EnumerationSettings(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_free_step_attempts": 0},
        {"max_free_step_attempts": True},
        {"token_margin_seconds": -1},
        {"min_token_seconds_at_start": float("inf")},
        {"poll_interval_seconds": 0},
        {"ingestion_timeout_seconds": float("nan")},
        {"ingestion_timeout_seconds": 0},
        {"ingestion_timeout_seconds": -1.0},
    ],
)
def test_run_limits_refuse_bad_values(kwargs: dict[str, Any]) -> None:
    """Limits are numbers in a range, whatever they are used for."""
    with pytest.raises(ValueError, match="limits"):
        RunLimits(**kwargs)


def test_run_limits_defaults() -> None:
    """The defaults are the ones the workflow is documented with."""
    limits = RunLimits()

    assert limits.max_free_step_attempts == 2
    assert limits.token_margin_seconds == 900.0
    assert limits.min_token_seconds_at_start == 7200.0
    assert limits.poll_interval_seconds == 5.0
    assert limits.ingestion_timeout_seconds > 0


@pytest.mark.parametrize("cls", [SearchSettings, EnumerationSettings, RunLimits])
def test_settings_cannot_be_changed_and_take_no_value_by_position(cls: Any) -> None:
    """A run reads its settings while it works, and a step name carries them: they are fixed when they are built, and every one of them is named."""
    settings = cls()
    first = next(iter(vars(settings)))

    with pytest.raises(FrozenInstanceError):
        setattr(settings, first, getattr(settings, first))
    with pytest.raises(TypeError):
        cls(1)


def test_the_workflow_takes_every_argument_by_keyword() -> None:
    """Nothing is given by position, so an argument added later can never change what an existing call means."""
    parameters = list(inspect.signature(CandidateWorkflow).parameters.values())

    assert parameters
    assert all(
        parameter.kind is inspect.Parameter.KEYWORD_ONLY for parameter in parameters
    ), [
        parameter.name
        for parameter in parameters
        if parameter.kind is not inspect.Parameter.KEYWORD_ONLY
    ]
    with pytest.raises(TypeError):
        CandidateWorkflow(SimpleNamespace())  # type: ignore[misc]


# -- the token guard -------------------------------------------------------------


def guard_for(
    token: str, *, margin: float = 900.0, start: float = 7200.0
) -> _TokenGuard:
    """Build a guard that watches a client holding ``token``."""
    return _TokenGuard(
        SimpleNamespace(token=token), margin_seconds=margin, min_start_seconds=start
    )


def test_token_guard_passes_a_token_that_lasts() -> None:
    """A token with more than the requirement and the margin left lets the step start."""
    guard = guard_for(unsigned_token(time.time() + 10_000))

    guard.check()
    guard.check(required=7_200.0)
    assert guard.seconds_left() == pytest.approx(10_000, abs=5)


def test_token_guard_stops_a_token_too_close_to_expiry() -> None:
    """A token that expires within the requirement plus the margin stops the step, with the numbers."""
    guard = guard_for(unsigned_token(time.time() + 1_000))

    guard.check()
    with pytest.raises(TokenExpiryError) as raised:
        guard.check(required=500.0)

    assert raised.value.required == 500.0
    assert raised.value.seconds_left == pytest.approx(1_000, abs=5)
    assert "new token" in str(raised.value)


def test_token_guard_stops_an_expired_token() -> None:
    """A token that has expired is refused, and the message does not show negative seconds."""
    guard = guard_for(unsigned_token(time.time() - 60))

    with pytest.raises(TokenExpiryError, match="expires in 0 s"):
        guard.check()


@pytest.mark.parametrize(
    "token", ["not-a-token", "a.b.c", unsigned_token(None), "", unsigned_token("soon")]
)
def test_token_of_unknown_shape_is_tolerated_with_one_warning(
    token: str, caplog: pytest.LogCaptureFixture
) -> None:
    """A token of another shape is not an error: the check is off and that is said once."""
    guard = guard_for(token)

    with caplog.at_level(logging.WARNING, logger=candidate_workflow.logger.name):
        guard.check(required=10**9)
        guard.check(required=10**9)
        assert guard.seconds_left() is None

    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "no readable expiry" in warnings[0].getMessage()


def test_token_guard_reads_the_current_token_each_time() -> None:
    """The expiry is read at every check, not once at construction."""
    client = SimpleNamespace(token=unsigned_token(time.time() + 10_000))
    guard = _TokenGuard(client, margin_seconds=10.0, min_start_seconds=0.0)
    guard.check(required=5_000.0)

    client.token = unsigned_token(time.time() + 100)

    with pytest.raises(TokenExpiryError):
        guard.check(required=5_000.0)


def test_token_close_to_expiry_stops_before_any_create(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run needs hours of token at its start: with less, nothing is created."""
    workflow = make_workflow(limits=RunLimits(min_token_seconds_at_start=7200.0))
    workflow._guard = guard_for(unsigned_token(time.time() + 3_600), start=7200.0)
    calls = scripted_steps(monkeypatch, [], [])

    with pytest.raises(TokenExpiryError) as raised:
        workflow.plan()

    assert calls == []
    assert raised.value.required == 7200.0


def scripted_pool(monkeypatch: pytest.MonkeyPatch, n: int = 3) -> list[int]:
    """Make ``plan`` return ``n`` candidates from one search, without running a step."""
    step = step_of(EXECUTION_STEP_SEARCH, "mcs")
    return scripted_steps(monkeypatch, [outcome_of(step, pool("O", n))], [])


def test_the_default_limits_are_the_ones_the_run_checks_its_token_against(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The limits reach the guard: by default a run starts only with its 7,200 s plus the 900 s margin of token left."""
    workflow = make_workflow()
    workflow._client.token = unsigned_token(time.time() + 7_500)
    calls = scripted_pool(monkeypatch)

    with pytest.raises(TokenExpiryError) as raised:
        workflow.plan()

    assert calls == []
    assert raised.value.required == 7200.0
    assert "8100 s" in str(raised.value)


def test_a_token_that_outlasts_the_default_limits_starts_the_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The other side of the boundary: a token above the requirement and the margin starts."""
    workflow = make_workflow()
    workflow._client.token = unsigned_token(time.time() + 9_000)
    scripted_pool(monkeypatch)

    assert len(workflow.plan().candidates) == 3


def test_limits_of_the_callers_own_are_the_ones_the_run_checks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both limits are read from the settings, not hard-coded: 1,000 s of token is enough for 500 plus 400 and not for 700 plus 400."""
    scripted_pool(monkeypatch)
    enough = make_workflow(
        limits=RunLimits(token_margin_seconds=400.0, min_token_seconds_at_start=500.0)
    )
    enough._client.token = unsigned_token(time.time() + 1_000)
    short = make_workflow(
        limits=RunLimits(token_margin_seconds=400.0, min_token_seconds_at_start=700.0)
    )
    short._client.token = unsigned_token(time.time() + 1_000)

    assert len(enough.plan().candidates) == 3
    with pytest.raises(TokenExpiryError) as raised:
        short.plan()

    assert raised.value.required == 700.0


# -- the step runner -------------------------------------------------------------


def test_runner_creates_a_step_that_does_not_exist_and_reads_it() -> None:
    """With nothing on the platform the step is created, and the execution it returns is waited for."""
    platform = FakePlatform()
    created: list[str] = []

    def create() -> tuple[dict[str, Any], None]:
        dto = dto_of(step, status=RUNNING)
        platform.executions.rows.append(dto)
        created.append(dto["executionId"])
        return dto, None

    step = step_of(EXECUTION_STEP_SEARCH, "ecfp4", create=create)

    [outcome] = runner_of(platform).run([step])

    assert outcome.result is not None
    assert outcome.result.frame["smiles"].tolist() == created
    assert outcome.adopted is False
    assert outcome.failures == ()
    assert platform.executions.kinds() == ["list", "wait"]


def test_runner_adopts_a_completed_step_without_creating_anything() -> None:
    """A step the platform already holds is read, not created again."""
    step = step_of(EXECUTION_STEP_SEARCH, "ecfp4")
    platform = FakePlatform([dto_of(step)])

    [outcome] = runner_of(platform).run([step])

    assert outcome.adopted is True
    assert outcome.result is not None
    assert platform.executions.kinds() == ["list", "get"]


def test_runner_adopts_a_running_step_and_waits_in_short_slices() -> None:
    """A step that is still running is waited for, in slices so that a stop is seen at once."""
    step = step_of(EXECUTION_STEP_SEARCH, "mcs")
    platform = FakePlatform([dto_of(step, status=RUNNING)])

    [outcome] = runner_of(platform, timeout=10_000.0).run([step])

    assert outcome.adopted is True
    waits = [call for kind, call in platform.executions.calls if kind == "wait"]
    assert len(waits) == 1
    assert waits[0]["timeout"] <= 60.0


def test_runner_starts_every_step_before_it_waits_for_any() -> None:
    """Both searches are created first, so they run on the platform at the same time."""
    platform = FakePlatform()
    first = step_of(EXECUTION_STEP_SEARCH, "ecfp4")
    second = step_of(EXECUTION_STEP_SEARCH, "mcs")

    def creating(step: _FreeStep) -> Callable[[], tuple[dict[str, Any], None]]:
        def create() -> tuple[dict[str, Any], None]:
            dto = dto_of(step, status=RUNNING)
            platform.executions.rows.append(dto)
            platform.executions.calls.append(("create", step.index))
            return dto, None

        return create

    steps = [
        _FreeStep(**{**vars(step), "create": creating(step)})
        for step in (first, second)
    ]

    outcomes = runner_of(platform).run(steps)

    assert [outcome.result is not None for outcome in outcomes] == [True, True]
    kinds = [
        kind for kind, _ in platform.executions.calls if kind in {"create", "wait"}
    ]
    assert kinds == ["create", "create", "wait", "wait"]


def test_free_step_in_quoted_state_is_refused() -> None:
    """A free tool never parks: one that does has become a priced tool, so it is cancelled and refused."""
    step = step_of(EXECUTION_STEP_SEARCH, "ecfp4")
    platform = FakePlatform([dto_of(step, status=QUOTED, quote=3.0)])

    with pytest.raises(ApprovalError, match="parked as a quote") as raised:
        runner_of(platform).run([step])

    assert platform.executions.kinds().count("cancel") == 1
    assert platform.executions.rows[0]["status"] == CANCELLED
    assert raised.value.stage == "search"
    assert "not confirmed" in str(raised.value)
    assert "was cancelled" in str(raised.value)
    assert "its tool may no longer be free, or the platform wants this" in str(
        raised.value
    ), "the cause is not claimed"
    assert "why the platform wants it approved" in raised.value.footer


def test_runner_refuses_a_step_that_parks_while_it_is_waited_for() -> None:
    """A quote that appears after the create is cancelled too, and an enumeration names its stage."""
    step = step_of(EXECUTION_STEP_ENUM, "s1")
    platform = FakePlatform([dto_of(step, status=RUNNING)])
    platform.executions.wait_status = lambda row: QUOTED

    with pytest.raises(ApprovalError) as raised:
        runner_of(platform).run([step])

    assert "cancel" in platform.executions.kinds()
    assert raised.value.stage == "enumerate"


def test_runner_still_refuses_when_the_cancel_of_the_quote_fails(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A cancel that fails is logged, the refusal is raised all the same, and the message does not claim the quote is gone."""
    step = step_of(EXECUTION_STEP_SEARCH, "ecfp4")
    platform = FakePlatform([dto_of(step, status=QUOTED)])
    platform.executions.cancel_errors = [DeepOriginException(message="cannot cancel")]

    with caplog.at_level(logging.WARNING, logger=candidate_workflow.logger.name):
        with pytest.raises(ApprovalError) as raised:
            runner_of(platform).run([step])

    assert "could not cancel the parked quote" in caplog.text
    assert "not confirmed" in str(raised.value)
    assert "was cancelled" not in str(raised.value)
    assert "could not be cancelled" in str(raised.value)
    assert "may still be parked" in str(raised.value)
    assert "is still parked" not in str(raised.value), "it is not known to be parked"
    assert platform.executions.rows[0]["status"] == QUOTED


def create_that_adds(
    platform: FakePlatform, step: _FreeStep, status: str, reason: Any = None
) -> Callable[[], tuple[dict[str, Any], None]]:
    """Return a create that stores an execution of the step in the given state."""

    def create() -> tuple[dict[str, Any], None]:
        dto = dto_of(step, status=status, reason=reason)
        platform.executions.rows.append(dto)
        platform.executions.calls.append(("create", step.index))
        return dto, None

    return create


def test_failed_free_step_is_recreated_then_stops() -> None:
    """Two attempts are allowed: a step that fails twice ends with both reasons and no third create."""
    platform = FakePlatform()
    step = step_of(EXECUTION_STEP_SEARCH, "ecfp4")
    step = _FreeStep(
        **{
            **vars(step),
            "create": create_that_adds(
                platform, step, FAILED, {"message": "out of memory"}
            ),
        }
    )
    platform.executions.wait_status = lambda row: FAILED

    [outcome] = runner_of(platform).run([step])

    assert outcome.result is None
    assert len(outcome.failures) == 2
    assert all(FAILED in line for line in outcome.failures)
    assert platform.executions.kinds().count("create") == 2
    assert platform.executions.kinds().count("create") == len(platform.executions.rows)


def test_an_ended_execution_of_another_kind_is_not_an_attempt_of_the_step() -> None:
    """Attempts are told apart by kind, index and hash together: the same index and hash under another kind is another step."""
    step = step_of(EXECUTION_STEP_SEARCH, "ecfp4")
    own = dto_of(step, status=FAILED)
    other_kind = make_dto(
        run_id=RUN_ID,
        step=EXECUTION_STEP_ENUM,
        index=step.index,
        params=SEARCH_PARAMS,
        status=FAILED,
        reason=None,
        session=RUN_ID,
        project=PROJECT,
    )
    runner = runner_of(FakePlatform([other_kind, own]))

    failed = runner._failed(runner._rows(), step)

    assert list(failed["execution_id"]) == [own["executionId"]]


def test_runner_reads_the_failed_attempts_from_the_platform_not_from_memory() -> None:
    """Both attempts failed before a restart: nothing is created, and the reasons are reported."""
    step = step_of(EXECUTION_STEP_SEARCH, "ecfp4")
    platform = FakePlatform(
        [
            dto_of(step, status=FAILED, reason={"message": "first failure"}),
            dto_of(step, status=FAILED, reason={"code": "SecondFailure"}),
        ]
    )

    [outcome] = runner_of(platform).run([step])

    assert outcome.result is None
    assert platform.executions.kinds().count("create") == 0
    assert any("first failure" in line for line in outcome.failures)
    assert any("SecondFailure" in line for line in outcome.failures)


def test_runner_counts_an_adopted_execution_that_fails_as_an_attempt() -> None:
    """An adopted execution that ends failed uses up an attempt: with two allowed, one more is created."""
    platform = FakePlatform()
    step = step_of(EXECUTION_STEP_SEARCH, "ecfp4")
    adopted = dto_of(step, status=RUNNING)
    platform.executions.rows.append(adopted)
    platform.executions.wait_status = lambda row: FAILED
    step = _FreeStep(
        **{**vars(step), "create": create_that_adds(platform, step, FAILED)}
    )

    [outcome] = runner_of(platform).run([step])

    assert outcome.result is None
    assert platform.executions.kinds().count("create") == 1
    assert len(outcome.failures) == 2
    assert len(platform.executions.rows) == 2


def test_outcome_says_adopted_only_when_the_execution_that_was_read_was_found() -> None:
    """An adopted execution that failed and was created again gives an outcome that is not adopted."""
    platform = FakePlatform()
    step = step_of(EXECUTION_STEP_SEARCH, "ecfp4")
    platform.executions.rows.append(dto_of(step, status=RUNNING))
    statuses = iter([FAILED, COMPLETED])
    platform.executions.wait_status = lambda row: next(statuses)
    step = _FreeStep(
        **{**vars(step), "create": create_that_adds(platform, step, RUNNING)}
    )

    [outcome] = runner_of(platform).run([step])

    assert outcome.result is not None
    assert outcome.adopted is False


def test_runner_creates_the_second_attempt_after_one_failure_on_the_platform() -> None:
    """One failed execution on the platform leaves one attempt, which is created."""
    platform = FakePlatform()
    step = step_of(EXECUTION_STEP_SEARCH, "ecfp4")
    platform.executions.rows.append(dto_of(step, status=FAILED))
    step = _FreeStep(
        **{**vars(step), "create": create_that_adds(platform, step, COMPLETED)}
    )

    [outcome] = runner_of(platform).run([step])

    assert outcome.result is not None
    assert outcome.adopted is False
    assert platform.executions.kinds().count("create") == 1


def test_a_failed_attempt_of_one_step_leaves_the_other_steps_attempts_alone() -> None:
    """Two searches that failed once each: the attempts are counted per step, so both are created again."""
    platform = FakePlatform()
    ecfp4 = step_of(EXECUTION_STEP_SEARCH, "ecfp4")
    mcs = step_of(EXECUTION_STEP_SEARCH, "mcs")
    platform.executions.rows.extend(
        [dto_of(ecfp4, status=FAILED), dto_of(mcs, status=FAILED)]
    )
    steps = [
        _FreeStep(
            **{**vars(step), "create": create_that_adds(platform, step, COMPLETED)}
        )
        for step in (ecfp4, mcs)
    ]

    outcomes = runner_of(platform).run(steps)

    assert [outcome.result is not None for outcome in outcomes] == [True, True]
    assert platform.executions.kinds().count("create") == 2


def test_a_failed_attempt_under_other_inputs_leaves_this_steps_attempts_alone() -> None:
    """A failed execution of the same step under an older hash was another request, so it is not one of this step's attempts.

    The older one is a create the tool rejected, the one kind of failed
    execution that can sit beside attempts of other inputs: any other kind of
    older execution that ran would have stopped the call as a change of inputs.
    """
    platform = FakePlatform()
    step = step_of(EXECUTION_STEP_SEARCH, "ecfp4")
    other_inputs = make_dto(
        run_id=RUN_ID,
        step=EXECUTION_STEP_SEARCH,
        index="ecfp4",
        params={"hit": OTHER_HIT, "mode": "ECFP4"},
        status=FAILED,
        reason={
            "code": "SubmissionFailed",
            "message": "the inputs were rejected",
            "detail": [{"title": "Ligand Smiles Embed", "check_name": "x"}],
        },
        session=RUN_ID,
        project=PROJECT,
    )
    platform.executions.rows.extend([other_inputs, dto_of(step, status=FAILED)])
    step = _FreeStep(
        **{**vars(step), "create": create_that_adds(platform, step, COMPLETED)}
    )

    [outcome] = runner_of(platform).run([step])

    assert outcome.result is not None
    assert platform.executions.kinds().count("create") == 1


@pytest.mark.parametrize("status", [FAILED, FAILED_QUOTATION, INSUFFICIENT_FUNDS])
def test_runner_counts_every_ended_attempt_the_platform_shows(status: str) -> None:
    """An execution that ended in a status a resume never adopts used up an attempt, whichever of them it is."""
    platform = FakePlatform()
    step = step_of(EXECUTION_STEP_SEARCH, "ecfp4")
    platform.executions.rows.append(dto_of(step, status=status))
    platform.executions.rows.append(dto_of(step, status=status))

    [outcome] = runner_of(platform).run([step])

    assert outcome.result is None
    assert platform.executions.kinds().count("create") == 0
    assert len(outcome.failures) == 2


@pytest.mark.parametrize("status", [FAILED_QUOTATION, INSUFFICIENT_FUNDS])
def test_runner_leaves_one_attempt_after_one_ended_execution(status: str) -> None:
    """One ended execution is one attempt of the two: the other is created, and that is the last one."""
    platform = FakePlatform()
    step = step_of(EXECUTION_STEP_SEARCH, "ecfp4")
    platform.executions.rows.append(dto_of(step, status=status))
    step = _FreeStep(
        **{**vars(step), "create": create_that_adds(platform, step, status)}
    )

    [outcome] = runner_of(platform).run([step])

    assert outcome.result is None
    assert platform.executions.kinds().count("create") == 1


def test_a_step_with_no_attempt_left_needs_a_higher_limit_to_be_created_again() -> None:
    """What the stop tells the caller has to be true: the same limits create nothing at all, a higher one creates the step again."""
    platform = FakePlatform()
    step = step_of(EXECUTION_STEP_SEARCH, "ecfp4")
    platform.executions.rows.append(dto_of(step, status=FAILED))
    platform.executions.rows.append(dto_of(step, status=FAILED))
    step = _FreeStep(
        **{**vars(step), "create": create_that_adds(platform, step, COMPLETED)}
    )

    [stopped] = runner_of(platform).run([step])
    [retried] = runner_of(
        platform,
        limits=RunLimits(max_free_step_attempts=3, poll_interval_seconds=0.01),
    ).run([step])

    assert stopped.result is None
    assert retried.result is not None
    assert platform.executions.kinds().count("create") == 1


def test_runner_does_not_count_a_cancelled_execution_as_a_failed_attempt() -> None:
    """A cancelled step is not an attempt that failed: it is created, and both attempts are still open."""
    platform = FakePlatform()
    step = step_of(EXECUTION_STEP_SEARCH, "ecfp4")
    platform.executions.rows.append(dto_of(step, status=CANCELLED))
    platform.executions.rows.append(dto_of(step, status=FAILED))
    step = _FreeStep(
        **{**vars(step), "create": create_that_adds(platform, step, COMPLETED)}
    )

    [outcome] = runner_of(platform).run([step])

    assert outcome.result is not None
    assert platform.executions.kinds().count("create") == 1


def test_runner_recovers_a_create_whose_answer_was_lost() -> None:
    """A create that raised after the execution landed is found by its name, not created twice."""
    platform = FakePlatform()
    step = step_of(EXECUTION_STEP_SEARCH, "ecfp4")

    def create() -> tuple[dict[str, Any], None]:
        platform.executions.rows.append(dto_of(step))
        raise DeepOriginException(message="gateway timeout", http_status=504)

    step = _FreeStep(**{**vars(step), "create": create})

    [outcome] = runner_of(platform).run([step])

    assert outcome.result is not None
    assert outcome.adopted is True


def test_runner_raises_the_error_of_a_create_that_left_nothing_behind() -> None:
    """A create that raised and left no execution is a real failure, not a silent one."""
    platform = FakePlatform()
    step = step_of(EXECUTION_STEP_SEARCH, "ecfp4")

    def create() -> tuple[dict[str, Any], None]:
        raise DeepOriginException(message="bad request", http_status=400)

    step = _FreeStep(**{**vars(step), "create": create})

    with pytest.raises(DeepOriginException, match="bad request"):
        runner_of(platform).run([step])


def test_runner_recovers_a_create_that_failed_on_the_wire() -> None:
    """A transport error is treated like a lost answer."""
    platform = FakePlatform()
    step = step_of(EXECUTION_STEP_ENUM, "s1")

    def create() -> tuple[dict[str, Any], None]:
        platform.executions.rows.append(dto_of(step))
        raise httpx.ReadTimeout("slow")

    step = _FreeStep(**{**vars(step), "create": create})

    [outcome] = runner_of(platform).run([step])

    assert outcome.adopted is True


def test_runner_re_raises_a_platform_restriction_unchanged() -> None:
    """A refusal under the platform's rules is not retried or recovered: it is shown as it is."""
    platform = FakePlatform()
    step = step_of(EXECUTION_STEP_SEARCH, "ecfp4")
    refusal = PlatformRestrictionError("not allowed", action="upgrade")

    def create() -> tuple[dict[str, Any], None]:
        raise refusal

    step = _FreeStep(**{**vars(step), "create": create})

    with pytest.raises(PlatformRestrictionError) as raised:
        runner_of(platform).run([step])

    assert raised.value is refusal
    assert platform.executions.kinds() == ["list"]


def test_runner_checks_the_token_before_every_create() -> None:
    """A token that is about to expire stops the run before the step is created."""
    platform = FakePlatform()
    step = step_of(EXECUTION_STEP_SEARCH, "ecfp4")

    def refuse(required: float = 0.0) -> None:
        raise TokenExpiryError("too late", seconds_left=5.0)

    with pytest.raises(TokenExpiryError):
        runner_of(platform, guard=SimpleNamespace(check=refuse)).run([step])

    assert platform.executions.kinds() == ["list"]


def test_runner_refuses_a_step_that_exists_under_other_inputs() -> None:
    """The same step under a different hash means the inputs changed: resume is refused."""
    step = step_of(EXECUTION_STEP_SEARCH, "ecfp4")
    other = make_dto(
        run_id=RUN_ID,
        step=EXECUTION_STEP_SEARCH,
        index="ecfp4",
        params={"hit": "CCO"},
        session=RUN_ID,
        project=PROJECT,
    )
    platform = FakePlatform([other])

    with pytest.raises(RunMismatchError):
        runner_of(platform).run([step])

    assert platform.executions.kinds() == ["list"]


def test_an_enumeration_is_waited_for_under_the_search_timeout() -> None:
    """The enumerations have no wait of their own: an adopted enumeration that keeps running is bounded by the same setting, and the message names it."""
    step = step_of(EXECUTION_STEP_ENUM, "s1")
    platform = FakePlatform([dto_of(step, status=RUNNING)])
    platform.executions.wait_error = TimeoutError("still running")

    with pytest.raises(StageError, match="keeps running") as raised:
        runner_of(platform, timeout=0.05).run([step])

    assert raised.value.stage == "enumerate"
    assert step.name in str(raised.value)
    assert "search.timeout_seconds" in str(raised.value)
    assert wait_timeouts(platform) and all(
        timeout <= 0.05 + CLOCK_ROUNDING for timeout in wait_timeouts(platform)
    )


def test_runner_times_out_naming_the_step_and_keeps_the_execution_running() -> None:
    """A step that does not finish in time stops the stage with a message that says it keeps running."""
    step = step_of(EXECUTION_STEP_SEARCH, "ecfp4")
    platform = FakePlatform([dto_of(step, status=RUNNING)])
    platform.executions.wait_error = TimeoutError("still running")

    with pytest.raises(StageError, match="keeps running") as raised:
        runner_of(platform, timeout=0.05).run([step])

    assert step.name in str(raised.value)
    assert raised.value.stage == "search"
    assert "cancel" not in platform.executions.kinds()


@pytest.mark.parametrize(
    "error",
    [
        httpx.ReadError("the connection dropped"),
        httpx.ConnectError("no route to the platform"),
        DeepOriginException(message="internal error", http_status=500),
    ],
    ids=["read error", "connect error", "platform error"],
)
@pytest.mark.parametrize(
    ("kind", "stage"),
    [(EXECUTION_STEP_SEARCH, "search"), (EXECUTION_STEP_ENUM, "enumerate")],
)
def test_runner_reports_a_wait_that_a_lost_connection_cut_short(
    error: Exception, kind: str, stage: str
) -> None:
    """An error of the network or the platform while a step is waited for is a stage error that names the run, the step and the way on, and the step is left running."""
    step = step_of(kind, "ecfp4")
    platform = FakePlatform([dto_of(step, status=RUNNING)])
    platform.executions.wait_error = error

    with pytest.raises(StageError) as raised:
        runner_of(platform).run([step])

    message = str(raised.value)
    assert f"{kind} step {step.name!r} of run {RUN_ID} " in message
    assert "keeps running" in message
    assert raised.value.stage == stage
    assert "same run id" in raised.value.footer
    assert RUN_ID in raised.value.footer
    assert raised.value.__cause__ is error
    assert f"failed ({error})" in message, "the message carries the cause"
    assert "cancel" not in platform.executions.kinds()


def test_runner_reports_a_lost_connection_met_after_an_earlier_slice_timed_out() -> (
    None
):
    """The error of a later slice is reported like the error of the first."""
    step = step_of(EXECUTION_STEP_SEARCH, "ecfp4")
    platform = FakePlatform([dto_of(step, status=RUNNING)])
    platform.executions.wait_errors = [
        TimeoutError("the slice is over"),
        httpx.ReadError("the connection dropped"),
    ]

    with pytest.raises(StageError, match="failed"):
        runner_of(platform, timeout=3600.0).run([step])

    assert len(wait_timeouts(platform)) == 2


def test_runner_lets_an_error_of_the_workflow_met_while_waiting_through_as_it_is() -> (
    None
):
    """An error that already says what to do is not wrapped in the message of a lost connection."""
    step = step_of(EXECUTION_STEP_SEARCH, "ecfp4")
    platform = FakePlatform([dto_of(step, status=RUNNING)])
    error = StageError("the run cannot go on", stage="search", fix="do it again")
    platform.executions.wait_error = error

    with pytest.raises(StageError) as raised:
        runner_of(platform).run([step])

    assert raised.value is error


def test_runner_lets_a_platform_restriction_met_while_waiting_through_as_it_is() -> (
    None
):
    """The refusal of the platform keeps its own type and advice."""
    step = step_of(EXECUTION_STEP_SEARCH, "ecfp4")
    platform = FakePlatform([dto_of(step, status=RUNNING)])
    refusal = PlatformRestrictionError("not allowed", action="upgrade")
    platform.executions.wait_error = refusal

    with pytest.raises(PlatformRestrictionError) as raised:
        runner_of(platform).run([step])

    assert raised.value is refusal


# A coarse clock (Windows with Python 3.12 moves in steps of about 15 ms) can
# return the same time twice. The time left is then a difference of two large
# floats and can come out a few ulps above the setting it was taken from.
CLOCK_ROUNDING = 1e-6


def wait_timeouts(platform: FakePlatform) -> list[float]:
    """Return the timeout of every wait the runner made, in order."""
    return [
        call["timeout"] for kind, call in platform.executions.calls if kind == "wait"
    ]


def test_runner_keeps_waiting_in_a_new_slice_after_a_slice_times_out() -> None:
    """A step longer than one slice is the normal case: the slice that times out must open the next one, not end the wait."""
    step = step_of(EXECUTION_STEP_SEARCH, "ecfp4")
    platform = FakePlatform([dto_of(step, status=RUNNING)])
    platform.executions.wait_errors = [TimeoutError("the slice is over")]

    [outcome] = runner_of(platform, timeout=3600.0).run([step])

    assert outcome.result is not None
    assert len(wait_timeouts(platform)) == 2


def test_runner_waits_in_slices_and_never_asks_for_more_than_is_left() -> None:
    """Each slice is a minute of the budget, and the last one is only what the budget still has."""
    step = step_of(EXECUTION_STEP_SEARCH, "ecfp4")
    platform = FakePlatform([dto_of(step, status=RUNNING)])
    platform.executions.wait_errors = [TimeoutError("over"), TimeoutError("over")]

    runner_of(platform, timeout=3600.0).run([step])
    long_budget = wait_timeouts(platform)

    short = FakePlatform([dto_of(step, status=RUNNING)])
    short.executions.wait_errors = [TimeoutError("over")]
    runner_of(short, timeout=10.0).run([step])
    short_budget = wait_timeouts(short)

    assert long_budget == [candidate_workflow._WAIT_SLICE_SECONDS] * 3
    assert len(short_budget) == 2
    assert all(0 < timeout <= 10.0 + CLOCK_ROUNDING for timeout in short_budget)


def test_runner_gives_up_between_slices_when_the_caller_has_left() -> None:
    """A stop raised between two slices leaves at once: the next slice is never opened."""
    step = step_of(EXECUTION_STEP_SEARCH, "ecfp4")
    platform = FakePlatform([dto_of(step, status=RUNNING)])
    stop = threading.Event()
    platform.executions.wait_errors = [TimeoutError("the slice is over")]
    platform.executions.on_wait = stop.set

    with pytest.raises(_Stopped):
        runner_of(platform, timeout=3600.0, stop=stop).run([step])

    assert len(wait_timeouts(platform)) == 1


def test_a_failed_attempt_is_not_created_again_once_the_caller_has_left() -> None:
    """The stop flag is seen between two attempts too: a step that fails while the call is abandoned is not started again."""
    platform = FakePlatform()
    stop = threading.Event()
    step = step_of(EXECUTION_STEP_SEARCH, "ecfp4")
    step = _FreeStep(
        **{
            **vars(step),
            "create": create_that_adds(platform, step, RUNNING, None),
        }
    )
    platform.executions.wait_status = lambda row: FAILED
    platform.executions.on_wait = stop.set

    with pytest.raises(_Stopped):
        runner_of(platform, stop=stop).run([step])

    assert platform.executions.kinds().count("create") == 1


def test_runner_leaves_at_once_when_it_is_told_to_stop() -> None:
    """A stop flag ends the wait without another request."""
    step = step_of(EXECUTION_STEP_SEARCH, "ecfp4")
    platform = FakePlatform([dto_of(step, status=RUNNING)])
    stop = threading.Event()
    stop.set()

    with pytest.raises(_Stopped):
        runner_of(platform, stop=stop).run([step])

    assert "wait" not in platform.executions.kinds()


def test_a_result_that_cannot_be_read_stops_the_stage_naming_the_run_and_the_execution() -> (
    None
):
    """A step that completed but whose results do not come back is a stage error, not a bare lower-layer error."""
    step = step_of(EXECUTION_STEP_SEARCH, "ecfp4")
    dto = dto_of(step)
    platform = FakePlatform([dto])
    step = _FreeStep(
        **{
            **vars(step),
            "read": _raise_read_failure,
        }
    )

    with pytest.raises(StageError) as raised:
        runner_of(platform).run([step])

    message = str(raised.value)
    assert RUN_ID in message
    assert step.name in message
    assert dto["executionId"] in message
    assert "not ready" in message
    assert raised.value.stage == "search"
    assert "cancel" not in platform.executions.kinds()


def test_a_transport_error_while_reading_a_result_is_a_stage_error_too() -> None:
    """A read that never reached the platform names the execution like one the platform refused, and the execution is kept."""
    step = step_of(EXECUTION_STEP_SEARCH, "ecfp4")
    dto = dto_of(step)
    platform = FakePlatform([dto])

    def read(_dto: dict[str, Any]) -> _Read:
        raise httpx.ConnectError("no route to the platform")

    step = _FreeStep(**{**vars(step), "read": read})

    with pytest.raises(StageError) as raised:
        runner_of(platform).run([step])

    message = str(raised.value)
    assert dto["executionId"] in message
    assert "no route to the platform" in message
    assert raised.value.stage == "search"
    assert "cancel" not in platform.executions.kinds()


def test_a_read_failure_of_an_enumeration_names_its_own_stage() -> None:
    """The stage of the error is the stage of the step, so the message points at the right half of the run."""
    step = step_of(EXECUTION_STEP_ENUM, "s1")
    platform = FakePlatform([dto_of(step)])
    step = _FreeStep(**{**vars(step), "read": _raise_read_failure})

    with pytest.raises(StageError) as raised:
        runner_of(platform).run([step])

    assert raised.value.stage == "enumerate"
    assert raised.value.footer


def _raise_read_failure(dto: dict[str, Any]) -> _Read:
    """Fail as the result read of a completed step does when its rows are not stored yet."""
    raise DeepOriginException(
        title="Ligand search results not ready",
        message="Call get_results() again in a moment.",
    )


def test_a_step_is_not_even_listed_or_created_once_the_caller_has_left() -> None:
    """The stop flag ends a step before it is looked up, so an abandoned call creates nothing."""
    platform = FakePlatform()
    stop = threading.Event()
    stop.set()
    step = _FreeStep(
        **{
            **vars(step_of(EXECUTION_STEP_SEARCH, "ecfp4")),
            "create": lambda: pytest.fail("no execution should be created"),
        }
    )

    with pytest.raises(_Stopped):
        runner_of(platform, stop=stop).run([step])

    assert platform.executions.kinds() == []


def test_the_next_site_is_not_enumerated_once_the_caller_has_left() -> None:
    """A site that finishes while the call is being abandoned is the last one created."""
    workflow = make_workflow()
    platform = FakePlatform()
    stop = threading.Event()
    created: list[str] = []

    class StoppingFactory:
        """Builds enumeration steps whose create ends the call."""

        def enumeration_step(self, site: str, atoms: Sequence[int]) -> _FreeStep:
            """Return a step that records its site, stops the call and completes."""
            step = step_of(EXECUTION_STEP_ENUM, site)

            def create() -> tuple[dict[str, Any], _Read]:
                created.append(site)
                stop.set()
                dto = dto_of(step)
                platform.executions.rows.append(dto)
                return dto, _Read(pd.DataFrame({"smiles": ["CCO"]}), None)

            return _FreeStep(**{**vars(step), "create": create})

    with pytest.raises(_Stopped):
        workflow._enumeration_stage(runner_of(platform, stop=stop), StoppingFactory())

    assert created == ["s1"]
    assert len(workflow._sites) > 1


# -- the settings reach the step runner ------------------------------------------


def search_only_workflow(platform: FakePlatform, **overrides: Any) -> CandidateWorkflow:
    """Build a workflow that searches with one mode and enumerates nothing, over a fake platform."""
    workflow = make_workflow(
        search=overrides.pop("search", SearchSettings(modes=("MCS",))),
        enumeration=EnumerationSettings(enabled=False),
        **overrides,
    )
    workflow._client = platform
    return workflow


def listed_search(
    workflow: CandidateWorkflow, status: str, *, mode: str = "MCS", **kwargs: Any
) -> dict[str, Any]:
    """Return the execution the platform lists for the search the workflow would make for a mode."""
    return make_dto(
        run_id=RUN_ID,
        step=EXECUTION_STEP_SEARCH,
        index=mode.lower(),
        name=workflow._factory().search_step(mode).name,
        status=status,
        session=RUN_ID,
        project=PROJECT,
        **kwargs,
    )


def test_plan_waits_for_a_search_as_long_and_as_often_as_its_settings_say(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The timeout of the search settings and the poll interval of the limits are what the wait uses."""
    platform = FakePlatform()
    workflow = search_only_workflow(
        platform,
        search=SearchSettings(modes=("MCS",), timeout_seconds=5.5),
        limits=RunLimits(poll_interval_seconds=0.25),
    )
    platform.executions.rows.append(listed_search(workflow, RUNNING))
    monkeypatch.setattr(
        _StepFactory,
        "_read_search",
        lambda self, dto: _Read(pd.DataFrame({"smiles": pool("O", 4)}), None),
    )

    plan = workflow.plan()

    [wait] = [call for kind, call in platform.executions.calls if kind == "wait"]
    assert 5.0 < wait["timeout"] <= 5.5 + CLOCK_ROUNDING
    assert wait["poll_interval"] == 0.25
    assert len(plan.candidates) == 4


def test_plan_gives_the_enumerations_the_wait_budget_of_the_search_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An enumeration that is already running has no wait of its own: the plan must hand it the timeout of the search settings, which is the setting its error tells the user to raise."""
    platform = FakePlatform()
    workflow = make_workflow(
        search=SearchSettings(modes=("MCS",), timeout_seconds=0.05),
        enumeration=EnumerationSettings(),
    )
    workflow._client = platform
    site, atoms = next(iter(workflow._sites.items()))
    workflow._sites = {site: atoms}
    enumeration = workflow._factory().enumeration_step(site, atoms)
    platform.executions.rows.append(listed_search(workflow, COMPLETED))
    platform.executions.rows.append(
        make_dto(
            run_id=RUN_ID,
            step=EXECUTION_STEP_ENUM,
            index=site,
            name=enumeration.name,
            status=RUNNING,
            session=RUN_ID,
            project=PROJECT,
        )
    )
    monkeypatch.setattr(
        _StepFactory,
        "_read_search",
        lambda self, dto: _Read(pd.DataFrame({"smiles": pool("O", 4)}), None),
    )
    platform.executions.wait_error = TimeoutError("still running")

    with pytest.raises(StageError, match="keeps running") as raised:
        workflow.plan()

    assert raised.value.stage == "enumerate"
    assert "search.timeout_seconds" in str(raised.value)
    timeouts = wait_timeouts(platform)
    assert timeouts and max(timeouts) == pytest.approx(0.05, abs=1e-3)


def enumeration_only_workflow(
    monkeypatch: pytest.MonkeyPatch, platform: FakePlatform, *, timeout: float
) -> tuple[CandidateWorkflow, str]:
    """Build a workflow with one site whose search is done and whose enumeration is not.

    Returns the workflow and the site. A new enumeration is then created by
    ``_create_enumeration``, which a test replaces.
    """
    workflow = make_workflow(
        search=SearchSettings(modes=("MCS",), timeout_seconds=timeout),
        enumeration=EnumerationSettings(),
    )
    workflow._client = platform
    site, atoms = next(iter(workflow._sites.items()))
    workflow._sites = {site: atoms}
    platform.executions.rows.append(listed_search(workflow, COMPLETED))
    monkeypatch.setattr(
        _StepFactory,
        "_read_search",
        lambda self, dto: _Read(pd.DataFrame({"smiles": pool("O", 4)}), None),
    )
    return workflow, site


def completed_enumeration(
    platform: FakePlatform, site: str, name: str
) -> tuple[dict[str, Any], _Read]:
    """Answer a create of an enumeration the way the synchronous request does: done, with its products."""
    dto = make_dto(
        run_id=RUN_ID,
        step=EXECUTION_STEP_ENUM,
        index=site,
        name=name,
        status=COMPLETED,
        session=RUN_ID,
        project=PROJECT,
    )
    platform.executions.rows.append(dto)
    return dto, _Read(pd.DataFrame({"smiles": pool("N", 4)}), None)


def test_a_new_enumeration_is_one_request_that_the_wait_budget_does_not_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A new enumeration is created with one request that returns when it is done: the plan makes no wait for it, so the timeout of the search settings is not what bounds it."""
    platform = FakePlatform()
    workflow, site = enumeration_only_workflow(monkeypatch, platform, timeout=0.05)
    blocked_for = 0.3

    def create(
        self: _StepFactory, indices: Sequence[int], name: str
    ) -> tuple[dict[str, Any], _Read]:
        time.sleep(blocked_for)
        return completed_enumeration(platform, site, name)

    monkeypatch.setattr(_StepFactory, "_create_enumeration", create)

    started = time.perf_counter()
    plan = workflow.plan()

    assert time.perf_counter() - started >= blocked_for
    assert wait_timeouts(platform) == []
    assert set(pool("N", 4)) <= set(plan.candidates["smiles"])


def test_a_stopped_plan_does_not_wait_for_an_enumeration_request_that_is_in_flight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The call ends at once, but the request that creates an enumeration is not cancelled: its worker learns of the stop only when the request returns."""
    platform = FakePlatform()
    workflow, site = enumeration_only_workflow(monkeypatch, platform, timeout=0.05)
    platform.executions.rows.clear()
    in_request = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    stops: list[threading.Event] = []
    seen: list[bool] = []
    real_init = candidate_workflow._StepRunner.__init__

    def init(self: Any, **kwargs: Any) -> None:
        real_init(self, **kwargs)
        stops.append(self._stop)

    def create(
        self: _StepFactory, indices: Sequence[int], name: str
    ) -> tuple[dict[str, Any], _Read]:
        in_request.set()
        assert release.wait(5.0)
        seen.append(stops[0].is_set())
        try:
            return completed_enumeration(platform, site, name)
        finally:
            finished.set()

    def search(self: _StepFactory, mode: str, name: str) -> Any:
        assert in_request.wait(5.0)
        raise RuntimeError("the search failed")

    monkeypatch.setattr(candidate_workflow._StepRunner, "__init__", init)
    monkeypatch.setattr(_StepFactory, "_create_enumeration", create)
    monkeypatch.setattr(_StepFactory, "_create_search", search)
    errors: list[BaseException] = []

    def call() -> None:
        try:
            workflow.plan()
        except BaseException as error:  # noqa: BLE001
            errors.append(error)

    caller = threading.Thread(target=call)
    caller.start()
    caller.join(5.0)

    assert not caller.is_alive(), "the plan waited for the worker inside the request"
    assert len(errors) == 1 and isinstance(errors[0], RuntimeError)
    assert stops[0].is_set() and not finished.is_set()
    release.set()
    assert finished.wait(5.0)
    assert seen == [True]


def test_plan_creates_a_failed_search_again_only_while_the_limit_allows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With one attempt allowed, one failed search on the platform is the end: the plan stops and names it."""
    platform = FakePlatform()
    workflow = search_only_workflow(
        platform, limits=RunLimits(max_free_step_attempts=1)
    )
    failed = listed_search(workflow, FAILED, reason={"message": "out of memory"})
    platform.executions.rows.append(failed)
    created: list[str] = []
    monkeypatch.setattr(
        _StepFactory,
        "_create_search",
        lambda self, mode, name: created.append(mode) or pytest.fail("created again"),
    )

    with pytest.raises(StageError, match="out of memory") as raised:
        workflow.plan()

    assert failed["executionId"] in str(raised.value)
    assert created == []


def test_a_step_with_no_attempt_left_is_not_counted_as_adopted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The count of a stage that stopped on a step with no attempt left says nothing about adopting one.

    Nothing was found for the step and nothing was created: the failed attempt
    on the platform is all there is, and it is not an execution the call used.
    """
    platform = FakePlatform()
    workflow = search_only_workflow(
        platform, limits=RunLimits(max_free_step_attempts=1)
    )
    platform.executions.rows.append(
        listed_search(workflow, FAILED, reason={"message": "out of memory"})
    )

    with pytest.raises(StageError, match="out of memory"):
        workflow.plan()

    (search,) = [stage for stage in workflow._stages if stage.stage == "search"]
    assert (search.n_in, search.n_out, search.n_failed) == (1, 0, 1)
    assert search.notes == ()


def test_plan_creates_a_failed_search_again_when_the_limit_allows_another_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The same failed search with two attempts allowed is created once more, which is what the limit is for."""
    platform = FakePlatform()
    workflow = search_only_workflow(
        platform, limits=RunLimits(max_free_step_attempts=2)
    )
    platform.executions.rows.append(
        listed_search(workflow, FAILED, reason={"message": "out of memory"})
    )
    created: list[str] = []

    def create(self: _StepFactory, mode: str, name: str) -> tuple[dict, _Read]:
        created.append(mode)
        dto = listed_search(workflow, COMPLETED)
        return dto, _Read(pd.DataFrame({"smiles": pool("O", 4)}), None)

    monkeypatch.setattr(_StepFactory, "_create_search", create)

    plan = workflow.plan()

    assert created == ["MCS"]
    assert len(plan.candidates) == 4


def test_plan_checks_the_token_before_every_create_not_only_at_its_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A token that is fine when the plan starts but runs short after the first search stops the plan before the second is created."""
    holder = SimpleNamespace(token=unsigned_token(time.time() + 10**6))
    platform = FakePlatform()
    workflow = search_only_workflow(
        platform, search=SearchSettings(modes=("ECFP4", "MCS"))
    )
    workflow._guard = _TokenGuard(holder, margin_seconds=900.0, min_start_seconds=0.0)
    created: list[str] = []

    def create(self: _StepFactory, mode: str, name: str) -> tuple[dict, _Read]:
        created.append(mode)
        holder.token = unsigned_token(time.time() + 60)
        dto = listed_search(workflow, COMPLETED, mode=mode)
        platform.executions.rows.append(dto)
        return dto, _Read(pd.DataFrame({"smiles": pool("O", 4)}), None)

    monkeypatch.setattr(_StepFactory, "_create_search", create)

    with pytest.raises(TokenExpiryError):
        workflow.plan()

    assert created == ["ECFP4"]


# -- the factory -----------------------------------------------------------------


def factory_of(
    client: Any,
    *,
    search: SearchSettings | None = None,
    hit: str = HIT,
    **kwargs: Any,
) -> _StepFactory:
    """Build a step factory over a client, for the hit given (the default hit otherwise)."""
    return _StepFactory(
        client=client,
        run_id=RUN_ID,
        project_id=PROJECT,
        hit=hit_ligand(hit),
        search=search or SearchSettings(),
        enumeration=kwargs.get("enumeration") or EnumerationSettings(),
    )


def test_search_names_carry_the_step_the_mode_and_a_hash_of_the_inputs() -> None:
    """Each mode is a step of its own, named so that the run can find it again."""
    factory = factory_of(base_client())

    ecfp4 = factory.search_step("ECFP4")
    mcs = factory.search_step("MCS")

    assert parse_execution_name(ecfp4.name)[1:3] == (EXECUTION_STEP_SEARCH, "ecfp4")
    assert parse_execution_name(mcs.name)[1:3] == (EXECUTION_STEP_SEARCH, "mcs")
    assert ecfp4.digest != mcs.digest
    assert ecfp4.label == "ECFP4"
    assert ecfp4.name.endswith(ecfp4.digest)


def test_search_hash_follows_the_inputs_that_change_the_results() -> None:
    """Another threshold, limit, library or tool version is another step; the order of libraries is not."""
    base = factory_of(base_client()).search_step("MCS").digest

    def digest(**kwargs: Any) -> str:
        return (
            factory_of(base_client(), search=SearchSettings(**kwargs))
            .search_step("MCS")
            .digest
        )

    assert digest(threshold=0.5) != base
    assert digest(limit=10) != base
    assert digest(libraries=("onepot",)) != base
    assert digest(tool_version="9.9.9") != base
    assert digest(timeout_seconds=1.0) == base


def test_the_steps_of_a_run_do_not_depend_on_the_order_the_libraries_were_given_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A resume that names the same libraries the other way round is the same request, so it must find the steps it made and pay for none of them again."""
    both = ("onepot", "enamine_real_synthons")

    def names(libraries: tuple[str, ...]) -> list[str]:
        factory = factory_of(base_client(), search=SearchSettings(libraries=libraries))
        return sorted(factory.search_step(mode).name for mode in factory.search_modes())

    assert names(both) == names(tuple(reversed(both)))

    # The libraries of one step are sorted into the hash. Only one of the two
    # libraries is scored by a fingerprint today, so the two orders reach the
    # sort as one-element lists unless both count as scored.
    monkeypatch.setattr(
        candidate_workflow, "LIGAND_SEARCH_CAPPED_LIBRARIES", frozenset()
    )
    scored = factory_of(base_client(), search=SearchSettings(libraries=both))

    def digest_of(libraries: tuple[str, ...]) -> str:
        return (
            factory_of(base_client(), search=SearchSettings(libraries=libraries))
            .search_step("MCS")
            .digest
        )

    assert len(scored._libraries_for("MCS")) == 2
    assert digest_of(both) == digest_of(tuple(reversed(both)))


def test_search_hash_follows_the_hit() -> None:
    """The hit is the query: a run id that is reused with another hit must not adopt the searches made for the first."""
    client = base_client()

    def digest(hit: str, mode: str = "MCS") -> str:
        return factory_of(client, hit=hit).search_step(mode).digest

    assert digest(OTHER_HIT) != digest(HIT)
    assert digest(OTHER_HIT, "ECFP4") != digest(HIT, "ECFP4")
    assert digest(HIT) == digest(HIT)


def test_enumeration_hash_follows_the_inputs_that_change_the_products() -> None:
    """Another site, job type, radius, count or seed is another step."""
    sites = {"s1": (0, 1, 2, 3)}

    def digest(site: str = "s1", **kwargs: Any) -> str:
        factory = factory_of(base_client(), enumeration=EnumerationSettings(**kwargs))
        return factory.enumeration_step(site, sites["s1"]).digest

    base = digest()
    assert digest(radius=2) != base
    assert digest(target_count=50) != base
    assert digest(seed=3) != base
    assert digest(max_fragment_size=5) != base
    assert digest(max_parallel_sites=2) == base
    # a scaffold takes one attachment atom, so the two job types are compared on one
    single = (8,)
    analogue = factory_of(base_client()).enumeration_step("s2", single)
    scaffold = factory_of(
        base_client(), enumeration=EnumerationSettings(job_type="SCAFFOLD")
    ).enumeration_step("s2", single)
    assert scaffold.digest != analogue.digest
    assert scaffold.name != analogue.name
    other = factory_of(base_client()).enumeration_step("s2", (8,))
    assert (
        other.name
        != factory_of(base_client()).enumeration_step("s1", (0, 1, 2, 3)).name
    )


def test_enumeration_hash_follows_the_hit_the_site_atoms_and_the_tool_version() -> None:
    """Another hit, other atoms under the same site label, or another tool version is another step."""
    client = base_client()
    atoms = (0, 1, 2, 3)

    def digest(hit: str = HIT, site_atoms: Sequence[int] = atoms, **kwargs: Any) -> str:
        factory = factory_of(client, hit=hit, enumeration=EnumerationSettings(**kwargs))
        return factory.enumeration_step("s1", site_atoms).digest

    base = digest()
    assert digest(hit=OTHER_HIT) != base
    assert digest(site_atoms=(0,)) != base
    assert digest(site_atoms=(0, 1, 2, 4)) != base
    assert digest(site_atoms=(0, 1)) != digest(site_atoms=(0,))
    assert digest(tool_version="9.9.9") != base
    assert digest(tool_version="9.9.9") != digest(tool_version="9.9.8")
    assert digest() == base
    assert digest(site_atoms=list(atoms)) == base


def test_search_is_created_under_its_name_with_an_approval_of_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A free step is created with an explicit approval of zero, so a tool that stops being free parks instead of running."""
    started: list[dict[str, Any]] = []

    class FakeSearch:
        """Records how the search is started."""

        name: str | None = None
        dto = {"executionId": "exec-3", "status": "Running"}

        def start(self, **kwargs: Any) -> None:
            """Record the arguments of the start."""
            started.append(kwargs)

    fake = FakeSearch()
    factory = factory_of(base_client())
    monkeypatch.setattr(factory, "make_search", lambda mode: fake)
    step = factory.search_step("MCS")

    dto, read = step.create()

    assert started == [{"approve_amount": 0}]
    assert fake.name == step.name
    assert dto["executionId"] == "exec-3"
    assert read is None


def bodies_sent(monkeypatch: pytest.MonkeyPatch, cls: type) -> list[dict[str, Any]]:
    """Record the create body of a tool class and stop the create there.

    The platform stores an absent spend cap and a cap of zero the same way, so
    what was sent can only be seen on the body itself.
    """
    sent: list[dict[str, Any]] = []

    def record(self: Any, *, data: dict[str, Any]) -> dict[str, Any]:
        sent.append(data)
        raise DeepOriginException(message="the body is all this test wants")

    monkeypatch.setattr(cls, "_create_execution", record)
    return sent


def test_an_enumeration_is_created_with_a_spending_cap_of_zero_on_the_wire(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The enumeration's cap of zero is sent, not left out: without one the platform applies the organization's own approval rules, so a priced enumerator could run and be billed outside the run's cost limit."""
    sent = bodies_sent(monkeypatch, Enumerator)
    client = base_client()
    client.project_id = PROJECT
    step = factory_of(client).enumeration_step("s1", (0, 1, 2, 3))

    with pytest.raises(DeepOriginException):
        step.create()

    assert len(sent) == 1
    assert sent[0]["approveAmount"] == 0


def test_the_docstrings_say_a_search_and_an_enumeration_are_both_created_with_a_cap_of_zero() -> (
    None
):
    """Both docstrings describe what the wire tests pin: an approve amount of 0 for each, never none."""
    module_text = " ".join((candidate_workflow.__doc__ or "").split())
    class_text = " ".join((CandidateWorkflow.__doc__ or "").split())

    assert (
        "Both are created with an approve amount of 0, so one that becomes priced "
        "is parked as a quote" in module_text
    )
    assert "is created without one" not in module_text
    assert "Both are created with an approve amount of 0" in class_text
    assert "created without an approve" not in class_text


def test_a_search_is_created_with_a_spending_cap_of_zero_on_the_wire(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The search's cap of zero is sent, not left out: an absent cap and a cap of zero look the same once the platform has stored them."""
    sent = bodies_sent(monkeypatch, LigandSearch)
    client = base_client()
    client.project_id = PROJECT
    step = factory_of(client).search_step("MCS")

    with pytest.raises(DeepOriginException):
        step.create()

    assert len(sent) == 1
    assert sent[0]["approveAmount"] == 0


def test_search_object_gets_the_settings_and_only_the_tool_version_that_was_set() -> (
    None
):
    """The search is built from the settings, and the SDK's pin applies unless a version was chosen."""
    client = base_client()
    client.project_id = PROJECT
    settings = SearchSettings(
        libraries=("enamine_real_synthons",), limit=40, threshold=0.55
    )

    plain = factory_of(client, search=settings).make_search("ECFP4")
    pinned = factory_of(
        client, search=SearchSettings(tool_version="9.9.9")
    ).make_search("MCS")

    assert (plain.limit, plain.threshold) == (40, 0.55)
    assert plain.fingerprint == "ECFP4"
    assert pinned.tool_version == "9.9.9"
    assert plain.tool_version != "9.9.9"


def test_search_object_searches_the_hit_in_the_libraries_that_were_chosen() -> None:
    """The query is the hit, and a library that scores by fingerprint is searched apart from one that does not."""
    client = base_client()
    client.project_id = PROJECT
    libraries = ("onepot", "enamine_real_synthons")

    chosen = factory_of(client, search=SearchSettings(libraries=libraries)).make_search(
        "MCS"
    )
    catalog = factory_of(
        client, search=SearchSettings(libraries=libraries)
    ).make_search(None)
    default = factory_of(client).make_search("MCS")

    assert chosen.libraries == ["enamine_real_synthons"]
    assert catalog.libraries == ["onepot"]
    assert chosen.query.smiles == HIT
    assert catalog.query.smiles == HIT
    assert chosen.fingerprint == "MCS"
    assert default.libraries == list(SearchSettings().libraries)


def test_a_library_that_ignores_the_mode_is_searched_once_whatever_the_modes_are() -> (
    None
):
    """A catalogue library runs its own similarity search, so repeating it per mode would send the hit to the third party twice for nothing."""
    client = base_client()
    client.project_id = PROJECT

    both = factory_of(
        client,
        search=SearchSettings(libraries=("enamine_real_synthons", "onepot")),
    )
    catalog_only = factory_of(client, search=SearchSettings(libraries=("onepot",)))
    one_mode = factory_of(
        client,
        search=SearchSettings(
            modes=("MCS",), libraries=("enamine_real_synthons", "onepot")
        ),
    )

    assert both.search_modes() == ["ECFP4", "MCS", None]
    assert catalog_only.search_modes() == [None]
    assert one_mode.search_modes() == ["MCS", None]
    assert factory_of(client).search_modes() == ["ECFP4", "MCS"]


def test_the_catalogue_step_is_named_and_labelled_by_its_library_not_by_a_mode() -> (
    None
):
    """Its rows are not scored by a fingerprint, so the step that holds them does not claim one."""
    client = base_client()
    client.project_id = PROJECT
    factory = factory_of(
        client, search=SearchSettings(libraries=("enamine_real_synthons", "onepot"))
    )

    step = factory.search_step(None)

    assert parse_execution_name(step.name)[1:3] == (EXECUTION_STEP_SEARCH, "onepot")
    assert step.label == "ONEPOT"
    assert step.digest != factory.search_step("ECFP4").digest
    assert step.digest != factory.search_step("MCS").digest


def test_the_catalogue_step_keeps_the_limit_its_library_accepts() -> None:
    """A limit that only the scored library can fill is cut to what a catalogue-only search takes."""
    client = base_client()
    client.project_id = PROJECT
    settings = SearchSettings(
        libraries=("enamine_real_synthons", "onepot"), limit=5_000
    )

    scored = factory_of(client, search=settings).make_search("MCS")
    catalog = factory_of(client, search=settings).make_search(None)

    assert scored.limit == 5_000
    assert catalog.limit == LIGAND_SEARCH_CAPPED_LIMIT_MAX


def test_enumerator_gets_only_the_settings_that_were_set() -> None:
    """With the defaults nothing new is sent, so an older tool version still accepts the call."""
    client = base_client()
    client.project_id = PROJECT

    plain = factory_of(client).make_enumerator([0, 1])
    tuned = factory_of(
        client,
        enumeration=EnumerationSettings(target_count=30, seed=4, tool_version="1.2.3"),
    ).make_enumerator([0, 1])

    assert plain.target_count is None
    assert plain.seed is None
    assert (tuned.target_count, tuned.seed) == (30, 4)


def test_enumerator_gets_the_hit_the_job_type_the_radius_the_size_and_every_site_atom() -> (
    None
):
    """What decides which analogues are made is passed as set: no atom of a site is lost, and no setting falls back to a default."""
    client = base_client()
    client.project_id = PROJECT
    tuned = EnumerationSettings(job_type="SCAFFOLD", radius=3, max_fragment_size=7)

    default = factory_of(client).make_enumerator([0, 1, 2, 3])
    scaffold = factory_of(client, enumeration=tuned).make_enumerator([8])

    assert default.ligand.smiles == HIT
    assert default.job_type == "ANALOGUE"
    assert default.replace_ix == [0, 1, 2, 3]
    assert (default.radius, default.max_fragment_size) == (1, 10)
    assert scaffold.ligand.smiles == HIT
    assert scaffold.job_type == "SCAFFOLD"
    assert scaffold.replace_ix == [8]
    assert (scaffold.radius, scaffold.max_fragment_size) == (3, 7)


def test_hydration_never_moves_the_project_of_the_shared_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The other worker thread reads the client's project while this one rebuilds, so the rebuild must not be able to move it, not even for an instant."""
    client = base_client()
    client.project_id = PROJECT
    seen: list[Any] = []

    class Moves:
        """A tool class whose rebuild moves the project of the client it is given."""

        @staticmethod
        def from_dto(dto: dict[str, Any], *, client: Any) -> Any:
            client.project_id = None
            seen.append(client.project_id)
            client.project_id = dto["projectId"]
            return SimpleNamespace(client=client)

    factory = factory_of(client)
    shared = []

    def watch(*_: Any, **__: Any) -> None:
        shared.append(client.project_id)

    class Watched(Moves):
        """Records what another worker would read while the rebuild runs."""

        @staticmethod
        def from_dto(dto: dict[str, Any], *, client: Any) -> Any:
            rebuilt = Moves.from_dto(dto, client=client)
            watch()
            return rebuilt

    rebuilt = factory._hydrate(Watched, {"projectId": OTHER_PROJECT})

    assert shared == [PROJECT], "the shared client moved while a step was rebuilt"
    assert client.project_id == PROJECT
    assert rebuilt.client is not client
    assert rebuilt.client.project_id == PROJECT
    assert seen == [None]


def test_hydration_puts_the_clients_project_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rebuilding a tool object moves the client to the project in the execution: it is moved back."""
    client = base_client()
    client.project_id = PROJECT

    class Moves:
        """A tool class whose rebuild changes the client's project."""

        @staticmethod
        def from_dto(dto: dict[str, Any], *, client: Any) -> str:
            client.project_id = dto["projectId"]
            return "rebuilt"

    factory = factory_of(client)

    assert factory._hydrate(Moves, {"projectId": OTHER_PROJECT}) == "rebuilt"
    assert client.project_id == PROJECT

    class Fails:
        """A tool class whose rebuild fails after moving the project."""

        @staticmethod
        def from_dto(dto: dict[str, Any], *, client: Any) -> str:
            client.project_id = None
            raise ValueError("bad execution")

    with pytest.raises(ValueError, match="bad execution"):
        factory._hydrate(Fails, {})
    assert client.project_id == PROJECT


def test_two_rebuilds_at_the_same_time_neither_block_nor_move_the_shared_client() -> (
    None
):
    """The two stages rebuild tool objects on their own threads: each works on a copy, so one rebuild waits for nothing and is invisible to the other."""
    client = base_client()
    client.project_id = PROJECT
    factory = factory_of(client)
    inside = threading.Event()
    carry_on = threading.Event()

    class Parks:
        """A tool class whose rebuild moves the project and stays there."""

        @staticmethod
        def from_dto(dto: dict[str, Any], *, client: Any) -> Any:
            client.project_id = dto["projectId"]
            inside.set()
            carry_on.wait(TIMEOUT)
            return SimpleNamespace(client=client)

    class Moves:
        """A tool class whose rebuild moves the project of the client it is given."""

        @staticmethod
        def from_dto(dto: dict[str, Any], *, client: Any) -> Any:
            client.project_id = dto["projectId"]
            return SimpleNamespace(client=client)

    parked: list[Any] = []
    worker = threading.Thread(
        target=lambda: parked.append(
            factory._hydrate(Parks, {"projectId": OTHER_PROJECT})
        )
    )
    worker.start()
    assert inside.wait(TIMEOUT), "the first rebuild never started"
    seen = client.project_id

    second = factory._hydrate(Moves, {"projectId": OTHER_PROJECT})

    carry_on.set()
    worker.join(TIMEOUT)
    assert not worker.is_alive()
    assert seen == PROJECT, "the shared client moved while a step was rebuilt"
    assert client.project_id == PROJECT
    assert second.client is not client
    assert parked[0].client is not second.client
    assert second.client.project_id == PROJECT


@pytest.mark.parametrize(
    ("reason", "expected"),
    [
        ({"message": "out of memory", "code": "Oom"}, "out of memory"),
        ({"code": "ExecutionFailed"}, "ExecutionFailed"),
        ({"message": ""}, "no reason given"),
        ({}, "no reason given"),
        (None, "no reason given"),
        ("the node was lost", "the node was lost"),
        ("", "no reason given"),
    ],
)
def test_a_status_reason_is_written_on_one_line(reason: Any, expected: str) -> None:
    """The message is preferred, then the code; a plain text is kept, and nothing says so."""
    assert candidate_workflow._reason_text(reason) == expected


class FakeEnumerator:
    """Stands in for an enumerator whose run returns a frame or fails as scripted."""

    def __init__(
        self, *, error: Exception | None = None, execution_id: str | None = None
    ) -> None:
        """Script the run."""
        self.error = error
        self.id = execution_id
        self.dto = {"executionId": execution_id, "status": "Failed"}
        self.cap_hit = True
        self.name: str | None = None
        self.caps: list[int | None] = []

    def run(self, *, approve_amount: int | None = None) -> pd.DataFrame:
        """Return products, or raise as scripted."""
        self.caps.append(approve_amount)
        if self.error is not None:
            raise self.error
        return pd.DataFrame({"smiles": ["CCO"]})


def create_with(monkeypatch: pytest.MonkeyPatch, enumerator: FakeEnumerator) -> Any:
    """Create the enumeration of a site with a scripted enumerator."""
    factory = factory_of(base_client())
    monkeypatch.setattr(factory, "make_enumerator", lambda indices: enumerator)
    return factory.enumeration_step("s1", (0, 1)).create()


def test_enumeration_create_returns_the_products_it_read_while_running(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The enumeration runs to its end inside the create, so its products and cap flag come with the DTO."""
    enumerator = FakeEnumerator(execution_id="exec-9")

    dto, read = create_with(monkeypatch, enumerator)

    assert dto["executionId"] == "exec-9"
    assert read is not None
    assert read.frame["smiles"].tolist() == ["CCO"]
    assert read.cap_hit is True
    assert parse_execution_name(enumerator.name) is not None
    assert enumerator.caps == [0]


def test_enumeration_that_failed_after_it_was_created_returns_its_dto_to_be_judged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run that raised once the execution existed gives the DTO and no products: the runner decides what it means."""
    enumerator = FakeEnumerator(
        error=DeepOriginException(message="enumeration failed"), execution_id="exec-9"
    )

    dto, read = create_with(monkeypatch, enumerator)

    assert dto["status"] == "Failed"
    assert read is None


def test_enumeration_that_raised_before_it_was_created_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without an execution there is nothing to judge, so the error is raised for the runner to recover by name."""
    enumerator = FakeEnumerator(error=DeepOriginException(message="bad request"))

    with pytest.raises(DeepOriginException, match="bad request"):
        create_with(monkeypatch, enumerator)


def test_enumeration_restriction_is_raised_as_it_is(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A platform restriction is not mistaken for a failed run, even when an execution exists."""
    refusal = PlatformRestrictionError("not allowed")
    enumerator = FakeEnumerator(error=refusal, execution_id="exec-9")

    with pytest.raises(PlatformRestrictionError) as raised:
        create_with(monkeypatch, enumerator)

    assert raised.value is refusal


# -- the plan --------------------------------------------------------------------


def search_step(mode: str) -> _FreeStep:
    """Return a search step for a mode, as the plan sees one."""
    step = step_of(EXECUTION_STEP_SEARCH, mode.lower())
    return _FreeStep(**{**vars(step), "label": mode})


def stage_named(plan: Any, name: str) -> Any:
    """Return the stage count of a stage."""
    return next(stage for stage in plan.stages if stage.stage == name)


def test_plan_counts_every_stage_and_keeps_the_cut_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The plan reports every stage, and what was dropped is listed or counted so nothing is lost."""
    workflow = make_workflow(budget=10, final_size=5)
    ecfp4 = outcome_of(search_step("ECFP4"), pool("O", 8))
    mcs = outcome_of(search_step("MCS"), pool("O", 4) + pool("N", 4))
    enumeration = outcome_of(step_of(EXECUTION_STEP_ENUM, "s1"), pool("F", 5))
    scripted_steps(monkeypatch, [ecfp4, mcs], [enumeration])

    plan = workflow.plan()

    assert [stage.stage for stage in plan.stages] == [
        "decompose",
        "search",
        "enumerate",
        "assemble",
        "prescreen",
    ]
    assemble = stage_named(plan, "assemble")
    assert assemble.n_in == 8 + 8 + 5
    assert assemble.n_out == len(plan.candidates) <= 10
    assert assemble.n_in == assemble.n_out + assemble.n_dropped
    listed = len(workflow.dropped)
    duplicates = assemble.reasons.get("duplicate", 0)
    assert listed + duplicates == assemble.n_dropped
    assert dict(plan.sites) == {"s1": (0, 1, 2, 3), "s2": (8,)}
    assert plan.run_id == RUN_ID
    assert plan.estimated_cost is None
    assert plan.estimate_basis == "unavailable"
    assert (
        workflow.candidates["candidate_id"].tolist()
        == plan.candidates["candidate_id"].tolist()
    )


def test_plan_stage_counts_of_the_free_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    """The search and enumeration stages count executions: requested, completed and failed."""
    workflow = make_workflow()
    scripted_steps(
        monkeypatch,
        [
            outcome_of(search_step("ECFP4"), pool("O", 3), adopted=True),
            outcome_of(search_step("MCS"), pool("N", 3)),
        ],
        [outcome_of(step_of(EXECUTION_STEP_ENUM, "s1"), pool("F", 3))],
    )

    plan = workflow.plan()

    search = stage_named(plan, "search")
    assert (search.n_in, search.n_out, search.n_failed) == (2, 2, 0)
    assert search.notes == ("adopted:1",)
    enumerate_ = stage_named(plan, "enumerate")
    assert (enumerate_.n_in, enumerate_.n_out) == (1, 1)
    assert enumerate_.notes == ()


def test_empty_search_result_is_noted_and_enumeration_continues(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A search that finds nothing is a note, not a failure: the other results are used."""
    workflow = make_workflow()
    scripted_steps(
        monkeypatch,
        [
            outcome_of(search_step("ECFP4"), []),
            outcome_of(search_step("MCS"), pool("O", 4)),
        ],
        [outcome_of(step_of(EXECUTION_STEP_ENUM, "s1"), pool("F", 3))],
    )

    plan = workflow.plan()

    assert "empty_result:ECFP4" in stage_named(plan, "search").notes
    assert stage_named(plan, "search").n_out == 2
    assert len(plan.candidates) == 7


def test_empty_pool_stops_the_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no rows from any step there is nothing to plan: the error says so, and the stages are kept."""
    workflow = make_workflow()
    scripted_steps(
        monkeypatch,
        [outcome_of(search_step("ECFP4"), []), outcome_of(search_step("MCS"), [])],
        [outcome_of(step_of(EXECUTION_STEP_ENUM, "s1"), [])],
    )

    with pytest.raises(StageError, match="No candidates") as raised:
        workflow.plan()

    assert raised.value.stage == "assemble"
    assert "searches: 2 requested, 2 completed, empty: ECFP4, MCS" in str(raised.value)
    assert "enumerations: 1 requested, 1 completed, empty: s1" in str(raised.value)
    assert [stage.stage for stage in workflow._stages] == [
        "decompose",
        "search",
        "enumerate",
    ]


def test_plan_with_enumeration_off_counts_no_enumeration_when_nothing_was_found(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The message separates the steps that returned nothing from the ones that were not asked for."""
    workflow = make_workflow(enumeration=EnumerationSettings(enabled=False))
    scripted_steps(monkeypatch, [outcome_of(search_step("MCS"), [])], [])

    with pytest.raises(StageError, match="No candidates") as raised:
        workflow.plan()

    assert "searches: 1 requested, 1 completed, empty: MCS" in str(raised.value)
    assert "enumerations: 0 requested, 0 completed" in str(raised.value)


def test_plan_surfaces_an_assembly_that_leaves_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rows that are not structures are all dropped by the assembly: its own error reaches the caller."""
    workflow = make_workflow()
    scripted_steps(
        monkeypatch,
        [outcome_of(search_step("MCS"), ["not a structure", "also not one"])],
        [],
    )

    with pytest.raises(StageError):
        workflow.plan()


def test_plan_logs_every_stage_with_its_counts_and_elapsed_time(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Each stage is logged at INFO with its counts and the seconds it took; nothing is printed."""
    workflow = make_workflow()
    scripted_steps(monkeypatch, [outcome_of(search_step("MCS"), pool("O", 4))], [])

    with caplog.at_level(logging.INFO, logger=candidate_workflow.logger.name):
        workflow.plan()

    messages = [record.getMessage() for record in caplog.records]
    assert any(
        "starting the free steps" in message and RUN_ID in message
        for message in messages
    )
    for stage in ("search", "enumerate", "assemble", "prescreen"):
        line = next(message for message in messages if message.startswith(f"{stage}:"))
        assert (
            " in, " in line
            and " out, " in line
            and " s since the previous stage" in line
        )


def test_plan_logs_the_start_of_the_assembly_and_of_the_screen_before_their_counts(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Each stage that follows the free steps says when it starts and what it starts with, ahead of the line with its counts."""
    workflow = make_workflow()
    scripted_steps(
        monkeypatch,
        [
            outcome_of(search_step("ECFP4"), pool("O", 4)),
            outcome_of(search_step("MCS"), pool("N", 3)),
        ],
        [],
    )

    with caplog.at_level(logging.INFO, logger=candidate_workflow.logger.name):
        plan = workflow.plan()

    messages = [record.getMessage() for record in caplog.records]
    assembling = messages.index("starting assemble: 7 row(s) from 2 source(s)")
    assembled = next(i for i, m in enumerate(messages) if m.startswith("assemble:"))
    screening = messages.index(
        f"starting prescreen: {len(plan.candidates)} candidate(s)"
    )
    screened = next(i for i, m in enumerate(messages) if m.startswith("prescreen:"))
    assert assembling < assembled < screening < screened


def test_plan_logs_no_start_of_the_screen_when_it_is_off(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """With the screen off there is no screen to start, and the assembly still says when it starts."""
    workflow = make_workflow(docking=DockingSettings(prescreen=False))
    scripted_steps(monkeypatch, [outcome_of(search_step("MCS"), pool("O", 4))], [])

    with caplog.at_level(logging.INFO, logger=candidate_workflow.logger.name):
        workflow.plan()

    messages = [record.getMessage() for record in caplog.records]
    assert "starting assemble: 4 row(s) from 1 source(s)" in messages
    assert not any(message.startswith("starting prescreen") for message in messages)


@pytest.mark.parametrize(("excluded", "warned"), [(4, False), (5, True), (7, True)])
def test_plan_warns_when_the_checks_remove_more_than_half_of_the_rows(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    excluded: int,
    warned: bool,
) -> None:
    """Rows the checks rejected, above half of those that entered, are warned about in the plan and in the log, with the count and the reason."""
    rows = pool("O", 8)
    scripted_steps(monkeypatch, [outcome_of(search_step("MCS"), rows)], [])
    workflow = make_workflow(budget=100, exclude=rows[:excluded])

    with caplog.at_level(logging.WARNING, logger=candidate_workflow.logger.name):
        plan = workflow.plan()

    expected = [
        f"the checks removed {excluded} of 8 candidate rows "
        f"(excluded_known: {excluded}): look at dropped for each one"
    ]
    assert stage_named(plan, "assemble").reasons == {"excluded_known": excluded}
    shown = [w for w in plan.warnings if w.startswith("the checks removed")]
    logged = [m for m in caplog.messages if m.startswith("the checks removed")]
    assert shown == (expected if warned else [])
    assert logged == (expected if warned else [])


@pytest.mark.parametrize(
    ("repeated", "budget", "reasons"),
    [
        pytest.param(True, 100, {"duplicate": 16}, id="repeated-rows"),
        pytest.param(False, 3, {"below_budget": 5}, id="cut-to-the-budget"),
    ],
)
def test_plan_does_not_warn_about_repeated_rows_or_the_cut_to_the_budget(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    repeated: bool,
    budget: int,
    reasons: dict[str, int],
) -> None:
    """Rows that repeat another row and rows cut to the budget leave in every run, so they are not what the warning is about, however many they are."""
    rows = pool("O", 8)
    searches = [outcome_of(search_step("ECFP4"), rows)]
    enumerations = []
    if repeated:
        searches.append(outcome_of(search_step("MCS"), rows))
        enumerations.append(outcome_of(step_of(EXECUTION_STEP_ENUM, "s1"), rows))
    scripted_steps(monkeypatch, searches, enumerations)
    workflow = make_workflow(budget=budget)

    with caplog.at_level(logging.WARNING, logger=candidate_workflow.logger.name):
        plan = workflow.plan()

    assemble = stage_named(plan, "assemble")
    assert assemble.reasons == reasons
    assert sum(reasons.values()) > assemble.n_in / 2
    assert not [w for w in plan.warnings if w.startswith("the checks removed")]
    assert not [m for m in caplog.messages if m.startswith("the checks removed")]


def test_enumerator_cap_hit_is_noted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A result the tool cut short is noted in its stage, and a capped enumeration is warned about."""
    workflow = make_workflow()
    scripted_steps(
        monkeypatch,
        [outcome_of(search_step("MCS"), pool("O", 4), cap_hit=True)],
        [
            outcome_of(step_of(EXECUTION_STEP_ENUM, "s1"), pool("F", 3), cap_hit=True),
            outcome_of(
                step_of(EXECUTION_STEP_ENUM, "s2"), pool("Cl", 3), cap_hit=False
            ),
        ],
    )

    plan = workflow.plan()

    assert "truncated:MCS" in stage_named(plan, "search").notes
    assert "capped:s1" in stage_named(plan, "enumerate").notes
    assert "capped:s2" not in stage_named(plan, "enumerate").notes
    assert any("site s1" in warning for warning in plan.warnings)
    assert not any("site s2" in warning for warning in plan.warnings)


@pytest.mark.parametrize(
    ("target_count", "says", "does_not_say"),
    [
        pytest.param(
            None,
            ("tool's own limit", "no target_count was set", "target_count=..."),
            ("asked for",),
            id="no count was given",
        ),
        pytest.param(
            3,
            ("as many products as it was asked for",),
            ("tool's own limit", "target_count"),
            id="a count was given",
        ),
    ],
)
def test_a_capped_enumeration_warning_names_the_limit_that_was_reached(
    monkeypatch: pytest.MonkeyPatch,
    target_count: int | None,
    says: tuple[str, ...],
    does_not_say: tuple[str, ...],
) -> None:
    """Without a count the limit that cut the products short is the tool's, and the text says so.

    A user who never set a count must not be told the site "returned as many
    products as it was asked for": that points at a setting that was not used.
    With a count the sentence stays as it was.
    """
    workflow = make_workflow(enumeration=EnumerationSettings(target_count=target_count))
    scripted_steps(
        monkeypatch,
        [outcome_of(search_step("MCS"), pool("O", 4))],
        [outcome_of(step_of(EXECUTION_STEP_ENUM, "s1"), pool("F", 3), cap_hit=True)],
    )

    plan = workflow.plan()

    assert "capped:s1" in stage_named(plan, "enumerate").notes
    (text,) = [warning for warning in plan.warnings if "site s1" in warning]
    for part in says:
        assert part in text
    for part in does_not_say:
        assert part not in text


def library_rows(libraries: list[str], smiles: list[str]) -> _Read:
    """Return the results of a search whose rows name the library each hit came from."""
    frame = pd.DataFrame(
        {
            "smiles": pd.Series(smiles, dtype=object),
            "library": pd.Series(libraries, dtype=object),
        }
    )
    return _Read(frame, None)


def silent_library_plan(
    monkeypatch: pytest.MonkeyPatch, answered: str, silent: str
) -> Any:
    """Plan a run whose search answered for one library and returned nothing for the other."""
    workflow = make_workflow(
        search=SearchSettings(modes=("MCS",), libraries=(answered, silent))
    )
    outcome = _StepOutcome(
        search_step("MCS"), library_rows([answered] * 3, pool("O", 3)), False
    )
    scripted_steps(monkeypatch, [outcome], [])
    return workflow.plan()


def test_a_scored_library_that_came_back_with_no_row_is_named_and_warned_about_with_its_causes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The libraries that answered are compared with the ones that were asked for; a library that scores by fingerprint may have reached no hit at the cutoff, or may not have been searched."""
    plan = silent_library_plan(monkeypatch, "onepot", "enamine_real_synthons")

    assert "no_rows:enamine_real_synthons" in stage_named(plan, "search").notes
    assert "no_rows:onepot" not in stage_named(plan, "search").notes
    [text] = [warning for warning in plan.warnings if "no rows" in warning]
    assert "enamine_real_synthons" in text
    for cause in ("similar enough", "threshold", "could not search", "new run id"):
        assert cause in text
    for not_a_cause in ("limit", "failed", "fails"):
        assert not_a_cause not in text


def test_the_catalogue_library_that_came_back_with_no_row_is_not_blamed_on_the_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The catalogue library takes no cutoff and is searched on its own, so the warning says it found nothing and that the cutoff is not sent to it."""
    plan = silent_library_plan(monkeypatch, "enamine_real_synthons", "onepot")

    assert "no_rows:onepot" in stage_named(plan, "search").notes
    assert "no_rows:enamine_real_synthons" not in stage_named(plan, "search").notes
    [text] = [warning for warning in plan.warnings if "no rows" in warning]
    assert "onepot" in text
    assert "found nothing" in text
    assert "not sent to it" in text
    for not_a_cause in (
        "similar enough",
        "a lower threshold finds more",
        "new run id",
        "could not search",
        "limit",
        "failed",
        "fails",
    ):
        assert not_a_cause not in text


def test_every_library_answering_leaves_no_note_and_a_result_without_the_column_is_left_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nothing is claimed about a result that does not say which library each row came from."""
    rows = pool("O", 2)
    settings = SearchSettings(
        modes=("MCS",), libraries=("enamine_real_synthons", "onepot")
    )
    both = _StepOutcome(
        search_step("MCS"),
        library_rows(["enamine_real_synthons", "onepot"], rows),
        False,
    )
    scripted_steps(monkeypatch, [both], [])

    answered = make_workflow(search=settings).plan()

    scripted_steps(monkeypatch, [outcome_of(search_step("MCS"), rows)], [])
    unknown = make_workflow(search=settings).plan()

    for plan in (answered, unknown):
        assert not [
            note
            for note in stage_named(plan, "search").notes
            if note.startswith("no_rows")
        ]
        assert not [warning for warning in plan.warnings if "no rows" in warning]


def test_an_enumeration_that_returned_fewer_products_than_asked_for_says_so(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A site that came back short ran out of products: it is noted and warned about, even though the tool did not call it capped."""
    workflow = make_workflow(enumeration=EnumerationSettings(target_count=4))
    scripted_steps(
        monkeypatch,
        [outcome_of(search_step("MCS"), pool("O", 4))],
        [
            outcome_of(step_of(EXECUTION_STEP_ENUM, "s1"), pool("F", 3), cap_hit=False),
            outcome_of(
                step_of(EXECUTION_STEP_ENUM, "s2"), pool("Cl", 4), cap_hit=False
            ),
        ],
    )

    plan = workflow.plan()

    notes = stage_named(plan, "enumerate").notes
    assert "below_target:s1" in notes
    assert "below_target:s2" not in notes
    assert any(
        "site s1" in warning and "3 of the 4" in warning and "ran out" in warning
        for warning in plan.warnings
    )
    assert not any("upper bound" in warning for warning in plan.warnings)
    assert not any("site s2" in warning for warning in plan.warnings)


def test_no_target_count_and_an_empty_site_leave_the_shortfall_note_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without a target count there is nothing to fall short of, and a site that returned nothing is already named by its own note."""
    scripted_steps(
        monkeypatch,
        [outcome_of(search_step("MCS"), pool("O", 4))],
        [
            outcome_of(step_of(EXECUTION_STEP_ENUM, "s1"), [], cap_hit=False),
            outcome_of(
                step_of(EXECUTION_STEP_ENUM, "s2"), pool("Cl", 1), cap_hit=False
            ),
        ],
    )

    open_ended = make_workflow().plan()

    assert not [
        note
        for note in stage_named(open_ended, "enumerate").notes
        if note.startswith("below_target")
    ]

    scripted_steps(
        monkeypatch,
        [outcome_of(search_step("MCS"), pool("O", 4))],
        [
            outcome_of(step_of(EXECUTION_STEP_ENUM, "s1"), [], cap_hit=False),
            outcome_of(
                step_of(EXECUTION_STEP_ENUM, "s2"), pool("Cl", 1), cap_hit=False
            ),
        ],
    )
    bounded = make_workflow(enumeration=EnumerationSettings(target_count=2)).plan()

    notes = stage_named(bounded, "enumerate").notes
    assert "empty_result:s1" in notes
    assert "below_target:s1" not in notes
    assert "below_target:s2" in notes


def test_plan_stops_with_the_reasons_when_a_step_failed_for_good(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A search that failed every attempt stops the plan after both stages are counted."""
    workflow = make_workflow()
    scripted_steps(
        monkeypatch,
        [
            outcome_of(search_step("ECFP4"), pool("O", 3)),
            outcome_of(
                search_step("MCS"),
                None,
                failures=(
                    "exec-1: ended Failed (out of memory)",
                    "exec-2: ended Failed (timeout)",
                ),
            ),
        ],
        [outcome_of(step_of(EXECUTION_STEP_ENUM, "s1"), pool("F", 3))],
    )

    with pytest.raises(StageError, match="out of memory") as raised:
        workflow.plan()

    assert "timeout" in str(raised.value)
    assert "MCS" in str(raised.value)
    assert "limits.max_free_step_attempts" in str(raised.value)
    assert "Call plan() again" not in str(raised.value), (
        "the attempts are used up, so a plain repeat creates nothing"
    )
    search = next(s for s in workflow._stages if s.stage == "search")
    assert (search.n_in, search.n_out, search.n_failed) == (2, 1, 1)
    assert search.reasons == {"execution_failed": 1}
    assert [stage.stage for stage in workflow._stages] == [
        "decompose",
        "search",
        "enumerate",
    ]
    assert workflow.candidates.empty


def test_plan_names_a_failed_step_without_an_execution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A step with no execution at all is reported as such, not as an empty reason."""
    workflow = make_workflow(enumeration=EnumerationSettings(enabled=False))
    scripted_steps(
        monkeypatch,
        [
            outcome_of(search_step("MCS"), None),
            outcome_of(search_step("ECFP4"), pool("O", 2)),
        ],
        [],
    )

    with pytest.raises(StageError, match="no execution was created"):
        workflow.plan()


def test_another_seed_gives_the_same_pool_because_every_candidate_is_scored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The diversity pick starts from the best-scoring candidate left, so the seed has nothing to vary here, as the argument says."""
    rows = pool("O", 12)
    pools = []
    for seed in (0, 1, 2147483647):
        scripted_steps(
            monkeypatch,
            [outcome_of(search_step("MCS"), rows)],
            [outcome_of(step_of(EXECUTION_STEP_ENUM, "s1"), pool("F", 8))],
        )
        plan = make_workflow(budget=9, seed=seed).plan()
        pools.append(plan.candidates["structure_key"].tolist())

    assert len(pools[0]) == 9
    assert pools[1] == pools[0]
    assert pools[2] == pools[0]
    assert len(set(plan.candidates["selected_by"])) > 1


def test_plan_with_enumeration_off_records_a_disabled_stage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Switching enumeration off is a stage with nothing in and a note, not a missing stage."""
    workflow = make_workflow(enumeration=EnumerationSettings(enabled=False))
    scripted_steps(monkeypatch, [outcome_of(search_step("MCS"), pool("O", 4))], [])

    plan = workflow.plan()

    enumerate_ = stage_named(plan, "enumerate")
    assert (enumerate_.n_in, enumerate_.n_out) == (0, 0)
    assert enumerate_.notes == ("disabled",)
    assert len(plan.candidates) == 4


def test_plan_returns_the_prescreened_cut_set_and_counts_the_prescreen(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Candidates the docking tool would reject are removed, listed with a reason and warned about."""
    workflow = make_workflow()
    scripted_steps(
        monkeypatch,
        [outcome_of(search_step("MCS"), [*pool("O", 4), BORON])],
        [],
    )

    with caplog.at_level(logging.WARNING, logger=candidate_workflow.logger.name):
        plan = workflow.plan()

    prescreen = stage_named(plan, "prescreen")
    assert prescreen.n_in == 5
    assert prescreen.n_dropped == 1
    assert prescreen.n_in == prescreen.n_out + prescreen.n_dropped
    assert BORON not in plan.candidates["smiles"].tolist()
    assert BORON in workflow.dropped["smiles"].tolist()
    assert (workflow.dropped["stage"] == "prescreen").sum() == 1
    assert any("local docking-input screen removed 1 of 5" in w for w in plan.warnings)
    assert "local docking-input screen" in caplog.text
    assert len(plan.candidates) == 4


def test_a_screen_that_removes_nothing_is_not_warned_about(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A pool the docking tool would take whole gives the caller nothing to read: the warning belongs to a screen that removed something."""
    workflow = make_workflow()
    scripted_steps(monkeypatch, [outcome_of(search_step("MCS"), pool("O", 4))], [])

    with caplog.at_level(logging.WARNING, logger=candidate_workflow.logger.name):
        plan = workflow.plan()

    prescreen = stage_named(plan, "prescreen")
    assert (prescreen.n_in, prescreen.n_out, prescreen.n_dropped) == (4, 4, 0)
    assert not any("docking-input screen" in warning for warning in plan.warnings)
    assert "docking-input screen" not in caplog.text


def test_a_plan_after_a_plan_that_stopped_counts_every_stage_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stages of a call are that call's own: a plan made after one that stopped does not add its counts to the ones already there."""
    workflow = make_workflow()
    scripted_steps(
        monkeypatch,
        [outcome_of(search_step("MCS"), None, failures=("exec-1: ended Failed",))],
        [],
    )
    with pytest.raises(StageError):
        workflow.plan()
    scripted_steps(monkeypatch, [outcome_of(search_step("MCS"), pool("O", 3))], [])

    plan = workflow.plan()

    assert [stage.stage for stage in plan.stages] == [
        "decompose",
        "search",
        "enumerate",
        "assemble",
        "prescreen",
    ]
    assert [stage.stage for stage in workflow._stages] == [
        stage.stage for stage in plan.stages
    ]


def test_the_plan_hands_out_a_copy_of_the_sites(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The sites are the run's own map of what it decomposed: a caller reading the plan cannot change what the run enumerates."""
    workflow = make_workflow()
    scripted_steps(monkeypatch, [outcome_of(search_step("MCS"), pool("O", 3))], [])
    plan = workflow.plan()
    sites = dict(plan.sites)

    plan.sites["s1"] = ()  # type: ignore[index]
    plan.sites["s3"] = (99,)  # type: ignore[index]

    assert dict(workflow._sites) == sites
    assert dict(workflow.plan().sites) == sites


def test_a_plan_cannot_be_changed_after_it_was_made(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A plan is the record of one call, and what it says is what was decided: it is not a form to fill in."""
    workflow = make_workflow()
    scripted_steps(monkeypatch, [outcome_of(search_step("MCS"), pool("O", 3))], [])

    plan = workflow.plan()

    with pytest.raises(FrozenInstanceError):
        plan.n_shards = 99  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        plan.estimated_cost = 1.0  # type: ignore[misc]


def test_an_enumeration_that_failed_for_good_stops_the_plan_in_its_own_stage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stage of the error is the stage that failed, so the advice is about the step the caller has to look at."""
    workflow = make_workflow()
    scripted_steps(
        monkeypatch,
        [outcome_of(search_step("MCS"), pool("O", 3))],
        [
            outcome_of(
                step_of(EXECUTION_STEP_ENUM, "s1"),
                None,
                failures=("exec-9: ended Failed (out of memory)",),
            )
        ],
    )

    with pytest.raises(StageError, match="out of memory") as raised:
        workflow.plan()

    assert raised.value.stage == "enumerate"


def test_a_prescreen_drop_is_listed_with_the_structure_as_it_was_written(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both halves of the dropped table name the structure the same way, so a row can be found by the text the search returned."""
    as_written = "OB(O)c1ccc(NC(C)=O)cc1"
    workflow = make_workflow()
    scripted_steps(
        monkeypatch,
        [outcome_of(search_step("MCS"), [*pool("O", 4), as_written])],
        [],
    )

    plan = workflow.plan()

    dropped = workflow.dropped
    assert as_written != BORON
    assert (dropped["stage"] == "prescreen").sum() == 1
    assert as_written in dropped["smiles"].tolist()
    assert BORON not in dropped["smiles"].tolist()
    assert as_written not in plan.candidates["smiles"].tolist()


def test_the_dropped_table_is_one_list_numbered_from_zero_whichever_step_listed_the_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The assembly and the screen each list rows; together they are one table, so a row is found by its position."""
    structures = [*pool("O", 4), BORON]
    workflow = make_workflow(exclude=[structures[0]])
    scripted_steps(monkeypatch, [outcome_of(search_step("MCS"), structures)], [])

    workflow.plan()

    dropped = workflow.dropped
    assert dropped["smiles"].tolist() == [structures[0], BORON]
    assert dropped["stage"].tolist() == ["assemble", "prescreen"]
    assert dropped.index.tolist() == [0, 1]


def test_plan_skips_the_screen_when_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    """With the screen off the candidates are those assembled, and no prescreen stage exists."""
    workflow = make_workflow(docking=DockingSettings(prescreen=False))
    scripted_steps(
        monkeypatch, [outcome_of(search_step("MCS"), [*pool("O", 4), BORON])], []
    )

    plan = workflow.plan()

    assert "prescreen" not in [stage.stage for stage in plan.stages]
    assert BORON in plan.candidates["smiles"].tolist()


def test_plan_screens_with_the_elements_of_the_docking_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An element the settings add is let through the screen, and the default list still removes it."""
    elements = sorted(DOCKING_SUPPORTED_ELEMENTS | {"B"})
    wider = make_workflow(docking=DockingSettings(allowed_elements=elements))
    scripted_steps(
        monkeypatch,
        [outcome_of(search_step("MCS"), [*pool("O", 4), BORON])],
        [],
    )
    assert BORON in wider.plan().candidates["smiles"].tolist()

    default = make_workflow()
    scripted_steps(
        monkeypatch,
        [outcome_of(search_step("MCS"), [*pool("O", 4), BORON])],
        [],
    )
    assert BORON not in default.plan().candidates["smiles"].tolist()


def test_plan_stops_when_the_screen_leaves_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If every candidate is rejected there is nothing to dock: the error says why."""
    workflow = make_workflow()
    scripted_steps(monkeypatch, [outcome_of(search_step("MCS"), [BORON])], [])

    with pytest.raises(StageError, match="local docking-input screen") as raised:
        workflow.plan()

    assert raised.value.stage == "prescreen"
    assert workflow.dropped["smiles"].tolist() == [BORON]
    assert [stage.stage for stage in workflow._stages][-1] == "prescreen"


def test_plan_warns_that_a_third_party_library_receives_the_hit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Including the onepot library sends the structure of the hit to a third party: the plan says so."""
    workflow = make_workflow(search=SearchSettings(libraries=("onepot",)))
    scripted_steps(monkeypatch, [outcome_of(search_step("MCS"), pool("O", 3))], [])

    plan = workflow.plan()

    assert any("third party" in warning for warning in plan.warnings)
    assert not make_workflow()._free_step_warnings([])


# -- the selection arguments reach the assembly ---------------------------------

_PARA_GROUPS = (
    "F Cl Br C CC CCC C(C)C OC OCC N NC C#N C(F)(F)F S SC C(=O)C C(=O)O C(=O)N CO "
    "CN C=C C#C OC(F)(F)F N(C)C S(C)(=O)=O c1ccccc1 C1CC1 OCC(F)F"
).split()
LIBRARY_HITS = [f"CC(=O)Nc1ccc({group})cc1" for group in _PARA_GROUPS]
"""Library hits: the hit with another group in place of the hydroxyl."""
KEPT_PRODUCTS = [
    f"{acyl}Nc1ccc(O)cc1"
    for acyl in (
        "CCC(=O)",
        "CC(C)C(=O)",
        "CCCC(=O)",
        "FC(F)C(=O)",
        "C1CC1C(=O)",
        "OCC(=O)",
        "NCC(=O)",
        "c1ccccc1C(=O)",
        "C=CC(=O)",
        "CC(C)CC(=O)",
    )
]
"""Enumerated products that keep the hydroxyl of the hit."""
LOST_PRODUCTS = [
    "CCC(=O)Nc1ccc(F)cc1",
    "CC(C)C(=O)Nc1ccc(Cl)cc1",
    "CCCC(=O)Nc1ccc(N)cc1",
]
"""Enumerated products that replace it."""
HYDROXYL_CORE = "c1ccc(O)cc1"


def script_selection_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the free steps return the library hits and the enumerated products above."""
    scripted_steps(
        monkeypatch,
        [outcome_of(search_step("ECFP4"), LIBRARY_HITS)],
        [outcome_of(step_of(EXECUTION_STEP_ENUM, "s1"), KEPT_PRODUCTS + LOST_PRODUCTS)],
    )


def direct_assembly(**kwargs: Any) -> Any:
    """Assemble the scripted pool by calling the assembly directly, as the plan should."""
    sources = {
        "search:ecfp4": search_hits_to_candidates(
            pd.DataFrame({"smiles": LIBRARY_HITS}), mode="ECFP4", parent_smiles=HIT
        ),
        "enum:s1": enumeration_to_candidates(
            pd.DataFrame({"smiles": KEPT_PRODUCTS + LOST_PRODUCTS}),
            site="s1",
            parent_smiles=HIT,
        ),
    }
    arguments = {
        "hit_smiles": HIT,
        "budget": 10,
        "run_id": RUN_ID,
        "property_filters": (),
        **kwargs,
    }
    return assemble_candidates(sources, **arguments)


def recorded_assemblies(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Record the arguments of every call the workflow makes to the assembly, and let it run."""
    calls: list[dict[str, Any]] = []
    real = candidate_workflow.assemble_candidates

    def record(sources: Any, **kwargs: Any) -> Any:
        calls.append({"labels": sorted(sources), **kwargs})
        return real(sources, **kwargs)

    monkeypatch.setattr(candidate_workflow, "assemble_candidates", record)
    return calls


@pytest.mark.parametrize("core_format", ["smiles", "smarts"])
def test_plan_hands_every_selection_argument_to_the_assembly(
    monkeypatch: pytest.MonkeyPatch, core_format: str
) -> None:
    """The arguments given at construction are the ones the assembly gets. The seed has no effect on the cut itself, so only the call can show it."""
    shares = {"score": 0.6, "diversity": 0.4, "coverage": 0.0}
    excluded = [LIBRARY_HITS[0], KEPT_PRODUCTS[0]]
    workflow = make_workflow(
        budget=12,
        final_size=5,
        seed=7,
        shares=shares,
        exclude=iter(excluded),
        core_format=core_format,
        fixed_core=HYDROXYL_CORE,
        fixed_core_scope="all",
        property_filters=(),
    )
    script_selection_pool(monkeypatch)
    calls = recorded_assemblies(monkeypatch)

    workflow.plan()

    assert len(calls) == 1
    call = calls[0]
    assert call["labels"] == ["enum:s1", "search:ecfp4"]
    assert call["hit_smiles"] == HIT
    assert (call["budget"], call["run_id"], call["seed"]) == (12, RUN_ID, 7)
    assert call["shares"] == shares
    assert list(call["exclude"]) == excluded
    assert call["property_filters"] == ()
    assert call["fixed_core"] == HYDROXYL_CORE
    assert call["fixed_core_format"] == core_format
    assert call["fixed_core_scope"] == "all"


def test_plan_gives_the_assembly_the_defaults_when_nothing_was_chosen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without a fixed core the core itself is the one enumerated products must keep, for enumerated products only."""
    workflow = make_workflow()
    script_selection_pool(monkeypatch)
    calls = recorded_assemblies(monkeypatch)

    workflow.plan()

    call = calls[0]
    assert (call["seed"], call["shares"]) == (0, None)
    assert list(call["exclude"]) == []
    assert call["fixed_core"] == CORE
    assert call["fixed_core_format"] == "smiles"
    assert call["fixed_core_scope"] == "enumeration"


def test_plan_never_proposes_an_excluded_structure_and_counts_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A structure the caller excluded is absent from the plan, however it was found, and is listed with its reason."""
    excluded = [LIBRARY_HITS[0], KEPT_PRODUCTS[0]]
    script_selection_pool(monkeypatch)
    open_pool = make_workflow(budget=100).plan()
    workflow = make_workflow(budget=100, exclude=excluded)

    plan = workflow.plan()

    assert set(excluded) <= set(open_pool.candidates["smiles"])
    assert set(excluded).isdisjoint(plan.candidates["smiles"])
    assert stage_named(plan, "assemble").reasons["excluded_known"] == 2
    listed = workflow.dropped[workflow.dropped["reason"] == "excluded_known"]
    assert set(listed["smiles"]) == set(excluded)
    assert len(plan.candidates) == len(open_pool.candidates) - 2


def test_plan_cuts_the_pool_with_the_shares_it_was_given(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shares that favour one strategy select what a direct assembly with those shares selects, and not what the default does."""
    by_score = {"score": 1.0, "diversity": 0.0, "coverage": 0.0}
    script_selection_pool(monkeypatch)

    default = set(make_workflow(budget=10).plan().candidates["smiles"])
    shared = set(make_workflow(budget=10, shares=by_score).plan().candidates["smiles"])

    assert default == set(direct_assembly().candidates["smiles"])
    assert shared == set(direct_assembly(shares=by_score).candidates["smiles"])
    assert shared != default


def test_plan_drops_the_enumerated_products_that_lose_the_fixed_core(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fixed core other than the core removes enumerated products that lack it, and leaves library hits alone by default."""
    script_selection_pool(monkeypatch)
    everything = make_workflow(budget=100).plan()
    workflow = make_workflow(budget=100, fixed_core=HYDROXYL_CORE)

    plan = workflow.plan()

    lost = workflow.dropped[workflow.dropped["reason"] == "fixed_core_lost"]
    assert set(lost["smiles"]) == set(LOST_PRODUCTS)
    assert set(LOST_PRODUCTS).isdisjoint(plan.candidates["smiles"])
    assert set(LIBRARY_HITS[1:]) <= set(plan.candidates["smiles"])
    assert stage_named(plan, "assemble").reasons["fixed_core_lost"] == len(
        LOST_PRODUCTS
    )
    assert set(LOST_PRODUCTS) <= set(everything.candidates["smiles"])
    expected = direct_assembly(
        budget=100, fixed_core=HYDROXYL_CORE, fixed_core_format="smiles"
    )
    assert set(plan.candidates["smiles"]) == set(expected.candidates["smiles"])


def test_a_fixed_core_of_several_motifs_is_refused_at_construction() -> None:
    """One fixed core is one connected substructure: asking for two motifs at once is refused, not silently read as one of them."""
    with pytest.raises(ValueError, match="disconnected fragments"):
        make_workflow(
            budget=100, fixed_core="[OX2H1]c.[NX3H1]C(=O)CC", core_format="smarts"
        )


def test_plan_applies_the_fixed_core_to_library_hits_when_the_scope_is_all(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With scope all a library hit that lacks the fixed core is removed too."""
    script_selection_pool(monkeypatch)
    workflow = make_workflow(
        budget=100, fixed_core=HYDROXYL_CORE, fixed_core_scope="all"
    )

    plan = workflow.plan()

    lost = set(
        workflow.dropped.loc[workflow.dropped["reason"] == "fixed_core_lost", "smiles"]
    )
    assert set(LOST_PRODUCTS) < lost
    assert "CC(=O)Nc1ccc(Cl)cc1" in lost
    assert lost.isdisjoint(plan.candidates["smiles"])
    assert "CC(=O)Nc1ccc(OC)cc1" in set(plan.candidates["smiles"])
    expected = direct_assembly(
        budget=100,
        fixed_core=HYDROXYL_CORE,
        fixed_core_format="smiles",
        fixed_core_scope="all",
    )
    assert set(plan.candidates["smiles"]) == set(expected.candidates["smiles"])


def test_second_plan_reads_the_kept_results_with_a_token_too_short_for_a_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The start-of-run check is about the hours of work a run starts: reading what is already kept makes no request and must not be refused."""
    workflow = make_workflow(limits=RunLimits(min_token_seconds_at_start=7200.0))
    holder = SimpleNamespace(token=unsigned_token(time.time() + 10**6))
    workflow._guard = _TokenGuard(
        holder, margin_seconds=900.0, min_start_seconds=7200.0
    )
    calls = scripted_steps(
        monkeypatch, [outcome_of(search_step("MCS"), pool("O", 4))], []
    )

    first = workflow.plan()
    holder.token = unsigned_token(time.time() + 3_600)
    again = workflow.plan(unit_price=2.0)

    assert calls == [1]
    assert (
        again.candidates["candidate_id"].tolist()
        == first.candidates["candidate_id"].tolist()
    )


def test_second_plan_repeats_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """The results are kept: a second call does not run the steps again and gives the same candidates."""
    workflow = make_workflow()
    calls = scripted_steps(
        monkeypatch, [outcome_of(search_step("MCS"), pool("O", 4))], []
    )

    first = workflow.plan()
    second = workflow.plan(unit_price=2.0)

    assert calls == [1]
    assert (
        first.candidates["candidate_id"].tolist()
        == second.candidates["candidate_id"].tolist()
    )
    assert second.estimated_cost == 2.0 * len(second.candidates)
    second.candidates.loc[:, "smiles"] = "changed"
    assert "changed" not in workflow.candidates["smiles"].tolist()


def test_candidates_and_dropped_are_copies_of_the_tables_the_run_keeps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Changing a table that was read changes neither the next read nor the table kept for registration."""
    workflow = make_workflow()
    scripted_steps(
        monkeypatch, [outcome_of(search_step("MCS"), [*pool("O", 4), BORON])], []
    )
    workflow.plan()
    kept = workflow._table.copy()
    kept_dropped = workflow.dropped.copy()
    assert not kept.empty
    assert not kept_dropped.empty

    table = workflow.candidates
    table["extra"] = 1
    table.loc[table.index[0], "smiles"] = "changed"
    listed = workflow.dropped
    listed["extra"] = 1
    listed.loc[listed.index[0], "smiles"] = "changed"

    assert workflow.candidates.equals(kept)
    assert workflow._table.equals(kept)
    assert workflow.dropped.equals(kept_dropped)
    assert workflow._dropped.equals(kept_dropped)
    assert "extra" not in workflow.candidates.columns


def test_plan_counts_the_shards_the_docking_would_make(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The number of docking executions follows from the candidates and the shard size."""
    workflow = make_workflow(budget=50, docking=DockingSettings(shard_size=4))
    scripted_steps(monkeypatch, [outcome_of(search_step("MCS"), pool("O", 10))], [])

    plan = workflow.plan()

    assert len(plan.candidates) == 10
    assert plan.n_shards == 3


@pytest.mark.parametrize("price", [0, -1.0, float("nan"), float("inf"), True, "2"])
def test_plan_refuses_a_unit_price_that_cannot_be_a_price(price: Any) -> None:
    """A price is a finite number above zero, checked before any step runs."""
    workflow = make_workflow()

    with pytest.raises(ValueError, match="unit_price"):
        workflow.plan(unit_price=price)


def test_plan_rejects_both_price_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    """The price comes from the caller or from a probe, not both, and nothing runs before the check."""
    calls = scripted_steps(monkeypatch, [], [])

    with pytest.raises(ValueError, match="not both"):
        make_workflow().plan(unit_price=1.0, probe_price=True)

    assert calls == []


def test_plan_probe_requires_a_registered_hit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The probe docks the hit, so the hit needs an id; the check comes before the free steps."""
    calls = scripted_steps(monkeypatch, [], [])

    with pytest.raises(ValueError, match="registered hit"):
        make_workflow().plan(probe_price=True)

    assert calls == []


@pytest.mark.parametrize(
    ("inputs", "named"),
    [
        ({"protein": SimpleNamespace(id=None)}, "protein"),
        ({"protein": SimpleNamespace(id="")}, "protein"),
        ({"reference_pose": SimpleNamespace(remote_path=None)}, "reference pose"),
        ({"reference_pose": SimpleNamespace()}, "reference pose"),
    ],
)
def test_plan_probe_refuses_inputs_that_are_not_on_the_platform_before_any_request(
    monkeypatch: pytest.MonkeyPatch, inputs: dict[str, Any], named: str
) -> None:
    """A plan uploads and registers nothing: a probe whose protein or pose would have to be sent is refused first."""
    hit = hit_ligand()
    hit.id = "hit-ligand-1"
    hit.remote_path = "ligands/hit.sdf"
    calls = scripted_steps(monkeypatch, [], [])
    monkeypatch.setattr(
        candidate_workflow,
        "sync_inputs",
        lambda *args: pytest.fail("nothing may be uploaded or registered by a plan"),
    )
    on_platform = {
        "protein": SimpleNamespace(id="protein-1"),
        "reference_pose": SimpleNamespace(remote_path="poses/hit.sdf"),
    }
    workflow = make_workflow(reference_ligand=hit, **{**on_platform, **inputs})

    with pytest.raises(ValueError, match=f"{named}.* on the platform"):
        workflow.plan(probe_price=True)

    assert calls == []


def test_plan_probe_refuses_a_hit_that_has_no_structure_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hit registered from a SMILES string alone has no file for the docking tool, and the refusal comes before the free steps, not after them."""
    hit = hit_ligand()
    hit.id = "hit-ligand-1"
    calls = scripted_steps(monkeypatch, [], [])
    monkeypatch.setattr(
        candidate_workflow,
        "sync_inputs",
        lambda *args: pytest.fail("nothing may be uploaded or registered by a plan"),
    )
    workflow = make_workflow(
        reference_ligand=hit,
        protein=SimpleNamespace(id="protein-1"),
        reference_pose=SimpleNamespace(remote_path="poses/hit.sdf"),
    )

    with pytest.raises(ValueError, match="probe_price") as raised:
        workflow.plan(probe_price=True)

    assert "reference_ligand.remote_path" in str(raised.value)
    assert "give unit_price" in str(raised.value), (
        "a hit with no file is told what helps"
    )
    assert "can be synced first" in str(raised.value)
    assert calls == []

    hit.remote_path = "ligands/hit.sdf"
    workflow._require_probe_inputs_on_platform()


def test_plan_estimate_uses_caller_unit_price_and_labels_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A caller's price is multiplied by the candidates and labelled as the caller's."""
    workflow = make_workflow()
    scripted_steps(monkeypatch, [outcome_of(search_step("MCS"), pool("O", 6))], [])

    plan = workflow.plan(unit_price=0.25)

    assert plan.estimated_cost == pytest.approx(1.5)
    assert plan.estimate_basis == "caller unit price"


def test_plan_remembers_the_price_it_was_given_for_the_check_before_registering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The price of one candidate that a plan was given is kept, with where it came from, and a plan without a price does not forget it."""
    workflow = make_workflow()
    scripted_steps(monkeypatch, [outcome_of(search_step("MCS"), pool("O", 6))], [])
    assert workflow._price.per_ligand is None
    assert workflow._price.basis == "unavailable"

    workflow.plan(unit_price=0.25)

    assert workflow._price.per_ligand == 0.25
    assert workflow._price.basis == "caller unit price"

    plan = workflow.plan()

    assert plan.estimated_cost is None
    assert plan.estimate_basis == "unavailable"
    assert workflow._price.per_ligand == 0.25
    assert workflow._price.basis == "caller unit price"

    workflow.plan(unit_price=0.5)

    assert workflow._price.per_ligand == 0.5
    assert workflow._price.basis == "caller unit price"


def test_free_steps_must_be_visible_in_the_listing_before_anything_is_paid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A listing that does not show an execution this run used stops the run, naming the run id and the ids."""
    workflow = make_workflow()
    first = outcome_of(search_step("MCS"), pool("O", 4))
    second = outcome_of(search_step("ECFP4"), pool("N", 4))
    first = replace(first, execution_id="exec-seen")
    second = replace(second, execution_id="exec-missing")
    scripted_steps(monkeypatch, [first, second], [])
    workflow.plan()
    seen = make_dto(
        run_id=RUN_ID,
        step=EXECUTION_STEP_SEARCH,
        index="mcs",
        session=RUN_ID,
        project=PROJECT,
        execution_id="exec-seen",
    )
    workflow._client = FakePlatform([seen])

    with pytest.raises(StageError, match="exec-missing") as raised:
        workflow._require_free_steps_listed()

    assert RUN_ID in str(raised.value)
    assert "exec-seen" not in str(raised.value)


def test_listing_check_passes_when_every_execution_is_listed_or_nothing_ran(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Before the free steps there is nothing to check, and a complete listing passes."""
    workflow = make_workflow()
    workflow._client = FakePlatform([])
    workflow._require_free_steps_listed()
    assert workflow._client.executions.calls == []

    outcome = replace(
        outcome_of(search_step("MCS"), pool("O", 4)), execution_id="exec-1"
    )
    scripted_steps(monkeypatch, [outcome], [])
    workflow.plan()
    listed = make_dto(
        run_id=RUN_ID,
        step=EXECUTION_STEP_SEARCH,
        index="mcs",
        session=RUN_ID,
        project=PROJECT,
        execution_id="exec-1",
    )
    workflow._client = FakePlatform([listed])

    workflow._require_free_steps_listed()

    assert workflow._client.executions.kinds() == ["list"]


# -- the price probe -------------------------------------------------------------


class FakeDocking:
    """Stands in for the docking object of the price probe and records what is done to it."""

    instances: list[FakeDocking] = []
    quote: Any = 0.4
    status: str = QUOTED
    estimate_error: Exception | None = None
    cancel_error: Exception | None = None
    start_error: Exception | None = None

    def __init__(self, **kwargs: Any) -> None:
        """Record the arguments."""
        self.kwargs = kwargs
        self.calls: list[tuple[str, Any]] = []
        self.id: str | None = None
        FakeDocking.instances.append(self)

    def start(self, **kwargs: Any) -> None:
        """Record the call; the execution gets an id and a status."""
        self.calls.append(("start", kwargs))
        if type(self).start_error is not None:
            raise type(self).start_error
        self.id = "probe-1"
        self.status = type(self).status

    @property
    def estimate(self) -> Any:
        """Return the scripted quote, or fail as scripted."""
        if type(self).estimate_error is not None:
            raise type(self).estimate_error
        return type(self).quote

    def sync(self) -> None:
        """Record the read of the execution, which is what makes the quote known."""
        self.calls.append(("sync", None))

    def cancel(self) -> None:
        """Record the cancel, or fail as scripted."""
        self.calls.append(("cancel", None))
        if type(self).cancel_error is not None:
            raise type(self).cancel_error

    def confirm(self) -> None:
        """Fail: the probe is never confirmed."""
        pytest.fail("the price probe must never be confirmed")


@pytest.fixture()
def probe(monkeypatch: pytest.MonkeyPatch) -> type[FakeDocking]:
    """Make the plan's price probe use a fake docking object and skip the input sync."""
    FakeDocking.instances = []
    FakeDocking.quote = 0.4
    FakeDocking.status = QUOTED
    FakeDocking.estimate_error = None
    FakeDocking.cancel_error = None
    FakeDocking.start_error = None
    monkeypatch.setattr(candidate_workflow, "ConstrainedDocking", FakeDocking)
    monkeypatch.setattr(candidate_workflow, "sync_inputs", lambda *args: None)
    return FakeDocking


def probed_workflow(
    monkeypatch: pytest.MonkeyPatch, **kwargs: Any
) -> CandidateWorkflow:
    """Build a workflow with a registered hit whose free steps are scripted."""
    hit = hit_ligand()
    hit.id = "hit-ligand-1"
    hit.remote_path = "ligands/hit.sdf"
    kwargs.setdefault("reference_pose", SimpleNamespace(remote_path="poses/hit.sdf"))
    workflow = make_workflow(reference_ligand=hit, **kwargs)
    scripted_steps(monkeypatch, [outcome_of(search_step("MCS"), pool("O", 5))], [])
    return workflow


class ExecutionsOnlyPlatform(FakePlatform):
    """A client that has an executions endpoint and nothing else: any other endpoint fails the test."""

    def __getattr__(self, name: str) -> Any:
        """Fail when a plan reaches for an endpoint that registers or uploads something."""
        if name.startswith("__"):
            raise AttributeError(name)
        pytest.fail(f"a plan used the platform's {name!r}")


@pytest.mark.parametrize("probe_price", [False, True], ids=["plain", "probe"])
def test_plan_creates_no_ligand_and_no_paid_execution(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    probe_price: bool,
) -> None:
    """The free steps run for real over a platform that has only executions: nothing is registered, uploaded, docked or confirmed."""
    hit = hit_ligand()
    hit.id = "hit-ligand-1"
    hit.remote_path = "ligands/hit.sdf"
    workflow = make_workflow(
        reference_ligand=hit,
        reference_pose=SimpleNamespace(remote_path="poses/hit.sdf"),
    )
    platform = ExecutionsOnlyPlatform()
    workflow._client = platform

    def made(kind: str, name: str, products: list[str]) -> tuple[dict, _Read]:
        dto = make_dto(
            run_id=RUN_ID,
            step=kind,
            index=parse_execution_name(name)[2],
            name=name,
            status=COMPLETED,
            session=RUN_ID,
            project=PROJECT,
        )
        platform.executions.rows.append(dto)
        return dto, _Read(pd.DataFrame({"smiles": products}), None)

    monkeypatch.setattr(
        _StepFactory,
        "_create_search",
        lambda self, mode, name: made(EXECUTION_STEP_SEARCH, name, pool("O", 5)),
    )
    monkeypatch.setattr(
        _StepFactory,
        "_create_enumeration",
        lambda self, indices, name: made(EXECUTION_STEP_ENUM, name, pool("F", 4)),
    )
    if probe_price:
        docking_class = request.getfixturevalue("probe")
    else:
        docking_class = None
        monkeypatch.setattr(
            candidate_workflow,
            "ConstrainedDocking",
            lambda **kwargs: pytest.fail("a plain plan made a docking execution"),
        )
        monkeypatch.setattr(
            candidate_workflow,
            "sync_inputs",
            lambda *args: pytest.fail("a plan uploaded or registered something"),
        )

    plan = workflow.plan(probe_price=probe_price)

    assert len(plan.candidates) > 0
    assert "ligand_id" not in plan.candidates.columns
    assert hit.id == "hit-ligand-1"
    rows = platform.executions.rows
    assert {parse_execution_name(row["name"])[1] for row in rows} == {
        EXECUTION_STEP_SEARCH,
        EXECUTION_STEP_ENUM,
    }
    assert not {"cancel", "create", "confirm"} & set(platform.executions.kinds())
    if docking_class is None:
        return
    [docking] = docking_class.instances
    assert docking.calls == [
        ("start", {"quote": True}),
        ("sync", None),
        ("cancel", None),
    ]
    assert parse_execution_name(docking.kwargs["name"]) is None


def test_plan_probe_quotes_cancels_and_never_confirms(
    monkeypatch: pytest.MonkeyPatch, probe: type[FakeDocking]
) -> None:
    """The probe asks for a quote of the hit, multiplies it, cancels the quote and confirms nothing."""
    workflow = probed_workflow(monkeypatch)

    plan = workflow.plan(probe_price=True)

    [docking] = probe.instances
    assert docking.calls == [
        ("start", {"quote": True}),
        ("sync", None),
        ("cancel", None),
    ]
    assert plan.estimated_cost == pytest.approx(0.4 * 5)
    assert plan.estimate_basis == "probe quote"
    assert len(docking.kwargs["ligands"]) == 1
    assert docking.kwargs["client"] is workflow._client


def test_plan_remembers_the_quote_of_the_probe_for_the_check_before_registering(
    monkeypatch: pytest.MonkeyPatch, probe: type[FakeDocking]
) -> None:
    """The quote that a probe read is kept as the price of one candidate, labelled as a probe quote, and a plan without a price keeps it."""
    workflow = probed_workflow(monkeypatch)
    assert workflow._price.per_ligand is None

    workflow.plan(probe_price=True)

    assert workflow._price.per_ligand == 0.4
    assert workflow._price.basis == "probe quote"

    workflow.plan()

    assert workflow._price.per_ligand == 0.4
    assert workflow._price.basis == "probe quote"

    workflow.plan(unit_price=0.1)

    assert workflow._price.per_ligand == 0.1
    assert workflow._price.basis == "caller unit price"


@pytest.mark.parametrize(
    "error",
    [
        httpx.ReadTimeout("the create timed out"),
        DeepOriginException(message="gateway timeout", http_status=504),
    ],
    ids=["network", "platform"],
)
def test_a_probe_whose_create_fails_stops_the_plan_in_words(
    monkeypatch: pytest.MonkeyPatch, probe: type[FakeDocking], error: Exception
) -> None:
    """A create that fails is no bare platform error: the text names the run and the probe, and says nothing was spent."""
    workflow = probed_workflow(monkeypatch)
    probe.start_error = error

    with pytest.raises(StageError) as raised:
        workflow.plan(probe_price=True)

    message = str(raised.value)
    assert f"price probe of run {RUN_ID} failed" in message
    assert "nothing was spent" in message
    assert "quote-probe-" in message
    assert raised.value.stage == "dock"
    assert raised.value.__cause__ is error
    assert "client.executions.cancel" in raised.value.footer
    [docking] = probe.instances
    assert [name for name, _ in docking.calls] == ["start"], "nothing was made"


def test_a_probe_that_fails_after_its_create_is_still_cancelled(
    monkeypatch: pytest.MonkeyPatch, probe: type[FakeDocking]
) -> None:
    """A quote that was made and whose price cannot be read is cancelled, and the error says how to go on."""
    workflow = probed_workflow(monkeypatch)
    probe.estimate_error = httpx.ReadTimeout("the read timed out")

    with pytest.raises(StageError, match="price probe of run") as raised:
        workflow.plan(probe_price=True)

    [docking] = probe.instances
    assert [name for name, _ in docking.calls][-1] == "cancel"
    assert "same run id" not in raised.value.footer
    assert "unit_price" in raised.value.footer


def test_a_platform_restriction_in_the_probe_is_not_turned_into_another_error(
    monkeypatch: pytest.MonkeyPatch, probe: type[FakeDocking]
) -> None:
    """A restriction stays what it is."""
    workflow = probed_workflow(monkeypatch)
    restriction = PlatformRestrictionError(message="not allowed", http_status=403)
    probe.start_error = restriction

    with pytest.raises(PlatformRestrictionError) as raised:
        workflow.plan(probe_price=True)

    assert raised.value is restriction


def test_probe_name_is_not_one_of_the_runs_executions(
    monkeypatch: pytest.MonkeyPatch, probe: type[FakeDocking]
) -> None:
    """The probe never enters the run's listing, its cost or a later run's driver."""
    workflow = probed_workflow(monkeypatch)

    workflow.plan(probe_price=True)

    name = probe.instances[0].kwargs["name"]
    assert parse_execution_name(name) is None
    assert name.startswith("quote-probe-")


def test_probe_passes_the_docking_settings_that_were_set(
    monkeypatch: pytest.MonkeyPatch, probe: type[FakeDocking]
) -> None:
    """The quote is for the docking the run would do, so its settings are passed on."""
    workflow = probed_workflow(
        monkeypatch, docking=DockingSettings(effort=4, constraint_energy=2.5)
    )

    workflow.plan(probe_price=True)

    kwargs = probe.instances[0].kwargs
    assert kwargs["effort"] == 4
    assert kwargs["constraint_energy"] == 2.5
    assert "batch_size" not in kwargs
    assert "tool_version" not in kwargs


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("batch_size", 10),
        ("tool_version", "9.9.9"),
        ("mcs_smarts", "c1ccccc1"),
        ("mcs_smiles", CORE),
    ],
)
def test_every_setting_the_price_of_a_docking_depends_on_reaches_the_probe(
    monkeypatch: pytest.MonkeyPatch,
    probe: type[FakeDocking],
    setting: str,
    value: Any,
) -> None:
    """A version or a substructure changes what the docking does, so a quote read without one is a quote for another run."""
    workflow = probed_workflow(monkeypatch, docking=DockingSettings(**{setting: value}))

    workflow.plan(probe_price=True)

    assert probe.instances[0].kwargs[setting] == value


def test_probe_that_reads_zero_gives_no_estimate_and_says_why(
    monkeypatch: pytest.MonkeyPatch, probe: type[FakeDocking]
) -> None:
    """A probe quote of zero gives no estimate, and the basis says that the probe read 0."""
    probe.quote = 0.0
    workflow = probed_workflow(monkeypatch)

    plan = workflow.plan(probe_price=True)

    assert plan.estimated_cost is None
    assert "read 0" in plan.estimate_basis
    assert workflow._price.per_ligand is None


def test_probe_without_a_price_is_unavailable(
    monkeypatch: pytest.MonkeyPatch, probe: type[FakeDocking]
) -> None:
    """A quote that carries no price gives no estimate, and the plan says it was unavailable."""
    probe.quote = None
    workflow = probed_workflow(monkeypatch)

    plan = workflow.plan(probe_price=True)

    assert plan.estimated_cost is None
    assert plan.estimate_basis == "unavailable"
    assert any("no price" in warning for warning in plan.warnings)


def test_plan_probe_checks_the_token_again_before_it_creates_the_quote(
    monkeypatch: pytest.MonkeyPatch, probe: type[FakeDocking]
) -> None:
    """The free steps can take hours: the token is checked again just before the quote is created."""
    workflow = probed_workflow(monkeypatch)
    holder = SimpleNamespace(token=unsigned_token(time.time() + 10**6))
    workflow._guard = _TokenGuard(
        holder, margin_seconds=900.0, min_start_seconds=7200.0
    )
    scripted = CandidateWorkflow._run_free_steps

    def free_steps_that_outlast_the_token(self: CandidateWorkflow) -> Any:
        holder.token = unsigned_token(time.time() + 60)
        return scripted(self)

    monkeypatch.setattr(
        CandidateWorkflow, "_run_free_steps", free_steps_that_outlast_the_token
    )

    with pytest.raises(TokenExpiryError):
        workflow.plan(probe_price=True)

    assert all(docking.calls == [] for docking in probe.instances)


def test_probe_is_cancelled_even_when_reading_the_quote_fails(
    monkeypatch: pytest.MonkeyPatch, probe: type[FakeDocking]
) -> None:
    """The quote is cancelled whatever happens to the read, so no quote is left parked."""
    probe.estimate_error = RuntimeError("cannot read the quote")
    workflow = probed_workflow(monkeypatch)

    with pytest.raises(RuntimeError, match="cannot read"):
        workflow.plan(probe_price=True)

    assert ("cancel", None) in probe.instances[0].calls


def test_probe_that_did_not_park_is_cancelled_and_refused(
    monkeypatch: pytest.MonkeyPatch, probe: type[FakeDocking]
) -> None:
    """A probe that is not parked as a quote may be running: it is cancelled and the plan stops."""
    probe.status = RUNNING
    workflow = probed_workflow(monkeypatch)

    with pytest.raises(StageError, match="did not park as a quote"):
        workflow.plan(probe_price=True)

    assert ("cancel", None) in probe.instances[0].calls


@pytest.mark.parametrize(
    "error",
    [
        DeepOriginException(message="gone"),
        ValueError("Cannot cancel: job is in 'Failed' state"),
        httpx.ConnectError("connection reset"),
    ],
    ids=["platform", "state", "transport"],
)
def test_probe_cancel_failure_is_logged_not_raised(
    monkeypatch: pytest.MonkeyPatch,
    probe: type[FakeDocking],
    caplog: pytest.LogCaptureFixture,
    error: Exception,
) -> None:
    """A quote that cannot be cancelled costs nothing, so the plan still returns its estimate, whichever way the cancel refused."""
    probe.cancel_error = error
    workflow = probed_workflow(monkeypatch)

    with caplog.at_level(logging.WARNING, logger=candidate_workflow.logger.name):
        plan = workflow.plan(probe_price=True)

    assert plan.estimate_basis == "probe quote"
    assert "could not cancel the price probe" in caplog.text


def test_a_probe_that_ended_keeps_its_own_error_when_the_cancel_refuses_it(
    monkeypatch: pytest.MonkeyPatch,
    probe: type[FakeDocking],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A probe that ended cannot be cancelled: the caller must still read why the probe itself stopped the plan."""
    probe.status = FAILED
    probe.cancel_error = ValueError("Cannot cancel: job is in 'Failed' state")
    workflow = probed_workflow(monkeypatch)

    with caplog.at_level(logging.WARNING, logger=candidate_workflow.logger.name):
        with pytest.raises(StageError, match="did not park as a quote") as raised:
            workflow.plan(probe_price=True)

    assert raised.value.stage == "dock"
    assert "could not cancel the price probe" in caplog.text


def test_probe_that_never_started_has_nothing_to_cancel(
    monkeypatch: pytest.MonkeyPatch, probe: type[FakeDocking]
) -> None:
    """If the probe has no id (it was never created) no cancel is sent."""
    docking: Any = FakeDocking()

    CandidateWorkflow._cancel_probe(docking)

    assert docking.calls == []


# -- the stages run together -----------------------------------------------------


def test_the_two_stages_run_at_the_same_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """The searches and the enumerations are carried out by two workers that overlap."""
    workflow = make_workflow(enumeration=EnumerationSettings(max_parallel_sites=1))
    started = {
        EXECUTION_STEP_SEARCH: threading.Event(),
        EXECUTION_STEP_ENUM: threading.Event(),
    }
    overlapped: list[bool] = []

    def run(self: _StepRunner, steps: list[_FreeStep]) -> list[_StepOutcome]:
        kind = steps[0].kind
        other = (
            EXECUTION_STEP_ENUM
            if kind == EXECUTION_STEP_SEARCH
            else EXECUTION_STEP_SEARCH
        )
        started[kind].set()
        overlapped.append(started[other].wait(5.0))
        return [
            outcome_of(step, pool("O", 3) if step.kind == "search" else pool("F", 3))
            for step in steps
        ]

    monkeypatch.setattr(_StepRunner, "run", run)

    plan = workflow.plan()

    assert overlapped and all(overlapped)
    assert len(plan.candidates) > 0


def test_enumerated_sites_run_one_at_a_time_unless_asked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The enumeration service takes one request at a time, so sites are sequential by default."""
    active = [0]
    peak = [0]
    lock = threading.Lock()

    def run(self: _StepRunner, steps: list[_FreeStep]) -> list[_StepOutcome]:
        if steps[0].kind != EXECUTION_STEP_ENUM:
            return [outcome_of(step, pool("O", 2)) for step in steps]
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        time.sleep(0.05)
        with lock:
            active[0] -= 1
        return [outcome_of(step, pool("F", 2)) for step in steps]

    monkeypatch.setattr(_StepRunner, "run", run)

    make_workflow().plan()

    assert peak[0] == 1


def test_enumerated_sites_run_together_when_asked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With two sites allowed at once, both are inside the step at the same moment.

    The two workers wait for each other at a barrier, so the test passes only
    when they are in flight together, whatever the speed of the machine.
    """
    both_inside = threading.Barrier(2, timeout=5.0)

    def run(self: _StepRunner, steps: list[_FreeStep]) -> list[_StepOutcome]:
        if steps[0].kind != EXECUTION_STEP_ENUM:
            return [outcome_of(step, pool("O", 2)) for step in steps]
        both_inside.wait()
        return [outcome_of(step, pool("F", 2)) for step in steps]

    monkeypatch.setattr(_StepRunner, "run", run)

    make_workflow(enumeration=EnumerationSettings(max_parallel_sites=2)).plan()

    assert not both_inside.broken


def test_an_error_in_one_site_is_raised_without_waiting_for_the_sites_still_running(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The other site is left to stop on its own: the error is not held back until its step ends."""
    workflow = make_workflow(enumeration=EnumerationSettings(max_parallel_sites=2))
    first = next(iter(workflow._sites))
    other_entered = threading.Event()
    hold = threading.Event()
    other_finished = threading.Event()

    def run(self: _StepRunner, steps: list[_FreeStep]) -> list[_StepOutcome]:
        if steps[0].kind != EXECUTION_STEP_ENUM:
            return [outcome_of(step, pool("O", 2)) for step in steps]
        if steps[0].index == first:
            other_entered.wait(5.0)
            raise StageError(
                "the first site failed", stage="enumerate", fix="call again"
            )
        other_entered.set()
        hold.wait(5.0)
        other_finished.set()
        return [outcome_of(step, pool("F", 2)) for step in steps]

    monkeypatch.setattr(_StepRunner, "run", run)

    with pytest.raises(StageError, match="first site failed"):
        workflow.plan()

    assert not other_finished.is_set(), "the error waited for the other site"
    hold.set()


def test_a_platform_restriction_in_a_later_site_is_raised_ahead_of_an_earlier_site_that_fails_after_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The limit a site met is the error the caller has to act on, whatever site was submitted first."""
    workflow = make_workflow(enumeration=EnumerationSettings(max_parallel_sites=2))
    first = next(iter(workflow._sites))
    refused = threading.Event()
    refusal = PlatformRestrictionError("not allowed", action="upgrade")

    def run(self: _StepRunner, steps: list[_FreeStep]) -> list[_StepOutcome]:
        if steps[0].kind != EXECUTION_STEP_ENUM:
            return [outcome_of(step, pool("O", 2)) for step in steps]
        if steps[0].index == first:
            refused.wait(5.0)
            time.sleep(0.3)
            raise StageError(
                "the first site failed", stage="enumerate", fix="call again"
            )
        refused.set()
        raise refusal

    monkeypatch.setattr(_StepRunner, "run", run)

    with pytest.raises(PlatformRestrictionError) as raised:
        workflow.plan()

    assert raised.value is refusal
    for thread in threading.enumerate():
        if thread.name.startswith("ThreadPoolExecutor"):
            thread.join(5.0)


def test_sites_that_have_not_started_are_not_started_after_an_error_in_another(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sites still queued behind the two that run are cancelled when one fails; the running ones are left to end."""
    workflow = make_workflow(enumeration=EnumerationSettings(max_parallel_sites=2))
    workflow._sites = {f"s{number}": [number] for number in range(1, 7)}
    second_entered = threading.Event()
    hold = threading.Event()
    lock = threading.Lock()
    ran: list[str] = []

    def run(self: _StepRunner, steps: list[_FreeStep]) -> list[_StepOutcome]:
        if steps[0].kind != EXECUTION_STEP_ENUM:
            return [outcome_of(step, pool("O", 2)) for step in steps]
        with lock:
            ran.append(steps[0].index)
        if steps[0].index == "s1":
            second_entered.wait(5.0)
            raise StageError(
                "the first site failed", stage="enumerate", fix="call again"
            )
        second_entered.set()
        hold.wait(5.0)
        return [outcome_of(step, pool("F", 2)) for step in steps]

    monkeypatch.setattr(_StepRunner, "run", run)

    with pytest.raises(StageError, match="first site failed"):
        workflow.plan()

    hold.set()
    for thread in threading.enumerate():
        if thread.name.startswith("ThreadPoolExecutor"):
            thread.join(5.0)
    assert len(ran) <= 3, f"sites that were still queued ran: {ran}"


def test_a_worker_error_stops_the_other_worker_and_is_raised(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An error in one stage is raised as it is, and the other stage is told to stop."""
    entered = threading.Event()
    released = threading.Event()

    def run(self: _StepRunner, steps: list[_FreeStep]) -> list[_StepOutcome]:
        if steps[0].kind == EXECUTION_STEP_SEARCH:
            entered.wait(5.0)
            raise ApprovalError("a free tool parked", stage="search")
        entered.set()
        if self._stop.wait(5.0):
            released.set()
        raise _Stopped

    monkeypatch.setattr(_StepRunner, "run", run)

    with pytest.raises(ApprovalError, match="parked"):
        make_workflow().plan()

    assert released.wait(5.0)


def test_keyboard_interrupt_during_free_steps_names_the_run_id(
    monkeypatch: pytest.MonkeyPatch, interruptible: None
) -> None:
    """Ctrl-C during the free steps returns control at once, naming the run id.

    One worker waits for the stop flag, the other cannot be stopped until the
    test lets it go. The call returns while that worker is still inside its
    step, so it did not wait for it, and the stop flag reached the first.
    """
    entered = threading.Event()
    slow_entered = threading.Event()
    stopped = threading.Event()
    hold = threading.Event()
    slow_finished = threading.Event()

    def run(self: _StepRunner, steps: list[_FreeStep]) -> list[_StepOutcome]:
        if steps[0].kind == EXECUTION_STEP_SEARCH:
            entered.set()
            if self._stop.wait(5.0):
                stopped.set()
            raise _Stopped
        slow_entered.set()
        hold.wait(5.0)
        slow_finished.set()
        raise _Stopped

    monkeypatch.setattr(_StepRunner, "run", run)

    def interrupt() -> None:
        entered.wait(5.0)
        slow_entered.wait(5.0)
        # Let the calling thread settle into its wait for the workers first: an
        # interrupt that lands while the second worker is still being registered
        # with the pool leaves the pool unable to wait for it, whatever the
        # shutdown does, and the test would then pass for the wrong reason.
        time.sleep(0.1)
        _thread.interrupt_main()

    threading.Thread(target=interrupt, daemon=True).start()

    with pytest.raises(StageError, match=RUN_ID) as raised:
        make_workflow().plan()

    assert not slow_finished.is_set(), "the call did not wait for the slowest worker"
    hold.set()
    assert "same run id" in str(raised.value)
    assert stopped.wait(5.0), "the stop flag was set"


# -- status ----------------------------------------------------------------------


def status_of(
    rows: list[dict[str, Any]],
    *,
    deep: bool = False,
    workflow: CandidateWorkflow | None = None,
) -> WorkflowStatus:
    """Read the status of a workflow whose platform holds ``rows``."""
    workflow = workflow or make_workflow()
    workflow._client = FakePlatform(rows)
    return workflow.status(deep=deep)


def dock_dto(
    status: str, *, quote: float | None = None, index: str = "r0-s0", **kwargs: Any
) -> dict[str, Any]:
    """Return a docking execution of the run."""
    return make_dto(
        run_id=RUN_ID,
        step=EXECUTION_STEP_DOCK,
        index=index,
        params={"shard": index},
        status=status,
        quote=quote,
        session=RUN_ID,
        project=PROJECT,
        **kwargs,
    )


@pytest.mark.parametrize(
    ("statuses", "expected"),
    [
        ([], "not_started"),
        ([("search", COMPLETED)], "finished"),
        ([("search", RUNNING)], "running"),
        ([("search", "Queued")], "running"),
        ([("enum", "Running"), ("search", COMPLETED)], "running"),
        ([("search", COMPLETED), ("dock", QUOTED)], "awaiting_approval"),
        ([("dock", QUOTED), ("dock", QUOTED)], "awaiting_approval"),
        ([("dock", QUOTED), ("dock", RUNNING)], "running"),
        ([("dock", COMPLETED), ("dock", FAILED)], "finished"),
        ([("dock", CANCELLED)], "finished"),
        ([("search", QUOTED)], "finished"),
    ],
)
def test_status_state_vocabulary(
    statuses: list[tuple[str, str]], expected: str
) -> None:
    """The state vocabulary is fixed, and a parked quote is awaiting approval only for docking."""
    rows = []
    for number, (kind, status) in enumerate(statuses):
        if kind == "dock":
            rows.append(dock_dto(status, quote=1.0, index=f"r0-s{number}"))
        else:
            rows.append(
                make_dto(
                    run_id=RUN_ID,
                    step=kind,
                    index=f"i{number}",
                    status=status,
                    session=RUN_ID,
                    project=PROJECT,
                )
            )

    assert status_of(rows).state == expected


def test_a_docking_execution_that_is_not_quoted_yet_does_not_hide_a_parked_quote() -> (
    None
):
    """A created execution with no quote is not running, so a quote that waits for approval still shows."""
    parked = dock_dto(QUOTED, quote=2.0, index="r0-s0")
    waiting = dock_dto(CREATED, quote=None, index="r0-s1")

    assert status_of([parked, waiting]).state == "awaiting_approval"
    assert status_of([waiting]).state == "running", "it is still being quoted"
    assert status_of([waiting, dock_dto(RUNNING, quote=1.0, index="r0-s2")]).state == (
        "running"
    )
    assert status_of(
        [waiting, dock_dto(COMPLETED, quote=1.0, index="r0-s2")]
    ).state == ("running")
    free = make_dto(
        run_id=RUN_ID,
        step=EXECUTION_STEP_SEARCH,
        index="ecfp4",
        status=CREATED,
        session=RUN_ID,
        project=PROJECT,
    )
    assert status_of([free, parked]).state == "running", (
        "a free step that is created is waiting to run"
    )


def test_the_advice_for_a_search_that_returned_nothing_does_not_ask_for_a_refused_change() -> (
    None
):
    """The same run id refuses a search with other inputs, so the advice names a new run id and not a limit."""
    error = candidate_workflow._no_rows_error([], [])

    assert "new run id" in error.footer
    assert "raise the limit" not in error.footer
    assert "same run id refuses" in error.footer


def test_status_notes_a_free_step_the_platform_left_parked_as_a_quote() -> None:
    """A search or an enumeration parked as a quote is work nothing will finish and nothing will confirm: the run looks finished, so a note has to say it is there."""
    parked = make_dto(
        run_id=RUN_ID,
        step=EXECUTION_STEP_SEARCH,
        index="ecfp4",
        status=QUOTED,
        quote=12.5,
        session=RUN_ID,
        project=PROJECT,
    )

    status = status_of([parked, dock_dto(COMPLETED, quote=1.0)])

    assert status.state == "finished"
    assert any("parked as quote" in note for note in status.notes)
    assert any("cancel()" in note for note in status.notes)


def test_status_says_nothing_about_a_free_step_that_ran() -> None:
    """The note is about a parked quote only: a step that completed is not remarked on."""
    done = make_dto(
        run_id=RUN_ID,
        step=EXECUTION_STEP_SEARCH,
        index="ecfp4",
        status=COMPLETED,
        session=RUN_ID,
        project=PROJECT,
    )

    status = status_of([done, dock_dto(QUOTED, quote=2.0)])

    assert not any("parked as quote" in note for note in status.notes)
    assert status.state == "awaiting_approval"


def test_status_derives_cost_ledger_from_executions() -> None:
    """Confirmed quotes are committed, parked quotes are quoted, and a cancelled never-started quote is neither."""
    rows = [
        dock_dto(
            COMPLETED, quote=3.0, index="r0-s0", started="2026-01-01T10:05:00.000Z"
        ),
        dock_dto(QUOTED, quote=4.0, index="r0-s1"),
        dock_dto(CANCELLED, quote=50.0, index="r0-s2", started=None),
    ]
    workflow = make_workflow()

    status = status_of(rows, workflow=workflow)

    assert status.committed_cost == pytest.approx(3.0)
    assert status.quoted_cost == pytest.approx(4.0)
    assert status.max_cost is None
    assert status.state == "awaiting_approval"
    assert status.run_id == RUN_ID
    assert (
        status.ranking_basis
        == "pose_score (higher is better); no trained model is applied"
    )
    assert set(workflow._client.executions.kinds()) == {"list"}
    assert len(status.executions) == 3
    assert status.has_gaps is None
    assert status.free_docked is None


def test_status_counts_only_parked_docking_quotes_as_quoted() -> None:
    """A search or an enumeration parked as a quote is refused by the run and is not a price that waits for approval."""
    search = make_dto(
        run_id=RUN_ID,
        step=EXECUTION_STEP_SEARCH,
        index="mcs",
        status=QUOTED,
        quote=9.0,
        session=RUN_ID,
        project=PROJECT,
    )
    enum = make_dto(
        run_id=RUN_ID,
        step=EXECUTION_STEP_ENUM,
        index="s1",
        status=QUOTED,
        quote=7.0,
        session=RUN_ID,
        project=PROJECT,
    )

    free_only = status_of([search, enum])
    with_docking = status_of([search, enum, dock_dto(QUOTED, quote=4.0)])

    assert free_only.quoted_cost == 0.0
    assert free_only.state == "finished"
    assert with_docking.quoted_cost == pytest.approx(4.0)
    assert with_docking.state == "awaiting_approval"


@pytest.mark.parametrize("missing", [None, "", "not a number"])
def test_a_parked_quote_without_a_readable_price_does_not_hide_the_others(
    missing: Any,
) -> None:
    """A quote whose price cannot be read is not a reason to report the total as unknown: what is known is still added up."""
    status = status_of(
        [
            dock_dto(QUOTED, quote=4.0, index="r0-s0"),
            dock_dto(QUOTED, quote=missing, index="r0-s1"),
        ]
    )

    assert status.quoted_cost == pytest.approx(4.0)


def test_status_notes_what_the_totals_do_not_show() -> None:
    """Duplicate names, an enumeration that cannot be cancelled and a run with no docking are noted."""
    enum = make_dto(
        run_id=RUN_ID,
        step=EXECUTION_STEP_ENUM,
        index="s1",
        status=RUNNING,
        session=RUN_ID,
        project=PROJECT,
    )
    twin = make_dto(
        run_id=RUN_ID,
        step=EXECUTION_STEP_SEARCH,
        index="mcs",
        status=COMPLETED,
        session=RUN_ID,
        project=PROJECT,
    )

    notes = status_of([enum, twin, dict(twin, executionId="twin-2")]).notes

    assert any("more than one live execution" in note for note in notes)
    twin_note = next(note for note in notes if "more than one live execution" in note)
    assert "oldest one that is running or has finished" in twin_note
    assert "else the oldest quote" in twin_note
    assert "has not quoted yet only when nothing else can go on" in twin_note
    assert "the oldest is the one that counts" not in twin_note
    assert any("cannot be cancelled" in note for note in notes)
    listing_note = next(note for note in notes if "no docking execution" in note)
    assert listing_note.startswith("the listing shows no docking execution")
    assert "exists" not in listing_note and "have run" not in listing_note, (
        "a listing that shows nothing is not proof that nothing exists"
    )
    assert "lags or hides" in listing_note


def search_dto(status: str, index: str = "ecfp4") -> dict[str, Any]:
    """Return the execution a platform lists for a search of one mode."""
    return make_dto(
        run_id=RUN_ID,
        step=EXECUTION_STEP_SEARCH,
        index=index,
        params=SEARCH_PARAMS,
        status=status,
        session=RUN_ID,
        project=PROJECT,
    )


def test_an_attempt_that_failed_and_its_retry_are_not_a_duplicate_name() -> None:
    """A step that was created again carries the name of the attempt that failed: only one of the two is live."""
    notes = status_of(
        [search_dto(FAILED), search_dto(COMPLETED), dock_dto(COMPLETED)]
    ).notes

    assert not any("more than one live execution" in note for note in notes), notes


def test_two_live_executions_with_names_of_their_own_are_not_duplicates() -> None:
    """The note counts names used twice, not executions."""
    notes = status_of(
        [search_dto(COMPLETED), enum_dto(COMPLETED), dock_dto(COMPLETED)]
    ).notes

    assert not any("more than one live execution" in note for note in notes), notes


def test_a_running_search_is_not_reported_as_an_enumeration_that_cannot_be_cancelled() -> (
    None
):
    """Only an enumeration the service has taken finishes by itself: a running search can be cancelled."""
    notes = status_of(
        [search_dto(RUNNING), enum_dto(COMPLETED), dock_dto(COMPLETED)]
    ).notes

    assert not any("cannot be cancelled" in note for note in notes), notes


def test_a_run_whose_listing_shows_a_docking_execution_is_not_told_there_is_none() -> (
    None
):
    """One docking row is enough: the note is about a listing that shows the free steps alone."""
    notes = status_of([search_dto(COMPLETED), dock_dto(COMPLETED)]).notes

    assert not any("no docking execution" in note for note in notes), notes


def test_a_run_with_no_execution_at_all_is_not_told_it_has_only_made_its_free_steps() -> (
    None
):
    """A listing with nothing in it says nothing about what was run."""
    status = status_of([])

    assert status.state == "not_started"
    assert not any("no docking execution" in note for note in status.notes)


def test_a_status_cannot_be_changed_after_it_was_read() -> None:
    """A status is what the platform showed at the moment it was read, not a place to keep a guess in."""
    status = status_of([dock_dto(COMPLETED, quote=1.0)])

    with pytest.raises(FrozenInstanceError):
        status.state = "finished"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        status.committed_cost = 0.0  # type: ignore[misc]


def test_status_says_when_the_token_has_no_readable_expiry() -> None:
    """A token of another shape is mentioned in the notes of a status."""
    workflow = make_workflow()
    workflow._guard = guard_for("opaque")

    status = status_of([], workflow=workflow)

    assert any("no readable expiry" in note for note in status.notes)


def deep_workflow(
    monkeypatch: pytest.MonkeyPatch, scores: pd.DataFrame
) -> tuple[CandidateWorkflow, dict[str, Any]]:
    """Build a workflow with registered candidates whose docking scores are ``scores``.

    Returns the workflow and a dictionary that records the arguments of the read.
    """
    workflow = make_workflow()
    workflow._table = pd.DataFrame(
        {"smiles": ["CCO", "CCN", "CCC"], "ligand_id": ["L1", "L2", "L3"]}
    )
    seen: dict[str, Any] = {}

    def read(client: Any, **kwargs: Any) -> pd.DataFrame:
        seen.update(kwargs)
        return scores

    monkeypatch.setattr(candidate_workflow, "read_scores", read)
    return workflow, seen


def test_deep_status_counts_gaps_and_free_docked_poses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Candidates without a score are a gap; poses docked without the constraint are counted."""
    scores = pd.DataFrame(
        {
            "ligand_id": ["L1", "L2"],
            "pose_score": [0.0, 1.5],
            "constrained": [True, False],
        }
    )
    workflow, seen = deep_workflow(monkeypatch, scores)
    rows = [dock_dto(COMPLETED, quote=1.0)]

    status = status_of(rows, deep=True, workflow=workflow)

    assert status.has_gaps is True
    assert status.free_docked == 1
    dock = next(stage for stage in status.stages if stage.stage == "dock")
    assert (dock.n_in, dock.n_out, dock.n_failed) == (3, 2, 1)
    assert dock.reasons == {"no_pose": 1}
    assert seen["protein_id"] == "protein-1"
    assert seen["execution_ids"] == [rows[0]["executionId"]]
    (note,) = [note for note in status.notes if "no pose row" in note]
    assert note.startswith("1 candidate(s) have no pose row")
    assert "may not have its results ingested yet" in note
    assert "status(deep=True) again" in note


def test_status_reads_no_results_unless_asked_to(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A status without ``deep`` is the listing alone; the scores are read only when ``deep`` is true."""
    scores = pd.DataFrame(
        {
            "ligand_id": ["L1", "L2"],
            "pose_score": [0.0, 1.5],
            "constrained": [True, False],
        }
    )
    workflow, seen = deep_workflow(monkeypatch, scores)
    workflow._client = FakePlatform([dock_dto(COMPLETED, quote=1.0)])

    plain = workflow.status()

    assert seen == {}, "nothing was read from the results"
    assert plain.has_gaps is None and plain.free_docked is None
    deep = workflow.status(deep=True)
    assert seen and deep.free_docked == 1, "the same instance reads them when asked"


def test_deep_status_with_every_candidate_scored_has_no_gap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A score of 0.0 is a score: it is never read as missing."""
    scores = pd.DataFrame(
        {
            "ligand_id": ["L1", "L2", "L3"],
            "pose_score": [0.0, 0.0, 0.0],
            "constrained": [True, None, True],
        }
    )
    workflow, _ = deep_workflow(monkeypatch, scores)

    status = status_of([dock_dto(COMPLETED, quote=1.0)], deep=True, workflow=workflow)

    assert status.has_gaps is False
    assert status.free_docked == 0
    dock = next(stage for stage in status.stages if stage.stage == "dock")
    assert dock.n_failed == 0
    assert dock.reasons == {}
    assert not any("ingested" in note for note in status.notes)


def test_the_constrained_mask_reads_a_missing_value_as_constrained_without_a_warning() -> (
    None
):
    """Only a docking known to be free counts as free; None, NaN and NA are not known, and no pandas version warns about the mix."""
    scores = pd.DataFrame(
        {
            "constrained": pd.Series(
                [True, False, None, np.nan, pd.NA, 1, 0],
                index=[10, 11, 12, 13, 14, 15, 16],
                dtype=object,
            )
        }
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mask = candidate_workflow._constrained_mask(scores)
        empty = candidate_workflow._constrained_mask(
            pd.DataFrame({"constrained": pd.Series([], dtype=object)})
        )

    assert mask.tolist() == [True, False, True, True, True, True, False]
    assert mask.dtype == bool
    assert mask.index.tolist() == [10, 11, 12, 13, 14, 15, 16]
    assert empty.empty and empty.dtype == bool


def test_deep_status_reads_the_scores_of_the_docking_executions_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A score is read for the run's docking executions and for each candidate once: a free step is not a source of poses, and a candidate docked twice is one candidate."""
    scores = pd.DataFrame(
        {
            "ligand_id": ["L1", "L2"],
            "pose_score": [1.0, 2.0],
            "constrained": [True, True],
        }
    )
    workflow, seen = deep_workflow(monkeypatch, scores)
    workflow._table = pd.DataFrame(
        {"smiles": ["CCO", "CCN", "CCO"], "ligand_id": ["L1", "L2", "L1"]}
    )
    docking = dock_dto(COMPLETED, quote=1.0)
    rows = [search_dto(COMPLETED), enum_dto(COMPLETED), docking]

    status = status_of(rows, deep=True, workflow=workflow)

    assert seen["execution_ids"] == [docking["executionId"]]
    assert seen["ligand_ids"] == ["L1", "L2"]
    assert status.has_gaps is False
    dock = next(stage for stage in status.stages if stage.stage == "dock")
    assert (dock.n_in, dock.n_out) == (2, 2)


def test_deep_status_leaves_the_answers_unknown_and_says_why(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With nothing registered, or a run still going, the results are not read and the notes say so."""
    status = status_of([dock_dto(COMPLETED, quote=1.0)], deep=True)
    assert status.has_gaps is None and status.free_docked is None
    assert any("registered no candidates" in note for note in status.notes)

    scores = pd.DataFrame({"ligand_id": ["L1"], "constrained": [True]})
    workflow, _ = deep_workflow(monkeypatch, scores)
    running = status_of([dock_dto(RUNNING)], deep=True, workflow=workflow)
    assert running.has_gaps is None
    assert any("not final" in note for note in running.notes)

    empty = make_workflow()
    empty._table = pd.DataFrame({"smiles": ["CCO"], "ligand_id": [None]})
    nothing = status_of([dock_dto(COMPLETED)], deep=True, workflow=empty)
    assert any("has a ligand id yet" in note for note in nothing.notes)


@pytest.mark.parametrize("protein", [SimpleNamespace(id=None), SimpleNamespace(id="")])
def test_deep_status_of_a_run_whose_protein_never_reached_the_platform(
    protein: Any,
) -> None:
    """A run that stopped before the protein was synced can still be looked at: the read is skipped with a note instead of raising."""
    workflow = make_workflow(protein=protein)
    workflow._table = pd.DataFrame(
        {"smiles": ["CCO", "CCN"], "ligand_id": ["L1", "L2"]}
    )

    status = status_of([dock_dto(COMPLETED, quote=1.0)], deep=True, workflow=workflow)

    assert status.has_gaps is None and status.free_docked is None
    assert any("protein" in note for note in status.notes)
    assert "dock" not in [stage.stage for stage in status.stages]


# -- cancel ----------------------------------------------------------------------


def test_cancel_cancels_cancellable_and_reports_direct_executions() -> None:
    """A parked, created, queued or running execution is cancelled, an enumeration is noted, finished ones are left alone."""
    quote = dock_dto(QUOTED, quote=2.0, index="r0-s0")
    running = dock_dto(RUNNING, index="r0-s1")
    done = dock_dto(COMPLETED, quote=1.0, index="r0-s2")
    created = dock_dto(CREATED, index="r0-s3")
    queued = dock_dto(QUEUED, index="r0-s4")
    failed = dock_dto(FAILED, index="r0-s5")
    enum = make_dto(
        run_id=RUN_ID,
        step=EXECUTION_STEP_ENUM,
        index="s1",
        status=RUNNING,
        session=RUN_ID,
        project=PROJECT,
    )
    workflow = make_workflow()
    workflow._client = FakePlatform(
        [quote, running, done, created, queued, failed, enum]
    )

    status = workflow.cancel()

    cancelled = [
        target for kind, target in workflow._client.executions.calls if kind == "cancel"
    ]
    assert sorted(cancelled) == sorted(
        [
            quote["executionId"],
            running["executionId"],
            created["executionId"],
            queued["executionId"],
        ]
    )
    assert any(
        "cannot be cancelled" in note and "enumeration" in note for note in status.notes
    )
    assert status.state == "running"
    assert status.quoted_cost == 0.0


def enum_dto(status: str, index: str = "s1") -> dict[str, Any]:
    """Return the execution a platform lists for an enumeration of one site."""
    return make_dto(
        run_id=RUN_ID,
        step=EXECUTION_STEP_ENUM,
        index=index,
        status=status,
        session=RUN_ID,
        project=PROJECT,
    )


def test_cancel_cancels_an_enumeration_that_is_parked_as_a_quote() -> None:
    """A parked enumeration is not running, nothing finishes it by itself, and the workflow cancels such a quote elsewhere: cancel() must cancel it too."""
    parked = enum_dto(QUOTED)
    workflow = make_workflow()
    workflow._client = FakePlatform([parked])

    status = workflow.cancel()

    cancelled = [
        target for kind, target in workflow._client.executions.calls if kind == "cancel"
    ]
    assert cancelled == [parked["executionId"]]
    assert not any("finishes by itself" in note for note in status.notes)


@pytest.mark.parametrize("status", [RUNNING, QUEUED, CREATED, "Suspended", "Finishing"])
def test_cancel_leaves_an_enumeration_that_has_not_been_quoted(status: str) -> None:
    """An enumeration that the service has taken is not cancelled, and the note says so."""
    started = enum_dto(status)
    workflow = make_workflow()
    workflow._client = FakePlatform([started])

    status_after = workflow.cancel()

    assert "cancel" not in workflow._client.executions.kinds()
    assert any("finishes by itself" in note for note in status_after.notes)


@pytest.mark.parametrize("status", ["Suspended", "Finishing", "PendingCallback"])
def test_cancel_cancels_a_docking_execution_the_platform_still_accepts_a_cancel_for(
    status: str,
) -> None:
    """An execution that is suspended, finishing or waiting for a callback is live too: cancel() must not leave it running unmentioned."""
    live = dock_dto(status, index="r0-s0")
    workflow = make_workflow()
    workflow._client = FakePlatform([live])

    status_after = workflow.cancel()

    cancelled = [
        target for kind, target in workflow._client.executions.calls if kind == "cancel"
    ]
    assert cancelled == [live["executionId"]]
    assert not status_after.notes


@pytest.mark.parametrize(
    "status", [COMPLETED, "Succeeded", FAILED, CANCELLED, "FailedQuotation"]
)
def test_cancel_leaves_a_docking_execution_that_has_ended(status: str) -> None:
    """An execution that ended is not asked to cancel again, and nothing is said about it."""
    ended = dock_dto(status, index="r0-s0")
    workflow = make_workflow()
    workflow._client = FakePlatform([ended])

    status_after = workflow.cancel()

    assert "cancel" not in workflow._client.executions.kinds()
    assert not status_after.notes


def test_cancel_rereads_on_conflict() -> None:
    """A conflict means the state changed: it is read again, and a cancel that is still possible is retried."""
    quote = dock_dto(QUOTED, quote=2.0)
    workflow = make_workflow()
    workflow._client = FakePlatform([quote])
    workflow._client.executions.cancel_errors = [
        DeepOriginException(message="conflict", http_status=409)
    ]

    status = workflow.cancel()

    kinds = workflow._client.executions.kinds()
    assert kinds.count("cancel") == 2
    assert "get" in kinds
    assert not any("could not be cancelled" in note for note in status.notes)
    assert status.state == "finished"


def test_cancel_does_not_retry_when_the_conflict_was_a_finished_execution() -> None:
    """If the execution has meanwhile reached a terminal state there is nothing left to cancel."""
    quote = dock_dto(QUOTED, quote=2.0)
    workflow = make_workflow()
    workflow._client = FakePlatform([quote])
    workflow._client.executions.get_status = COMPLETED
    workflow._client.executions.cancel_errors = [
        DeepOriginException(message="conflict", http_status=409)
    ]

    status = workflow.cancel()

    assert workflow._client.executions.kinds().count("cancel") == 1
    assert not any("could not be cancelled" in note for note in status.notes)


@pytest.mark.parametrize(
    "error",
    [
        httpx.ConnectError("connection reset"),
        DeepOriginException(message="server error", http_status=500),
    ],
    ids=["unreachable", "refused"],
)
def test_cancel_carries_on_when_the_state_cannot_be_read_after_a_conflict(
    error: BaseException, caplog: pytest.LogCaptureFixture
) -> None:
    """A conflict sends the cancel back for the state: a read that fails there is a note, not the end of the loop, and the next execution is still cancelled."""
    first = dock_dto(RUNNING, index="r0-s0")
    second = dock_dto(RUNNING, index="r0-s1")
    workflow = make_workflow()
    workflow._client = FakePlatform([first, second])
    workflow._client.executions.cancel_errors = [
        DeepOriginException(message="conflict", http_status=409)
    ]
    workflow._client.executions.get_error = error

    with caplog.at_level(logging.WARNING, logger=candidate_workflow.logger.name):
        status = workflow.cancel()

    cancelled = [
        target for kind, target in workflow._client.executions.calls if kind == "cancel"
    ]
    assert cancelled == [first["executionId"], second["executionId"]]
    assert (
        workflow._client.executions.find(second["executionId"])["status"] == CANCELLED
    )
    assert sum("could not be cancelled" in note for note in status.notes) == 1
    assert any("state could not be read" in note for note in status.notes)
    assert "could not read" in caplog.text


def test_cancel_notes_a_failure_and_carries_on_with_the_others(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """One cancel that fails is noted and logged, and the next execution is still cancelled."""
    first = dock_dto(QUOTED, quote=2.0, index="r0-s0")
    second = dock_dto(QUOTED, quote=2.0, index="r0-s1")
    workflow = make_workflow()
    workflow._client = FakePlatform([first, second])
    workflow._client.executions.cancel_errors = [
        DeepOriginException(message="server error", http_status=500)
    ]

    with caplog.at_level(logging.WARNING, logger=candidate_workflow.logger.name):
        status = workflow.cancel()

    assert workflow._client.executions.kinds().count("cancel") == 2
    assert sum("could not be cancelled" in note for note in status.notes) == 1
    assert "could not cancel" in caplog.text


def test_cancel_carries_on_when_the_platform_cannot_be_reached_for_one_execution(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A connection that drops on one cancel is a note, not the end of the loop: the other executions are still cancelled."""
    first = dock_dto(QUOTED, quote=2.0, index="r0-s0")
    second = dock_dto(RUNNING, index="r0-s1")
    workflow = make_workflow()
    workflow._client = FakePlatform([first, second])
    workflow._client.executions.cancel_errors = [httpx.ConnectError("connection reset")]

    with caplog.at_level(logging.WARNING, logger=candidate_workflow.logger.name):
        status = workflow.cancel()

    cancelled = [
        target for kind, target in workflow._client.executions.calls if kind == "cancel"
    ]
    assert cancelled == [first["executionId"], second["executionId"]]
    assert (
        workflow._client.executions.find(second["executionId"])["status"] == CANCELLED
    )
    assert sum("could not be cancelled" in note for note in status.notes) == 1
    assert any("connection reset" in note for note in status.notes)
    assert "could not cancel" in caplog.text


def test_a_parked_quote_is_still_refused_when_the_platform_cannot_be_reached(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The designed refusal is what the caller sees, not the transport error of the cancel that went with it."""
    step = step_of(EXECUTION_STEP_SEARCH, "ecfp4")
    platform = FakePlatform([dto_of(step, status=QUOTED)])
    platform.executions.cancel_errors = [httpx.ConnectError("connection reset")]

    with caplog.at_level(logging.WARNING, logger=candidate_workflow.logger.name):
        with pytest.raises(ApprovalError):
            runner_of(platform).run([step])

    assert "could not cancel the parked quote" in caplog.text


def test_cancel_does_not_turn_an_unexpected_error_into_a_note() -> None:
    """Only a refusal of the platform and a connection that drops are notes: anything else is a fault of this code and must reach the caller."""
    workflow = make_workflow()
    workflow._client = FakePlatform([dock_dto(QUOTED, quote=2.0)])
    workflow._client.executions.cancel_errors = [
        TypeError("cancel() takes no argument")
    ]

    with pytest.raises(TypeError, match="takes no argument"):
        workflow.cancel()


def test_cancel_gives_up_after_two_conflicts() -> None:
    """A conflict that repeats is noted, not retried for ever."""
    quote = dock_dto(QUOTED, quote=2.0)
    workflow = make_workflow()
    workflow._client = FakePlatform([quote])
    conflict = DeepOriginException(message="conflict", http_status=409)
    workflow._client.executions.cancel_errors = [conflict, conflict]

    status = workflow.cancel()

    assert workflow._client.executions.kinds().count("cancel") == 2
    assert any("could not be cancelled" in note for note in status.notes)


# -- finding runs ----------------------------------------------------------------


def test_find_runs_is_read_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The listing is passed the project and the time filter, and nothing but a list is asked of the platform."""
    seen: dict[str, Any] = {}
    frame = pd.DataFrame({"run_id": [RUN_ID]})

    def list_runs(
        client: Any, *, project_id: str, created_after: Any = None
    ) -> pd.DataFrame:
        seen.update(client=client, project_id=project_id, created_after=created_after)
        return frame

    monkeypatch.setattr(candidate_workflow, "list_runs", list_runs)
    client = base_client()

    result = CandidateWorkflow.find_runs(
        client=client, project_id=PROJECT, created_after="2026-01-01T00:00:00Z"
    )

    assert result is frame
    assert seen == {
        "client": client,
        "project_id": PROJECT,
        "created_after": "2026-01-01T00:00:00Z",
    }


def test_find_runs_groups_executions_by_session() -> None:
    """Executions of two runs are two rows, and nothing but a listing is asked of the platform."""
    other = "wxyz9876-5432-4abc-8def-000000000002"
    rows = [
        make_dto(
            run_id=RUN_ID,
            step=EXECUTION_STEP_SEARCH,
            index="mcs",
            session=RUN_ID,
            project=PROJECT,
            created="2026-01-01T10:00:00.000Z",
        ),
        make_dto(
            run_id=RUN_ID,
            step=EXECUTION_STEP_ENUM,
            index="s1",
            session=RUN_ID,
            project=PROJECT,
            created="2026-01-01T10:00:01.000Z",
        ),
        make_dto(
            run_id=other,
            step=EXECUTION_STEP_SEARCH,
            index="mcs",
            session=other,
            project=PROJECT,
            created="2026-01-02T10:00:00.000Z",
        ),
    ]
    platform = FakePlatform(rows)

    runs = CandidateWorkflow.find_runs(client=platform, project_id=PROJECT)

    assert runs["run8"].tolist() == [RUN_ID[:8], other[:8]]
    assert runs["n_executions"].tolist() == [2, 1]
    assert runs["committed_cost"].tolist() == [0.0, 0.0]
    assert runs["n_docking"].tolist() == [0, 0]
    assert platform.executions.kinds() == ["list"]


def test_find_runs_defaults_to_the_clients_project_and_needs_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The project comes from the client when it is not given; with neither there is no run to find."""
    seen: list[str] = []
    monkeypatch.setattr(
        candidate_workflow,
        "list_runs",
        lambda client, *, project_id, created_after=None: seen.append(project_id)
        or pd.DataFrame(),
    )
    client = base_client()
    with pytest.raises(ValueError, match="project id is required"):
        CandidateWorkflow.find_runs(client=client)

    client.project_id = OTHER_PROJECT
    CandidateWorkflow.find_runs(client=client)

    assert seen == [OTHER_PROJECT]


def test_a_step_that_has_no_result_has_no_rows() -> None:
    """A step that did not complete yields an empty table, not a failed assertion."""
    outcome = _StepOutcome(step_of(EXECUTION_STEP_SEARCH, "mcs"), None, False)

    rows = candidate_workflow._rows_of(outcome)

    assert rows.empty
