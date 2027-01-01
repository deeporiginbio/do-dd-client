"""Mock-server tests for the candidate workflow: the free steps, the plan, status, cancel and run lookup."""

from __future__ import annotations

import dataclasses
import logging
import time
from typing import Any

import pandas as pd
import pytest
from rdkit import Chem

from deeporigin.drug_discovery import (
    BRD_DATA_DIR,
    Ligand,
    Protein,
    candidate_workflow,
    sharded_docking,
)
from deeporigin.drug_discovery.candidate_workflow import (
    CandidateWorkflow,
    EnumerationSettings,
    RunLimits,
    SearchSettings,
)
from deeporigin.drug_discovery.run_identity import (
    EXECUTION_STEP_DOCK,
    EXECUTION_STEP_ENUM,
    EXECUTION_STEP_SEARCH,
    execution_name,
    list_run_executions,
    parse_execution_name,
)
from deeporigin.drug_discovery.sharded_docking import DockingSettings
from deeporigin.exceptions import (
    ApprovalError,
    RegistrationError,
    RunMismatchError,
    StageError,
    TokenExpiryError,
)
from deeporigin.platform import DeepOriginClient
from deeporigin.platform.entities import Entities
from deeporigin.platform.executions import Executions
from deeporigin.utils.constants import (
    LIGAND_TAG_PARENT,
    LIGAND_TAG_RANK,
    LIGAND_TAG_RUN_NAME,
)
from tests.ligand_registration_helpers import (
    create_rows,
    new_project_id,
    new_run_id,
    project_ligands,
    run_client,
)
from tests.mock_server.faults import MockFaults
from tests.mock_server.routers import data_platform
from tests.mock_server.routers.tools import MOCK_ENUMERATOR_AVAILABLE_PRODUCTS
from tests.test_sharded_docking_local import (
    candidates_of,
    docking_object,
    reference_pair,
)

HIT = "CC(=O)Nc1ccc(O)cc1"
OTHER_HIT = "CC(=O)Nc1ccc(N)cc1"
"""A hit with the same groups outside the core as ``HIT``, so only the hit differs."""
BORONIC_HIT = "CC(=O)Nc1ccc(B(O)O)cc1"
"""A hit with an element the docking tool does not accept: every product of it keeps the element."""
SINGLE_ATOM_SITES_HIT = "Cc1ccc(O)cc1"
"""A hit whose two groups outside the core are one atom each, as a scaffold needs."""
CORE = "c1ccccc1"
SMALLER_CORE = "CC(=O)Nc1ccccc1"
"""A core of ``HIT`` that leaves one site, one atom, where ``CORE`` leaves a group of four atoms there."""
BUDGET = 25
_PROTEIN_REMOTE_PATH = "testing/brd.pdb"
_QUOTE_PER_LIGAND = 0.2


@pytest.fixture()
def run() -> tuple[str, str]:
    """Return a run id and a project id that no other test uses."""
    return new_run_id(), new_project_id()


@pytest.fixture()
def base() -> DeepOriginClient:
    """Return a client of the local mock server that is not the run's.

    It replaces the shared ``client`` fixture for this module on purpose: these
    tests create executions, so they must never reach a live platform, whatever
    ``--env`` says.
    """
    return DeepOriginClient.from_local(retry_backoff_factor=0.0)


@pytest.fixture()
def registered_protein(run: tuple[str, str]) -> Protein:
    """Register the test protein with the mock platform, in the run's project, and return it."""
    protein = Protein.from_file(BRD_DATA_DIR / "brd.pdb")
    protein.remove_water()
    protein.sync(client=run_client(*run), remote_path=_PROTEIN_REMOTE_PATH)
    return protein


def workflow_for(
    run: tuple[str, str], base: DeepOriginClient, **overrides: Any
) -> CandidateWorkflow:
    """Build a workflow for the run on the mock, with no property window."""
    kwargs: dict[str, Any] = {
        "protein": None,
        "pocket": None,
        "reference_ligand": Ligand.from_smiles(HIT),
        "reference_pose": None,
        "core": CORE,
        "core_format": "smiles",
        "budget": BUDGET,
        "run_id": run[0],
        "project_id": run[1],
        "client": base,
        "property_filters": (),
        "limits": RunLimits(poll_interval_seconds=0.1),
    }
    kwargs.update(overrides)
    return CandidateWorkflow(**kwargs)


def stored(run: tuple[str, str]) -> list[dict[str, Any]]:
    """Return every execution the mock holds for the run, as the platform lists them."""
    client = run_client(*run)
    response = client.executions.list(
        session=run[0], project_id=run[1], fetch_all_pages=True, page_size=100
    )
    return [dto for dto in response["data"] if dto.get("session") == run[0]]


def tool_key_of(dto: dict[str, Any]) -> str:
    """Return the tool key of a stored execution, which the platform nests under ``tool``."""
    tool = dto.get("tool") or {}
    return str(tool.get("key", "")) if isinstance(tool, dict) else ""


def steps_of(rows: pd.DataFrame) -> list[str]:
    """Return the sorted step and index of every execution of a run listing."""
    return sorted(f"{row['step']}:{row['index']}" for _, row in rows.iterrows())


def assert_nothing_is_lost(workflow: CandidateWorkflow, plan: Any) -> None:
    """Check the invariant of every stage, and that every candidate that left is accounted for.

    Each stage's inputs equal its outputs plus what it dropped, failed or skipped;
    the candidates that left the assembly and the screen are either listed with a
    reason or counted as merged duplicates; and the plan's table is the workflow's.
    """
    for stage in plan.stages:
        assert stage.n_in == (
            stage.n_out + stage.n_dropped + stage.n_failed + stage.n_skipped
        ), stage
    assemble = next(s for s in plan.stages if s.stage == "assemble")
    prescreen = next((s for s in plan.stages if s.stage == "prescreen"), None)
    removed = assemble.n_dropped + (prescreen.n_dropped if prescreen else 0)
    merged = assemble.reasons.get("duplicate", 0)
    assert len(workflow.dropped) + merged == removed
    assert len(plan.candidates) == assemble.n_out - (
        prescreen.n_dropped if prescreen else 0
    )
    assert plan.candidates["candidate_id"].tolist() == (
        workflow.candidates["candidate_id"].tolist()
    )
    listed = set(workflow.dropped["smiles"])
    assert listed.isdisjoint(plan.candidates["smiles"]), "a candidate is in both tables"


def test_plan_on_mock_reports_counts_and_cost_basis(
    run: tuple[str, str], base: DeepOriginClient
) -> None:
    """A plan creates the searches and enumerations, nothing that costs, and no ligand."""
    workflow = workflow_for(run, base)

    started = time.monotonic()
    plan = workflow.plan()
    elapsed = time.monotonic() - started

    assert elapsed < 60.0
    assert [stage.stage for stage in plan.stages] == [
        "decompose",
        "search",
        "enumerate",
        "assemble",
        "prescreen",
    ]
    search = next(s for s in plan.stages if s.stage == "search")
    enumerate_ = next(s for s in plan.stages if s.stage == "enumerate")
    assert (search.n_in, search.n_out, search.n_failed) == (2, 2, 0)
    assert (enumerate_.n_in, enumerate_.n_out, enumerate_.n_failed) == (2, 2, 0)
    assert plan.estimated_cost is None
    assert plan.estimate_basis == "unavailable"
    assert_nothing_is_lost(workflow, plan)

    listing = list_run_executions(run_client(*run), run_id=run[0], project_id=run[1])
    assert steps_of(listing) == [
        f"{EXECUTION_STEP_ENUM}:s1",
        f"{EXECUTION_STEP_ENUM}:s2",
        f"{EXECUTION_STEP_SEARCH}:ecfp4",
        f"{EXECUTION_STEP_SEARCH}:mcs",
    ]
    assert not listing["step"].eq(EXECUTION_STEP_DOCK).any()
    assert project_ligands(run_client(*run)) == []


def test_every_stage_keeps_its_counts_and_every_dropped_candidate_is_accounted_for(
    run: tuple[str, str], base: DeepOriginClient
) -> None:
    """What the assembly drops is listed or counted as a duplicate, and the cut set fits the budget."""
    workflow = workflow_for(run, base)

    plan = workflow.plan()

    assert_nothing_is_lost(workflow, plan)
    assemble = next(s for s in plan.stages if s.stage == "assemble")
    prescreen = next(s for s in plan.stages if s.stage == "prescreen")
    assert assemble.n_in == 30 + 30 + 4
    assert len(plan.candidates) == prescreen.n_out <= BUDGET
    assert assemble.reasons.get("duplicate", 0) > 0, (
        "the two modes and the two sites overlap"
    )
    assert plan.candidates["smiles"].is_unique


def test_session_is_stamped_on_every_execution_on_mock(
    run: tuple[str, str], base: DeepOriginClient
) -> None:
    """The run id is stamped on every execution, so the run can be found again from it."""
    workflow_for(run, base).plan()

    executions = stored(run)

    assert len(executions) == 4
    assert {dto["session"] for dto in executions} == {run[0]}
    parts = [parse_execution_name(dto["name"]) for dto in executions]
    assert all(part is not None for part in parts)
    assert {part[0] for part in parts if part} == {run[0][:8]}
    assert {dto["status"] for dto in executions} == {"Completed"}
    searches = [
        dto
        for dto in executions
        if parse_execution_name(dto["name"])[1] == EXECUTION_STEP_SEARCH
    ]
    assert len(searches) == 2
    assert {dto["approveAmount"] for dto in searches} == {0}, (
        "no free step may run under a cap above zero; the platform stores an "
        "absent cap as zero too, so that the cap of zero was sent at all is "
        "pinned on the create body in the unit tests"
    )


@pytest.mark.parametrize(
    ("hit", "job_type", "sites"),
    [
        (HIT, "ANALOGUE", {"s1": (0, 1, 2, 3), "s2": (8,)}),
        (SINGLE_ATOM_SITES_HIT, "SCAFFOLD", {"s1": (0,), "s2": (5,)}),
    ],
)
def test_the_stored_executions_carry_the_inputs_the_settings_ask_for(
    run: tuple[str, str],
    base: DeepOriginClient,
    hit: str,
    job_type: str,
    sites: dict[str, tuple[int, ...]],
) -> None:
    """What the platform holds for each step is what the settings and the sites say, as the mock cannot tell."""
    libraries = ("enamine_real_synthons", "onepot")
    workflow = workflow_for(
        run,
        base,
        reference_ligand=Ligand.from_smiles(hit),
        search=SearchSettings(libraries=libraries, limit=40, threshold=0.4),
        enumeration=EnumerationSettings(
            job_type=job_type, radius=2, max_fragment_size=6, target_count=50, seed=3
        ),
    )

    plan = workflow.plan()

    by_step: dict[tuple[str, str], dict[str, Any]] = {}
    for dto in stored(run):
        _, step, index, _ = parse_execution_name(dto["name"])
        by_step[(step, index)] = dto["userInputs"]
    assert plan.sites == sites
    for mode in ("ECFP4", "MCS"):
        sent = by_step[(EXECUTION_STEP_SEARCH, mode.lower())]
        assert sent["libraries"] == ["enamine_real_synthons"]
        assert sent["fingerprint"] == mode
        assert (sent["limit"], sent["threshold"]) == (40, 0.4)
        assert sent["query"]["smiles"] == hit
    catalog = by_step[(EXECUTION_STEP_SEARCH, "onepot")]
    assert catalog["libraries"] == ["onepot"]
    assert catalog["limit"] == 40
    assert catalog["query"]["smiles"] == hit
    for site, atoms in plan.sites.items():
        sent = by_step[(EXECUTION_STEP_ENUM, site)]
        assert sent["replace_ix"] == list(atoms)
        assert sent["job_type"] == job_type
        assert (sent["radius"], sent["max_fragment_size"]) == (2, 6)
        assert (sent["target_count"], sent["seed"]) == (50, 3)
        assert sent["ligand"]["smiles"] == hit


def test_a_library_that_runs_its_own_search_is_queried_once_for_the_whole_run(
    run: tuple[str, str], base: DeepOriginClient
) -> None:
    """The hit leaves for the third party once, not once per similarity mode, and resuming adopts that one execution."""
    settings = {"search": SearchSettings(libraries=("enamine_real_synthons", "onepot"))}
    workflow_for(run, base, **settings).plan()

    searches = [
        dto
        for dto in stored(run)
        if parse_execution_name(dto["name"])[1] == EXECUTION_STEP_SEARCH
    ]
    created = {dto["executionId"] for dto in stored(run)}
    workflow_for(run, base, **settings).plan()

    assert sorted(parse_execution_name(dto["name"])[2] for dto in searches) == [
        "ecfp4",
        "mcs",
        "onepot",
    ]
    sent = [dto["userInputs"]["libraries"] for dto in searches]
    assert sent.count(["onepot"]) == 1
    assert sent.count(["enamine_real_synthons"]) == 2
    assert {dto["executionId"] for dto in stored(run)} == created


def test_plan_then_plan_again_creates_no_new_execution(
    run: tuple[str, str], base: DeepOriginClient
) -> None:
    """The same run id and inputs resume: the steps are found by name and read, never created again."""
    first = workflow_for(run, base).plan()
    created = {dto["executionId"] for dto in stored(run)}

    again = workflow_for(run, base)
    second = again.plan()
    assert_nothing_is_lost(again, second)

    assert {dto["executionId"] for dto in stored(run)} == created
    assert (
        first.candidates["candidate_id"].tolist()
        == second.candidates["candidate_id"].tolist()
    )
    search = next(s for s in second.stages if s.stage == "search")
    enumerate_ = next(s for s in second.stages if s.stage == "enumerate")
    assert "adopted:2" in search.notes
    assert "adopted:2" in enumerate_.notes
    assert len(again.plan().candidates) == len(second.candidates)
    assert {dto["executionId"] for dto in stored(run)} == created


def test_a_capped_result_is_noted_when_it_is_made_and_again_when_it_is_read_back(
    run: tuple[str, str], base: DeepOriginClient
) -> None:
    """A search or enumeration the tool cut short says so in its stage, and so does the same one found again by a new instance."""
    settings: dict[str, Any] = {
        "reference_ligand": Ligand.from_smiles(SINGLE_ATOM_SITES_HIT),
        "search": SearchSettings(limit=10),
        "enumeration": EnumerationSettings(job_type="SCAFFOLD", target_count=3, seed=1),
    }
    first = workflow_for(run, base, **settings)
    made = first.plan()
    created = {dto["executionId"] for dto in stored(run)}
    again = workflow_for(run, base, **settings)

    read_back = again.plan()

    assert {dto["executionId"] for dto in stored(run)} == created
    assert_nothing_is_lost(first, made)
    assert_nothing_is_lost(again, read_back)
    for plan, adopted in ((made, False), (read_back, True)):
        search = next(s for s in plan.stages if s.stage == "search")
        enumerate_ = next(s for s in plan.stages if s.stage == "enumerate")
        assert {"truncated:ECFP4", "truncated:MCS"} <= set(search.notes)
        assert {"capped:s1", "capped:s2"} <= set(enumerate_.notes)
        assert ("adopted:2" in search.notes) is adopted
        assert ("adopted:2" in enumerate_.notes) is adopted
        for site in ("s1", "s2"):
            assert any(f"site {site}" in warning for warning in plan.warnings)


def test_an_enumeration_that_falls_short_of_its_target_count_is_noted_and_warned_about(
    run: tuple[str, str], base: DeepOriginClient
) -> None:
    """The tool reports a short result as uncapped, so the shortfall is read from the rows themselves."""
    asked_for = MOCK_ENUMERATOR_AVAILABLE_PRODUCTS + 40
    settings: dict[str, Any] = {
        "search": SearchSettings(limit=10),
        "enumeration": EnumerationSettings(target_count=asked_for, seed=1),
    }

    plan = workflow_for(run, base, **settings).plan()

    enumerate_ = next(s for s in plan.stages if s.stage == "enumerate")
    assert {"below_target:s1", "below_target:s2"} <= set(enumerate_.notes)
    assert not [note for note in enumerate_.notes if note.startswith("capped:")]
    for site in ("s1", "s2"):
        assert any(
            f"site {site}" in warning
            and f"{MOCK_ENUMERATOR_AVAILABLE_PRODUCTS} of the {asked_for}" in warning
            and "ran out" in warning
            for warning in plan.warnings
        )


def test_empty_search_mode_on_mock(
    run: tuple[str, str], base: DeepOriginClient, mock_faults: MockFaults
) -> None:
    """A search that completes with no hit is a note in its stage, not a failure."""
    mock_faults.search_empty_modes = {"ECFP4"}

    workflow = workflow_for(run, base)
    plan = workflow.plan()

    search = next(s for s in plan.stages if s.stage == "search")
    assert "empty_result:ECFP4" in search.notes
    assert (search.n_in, search.n_out, search.n_failed) == (2, 2, 0)
    assert_nothing_is_lost(workflow, plan)
    assemble = next(s for s in plan.stages if s.stage == "assemble")
    assert assemble.n_in == 30 + 4
    assert len(plan.candidates) > 0


def test_a_library_that_returns_nothing_is_named_in_the_plan_on_mock(
    run: tuple[str, str], base: DeepOriginClient, mock_faults: MockFaults
) -> None:
    """Both modes of the scored library come back empty while the catalogue answers: the plan says which library brought nothing."""
    mock_faults.search_empty_modes = {"ECFP4", "MCS"}

    plan = workflow_for(
        run,
        base,
        search=SearchSettings(libraries=("enamine_real_synthons", "onepot")),
    ).plan()

    search = next(s for s in plan.stages if s.stage == "search")
    assert "no_rows:enamine_real_synthons" in search.notes
    assert "no_rows:onepot" not in search.notes
    assert any(
        "enamine_real_synthons" in warning and "no rows" in warning
        for warning in plan.warnings
    )
    assert len(plan.candidates) > 0


def test_resume_with_changed_parameters_is_refused_on_mock(
    run: tuple[str, str], base: DeepOriginClient
) -> None:
    """A run id that already holds a step with other inputs is not silently mixed."""
    workflow_for(run, base).plan()
    created = {dto["executionId"] for dto in stored(run)}
    changed = workflow_for(run, base, search=SearchSettings(threshold=0.7))

    with pytest.raises(RunMismatchError):
        changed.plan()

    assert {dto["executionId"] for dto in stored(run)} == created


def test_resuming_with_another_job_type_is_refused_and_creates_nothing(
    run: tuple[str, str], base: DeepOriginClient
) -> None:
    """An enumeration made for one job type is not adopted by a run that asks for another."""
    hit = {"reference_ligand": Ligand.from_smiles(SINGLE_ATOM_SITES_HIT)}
    workflow_for(run, base, **hit).plan()
    created = {dto["executionId"] for dto in stored(run)}
    changed = workflow_for(
        run, base, enumeration=EnumerationSettings(job_type="SCAFFOLD"), **hit
    )

    with pytest.raises(RunMismatchError):
        changed.plan()

    assert {dto["executionId"] for dto in stored(run)} == created


def resumed_workflow(
    run: tuple[str, str],
    base: DeepOriginClient,
    *,
    hit: str = HIT,
    core: str = CORE,
    **enumeration: Any,
) -> CandidateWorkflow:
    """Build a workflow for the run with the hit, the core and the enumeration settings given."""
    return workflow_for(
        run,
        base,
        reference_ligand=Ligand.from_smiles(hit),
        core=core,
        enumeration=EnumerationSettings(**enumeration),
    )


@pytest.mark.parametrize(
    ("first", "changed", "steps"),
    [
        pytest.param(
            {"enabled": False},
            {"enabled": False, "hit": OTHER_HIT},
            {EXECUTION_STEP_SEARCH},
            id="hit-searches-only",
        ),
        pytest.param(
            {},
            {"hit": OTHER_HIT},
            {EXECUTION_STEP_SEARCH, EXECUTION_STEP_ENUM},
            id="hit",
        ),
        pytest.param(
            {}, {"core": SMALLER_CORE}, {EXECUTION_STEP_ENUM}, id="core-and-site-atoms"
        ),
        pytest.param(
            {},
            {"tool_version": "9.9.9"},
            {EXECUTION_STEP_ENUM},
            id="enumerator-tool-version",
        ),
    ],
)
def test_resuming_with_another_hit_core_or_enumerator_version_is_refused_and_creates_nothing(
    run: tuple[str, str],
    base: DeepOriginClient,
    first: dict[str, Any],
    changed: dict[str, Any],
    steps: set[str],
) -> None:
    """A run id used again with another hit, another group left to enumerate or another tool version does not adopt the first run's executions."""
    resumed_workflow(run, base, **first).plan()
    created = {dto["executionId"] for dto in stored(run)}
    again = resumed_workflow(run, base, **changed)

    with pytest.raises(RunMismatchError) as raised:
        again.plan()

    assert raised.value.step in steps
    assert {dto["executionId"] for dto in stored(run)} == created


def test_the_faults_this_module_uses_are_off_by_default_and_a_reset_turns_them_off(
    mock_faults: MockFaults,
) -> None:
    """A fault one test sets must not reach the next one: both default to nothing and a reset empties them again."""
    assert mock_faults.search_empty_modes == set()
    assert mock_faults.listing_hidden_name_parts == set()

    mock_faults.search_empty_modes = {"ECFP4"}
    mock_faults.listing_hidden_name_parts = {f":{EXECUTION_STEP_SEARCH}:"}
    mock_faults.reset()

    assert mock_faults.search_empty_modes == set()
    assert mock_faults.listing_hidden_name_parts == set()


def test_a_listing_that_lags_is_noticed_before_anything_is_paid(
    run: tuple[str, str], base: DeepOriginClient, mock_faults: MockFaults
) -> None:
    """If the platform's listing does not show the free steps this run used, the check names them."""
    workflow = workflow_for(run, base)
    workflow.plan()
    workflow._require_free_steps_listed()
    searches = [
        dto["executionId"]
        for dto in stored(run)
        if f":{EXECUTION_STEP_SEARCH}:" in dto["name"]
    ]
    assert len(searches) == 2

    mock_faults.listing_hidden_name_parts = {f":{EXECUTION_STEP_SEARCH}:"}

    with pytest.raises(StageError, match=run[0]) as raised:
        workflow._require_free_steps_listed()

    assert all(execution_id in str(raised.value) for execution_id in searches)
    assert not any(
        part in str(raised.value)
        for part in (dto["executionId"] for dto in stored(run))
    )


def test_enumeration_can_be_switched_off(
    run: tuple[str, str], base: DeepOriginClient
) -> None:
    """With enumeration off only the searches are created, and the stage says it was disabled."""
    workflow = workflow_for(run, base, enumeration=EnumerationSettings(enabled=False))

    plan = workflow.plan()

    assert_nothing_is_lost(workflow, plan)
    enumerate_ = next(s for s in plan.stages if s.stage == "enumerate")
    assert enumerate_.notes == ("disabled",)
    assert {dto["name"].split(":")[2] for dto in stored(run)} == {EXECUTION_STEP_SEARCH}


def test_status_on_mock_after_plan(
    run: tuple[str, str], base: DeepOriginClient
) -> None:
    """After the free steps the run is finished, nothing is committed, and the status says that only the free steps are listed."""
    workflow = workflow_for(run, base)
    workflow.plan()
    before = len(stored(run))

    status = workflow.status()

    assert status.state == "finished"
    assert status.committed_cost == 0.0
    assert status.quoted_cost == 0.0
    assert status.max_cost is None
    assert len(status.executions) == 4
    assert any(
        "the listing shows no docking execution" in note for note in status.notes
    )
    assert [stage.stage for stage in status.stages][:3] == [
        "decompose",
        "search",
        "enumerate",
    ]
    assert len(stored(run)) == before


def test_status_of_a_run_that_was_never_started(
    run: tuple[str, str], base: DeepOriginClient
) -> None:
    """A run id with nothing on the platform is not started, and asking creates nothing."""
    workflow = workflow_for(run, base)

    status = workflow.status()

    assert status.state == "not_started"
    assert status.executions.empty
    assert stored(run) == []


def test_status_sees_a_run_through_a_new_instance(
    run: tuple[str, str], base: DeepOriginClient
) -> None:
    """The platform is the only memory: a new object with the run id reads what the first made."""
    workflow_for(run, base).plan()

    status = workflow_for(run, base).status()

    assert status.state == "finished"
    assert len(status.executions) == 4


def test_find_runs_on_mock(
    base: DeepOriginClient,
) -> None:
    """Two runs in one project are two rows, with their execution counts, and finding them is read-only."""
    project = new_project_id()
    first, second = (new_run_id(), project), (new_run_id(), project)
    workflow_for(first, base).plan()
    workflow_for(second, base, enumeration=EnumerationSettings(enabled=False)).plan()
    held = len(stored(first)) + len(stored(second))

    runs = CandidateWorkflow.find_runs(client=base, project_id=project)

    assert sorted(runs["run_id"]) == sorted([first[0], second[0]])
    assert set(runs["run8"]) == {first[0][:8], second[0][:8]}
    counts = dict(zip(runs["run8"], runs["n_executions"], strict=True))
    assert counts == {first[0][:8]: 4, second[0][:8]: 2}
    assert runs["committed_cost"].eq(0.0).all()
    assert runs["n_docking"].eq(0).all()
    assert len(stored(first)) + len(stored(second)) == held


def test_find_runs_in_a_project_without_runs_is_empty(base: DeepOriginClient) -> None:
    """A project with no run gives an empty table with the columns."""
    runs = CandidateWorkflow.find_runs(client=base, project_id=new_project_id())

    assert runs.empty
    assert "run_id" in runs.columns


def test_cancel_parked_quotes_on_mock(
    run: tuple[str, str],
    base: DeepOriginClient,
    registered_protein: Protein,
    unregistered_pocket,
) -> None:
    """A docking quote left parked is cancelled by name, finished steps are left alone, and the cost stays zero."""
    workflow = workflow_for(run, base)
    workflow.plan()
    client = workflow._client
    candidates = candidates_of(4)
    docking = docking_object(
        client,
        registered_protein,
        unregistered_pocket,
        candidates,
        execution_name(run[0], EXECUTION_STEP_DOCK, "r0-s0", {"ligands": "x"}),
    )
    docking.start(quote=True)

    parked = workflow.status()
    cancelled = workflow.cancel()

    assert parked.state == "awaiting_approval"
    assert parked.quoted_cost == pytest.approx(_QUOTE_PER_LIGAND * 4)
    assert parked.committed_cost == 0.0
    assert cancelled.state == "finished"
    assert cancelled.quoted_cost == 0.0
    assert cancelled.committed_cost == 0.0
    by_id = {dto["executionId"]: dto["status"] for dto in stored(run)}
    assert by_id[docking.id] == "Cancelled"
    ours = {
        dto["executionId"]: dto["status"]
        for dto in stored(run)
        if parse_execution_name(dto["name"]) is not None
    }
    assert sorted(ours.values()) == ["Cancelled"] + ["Completed"] * 4


def test_cancel_of_a_run_with_nothing_to_cancel_changes_nothing(
    run: tuple[str, str], base: DeepOriginClient
) -> None:
    """Everything has finished, so the cancel finds nothing and the status is the same."""
    workflow = workflow_for(run, base)
    workflow.plan()
    before = {dto["executionId"]: dto["status"] for dto in stored(run)}

    status = workflow.cancel()

    assert {dto["executionId"]: dto["status"] for dto in stored(run)} == before
    assert status.state == "finished"


def test_probe_price_with_a_pose_that_is_not_on_the_platform_creates_nothing(
    run: tuple[str, str],
    base: DeepOriginClient,
    registered_protein: Protein,
    unregistered_pocket,
) -> None:
    """The refusal comes before any request: no import, no search, no quote is created for the run."""
    hit, pose = reference_pair()
    pose.remote_path = None
    workflow = workflow_for(
        run,
        base,
        protein=registered_protein,
        pocket=unregistered_pocket,
        reference_ligand=hit,
        reference_pose=pose,
    )
    held = {dto["executionId"] for dto in stored(run)}

    with pytest.raises(ValueError, match="reference pose"):
        workflow.plan(probe_price=True)

    assert {dto["executionId"] for dto in stored(run)} == held


def test_probe_price_with_a_hit_that_has_no_file_creates_nothing(
    run: tuple[str, str],
    base: DeepOriginClient,
    registered_protein: Protein,
    unregistered_pocket,
) -> None:
    """A registered hit still needs its structure file for the quote, and the refusal comes before the free steps run."""
    hit, pose = reference_pair()
    hit.remote_path = None
    workflow = workflow_for(
        run,
        base,
        protein=registered_protein,
        pocket=unregistered_pocket,
        reference_ligand=hit,
        reference_pose=pose,
    )
    held = {dto["executionId"] for dto in stored(run)}

    with pytest.raises(ValueError, match="reference_ligand.remote_path"):
        workflow.plan(probe_price=True)

    assert {dto["executionId"] for dto in stored(run)} == held


def test_probe_price_quotes_the_registered_hit_and_never_confirms_it(
    run: tuple[str, str],
    base: DeepOriginClient,
    registered_protein: Protein,
    unregistered_pocket,
    mock_faults: MockFaults,
) -> None:
    """The probe asks for a quote of the hit alone, reads its price, cancels it, and the run does not count it."""
    hit, pose = reference_pair()
    mock_faults.docking_price_per_ligand = 0.5
    workflow = workflow_for(
        run,
        base,
        protein=registered_protein,
        pocket=unregistered_pocket,
        reference_ligand=hit,
        reference_pose=pose,
        enumeration=EnumerationSettings(enabled=False),
    )

    plan = workflow.plan(probe_price=True)

    assert plan.estimate_basis == "probe quote"
    assert plan.estimated_cost == pytest.approx(0.5 * len(plan.candidates))
    assert workflow._price.per_ligand == pytest.approx(0.5)
    assert workflow._price.basis == "probe quote"
    probes = [
        dto
        for dto in stored(run)
        if str(dto.get("name", "")).startswith("quote-probe-")
    ]
    assert len(probes) == 1
    assert probes[0]["status"] == "Cancelled"
    assert probes[0]["approveAmount"] == -1
    docked = [dto for dto in stored(run) if "constrained" in tool_key_of(dto)]
    assert len(docked) == 1
    assert not any(dto["status"] in {"Running", "Completed"} for dto in docked)
    status = workflow.status()
    assert status.committed_cost == 0.0
    assert not status.executions["name"].str.startswith("quote-probe-").any()


# -- running ----------------------------------------------------------------------

RUN_BUDGET = 12
FINAL_SIZE = 3
SHARD_SIZE = 4
CAP = 1000.0
_HIT_ID = "brd-2"
_RUN_LIMITS = RunLimits(poll_interval_seconds=0.1, ingestion_timeout_seconds=60.0)
MERGING_LIMITS = dataclasses.replace(_RUN_LIMITS, allow_ligand_merges=True)


def docking_workflow(
    run: tuple[str, str],
    base: DeepOriginClient,
    protein: Protein,
    pocket: Any,
    **overrides: Any,
) -> CandidateWorkflow:
    """Build a workflow that can dock on the mock: a registered protein, a hit with an id and a pose on the platform."""
    hit = Ligand.from_smiles(HIT)
    hit.id = _HIT_ID
    hit.remote_path = "testing/brd-2.sdf"
    _, pose = reference_pair()
    kwargs: dict[str, Any] = {
        "protein": protein,
        "pocket": pocket,
        "reference_ligand": hit,
        "reference_pose": pose,
        "budget": RUN_BUDGET,
        "final_size": FINAL_SIZE,
        "docking": DockingSettings(shard_size=SHARD_SIZE),
        "limits": _RUN_LIMITS,
    }
    kwargs.update(overrides)
    return workflow_for(run, base, **kwargs)


def docking_rows(run: tuple[str, str]) -> list[dict[str, Any]]:
    """Return the run's docking executions the mock holds, oldest first."""
    rows = [
        dto
        for dto in stored(run)
        if (parse_execution_name(dto.get("name")) or ("",) * 4)[1]
        == EXECUTION_STEP_DOCK
    ]
    return sorted(rows, key=lambda dto: (dto["createdAt"], dto["executionId"]))


def is_free_step(dto: dict[str, Any]) -> bool:
    """Return whether an execution is one of the run's searches or enumerations."""
    parsed = parse_execution_name(dto.get("name"))
    return parsed is not None and parsed[1] != EXECUTION_STEP_DOCK


def assert_run_invariant(workflow: CandidateWorkflow) -> None:
    """Check every stage's counts and that every candidate the assembly kept is in the table or listed as dropped."""
    stages = {stage.stage: stage for stage in workflow._stages}
    for stage in stages.values():
        removed = stage.n_dropped + stage.n_failed + stage.n_skipped
        assert stage.n_in == stage.n_out + removed, stage
        assert sum(stage.reasons.values()) == removed, stage
    later = workflow.dropped[workflow.dropped["stage"].isin(["prescreen", "register"])]
    table = workflow.candidates
    assert len(table) + len(later) == stages["assemble"].n_out
    assert set(later["smiles"]).isdisjoint(table["structure_key"])
    assert table["candidate_id"].is_unique


def test_run_end_to_end_on_mock(
    run: tuple[str, str],
    base: DeepOriginClient,
    registered_protein: Protein,
    unregistered_pocket: Any,
) -> None:
    """A small run registers, docks in shards, ranks and annotates; the batch is best first and nothing is lost."""
    workflow = docking_workflow(run, base, registered_protein, unregistered_pocket)

    final = workflow.run(max_cost=CAP)

    assert len(final) == FINAL_SIZE
    assert final["rank"].tolist() == [1, 2, 3] and final["final"].all()
    assert final["pose_score"].is_monotonic_decreasing
    assert final["pose_score"].nunique() == FINAL_SIZE
    table = workflow.candidates
    assert len(table) <= RUN_BUDGET
    assert (table["dock_status"] == "scored").all()
    assert table["ligand_id"].is_unique and table["ligand_id"].notna().all()
    assert set(table["registration"]) == {"created"}
    assert table["rank"].notna().all()
    assert [stage.stage for stage in workflow._stages] == [
        "decompose",
        "search",
        "enumerate",
        "assemble",
        "prescreen",
        "register",
        "dock",
        "rank",
        "annotate",
    ]
    assert_run_invariant(workflow)
    status = workflow.status()
    assert status.has_gaps is False and status.free_docked == 0
    assert status.committed_cost == pytest.approx(len(table) * _QUOTE_PER_LIGAND)
    docking = docking_rows(run)
    assert len(docking) >= len(table) // SHARD_SIZE
    assert {dto["status"] for dto in docking} == {"Completed"}
    assert {dto["approveAmount"] for dto in docking} == {-1}


def test_run_with_a_hit_that_has_no_structure_file_creates_nothing_on_mock(
    run: tuple[str, str],
    base: DeepOriginClient,
    registered_protein: Protein,
    unregistered_pocket: Any,
) -> None:
    """The docking tool needs the hit's file: the run says so before it registers a single ligand."""
    workflow = docking_workflow(
        run,
        base,
        registered_protein,
        unregistered_pocket,
        reference_ligand=Ligand.from_smiles(HIT),
    )

    with pytest.raises(ValueError, match="reference_ligand") as raised:
        workflow.run(max_cost=CAP)

    assert "Nothing was done" in str(raised.value)
    assert project_ligands(run_client(*run)) == []
    assert [dto for dto in stored(run) if is_free_step(dto)] == []
    assert docking_rows(run) == []


def after_registration(monkeypatch: pytest.MonkeyPatch, action: Any) -> None:
    """Call ``action(outcome)`` right after the real registration has finished, before docking starts."""
    real = candidate_workflow.register_ligands

    def register_then_act(*args: Any, **kwargs: Any) -> Any:
        outcome = real(*args, **kwargs)
        action(outcome)
        return outcome

    monkeypatch.setattr(candidate_workflow, "register_ligands", register_then_act)


def test_run_refuses_on_the_estimate_before_registering_on_mock(
    run: tuple[str, str],
    base: DeepOriginClient,
    registered_protein: Protein,
    unregistered_pocket: Any,
) -> None:
    """An estimate above the cap leaves the project without a new ligand and the run without a docking execution."""
    workflow = docking_workflow(run, base, registered_protein, unregistered_pocket)

    with pytest.raises(ApprovalError, match="estimate") as raised:
        workflow.run(max_cost=1.0, unit_price=_QUOTE_PER_LIGAND)

    assert raised.value.quoted > 1.0 and raised.value.committed == 0.0
    assert project_ligands(run_client(*run)) == []
    assert docking_rows(run) == []
    assert len(workflow.candidates) > 0, "the free steps' candidates stay readable"


@pytest.mark.parametrize("cancel_quoted_on_stop", [True, False])
def test_run_stops_on_cap_before_any_confirm_on_mock(
    run: tuple[str, str],
    base: DeepOriginClient,
    registered_protein: Protein,
    unregistered_pocket: Any,
    cancel_quoted_on_stop: bool,
) -> None:
    """With the cap under the quotes nothing is confirmed: every docking execution was created as a quote and none ran."""
    workflow = docking_workflow(
        run,
        base,
        registered_protein,
        unregistered_pocket,
        limits=RunLimits(
            poll_interval_seconds=0.1, cancel_quoted_on_stop=cancel_quoted_on_stop
        ),
    )

    with pytest.raises(ApprovalError) as raised:
        workflow.run(max_cost=1.0)

    assert raised.value.cap == 1.0 and raised.value.quoted > 1.0
    docking = docking_rows(run)
    assert len(docking) >= 2
    assert {dto["approveAmount"] for dto in docking} == {-1}
    assert {dto["status"] for dto in docking} == (
        {"Cancelled"} if cancel_quoted_on_stop else {"Quoted"}
    )
    assert not any(dto.get("startedAt") for dto in docking), "nothing ran"
    status = workflow.status()
    assert status.committed_cost == 0.0
    ligands = project_ligands(run_client(*run))
    assert len(ligands) == len(workflow.candidates)
    assert not any(LIGAND_TAG_RUN_NAME in (item.get("tags") or {}) for item in ligands)
    assert workflow.ranked().empty
    assert "dock_status" in workflow.candidates.columns
    assert [stage.stage for stage in workflow._stages][-1] == "dock"


def test_resume_after_interruption_adopts_instead_of_recreating(
    run: tuple[str, str],
    base: DeepOriginClient,
    registered_protein: Protein,
    unregistered_pocket: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run stopped in the middle of docking is called again with its run id: free steps and the confirmed shard are adopted, never created or quoted a second time."""
    settings = DockingSettings(shard_size=SHARD_SIZE, max_parallel_shards=1)
    workflow = docking_workflow(
        run, base, registered_protein, unregistered_pocket, docking=settings
    )
    armed = {"on": False}
    original = workflow._guard.check

    def expiring(required: float = 0.0) -> None:
        """Pass until a docking shard has been confirmed, then refuse, as a token that expires does."""
        if armed["on"] and any(
            dto["status"] not in {"Quoted", "Cancelled"} for dto in docking_rows(run)
        ):
            raise TokenExpiryError(
                "the token expires too soon", seconds_left=1.0, required=required
            )
        original(required)

    workflow._guard.check = expiring
    after_registration(monkeypatch, lambda outcome: armed.update(on=True))

    with pytest.raises(TokenExpiryError):
        workflow.run(max_cost=CAP)

    before = stored(run)
    free_ids = {dto["executionId"] for dto in before if is_free_step(dto)}
    confirmed = [
        dto for dto in docking_rows(run) if dto["status"] not in {"Quoted", "Cancelled"}
    ]
    assert len(free_ids) == 4 and confirmed, "a shard was confirmed before the stop"
    assert workflow.status().committed_cost > 0.0
    monkeypatch.undo()

    resumed = docking_workflow(
        run, base, registered_protein, unregistered_pocket, docking=settings
    )
    final = resumed.run(max_cost=CAP)

    after = stored(run)
    assert free_ids <= {dto["executionId"] for dto in after}
    assert {dto["executionId"] for dto in after if is_free_step(dto)} == free_ids, (
        "no free step was created again"
    )
    for dto in confirmed:
        same = [other for other in after if other["name"] == dto["name"]]
        assert [other["executionId"] for other in same] == [dto["executionId"]], (
            "the confirmed shard was adopted, not quoted again"
        )
    table = resumed.candidates
    assert len(final) == FINAL_SIZE and (table["dock_status"] == "scored").all()
    assert resumed.status().committed_cost == pytest.approx(
        len(table) * _QUOTE_PER_LIGAND
    ), "every ligand was paid for exactly once"
    assert_run_invariant(resumed)


def test_partial_docking_failure_redocks_gap_and_finishes_with_gaps_on_mock(
    run: tuple[str, str],
    base: DeepOriginClient,
    registered_protein: Protein,
    unregistered_pocket: Any,
    mock_faults: MockFaults,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Candidates the tool never scores are docked again alone, and when they still fail the run finishes with gaps and ranks the rest."""
    failing: list[str] = []

    def fail_two(outcome: Any) -> None:
        failing.extend(outcome.table["ligand_id"].tolist()[:2])
        mock_faults.docking_fail_ligands = set(failing)

    after_registration(monkeypatch, fail_two)
    workflow = docking_workflow(
        run,
        base,
        registered_protein,
        unregistered_pocket,
        docking=DockingSettings(shard_size=SHARD_SIZE, max_gap_rounds=1),
    )

    final = workflow.run(max_cost=CAP)

    table = workflow.candidates
    failed = table[table["dock_status"] == "failed"]
    assert set(failed["ligand_id"]) == set(failing) and len(failed) == 2
    assert failed["dock_reason"].tolist() == ["no_pose"] * 2
    assert failed["rank"].isna().all()
    assert (table[table["dock_status"] == "scored"]["rank"].notna()).all()
    assert len(final) == FINAL_SIZE and set(final["ligand_id"]).isdisjoint(failing)
    status = workflow.status()
    assert status.has_gaps is True
    names = [parse_execution_name(dto["name"])[2] for dto in docking_rows(run)]
    second_round = [name for name in names if name.startswith("r1-")]
    assert second_round, "a gap round was made"
    for dto in docking_rows(run):
        if parse_execution_name(dto["name"])[2].startswith("r1-"):
            ids = [row["id"] for row in dto["userInputs"]["ligands"]]
            assert set(ids) <= set(failing), "only the gap was docked again"
    dock = next(s for s in workflow._stages if s.stage == "dock")
    assert dock.n_failed == 2 and dock.reasons == {"no_pose": 2}
    assert_run_invariant(workflow)


def test_a_gap_round_makes_more_executions_than_the_plan_counted_on_mock(
    run: tuple[str, str],
    base: DeepOriginClient,
    registered_protein: Protein,
    unregistered_pocket: Any,
    mock_faults: MockFaults,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The plan counts the first round of shards: docking a gap again adds executions and cost beyond it."""
    failing: list[str] = []

    def fail_two(outcome: Any) -> None:
        failing.extend(outcome.table["ligand_id"].tolist()[:2])
        mock_faults.docking_fail_ligands = set(failing)

    after_registration(monkeypatch, fail_two)
    workflow = docking_workflow(
        run,
        base,
        registered_protein,
        unregistered_pocket,
        docking=DockingSettings(shard_size=SHARD_SIZE, max_gap_rounds=1),
    )
    plan = workflow.plan(unit_price=_QUOTE_PER_LIGAND)

    workflow.run(max_cost=CAP)

    made = len(docking_rows(run))
    assert made > plan.n_shards, "the gap round is not in the plan's shard count"
    assert workflow.status().committed_cost > plan.estimated_cost, (
        "the estimate counts the first round only, so it is not a bound on spending"
    )
    assert workflow.status().has_gaps is True


def test_annotation_leaves_an_existing_ligand_untouched_on_mock(
    run: tuple[str, str],
    base: DeepOriginClient,
    registered_protein: Protein,
    unregistered_pocket: Any,
) -> None:
    """A ligand the project had under another session is docked and ranked, never renamed or re-tagged."""
    workflow = docking_workflow(
        run,
        base,
        registered_protein,
        unregistered_pocket,
        final_size=RUN_BUDGET,
    )
    candidates = workflow.plan().candidates
    theirs = candidates.loc[3, "structure_key"]
    owner = run_client(DeepOriginClient.from_local()._session, run[1])
    seeded = create_rows(
        owner, [theirs], name="a scientist's ligand", tags={"note": "keep me"}
    )["data"][0]

    final = workflow.run(max_cost=CAP)

    after = run_client(*run).entities.get_ligand(seeded["id"])
    assert after["name"] == "a scientist's ligand"
    assert after["tags"]["note"] == "keep me"
    assert after["tags"]["session"] == owner._session != run[0]
    assert LIGAND_TAG_RUN_NAME not in after["tags"]
    assert after["version"] == 1, "no write reached it"
    row = final[final["ligand_id"] == seeded["id"]]
    assert len(row) == 1 and row["registration"].item() == "existing"
    assert row["dock_status"].item() == "scored" and row["rank"].notna().all()
    mine = final[final["registration"] == "created"]
    assert len(mine) == len(final) - 1
    ligands = {item["id"]: item for item in project_ligands(run_client(*run))}
    for _, owned in mine.iterrows():
        written = ligands[owned["ligand_id"]]
        assert written["name"] == f"{workflow.run_name}-{int(owned['rank']):04d}"
        assert written["tags"][LIGAND_TAG_RUN_NAME] == workflow.run_name
        assert written["tags"][LIGAND_TAG_RANK] == int(owned["rank"])
        assert written["tags"]["session"] == run[0]
    annotate = next(s for s in workflow._stages if s.stage == "annotate")
    assert (annotate.n_skipped, annotate.n_out) == (1, len(final) - 1)
    assert_run_invariant(workflow)


def labelled_ligands(run: tuple[str, str]) -> dict[str, dict[str, Any]]:
    """Return the project's ligands that carry the run name tag, by ligand id."""
    return {
        item["id"]: item
        for item in project_ligands(run_client(*run))
        if LIGAND_TAG_RUN_NAME in (item.get("tags") or {})
    }


def test_a_smaller_final_batch_on_the_same_run_id_unnames_what_left_it_on_mock(
    run: tuple[str, str],
    base: DeepOriginClient,
    registered_protein: Protein,
    unregistered_pocket: Any,
) -> None:
    """Lowering the final size and calling again leaves the project with one name per ligand and the rank tag on the batch."""
    first = docking_workflow(
        run, base, registered_protein, unregistered_pocket, final_size=4
    )
    batch = first.run(max_cost=CAP)
    assert set(labelled_ligands(run)) == set(batch["ligand_id"])
    spent = first.status().committed_cost

    second = docking_workflow(
        run, base, registered_protein, unregistered_pocket, final_size=2
    )
    smaller = second.run(max_cost=CAP)

    ligands = {item["id"]: item for item in project_ligands(run_client(*run))}
    assert set(labelled_ligands(run)) == set(smaller["ligand_id"])
    names = [item["name"] for item in ligands.values()]
    assert len(names) == len(set(names)), "no two ligands carry the same name"
    assert sorted(ligands[i]["name"] for i in smaller["ligand_id"]) == [
        f"{second.run_name}-0001",
        f"{second.run_name}-0002",
    ]
    candidate_of = dict(
        zip(
            second.candidates["ligand_id"],
            second.candidates["candidate_id"],
            strict=True,
        )
    )
    for ligand_id in set(batch["ligand_id"]) - set(smaller["ligand_id"]):
        item = ligands[ligand_id]
        assert item["name"] == candidate_of[ligand_id], "the neutral name is back"
        assert LIGAND_TAG_RANK not in item["tags"]
        assert item["tags"][LIGAND_TAG_PARENT] == _HIT_ID
        assert item["tags"]["session"] == run[0]
    annotate = next(s for s in second._stages if s.stage == "annotate")
    assert "retracted:2" in annotate.notes
    assert second.status().committed_cost == pytest.approx(spent), "nothing was docked"
    assert_run_invariant(second)


def test_a_ligand_that_left_the_final_batch_is_named_again_when_it_returns_on_mock(
    run: tuple[str, str],
    base: DeepOriginClient,
    registered_protein: Protein,
    unregistered_pocket: Any,
) -> None:
    """Taking the annotation back keeps the ligand the run's own, so raising the final size names it again."""
    docking_workflow(
        run, base, registered_protein, unregistered_pocket, final_size=4
    ).run(max_cost=CAP)
    docking_workflow(
        run, base, registered_protein, unregistered_pocket, final_size=2
    ).run(max_cost=CAP)

    third = docking_workflow(
        run, base, registered_protein, unregistered_pocket, final_size=4
    )
    again = third.run(max_cost=CAP)

    assert set(third.candidates["registration"]) == {"created"}, (
        "the run still owns them"
    )
    ligands = {item["id"]: item for item in project_ligands(run_client(*run))}
    assert set(labelled_ligands(run)) == set(again["ligand_id"])
    assert sorted(ligands[i]["name"] for i in again["ligand_id"]) == [
        f"{third.run_name}-{rank:04d}" for rank in (1, 2, 3, 4)
    ]
    for _, row in again.iterrows():
        assert ligands[row["ligand_id"]]["tags"][LIGAND_TAG_RANK] == int(row["rank"])
    annotate = next(s for s in third._stages if s.stage == "annotate")
    assert (annotate.n_in, annotate.n_out, annotate.n_skipped) == (4, 4, 0)


def test_a_run_labelled_with_its_own_candidate_prefix_retracts_nothing_on_mock(
    run: tuple[str, str],
    base: DeepOriginClient,
    registered_protein: Protein,
    unregistered_pocket: Any,
) -> None:
    """A run whose label is the prefix of its candidate ids does not read those neutral names as its own annotation."""
    label = run[0][:8]
    first = docking_workflow(
        run, base, registered_protein, unregistered_pocket, run_name=label
    )
    batch = first.run(max_cost=CAP)
    before = {item["id"]: item for item in project_ligands(run_client(*run))}

    second = docking_workflow(
        run, base, registered_protein, unregistered_pocket, run_name=label
    )
    again = second.run(max_cost=CAP)

    assert set(again["ligand_id"]) == set(batch["ligand_id"])
    annotate = next(s for s in second._stages if s.stage == "annotate")
    assert not any(note.startswith("retracted") for note in annotate.notes), (
        "nothing left the final batch, so nothing is taken back"
    )
    after = {item["id"]: item for item in project_ligands(run_client(*run))}
    never_named = set(before) - set(batch["ligand_id"])
    assert len(never_named) >= 2, "the run owns candidates outside the final batch"
    for ligand_id in never_named:
        assert after[ligand_id] == before[ligand_id], (
            "a ligand this run never named is not written to"
        )


def merge_on_the_platform(
    monkeypatch: pytest.MonkeyPatch, pairs: dict[str, str]
) -> None:
    """Make the mock's chemistry treat each key of ``pairs`` as the molecule of its value.

    A platform whose cartridge standardises more than the client does holds two
    candidates of a pool as one ligand, which is the case the registration
    module describes. The client cannot tell the two apart.
    """
    real = data_platform._canonical_identity

    def merged(smiles: str) -> str | None:
        return real(pairs.get(smiles, smiles))

    monkeypatch.setattr(data_platform, "_canonical_identity", merged)


def test_a_resume_refused_because_candidates_share_a_ligand_names_the_way_out_on_mock(
    run: tuple[str, str],
    base: DeepOriginClient,
    registered_protein: Protein,
    unregistered_pocket: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Candidates the platform holds as one molecule are not found again, and the message says how to go on for free."""
    first = docking_workflow(run, base, registered_protein, unregistered_pocket)
    keys = list(first._free_state().candidates["structure_key"])
    merge_on_the_platform(monkeypatch, {keys[-(i + 1)]: keys[i] for i in range(3)})
    first.run(max_cost=CAP)
    spent = first.status().committed_cost
    executions = len(docking_rows(run))
    assert first.candidates["ligand_id"].nunique() == len(first.candidates) - 3

    second = docking_workflow(run, base, registered_protein, unregistered_pocket)
    with pytest.raises(RunMismatchError) as raised:
        second.run(max_cost=CAP)

    assert "one molecule" in str(raised.value)
    assert "max_unresolved_fraction" in raised.value.footer
    assert "RunLimits(allow_ligand_merges=True)" in raised.value.footer
    assert len(docking_rows(run)) == executions, "nothing was created"

    # Raising the share alone registers them again, and each create merges into
    # the ligand the run already made, which stops the call before any docking.
    third = docking_workflow(
        run,
        base,
        registered_protein,
        unregistered_pocket,
        limits=dataclasses.replace(_RUN_LIMITS, max_unresolved_fraction=1.0),
    )
    with pytest.raises(RegistrationError, match="merged into by a create") as stopped:
        third.run(max_cost=CAP)

    assert "RunLimits(allow_ligand_merges=True)" in stopped.value.footer
    assert "allow_merges=True" not in stopped.value.footer
    assert len(docking_rows(run)) == executions, "the stop came before any docking"

    fourth = docking_workflow(
        run,
        base,
        registered_protein,
        unregistered_pocket,
        limits=dataclasses.replace(
            _RUN_LIMITS, max_unresolved_fraction=1.0, allow_ligand_merges=True
        ),
    )
    final = fourth.run(max_cost=CAP)

    assert len(final) == FINAL_SIZE
    assert len(docking_rows(run)) == executions, "the resume docked nothing again"
    assert fourth.status().committed_cost == pytest.approx(spent)


def ingest_only_the_first_shard(
    monkeypatch: pytest.MonkeyPatch, faults: MockFaults
) -> None:
    """Let the first docking shard see its rows and leave the later ones unread.

    Every execution's rows reach storage well after it ends, and only the wait
    of the first shard is given the time to see them, so the other shards end
    with results that are not readable yet.
    """
    faults.docking_ingestion_delay_s = 1.5
    real = Executions.wait_for_ingestion
    seen = {"shards": 0}

    def wait(self: Any, execution_id: str, **kwargs: Any) -> Any:
        if ":dock:" in str(self.get(execution_id).get("name")):
            seen["shards"] += 1
            if seen["shards"] == 1:
                kwargs["timeout"] = 10.0
        return real(self, execution_id, **kwargs)

    monkeypatch.setattr(Executions, "wait_for_ingestion", wait)


def test_candidates_whose_results_are_not_readable_yet_are_named_on_mock(
    run: tuple[str, str],
    base: DeepOriginClient,
    registered_protein: Protein,
    unregistered_pocket: Any,
    mock_faults: MockFaults,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Reading a partly stored run gives a smaller final batch, and the run says why and where to look."""
    ingest_only_the_first_shard(monkeypatch, mock_faults)
    workflow = docking_workflow(
        run,
        base,
        registered_protein,
        unregistered_pocket,
        final_size=RUN_BUDGET,
        docking=DockingSettings(shard_size=SHARD_SIZE, max_parallel_shards=1),
        limits=RunLimits(
            poll_interval_seconds=0.1,
            ingestion_timeout_seconds=0.5,
            on_ingestion_timeout="read_partial",
        ),
    )

    with caplog.at_level(logging.WARNING, logger=candidate_workflow.logger.name):
        final = workflow.run(max_cost=CAP)

    table = workflow.candidates
    pending = table[table["dock_status"] == "pending"]
    assert len(pending) > 0 and len(final) == len(table) - len(pending)
    said = [
        r.getMessage() for r in caplog.records if "no readable result" in r.getMessage()
    ]
    assert len(said) == 1 and f"{len(pending)} candidate(s)" in said[0]
    listed = workflow.dropped.query("reason == 'ingestion_pending'")
    assert len(listed) == len(pending)
    assert workflow.status().has_gaps is False, "calling again reads them"
    assert_run_invariant(workflow)


def test_a_ligand_the_docking_checks_reject_is_listed_with_the_check_on_mock(
    run: tuple[str, str],
    base: DeepOriginClient,
    registered_protein: Protein,
    unregistered_pocket: Any,
    mock_faults: MockFaults,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A candidate the local screen lets through and the tool rejects at create time is listed with the check that failed."""
    rejected: list[str] = []

    def reject_one(outcome: Any) -> None:
        rejected.append(outcome.table["ligand_id"].tolist()[-1])
        mock_faults.docking_preflight_reject_ligands = {rejected[0]}

    after_registration(monkeypatch, reject_one)
    workflow = docking_workflow(run, base, registered_protein, unregistered_pocket)

    workflow.run(max_cost=CAP)

    dropped = workflow.dropped
    dock_rows = dropped[dropped["stage"] == "dock"]
    assert len(dock_rows) == 1
    row = dock_rows.iloc[0]
    assert row["reason"] == "dock_preflight_rejected"
    assert "rejected this ligand" in row["detail"]
    assert row["smiles"] in set(workflow.candidates["smiles"])
    table = workflow.candidates
    mine = table[table["ligand_id"] == rejected[0]]
    assert mine["dock_status"].tolist() == ["failed"]
    prescreen = next(s for s in workflow._stages if s.stage == "prescreen")
    assert prescreen.n_dropped == 0, "the local screen let it through"
    assert_run_invariant(workflow)


def test_run_prescreen_removes_a_boronic_acid_on_mock(
    run: tuple[str, str],
    base: DeepOriginClient,
    registered_protein: Protein,
    unregistered_pocket: Any,
) -> None:
    """Products the docking tool would reject are dropped by the local screen and never registered."""
    hit = Ligand.from_smiles(BORONIC_HIT)
    hit.id = _HIT_ID
    hit.remote_path = "testing/brd-2.sdf"
    workflow = docking_workflow(
        run,
        base,
        registered_protein,
        unregistered_pocket,
        reference_ligand=hit,
        final_size=RUN_BUDGET,
        enumeration=EnumerationSettings(target_count=30, seed=1),
    )

    final = workflow.run(max_cost=CAP)

    rejected = workflow.dropped[workflow.dropped["reason"] == "dock_preflight_rejected"]
    assert len(rejected) > 0 and set(rejected["stage"]) == {"prescreen"}
    assert rejected["smiles"].str.contains("B").all()
    registered = {item["smiles"] for item in project_ligands(run_client(*run))}
    assert registered.isdisjoint(rejected["smiles"])
    assert not any(
        "B(" in smiles or "B" in smiles.replace("Br", "") for smiles in registered
    )
    assert len(final) == len(workflow.candidates) > 0
    prescreen = next(s for s in workflow._stages if s.stage == "prescreen")
    assert prescreen.n_dropped == len(rejected)
    assert_run_invariant(workflow)


@pytest.mark.parametrize("policy", ["list_apart", "rank"])
def test_free_docked_ligand_is_listed_apart_on_mock(
    run: tuple[str, str],
    base: DeepOriginClient,
    registered_protein: Protein,
    unregistered_pocket: Any,
    mock_faults: MockFaults,
    monkeypatch: pytest.MonkeyPatch,
    policy: str,
) -> None:
    """A ligand the tool docked without the constraint is scored and counted, and ranked only when asked to."""
    free: list[str] = []

    def free_one(outcome: Any) -> None:
        free.append(outcome.table["ligand_id"].tolist()[0])
        mock_faults.docking_free_dock_ligands = set(free)

    after_registration(monkeypatch, free_one)
    workflow = docking_workflow(
        run,
        base,
        registered_protein,
        unregistered_pocket,
        final_size=RUN_BUDGET,
        limits=RunLimits(poll_interval_seconds=0.1, free_docked=policy),
    )

    final = workflow.run(max_cost=CAP)

    table = workflow.candidates
    row = table[table["ligand_id"] == free[0]].iloc[0]
    assert row["dock_status"] == "scored" and not pd.isna(row["pose_score"])
    assert row["dock_constrained"] == False  # noqa: E712
    assert table[table["ligand_id"] != free[0]]["dock_constrained"].astype(bool).all()
    assert workflow.status().free_docked == 1
    assert workflow.status().has_gaps is False
    in_final = free[0] in set(final["ligand_id"])
    assert in_final is (policy == "rank")
    assert pd.isna(row["rank"]) is (policy == "list_apart")
    assert len(final) == len(table) - (policy == "list_apart")
    view = workflow.ranked()
    assert free[0] in set(view["ligand_id"]), "listed apart candidates stay visible"
    if policy == "list_apart":
        assert view["ligand_id"].tolist()[-1] == free[0]
    assert_run_invariant(workflow)


def test_session_is_stamped_on_every_registered_ligand_on_mock(
    run: tuple[str, str],
    base: DeepOriginClient,
    registered_protein: Protein,
    unregistered_pocket: Any,
) -> None:
    """Every ligand the run made carries the run id in its tags, and the annotation keeps it."""
    workflow = docking_workflow(run, base, registered_protein, unregistered_pocket)

    final = workflow.run(max_cost=CAP)

    ligands = project_ligands(run_client(*run))
    assert len(ligands) == len(workflow.candidates) > FINAL_SIZE
    assert {item["tags"]["session"] for item in ligands} == {run[0]}
    annotated = [item for item in ligands if LIGAND_TAG_RUN_NAME in item["tags"]]
    assert {item["id"] for item in annotated} == set(final["ligand_id"])
    assert all(item["tags"]["app"] for item in ligands)
    plain = [item for item in ligands if LIGAND_TAG_RUN_NAME not in item["tags"]]
    assert all(item["version"] == 1 for item in plain), (
        "only the final batch was written to"
    )


def test_a_run_id_that_shares_its_first_eight_characters_is_another_run_on_mock(
    run: tuple[str, str],
    base: DeepOriginClient,
    registered_protein: Protein,
    unregistered_pocket: Any,
) -> None:
    """A run id that differs only after its eighth character adopts the first run's ligands as existing and never writes to them."""
    other = (f"{run[0][:8]}-{'b' * 12}", run[1])
    assert other[0][:8] == run[0][:8] and other[0] != run[0]
    first = docking_workflow(run, base, registered_protein, unregistered_pocket)
    first.run(max_cost=CAP)
    held = {
        item["id"]: (item["name"], item["tags"], item["version"])
        for item in project_ligands(run_client(*run))
    }
    first_executions = {dto["executionId"] for dto in stored(run)}
    second = docking_workflow(other, base, registered_protein, unregistered_pocket)

    final = second.run(max_cost=CAP)

    assert set(second.candidates["registration"]) == {"existing"}
    assert {
        item["id"]: (item["name"], item["tags"], item["version"])
        for item in project_ligands(run_client(*run))
    } == held
    assert {dto["executionId"] for dto in stored(run)} == first_executions
    assert first_executions.isdisjoint(dto["executionId"] for dto in stored(other))
    assert len(final) == FINAL_SIZE


def test_run_with_changed_parameters_is_refused_on_mock(
    run: tuple[str, str],
    base: DeepOriginClient,
    registered_protein: Protein,
    unregistered_pocket: Any,
) -> None:
    """The run id used again with another docking setting does not adopt the first run's shards, and creates nothing."""
    first = docking_workflow(run, base, registered_protein, unregistered_pocket)
    first.run(max_cost=CAP)
    created = {dto["executionId"] for dto in stored(run)}
    again = docking_workflow(
        run,
        base,
        registered_protein,
        unregistered_pocket,
        docking=DockingSettings(shard_size=SHARD_SIZE, constraint_energy=9.0),
    )

    with pytest.raises(RunMismatchError) as raised:
        again.run(max_cost=CAP)

    assert raised.value.step == EXECUTION_STEP_DOCK
    assert {dto["executionId"] for dto in stored(run)} == created


def test_a_pool_changed_after_docking_is_refused_before_any_ligand_is_registered_on_mock(
    run: tuple[str, str],
    base: DeepOriginClient,
    registered_protein: Protein,
    unregistered_pocket: Any,
) -> None:
    """The run id used again with a bigger budget registers nothing and says which settings define the pool."""
    first = docking_workflow(run, base, registered_protein, unregistered_pocket)
    first.run(max_cost=CAP)
    ligands = {item["id"] for item in project_ligands(run_client(*run))}
    created = {dto["executionId"] for dto in stored(run)}
    again = docking_workflow(
        run, base, registered_protein, unregistered_pocket, budget=RUN_BUDGET + 8
    )
    assert set(again.plan().candidates["structure_key"]) != set(
        first.candidates["structure_key"]
    ), "the setting changes the pool"

    with pytest.raises(RunMismatchError, match="budget") as raised:
        again.run(max_cost=CAP)

    assert raised.value.step == EXECUTION_STEP_DOCK
    assert {item["id"] for item in project_ligands(run_client(*run))} == ligands
    assert {dto["executionId"] for dto in stored(run)} == created


def test_run_proceeds_on_the_mock_when_the_estimate_is_the_cap_up_to_float_noise(
    run: tuple[str, str],
    base: DeepOriginClient,
    registered_protein: Protein,
    unregistered_pocket: Any,
) -> None:
    """Twelve ligands at 0.2 each are priced 2.4000000000000004: a cap of 2.4 is enough, as for the docking gate."""
    workflow = docking_workflow(run, base, registered_protein, unregistered_pocket)
    assert len(workflow.plan().candidates) == RUN_BUDGET

    final = workflow.run(max_cost=2.4, unit_price=_QUOTE_PER_LIGAND)

    assert len(final) == FINAL_SIZE
    assert workflow.status().committed_cost == pytest.approx(2.4)


def test_run_again_on_a_new_instance_creates_and_spends_nothing_on_mock(
    run: tuple[str, str],
    base: DeepOriginClient,
    registered_protein: Protein,
    unregistered_pocket: Any,
) -> None:
    """With everything docked a second call finds the ligands and the shards by name: no execution, no ligand, no new cost."""
    first = docking_workflow(run, base, registered_protein, unregistered_pocket)
    expected = first.run(max_cost=CAP)
    created = {dto["executionId"] for dto in stored(run)}
    ligands = {item["id"] for item in project_ligands(run_client(*run))}
    spent = first.status().committed_cost
    again = docking_workflow(run, base, registered_protein, unregistered_pocket)

    final = again.run(max_cost=CAP)

    assert {dto["executionId"] for dto in stored(run)} == created
    assert {item["id"] for item in project_ligands(run_client(*run))} == ligands
    assert again.status().committed_cost == pytest.approx(spent)
    assert final["candidate_id"].tolist() == expected["candidate_id"].tolist()
    assert final["ligand_id"].tolist() == expected["ligand_id"].tolist()
    assert set(again.candidates["registration"]) == {"created"}, (
        "the run still owns what it annotated"
    )
    assert final["pose_score"].tolist() == expected["pose_score"].tolist()
    assert_run_invariant(again)


def test_run_again_with_a_lower_cap_on_a_finished_run_spends_nothing_on_mock(
    run: tuple[str, str],
    base: DeepOriginClient,
    registered_protein: Protein,
    unregistered_pocket: Any,
) -> None:
    """A finished run called again with a cap under what it spent reads the results and raises nothing."""
    first = docking_workflow(run, base, registered_protein, unregistered_pocket)
    first.run(max_cost=CAP)
    created = {dto["executionId"] for dto in stored(run)}
    again = docking_workflow(run, base, registered_protein, unregistered_pocket)

    final = again.run(max_cost=0.01)

    assert len(final) == FINAL_SIZE
    assert {dto["executionId"] for dto in stored(run)} == created


def test_a_listing_that_lags_stops_the_run_before_it_registers_on_mock(
    run: tuple[str, str],
    base: DeepOriginClient,
    registered_protein: Protein,
    unregistered_pocket: Any,
    mock_faults: MockFaults,
) -> None:
    """If the listing cannot show the free steps the run used, it stops before writing a ligand or quoting anything."""
    workflow = docking_workflow(run, base, registered_protein, unregistered_pocket)
    workflow.plan()
    mock_faults.listing_hidden_name_parts = {f":{EXECUTION_STEP_SEARCH}:"}

    with pytest.raises(StageError, match=run[0]):
        workflow.run(max_cost=CAP)

    assert project_ligands(run_client(*run)) == []
    assert docking_rows(run) == []


def test_ligand_headroom_stops_the_run_before_the_first_write_on_mock(
    run: tuple[str, str],
    base: DeepOriginClient,
    registered_protein: Protein,
    unregistered_pocket: Any,
) -> None:
    """A project without room for the new ligands is left as it was, and nothing is quoted."""
    workflow = docking_workflow(
        run,
        base,
        registered_protein,
        unregistered_pocket,
        limits=RunLimits(poll_interval_seconds=0.1, ligand_headroom=2),
    )

    with pytest.raises(RegistrationError):
        workflow.run(max_cost=CAP)

    assert project_ligands(run_client(*run)) == []
    assert docking_rows(run) == []
    assert len(workflow.candidates) > 2


def another_spelling(structure: str) -> str:
    """Return a valid, different spelling of a structure (written from another atom)."""
    mol = Chem.MolFromSmiles(structure)
    for atom in range(mol.GetNumAtoms()):
        spelled = Chem.MolToSmiles(mol, rootedAtAtom=atom, canonical=False)
        if spelled != structure:
            return spelled
    raise AssertionError(f"no other spelling of {structure}")


def test_a_merged_ligand_stays_existing_through_the_run_and_a_second_call_on_mock(
    run: tuple[str, str],
    base: DeepOriginClient,
    registered_protein: Protein,
    unregistered_pocket: Any,
    mock_faults: MockFaults,
) -> None:
    """A ligand the registration merged into stays the project's: ranked, never renamed, and not owned by the run on a second call."""
    workflow = docking_workflow(
        run,
        base,
        registered_protein,
        unregistered_pocket,
        final_size=RUN_BUDGET,
        limits=MERGING_LIMITS,
    )
    candidates = workflow.plan().candidates
    structure = candidates.loc[2, "structure_key"]
    spelling = another_spelling(structure)
    mock_faults.canonicalizer_mismatch = {spelling}
    owner = run_client(DeepOriginClient.from_local()._session, run[1])
    seeded = create_rows(owner, [spelling], name="theirs")["data"][0]

    final = workflow.run(max_cost=CAP)

    row = final[final["ligand_id"] == seeded["id"]]
    assert row["registration"].item() == "existing" and row["rank"].notna().all()
    merged = run_client(*run).entities.get_ligand(seeded["id"])
    assert merged["version"] == 2, "the merge wrote once, the annotation not at all"
    assert LIGAND_TAG_RUN_NAME not in merged["tags"]
    assert merged["name"] != "theirs" and not merged["name"].startswith(
        workflow.run_name
    )
    again = docking_workflow(
        run,
        base,
        registered_protein,
        unregistered_pocket,
        final_size=RUN_BUDGET,
        limits=MERGING_LIMITS,
    )

    second = again.run(max_cost=CAP)

    row = second[second["ligand_id"] == seeded["id"]]
    assert row["registration"].item() == "existing"
    assert run_client(*run).entities.get_ligand(seeded["id"])["version"] == 2
    mine = second[second["registration"] == "created"]
    assert len(mine) == len(second) - 1
    assert_run_invariant(again)


# -- a listing or a look-up that cannot be trusted ----------------------------------


def paid_executions(run: tuple[str, str]) -> list[dict[str, Any]]:
    """Return the run's docking executions that were confirmed: the ones that cost something."""
    return [
        dto for dto in docking_rows(run) if dto["status"] not in {"Quoted", "Cancelled"}
    ]


def test_a_listing_blind_to_docking_rows_stops_the_run_before_any_confirm_on_mock(
    run: tuple[str, str],
    base: DeepOriginClient,
    registered_protein: Protein,
    unregistered_pocket: Any,
    mock_faults: MockFaults,
) -> None:
    """With the free steps visible and the docking rows hidden, the cap would count nothing.

    Without the check the run docks every ligand, cannot read what it paid for,
    docks the gap again twice, and spends about three times the cap.
    """
    probe = docking_workflow(run, base, registered_protein, unregistered_pocket)
    cap = len(probe.plan().candidates) * _QUOTE_PER_LIGAND + 0.05
    mock_faults.listing_hidden_name_parts = {f":{EXECUTION_STEP_DOCK}:"}
    workflow = docking_workflow(
        run,
        base,
        registered_protein,
        unregistered_pocket,
        docking=DockingSettings(shard_size=SHARD_SIZE, max_gap_rounds=2),
    )

    with pytest.raises(StageError, match="does not show") as raised:
        workflow.run(max_cost=cap)

    mock_faults.listing_hidden_name_parts = set()
    assert raised.value.stage == "dock"
    assert docking_rows(run), "the quotes were made"
    assert paid_executions(run) == []
    assert {dto["status"] for dto in docking_rows(run)} == {"Cancelled"}


def blind_to_docking_after_registration(
    monkeypatch: pytest.MonkeyPatch, mock_faults: MockFaults, how: str
) -> None:
    """Turn the listing blind once registration is done: hide the docking rows, or answer nothing usable."""

    def go_blind(outcome: Any) -> None:
        if how == "hidden_docking_rows":
            mock_faults.listing_hidden_name_parts = {f":{EXECUTION_STEP_DOCK}:"}
        else:
            monkeypatch.setattr(Executions, "list", lambda self, **kwargs: {})

    after_registration(monkeypatch, go_blind)


@pytest.mark.parametrize("how", ["hidden_docking_rows", "malformed_answer"])
def test_a_paid_run_called_again_under_a_blind_listing_is_not_docked_again_on_mock(
    run: tuple[str, str],
    base: DeepOriginClient,
    registered_protein: Protein,
    unregistered_pocket: Any,
    mock_faults: MockFaults,
    monkeypatch: pytest.MonkeyPatch,
    how: str,
) -> None:
    """A finished run that is called again, with a listing that goes blind after registration, pays nothing more."""
    first = docking_workflow(run, base, registered_protein, unregistered_pocket)
    first.run(max_cost=2.5)
    paid = {dto["executionId"] for dto in paid_executions(run)}
    assert paid and first.status().committed_cost == pytest.approx(
        len(first.candidates) * _QUOTE_PER_LIGAND
    )
    second = docking_workflow(run, base, registered_protein, unregistered_pocket)
    blind_to_docking_after_registration(monkeypatch, mock_faults, how)

    with pytest.raises(
        StageError, match="no longer shows|does not show|did not come back as a list"
    ):
        second.run(max_cost=2.5)

    monkeypatch.undo()
    mock_faults.listing_hidden_name_parts = set()
    assert {dto["executionId"] for dto in paid_executions(run)} == paid


def test_a_listing_that_hides_old_docking_only_from_the_docking_call_cannot_make_the_run_pay_twice_on_mock(
    run: tuple[str, str],
    base: DeepOriginClient,
    registered_protein: Protein,
    unregistered_pocket: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The workflow's own reads are healthy; the docking call's reads hide the shards that were paid.

    The cost the workflow read from its listing is the floor of the docking
    call, so the shards that look new are quoted against what was spent: they do
    not fit under the cap, nothing is confirmed, and the spend does not change.
    """
    first = docking_workflow(run, base, registered_protein, unregistered_pocket)
    first.run(max_cost=2.5)
    paid = {dto["executionId"] for dto in paid_executions(run)}
    spent = first.status().committed_cost
    assert paid and spent == pytest.approx(len(first.candidates) * _QUOTE_PER_LIGAND)
    real = sharded_docking.list_run_executions
    reads: list[int] = []

    def hide_the_paid_shards(*args: Any, **kwargs: Any) -> pd.DataFrame:
        rows = real(*args, **kwargs)
        reads.append(len(rows))
        return rows[~rows["execution_id"].isin(paid)].reset_index(drop=True)

    monkeypatch.setattr(sharded_docking, "list_run_executions", hide_the_paid_shards)
    second = docking_workflow(run, base, registered_protein, unregistered_pocket)

    with pytest.raises(ApprovalError) as raised:
        second.run(max_cost=2.5)

    monkeypatch.undo()
    assert reads, "the docking call read the listing"
    assert raised.value.committed == pytest.approx(spent)
    assert {dto["executionId"] for dto in paid_executions(run)} == paid
    assert second.status().committed_cost == pytest.approx(spent)


def test_a_malformed_listing_answer_stops_a_resumed_run_before_any_step_on_mock(
    run: tuple[str, str],
    base: DeepOriginClient,
    registered_protein: Protein,
    unregistered_pocket: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An answer that is not a list is not read as "the run has no executions": nothing is created."""
    docking_workflow(run, base, registered_protein, unregistered_pocket).plan()
    free_steps = {dto["executionId"] for dto in stored(run)}
    again = docking_workflow(run, base, registered_protein, unregistered_pocket)
    monkeypatch.setattr(Executions, "list", lambda self, **kwargs: {})

    with pytest.raises(StageError, match="did not come back as a list"):
        again.run(max_cost=CAP)

    monkeypatch.undo()
    assert {dto["executionId"] for dto in stored(run)} == free_steps
    assert docking_rows(run) == []
    assert project_ligands(run_client(*run)) == []


def seed_a_users_ligand(
    run: tuple[str, str],
    base: DeepOriginClient,
    workflow: CandidateWorkflow,
    *,
    first: bool = False,
) -> dict[str, Any]:
    """Create, in the run's project, a ligand of somebody else that a candidate of the run also is.

    Args:
        run: The run id and project.
        base: The client the run's own client is made from.
        workflow: The workflow whose plan names the candidate.
        first: Whether the candidate is the first one registration sends, which
            makes the one-row first chunk merge into the ligand. By default it is
            a later one.

    Returns:
        The ligand that was created.
    """
    candidates = workflow.plan().candidates
    structure = (
        candidates.sort_values("candidate_id")["structure_key"].iloc[0]
        if first
        else candidates.loc[3, "structure_key"]
    )
    owner = run_client(DeepOriginClient.from_local()._session, run[1])
    return create_rows(
        owner, [structure], name="a scientist's ligand", tags={"note": "keep me"}
    )["data"][0]


def users_ligand_is_untouched(run: tuple[str, str], ligand_id: str) -> bool:
    """Tell whether the seeded ligand still has its own name, tag and version."""
    stored_ligand = run_client(*run).entities.get_ligand(ligand_id)
    return (
        stored_ligand["name"] == "a scientist's ligand"
        and stored_ligand["tags"]["note"] == "keep me"
        and stored_ligand["version"] == 1
    )


@pytest.mark.parametrize("answer", [{}, {"data": None}])
def test_an_unusable_ligand_lookup_stops_the_run_before_it_writes_on_mock(
    run: tuple[str, str],
    base: DeepOriginClient,
    registered_protein: Protein,
    unregistered_pocket: Any,
    monkeypatch: pytest.MonkeyPatch,
    answer: dict,
) -> None:
    """A look-up that answers nothing usable does not let the run create into a structure the project has."""
    workflow = docking_workflow(run, base, registered_protein, unregistered_pocket)
    seeded = seed_a_users_ligand(run, base, workflow)
    monkeypatch.setattr(Entities, "search_ligands", lambda self, **kwargs: answer)

    with pytest.raises(RegistrationError, match="not a list of ligands"):
        workflow.run(max_cost=CAP)

    monkeypatch.undo()
    assert users_ligand_is_untouched(run, seeded["id"])
    assert len(project_ligands(run_client(*run))) == 1
    assert docking_rows(run) == []


def test_a_lookup_blind_to_structures_stops_the_run_before_it_writes_on_mock(
    run: tuple[str, str],
    base: DeepOriginClient,
    registered_protein: Protein,
    unregistered_pocket: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty answers for a structure the project has are caught by asking for a ligand the project is known to have."""
    workflow = docking_workflow(run, base, registered_protein, unregistered_pocket)
    seeded = seed_a_users_ligand(run, base, workflow)
    real = Entities.search_ligands

    def blind(self, **kwargs):
        by_structure = kwargs.get("smiles_list") is not None or "props" in (
            kwargs.get("filter_dict") or {}
        )
        return {"data": [], "count": 0} if by_structure else real(self, **kwargs)

    monkeypatch.setattr(Entities, "search_ligands", blind)

    with pytest.raises(RegistrationError, match="did not find ligand"):
        workflow.run(max_cost=CAP)

    monkeypatch.undo()
    assert users_ligand_is_untouched(run, seeded["id"])
    assert len(project_ligands(run_client(*run))) == 1
    assert docking_rows(run) == []


def test_a_search_blind_to_everything_is_caught_by_the_first_write_without_a_merge_on_mock(
    run: tuple[str, str],
    base: DeepOriginClient,
    registered_protein: Protein,
    unregistered_pocket: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the first ligand to be created is new, a look-up that cannot see it stops the run at once: no ligand of the user is merged into."""
    workflow = docking_workflow(
        run,
        base,
        registered_protein,
        unregistered_pocket,
        final_size=RUN_BUDGET,
        limits=dataclasses.replace(_RUN_LIMITS, registration_chunk_size=2),
    )
    seeded = seed_a_users_ligand(run, base, workflow)
    monkeypatch.setattr(
        Entities, "search_ligands", lambda self, **kwargs: {"data": [], "count": 0}
    )

    with pytest.raises(RegistrationError, match="which this call created") as raised:
        workflow.run(max_cost=CAP)

    monkeypatch.undo()
    assert raised.value.outcome.n_overwritten == 0
    assert users_ligand_is_untouched(run, seeded["id"])
    assert len(project_ligands(run_client(*run))) == 2, (
        "the user's ligand and the one single-row first chunk created"
    )
    assert docking_rows(run) == []


def test_a_search_blind_to_everything_costs_one_merge_and_a_rerun_goes_on_on_mock(
    run: tuple[str, str],
    base: DeepOriginClient,
    registered_protein: Protein,
    unregistered_pocket: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When nothing can reveal the blindness, the chunk that merged is the last one and nothing is docked.

    Called again with a working search, the run finds the ligand it merged into
    as an existing one and finishes.
    """
    workflow = docking_workflow(
        run,
        base,
        registered_protein,
        unregistered_pocket,
        final_size=RUN_BUDGET,
        limits=dataclasses.replace(_RUN_LIMITS, registration_chunk_size=2),
    )
    seeded = seed_a_users_ligand(run, base, workflow, first=True)
    monkeypatch.setattr(
        Entities, "search_ligands", lambda self, **kwargs: {"data": [], "count": 0}
    )

    with pytest.raises(RegistrationError, match="merged into by a create") as raised:
        workflow.run(max_cost=CAP)

    monkeypatch.undo()
    assert raised.value.outcome.n_overwritten == 1
    assert run_client(*run).entities.get_ligand(seeded["id"])["version"] == 2
    assert docking_rows(run) == []
    assert len(project_ligands(run_client(*run))) < RUN_BUDGET, (
        "later chunks were not sent"
    )
    again = docking_workflow(
        run,
        base,
        registered_protein,
        unregistered_pocket,
        final_size=RUN_BUDGET,
        limits=dataclasses.replace(_RUN_LIMITS, registration_chunk_size=2),
    )

    final = again.run(max_cost=CAP)

    row = final[final["ligand_id"] == seeded["id"]]
    assert row["registration"].item() == "existing"
    assert run_client(*run).entities.get_ligand(seeded["id"])["version"] == 2
