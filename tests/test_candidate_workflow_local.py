"""Mock-server tests for the candidate workflow: the free steps, the plan, status, cancel and run lookup."""

from __future__ import annotations

import time
from typing import Any

import pandas as pd
import pytest

from deeporigin.drug_discovery import BRD_DATA_DIR, Ligand, Protein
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
from deeporigin.exceptions import RunMismatchError, StageError
from deeporigin.platform import DeepOriginClient
from tests.ligand_registration_helpers import (
    new_project_id,
    new_run_id,
    project_ligands,
    run_client,
)
from tests.mock_server.faults import MockFaults
from tests.mock_server.routers.tools import MOCK_ENUMERATOR_AVAILABLE_PRODUCTS
from tests.test_sharded_docking_local import (
    candidates_of,
    docking_object,
    reference_pair,
)

HIT = "CC(=O)Nc1ccc(O)cc1"
OTHER_HIT = "CC(=O)Nc1ccc(N)cc1"
"""A hit with the same groups outside the core as ``HIT``, so only the hit differs."""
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
