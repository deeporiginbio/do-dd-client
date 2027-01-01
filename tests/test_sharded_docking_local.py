"""Mock-server tests for docking candidates in shards with a quote check before any spend."""

from __future__ import annotations

import time

import pandas as pd
import pytest

from deeporigin.drug_discovery import BRD_DATA_DIR, Ligand, Protein
from deeporigin.drug_discovery.constrained_docking import ConstrainedDocking
from deeporigin.drug_discovery.run_identity import (
    EXECUTION_STEP_DOCK,
    execution_name,
    is_create_rejection,
    list_run_executions,
    parse_execution_name,
    rejection_check_names,
)
from deeporigin.drug_discovery.sharded_docking import (
    CostLedger,
    DockingSettings,
    DockOutcome,
    dock_in_shards,
)
from deeporigin.drug_discovery.structures.ligand import LigandSet
from deeporigin.exceptions import (
    ApprovalError,
    DeepOriginException,
    RunMismatchError,
    StageError,
)
from deeporigin.platform import DeepOriginClient
from deeporigin.platform.executions import Executions
from tests.ligand_registration_helpers import (
    alcohols,
    new_project_id,
    new_run_id,
    run_client,
)
from tests.mock_server.faults import MockFaults
from tests.test_docking_readback_local import new_ligand_ids

_REFERENCE_LIGAND_ID = "brd-2"
_PROTEIN_REMOTE_PATH = "testing/brd.pdb"
_QUOTE_PER_LIGAND = 0.2
_FAST = {"poll_interval": 0.05, "ingestion_timeout": 60.0}


@pytest.fixture()
def run() -> tuple[str, str]:
    """Return a run id and a project id that no other test uses."""
    return new_run_id(), new_project_id()


@pytest.fixture()
def client(run: tuple[str, str]) -> DeepOriginClient:
    """Return a client of the local mock server for the run.

    It replaces the shared ``client`` fixture for this module on purpose: these
    tests confirm docking executions, so they must never reach a live platform,
    whatever ``--env`` says.
    """
    return run_client(*run)


@pytest.fixture()
def registered_protein(client: DeepOriginClient) -> Protein:
    """Register the test protein with the mock platform and return it."""
    protein = Protein.from_file(BRD_DATA_DIR / "brd.pdb")
    protein.remove_water()
    protein.sync(client=client, remote_path=_PROTEIN_REMOTE_PATH)
    return protein


def reference_pair() -> tuple[Ligand, Ligand]:
    """Return the reference ligand and its reference pose, with platform ids."""
    ligand = Ligand.from_sdf(BRD_DATA_DIR / "brd-2.sdf")
    ligand.remote_path = "testing/brd-2.sdf"
    ligand.id = _REFERENCE_LIGAND_ID
    pose = Ligand.from_sdf(BRD_DATA_DIR / "brd-2.sdf")
    pose.remote_path = "testing/docked-pose.sdf"
    pose.id = _REFERENCE_LIGAND_ID
    pose.properties["pose_result_id"] = "pose-from-docking"
    return ligand, pose


def candidates_of(n: int, ids: list[str] | None = None) -> pd.DataFrame:
    """Return ``n`` candidates that have distinct structures and a ligand id each."""
    frame = alcohols(n)
    frame["ligand_id"] = ids if ids is not None else new_ligand_ids(n)
    return frame


def dock_with(
    client: DeepOriginClient,
    protein,
    pocket,
    run: tuple[str, str],
    candidates: pd.DataFrame,
    **kwargs,
) -> DockOutcome:
    """Call ``dock_in_shards`` with the test's run, protein and reference pair."""
    reference_ligand, reference_pose = reference_pair()
    kwargs.setdefault("max_cost", 1000.0)
    kwargs.setdefault("settings", DockingSettings(shard_size=4))
    return dock_in_shards(
        client,
        protein=protein,
        pocket=pocket,
        reference_ligand=reference_ligand,
        reference_pose=reference_pose,
        candidates=candidates,
        run_id=run[0],
        project_id=run[1],
        **{**_FAST, **kwargs},
    )


def stored(client: DeepOriginClient, run: tuple[str, str]) -> list[dict]:
    """Return every execution the mock holds for the run, as the platform lists them."""
    response = client.executions.list(
        session=run[0], project_id=run[1], fetch_all_pages=True, page_size=100
    )
    return [dto for dto in response["data"] if dto.get("session") == run[0]]


def docking_executions(client: DeepOriginClient, run: tuple[str, str]) -> list[dict]:
    """Return the run's docking executions, oldest first."""
    rows = [
        dto
        for dto in stored(client, run)
        if (parse_execution_name(dto.get("name")) or ("", "", "", ""))[1]
        == EXECUTION_STEP_DOCK
    ]
    return sorted(rows, key=lambda dto: (dto["createdAt"], dto["executionId"]))


def ligands_of(dto: dict) -> list[str]:
    """Return the ligand ids an execution was made for."""
    return [row["id"] for row in dto["userInputs"]["ligands"]]


def test_dock_round_trip_on_mock(
    client, registered_protein, unregistered_pocket, run
) -> None:
    """Two shards are quoted, confirmed, read back by ligand id and scored."""
    candidates = candidates_of(8)

    outcome = dock_with(
        client, registered_protein, unregistered_pocket, run, candidates
    )

    assert list(outcome.table["ligand_id"]) == list(candidates["ligand_id"])
    assert (outcome.table["dock_status"] == "scored").all()
    assert outcome.table["pose_score"].between(5.0, 15.0).all()
    assert outcome.table["pose_score"].nunique() == 8, "the score depends on the ligand"
    assert outcome.table["binding_energy"].equals(-outcome.table["pose_score"]), (
        "the energy column is filled from the energy of the pose that was read"
    )
    assert outcome.table["pose_id"].nunique() == 8, "each row names its own pose"
    assert outcome.table["pose_id"].map(type).eq(str).all()
    assert not outcome.table["pose_id"].isin(outcome.table["dock_execution_id"]).any()
    assert outcome.table["dock_constrained"].astype(bool).all()
    assert (outcome.table["dock_round"] == 0).all()
    assert outcome.stages[0].n_in == 8 and outcome.stages[0].n_out == 8
    assert not outcome.has_gaps and outcome.free_docked == 0
    assert len(outcome.executions) == 2
    assert outcome.committed_cost == pytest.approx(8 * _QUOTE_PER_LIGAND)
    owners = {
        dto["executionId"]: set(ligands_of(dto))
        for dto in docking_executions(client, run)
    }
    assert len(owners) == 2
    for ligand, execution_id in zip(
        outcome.table["ligand_id"], outcome.table["dock_execution_id"], strict=True
    ):
        assert ligand in owners[execution_id], (
            "each score is bound to the shard that docked it"
        )


def test_dock_names_are_stored_on_mock_executions(
    client, registered_protein, unregistered_pocket, run
) -> None:
    """The platform keeps the derived name, the session and the quote flag of every shard."""
    dock_with(client, registered_protein, unregistered_pocket, run, candidates_of(8))

    rows = docking_executions(client, run)
    parsed = [parse_execution_name(dto["name"]) for dto in rows]
    assert sorted(p[2] for p in parsed) == ["r0-s0", "r0-s1"]
    assert {p[0] for p in parsed} == {run[0][:8]}
    assert len({p[3] for p in parsed}) == 2, "the hash follows each shard's ligands"
    assert all(dto["session"] == run[0] for dto in rows)
    assert all(dto["approveAmount"] == -1 for dto in rows)


def test_dock_cap_below_quote_confirms_nothing_on_mock(
    client, registered_protein, unregistered_pocket, run
) -> None:
    """With the cap under the quotes, every execution stays quoted and none was created with an approval."""
    from deeporigin.exceptions import ApprovalError

    with pytest.raises(ApprovalError) as info:
        dock_with(
            client,
            registered_protein,
            unregistered_pocket,
            run,
            candidates_of(8),
            max_cost=1.0,
            cancel_quoted_on_stop=False,
        )

    rows = docking_executions(client, run)
    assert len(rows) == 2
    assert {dto["status"] for dto in rows} == {"Quoted"}, (
        "no execution left its quoted state"
    )
    assert [dto["approveAmount"] for dto in rows] == [-1, -1]
    assert info.value.quoted == pytest.approx(8 * _QUOTE_PER_LIGAND)
    assert info.value.committed == 0.0


def test_dock_cap_stop_cancels_the_quotes_and_keeps_started_at_null_on_mock(
    client, registered_protein, unregistered_pocket, run
) -> None:
    """By default the parked quotes are cancelled; a cancelled quote shows startedAt present and empty."""
    from deeporigin.exceptions import ApprovalError

    with pytest.raises(ApprovalError):
        dock_with(
            client,
            registered_protein,
            unregistered_pocket,
            run,
            candidates_of(8),
            max_cost=1.0,
        )

    rows = docking_executions(client, run)
    assert {dto["status"] for dto in rows} == {"Cancelled"}
    assert all("startedAt" in dto and dto["startedAt"] is None for dto in rows)
    assert (
        CostLedger.from_executions(
            list_run_executions(client, run_id=run[0], project_id=run[1]), 10.0
        ).committed
        == 0.0
    )


def test_dock_partial_failure_and_gap_redock_on_mock(
    client, registered_protein, unregistered_pocket, run, mock_faults: MockFaults
) -> None:
    """A run that fails part of the way keeps its poses; the ligands without one are docked again."""
    mock_faults.docking_fail_execution_after = 2
    candidates = candidates_of(4)

    outcome = dock_with(
        client,
        registered_protein,
        unregistered_pocket,
        run,
        candidates,
        settings=DockingSettings(shard_size=4, max_gap_rounds=2),
    )

    rows = docking_executions(client, run)
    assert [len(ligands_of(dto)) for dto in rows] == [4, 2]
    assert {dto["status"] for dto in rows} == {"Failed"}
    assert (outcome.table["dock_status"] == "scored").all()
    assert list(outcome.table["dock_round"]) == [0, 0, 1, 1]
    assert outcome.stages[0].notes[0] == "rounds:2"


def test_dock_ligands_that_never_get_a_pose_end_failed_on_mock(
    client, registered_protein, unregistered_pocket, run, mock_faults: MockFaults
) -> None:
    """A ligand the tool cannot dock is docked again once and then reported failed, with a reason."""
    candidates = candidates_of(4)
    mock_faults.docking_fail_ligands = {candidates.loc[1, "ligand_id"]}

    outcome = dock_with(
        client,
        registered_protein,
        unregistered_pocket,
        run,
        candidates,
        settings=DockingSettings(shard_size=4, max_gap_rounds=1),
    )

    assert list(outcome.table["dock_status"]) == [
        "scored",
        "failed",
        "scored",
        "scored",
    ]
    assert outcome.table.loc[1, "dock_reason"] == "no_pose"
    assert outcome.has_gaps
    assert len(outcome.dropped) == 1
    assert len(docking_executions(client, run)) == 2


def test_dock_free_docked_ligand_keeps_its_flag_on_mock(
    client, registered_protein, unregistered_pocket, run, mock_faults: MockFaults
) -> None:
    """A pose the tool docked without the constraint is scored, flagged and counted."""
    candidates = candidates_of(4)
    mock_faults.docking_free_dock_ligands = {candidates.loc[2, "ligand_id"]}

    outcome = dock_with(
        client, registered_protein, unregistered_pocket, run, candidates
    )

    assert list(outcome.table["dock_constrained"].astype(bool)) == [
        True,
        True,
        False,
        True,
    ]
    assert outcome.free_docked == 1
    assert (outcome.table["dock_status"] == "scored").all()


def test_dock_resume_after_interruption_on_mock(
    client, registered_protein, unregistered_pocket, run
) -> None:
    """A call stopped between waves is resumed with the same run id: nothing is quoted or paid for twice."""
    candidates = candidates_of(8)
    settings = DockingSettings(shard_size=4, max_parallel_shards=1)

    def stop_before_the_second_wave() -> None:
        confirmed = [
            d for d in docking_executions(client, run) if d["status"] != "Quoted"
        ]
        if confirmed:
            raise RuntimeError("the first call ends here")

    with pytest.raises(RuntimeError):
        dock_with(
            client,
            registered_protein,
            unregistered_pocket,
            run,
            candidates,
            settings=settings,
            token_check=stop_before_the_second_wave,
            max_cost=1.6,
        )
    first = docking_executions(client, run)
    assert [dto["status"] for dto in first].count("Completed") == 1

    outcome = dock_with(
        client,
        registered_protein,
        unregistered_pocket,
        run,
        candidates,
        settings=settings,
        max_cost=1.6,
    )

    rows = docking_executions(client, run)
    live = [dto for dto in rows if dto["status"] != "Cancelled"]
    assert len(live) == 2, "each shard exists once"
    assert {dto["status"] for dto in live} == {"Completed"}
    assert outcome.committed_cost == pytest.approx(8 * _QUOTE_PER_LIGAND)
    assert (outcome.table["dock_status"] == "scored").all()


def test_second_driver_adopts_the_first_drivers_quotes_and_confirms_each_shard_once_on_mock(
    client, registered_protein, unregistered_pocket, run
) -> None:
    """A second call adopts the quotes the first one left behind, and each shard is confirmed once."""
    candidates = candidates_of(8)

    def stop_at_the_first_confirm() -> None:
        if len(docking_executions(client, run)) == 2:
            raise RuntimeError("the first call stops after quoting")

    with pytest.raises(RuntimeError):
        dock_with(
            client,
            registered_protein,
            unregistered_pocket,
            run,
            candidates,
            token_check=stop_at_the_first_confirm,
            cancel_quoted_on_stop=False,
        )
    quotes = docking_executions(client, run)
    assert {dto["status"] for dto in quotes} == {"Quoted"}

    outcome = dock_with(
        client, registered_protein, unregistered_pocket, run, candidates
    )

    rows = docking_executions(client, run)
    assert [dto["executionId"] for dto in rows] == [
        dto["executionId"] for dto in quotes
    ]
    assert {dto["status"] for dto in rows} == {"Completed"}, (
        "adopted and confirmed, once each"
    )
    assert outcome.committed_cost == pytest.approx(8 * _QUOTE_PER_LIGAND), (
        "one set of quotes"
    )
    assert (outcome.table["dock_status"] == "scored").all()


def test_dock_confirm_noop_is_not_treated_as_confirmed_on_mock(
    client, registered_protein, unregistered_pocket, run, mock_faults: MockFaults
) -> None:
    """A confirm answered 200 with the execution still quoted stops the round; the next call confirms it."""
    mock_faults.docking_confirm_noop_once = True
    candidates = candidates_of(4)

    with pytest.raises(StageError) as info:
        dock_with(client, registered_protein, unregistered_pocket, run, candidates)

    assert "did not take effect" in info.value.user_message
    rows = docking_executions(client, run)
    assert [dto["status"] for dto in rows] == ["Quoted"]

    outcome = dock_with(
        client, registered_protein, unregistered_pocket, run, candidates
    )

    assert [dto["status"] for dto in docking_executions(client, run)] == ["Completed"]
    assert (outcome.table["dock_status"] == "scored").all()


def test_dock_confirm_refused_without_acting_is_sent_again_on_mock(
    client, registered_protein, unregistered_pocket, run, mock_faults: MockFaults
) -> None:
    """A confirm the platform refused once (and did not act on) is read, found quoted, and sent again."""
    mock_faults.docking_confirm_status_once = 503

    outcome = dock_with(
        client, registered_protein, unregistered_pocket, run, candidates_of(4)
    )

    assert (outcome.table["dock_status"] == "scored").all()
    assert [dto["status"] for dto in docking_executions(client, run)] == ["Completed"]


def test_dock_create_timeout_adopts_the_execution_that_landed_on_mock(
    client, registered_protein, unregistered_pocket, run, mock_faults: MockFaults
) -> None:
    """A create answered 504 after it was stored is found by listing: no shard is created twice."""
    mock_faults.docking_create_timeout_once = True

    outcome = dock_with(
        client, registered_protein, unregistered_pocket, run, candidates_of(8)
    )

    assert len(docking_executions(client, run)) == 2
    assert (outcome.table["dock_status"] == "scored").all()


def test_mock_shard_too_large_is_split(
    client, registered_protein, unregistered_pocket, run, mock_faults: MockFaults
) -> None:
    """A shard the mock refuses as too large (HTTP 413) is split in two, and noted."""
    mock_faults.docking_create_413_above = 4
    candidates = candidates_of(8)

    outcome = dock_with(
        client,
        registered_protein,
        unregistered_pocket,
        run,
        candidates,
        settings=DockingSettings(shard_size=8),
    )

    rows = docking_executions(client, run)
    assert sorted(len(ligands_of(dto)) for dto in rows) == [4, 4]
    assert sorted(parse_execution_name(dto["name"])[2] for dto in rows) == [
        "r0-s0-0",
        "r0-s0-1",
    ]
    assert "shard_split:1" in outcome.stages[0].notes
    assert (outcome.table["dock_status"] == "scored").all()


def test_dock_zero_pose_failure_halves_then_stops_on_mock(
    client, registered_protein, unregistered_pocket, run, mock_faults: MockFaults
) -> None:
    """A shard that fails with no pose is tried again at half the size; failing again stops the call."""
    mock_faults.docking_zero_pose_fail = 2

    with pytest.raises(StageError) as info:
        dock_with(
            client,
            registered_protein,
            unregistered_pocket,
            run,
            candidates_of(8),
            settings=DockingSettings(shard_size=8),
        )

    assert "injected fault" in info.value.user_message
    rows = docking_executions(client, run)
    assert sorted(len(ligands_of(dto)) for dto in rows) == [4, 4, 8]


def test_dock_zero_pose_failure_recovers_at_half_size_on_mock(
    client, registered_protein, unregistered_pocket, run, mock_faults: MockFaults
) -> None:
    """When the second try works, every ligand is scored by the smaller shards."""
    mock_faults.docking_zero_pose_fail = 1

    outcome = dock_with(
        client,
        registered_protein,
        unregistered_pocket,
        run,
        candidates_of(8),
        settings=DockingSettings(shard_size=8),
    )

    assert (outcome.table["dock_status"] == "scored").all()
    assert list(outcome.table["dock_round"]) == [1] * 8
    assert "rounds:2" in outcome.stages[0].notes


def test_dock_ingestion_delay_on_mock(
    client, registered_protein, unregistered_pocket, run, mock_faults: MockFaults
) -> None:
    """The poses are read after ingestion finished, not before: a late ingestion is not a gap."""
    mock_faults.docking_ingestion_delay_s = 1.5
    started = time.monotonic()

    outcome = dock_with(
        client, registered_protein, unregistered_pocket, run, candidates_of(4)
    )

    assert time.monotonic() - started >= 1.5
    assert (outcome.table["dock_status"] == "scored").all()
    assert len(docking_executions(client, run)) == 1, "no gap round was started"


def test_dock_ingestion_timeout_modes_on_mock(
    client, registered_protein, unregistered_pocket, run, mock_faults: MockFaults
) -> None:
    """When ingestion is too slow, stop mode raises and read_partial marks the ligands pending."""
    mock_faults.docking_ingestion_delay_s = 30.0
    candidates = candidates_of(4)

    with pytest.raises(StageError) as info:
        dock_with(
            client,
            registered_protein,
            unregistered_pocket,
            run,
            candidates,
            ingestion_timeout=0.3,
        )
    assert "ingestion not finished" in info.value.user_message

    outcome = dock_with(
        client,
        registered_protein,
        unregistered_pocket,
        run,
        candidates,
        ingestion_timeout=0.3,
        on_ingestion_timeout="read_partial",
    )

    assert list(outcome.table["dock_status"]) == ["pending"] * 4
    assert set(outcome.table["dock_reason"]) == {"ingestion_pending"}
    assert not outcome.has_gaps
    assert len(docking_executions(client, run)) == 1, "nothing was docked again"


def test_mock_refuses_to_confirm_an_execution_that_is_not_quoted(
    client, registered_protein, unregistered_pocket, run
) -> None:
    """The mock confirms a docking quote once: a second confirm is refused with HTTP 403."""
    dock_with(client, registered_protein, unregistered_pocket, run, candidates_of(4))
    execution_id = docking_executions(client, run)[0]["executionId"]

    with pytest.raises(DeepOriginException) as info:
        client.executions.confirm(execution_id, retry=False)

    assert info.value.http_status == 403
    assert info.value.response_data == {"detail": "the execution is not quoted"}, (
        "the refusal says it in plain words, with no platform error-code name"
    )
    assert client.executions.get(execution_id)["status"] == "Completed"


def test_dock_stored_inputs_pair_each_ligand_with_its_own_structure_on_mock(
    client, registered_protein, unregistered_pocket, run, mock_faults: MockFaults
) -> None:
    """The platform stores every ligand id next to its own structure, and the reference ligand and pose each as themselves: in split parts and in a gap round too."""
    candidates = candidates_of(8)
    wanted = dict(
        zip(candidates["ligand_id"], candidates["structure_key"], strict=True)
    )
    mock_faults.docking_create_413_above = 4
    mock_faults.docking_fail_ligands = {candidates.loc[1, "ligand_id"]}

    dock_with(
        client,
        registered_protein,
        unregistered_pocket,
        run,
        candidates,
        settings=DockingSettings(shard_size=8, max_gap_rounds=1),
    )

    rows = docking_executions(client, run)
    names = [parse_execution_name(dto["name"])[2] for dto in rows]
    assert "r0-s0-0" in names and "r1-s0" in names, (
        "a shard was split and a gap re-docked"
    )
    stored_pairs = [
        (ligand["id"], ligand["smiles"])
        for dto in rows
        for ligand in dto["userInputs"]["ligands"]
    ]
    assert all(wanted[ligand] == smiles for ligand, smiles in stored_pairs)
    assert {ligand for ligand, _ in stored_pairs} == set(wanted)
    for dto in rows:
        reference = dto["userInputs"]["reference"]
        assert reference["ligand"]["id"] == _REFERENCE_LIGAND_ID
        assert reference["ligand"]["file_path"] == "testing/brd-2.sdf"
        assert reference["pose"]["id"] == "pose-from-docking"
        assert reference["pose"]["file_path"] == "testing/docked-pose.sdf"


def test_mock_recall_after_a_split_adopts_the_parts_and_creates_nothing(
    client, registered_protein, unregistered_pocket, run, mock_faults: MockFaults
) -> None:
    """Calling a finished run again finds the two parts of its split shard, even if the whole shard would now be accepted."""
    mock_faults.docking_create_413_above = 4
    candidates = candidates_of(8)
    settings = DockingSettings(shard_size=8)
    first = dock_with(
        client,
        registered_protein,
        unregistered_pocket,
        run,
        candidates,
        settings=settings,
        max_cost=8 * _QUOTE_PER_LIGAND,
    )
    executions = [dto["executionId"] for dto in docking_executions(client, run)]
    assert len(executions) == 2
    mock_faults.docking_create_413_above = None

    again = dock_with(
        client,
        registered_protein,
        unregistered_pocket,
        run,
        candidates,
        settings=settings,
        max_cost=8 * _QUOTE_PER_LIGAND,
    )

    assert [dto["executionId"] for dto in docking_executions(client, run)] == executions
    assert again.committed_cost == pytest.approx(first.committed_cost)
    pd.testing.assert_frame_equal(first.table, again.table)


def docking_object(
    client: DeepOriginClient,
    protein,
    pocket,
    candidates: pd.DataFrame,
    name: str,
) -> ConstrainedDocking:
    """Return an unstarted docking object for the candidates, as the shards of a run are made."""
    reference_ligand, reference_pose = reference_pair()
    ligands = []
    for ligand_id, structure in zip(
        candidates["ligand_id"], candidates["structure_key"], strict=True
    ):
        ligand = Ligand.from_smiles(structure)
        ligand.id = ligand_id
        ligands.append(ligand)
    return ConstrainedDocking(
        protein=protein,
        pocket=pocket,
        reference_ligand=reference_ligand,
        reference_pose=reference_pose,
        ligands=LigandSet(ligands=ligands),
        client=client,
        name=name,
    )


def test_mock_rejected_create_is_stored_failed_without_a_quote(
    client, registered_protein, unregistered_pocket, run, mock_faults: MockFaults
) -> None:
    """A create the tool's input checks reject is stored Failed before any quote, and answered as a normal create."""
    candidates = candidates_of(4)
    bad_id = candidates.loc[2, "ligand_id"]
    mock_faults.docking_preflight_reject_ligands = {bad_id}
    name = execution_name(run[0], EXECUTION_STEP_DOCK, "r0-s0", {"ligands": "x"})
    docking = docking_object(
        client, registered_protein, unregistered_pocket, candidates, name
    )

    docking.start(quote=True)

    stored = client.executions.get(docking.id)
    assert stored["status"] == "Failed"
    assert stored["approveAmount"] == -1
    assert not stored.get("quotationResult"), "it was never quoted"
    reason = stored["statusReason"]
    assert is_create_rejection(reason)
    assert reason["code"] == "SubmissionFailed"
    assert rejection_check_names(reason) == ["ligand_pdbqt_unsupported_elements"]
    problem = reason["detail"][0]
    assert set(problem) == {"type", "title", "status", "detail", "check_name"}
    assert problem["title"] == "Ligand Pdbqt Unsupported Elements"
    assert problem["status"] == 422
    assert bad_id not in problem["detail"], "the message does not name the ligand"
    assert reason["message"] == problem["detail"]
    rows = list_run_executions(client, run_id=run[0], project_id=run[1])
    assert CostLedger.from_executions(rows, 10.0).committed == 0.0


def test_mock_rejection_follows_the_listed_ligands_and_the_smiles_too(
    client, registered_protein, unregistered_pocket, run, mock_faults: MockFaults
) -> None:
    """Only a create that includes a listed ligand (by id or by SMILES) is rejected; the others are quoted."""
    candidates = candidates_of(4)
    mock_faults.docking_preflight_reject_ligands = {candidates.loc[3, "structure_key"]}
    clean = candidates.iloc[:3]
    docked = docking_object(
        client, registered_protein, unregistered_pocket, clean, "clean-three"
    )
    rejected = docking_object(
        client, registered_protein, unregistered_pocket, candidates, "all-four"
    )

    docked.start(quote=True)
    rejected.start(quote=True)

    assert client.executions.get(docked.id)["status"] == "Quoted"
    assert client.executions.get(rejected.id)["status"] == "Failed"
    mock_faults.reset()
    again = docking_object(
        client, registered_protein, unregistered_pocket, candidates, "all-four-again"
    )
    again.start(quote=True)
    assert client.executions.get(again.id)["status"] == "Quoted", "faults reset"


def test_mock_pocket_rejection_names_a_check_that_is_not_about_a_ligand(
    client, registered_protein, unregistered_pocket, run, mock_faults: MockFaults
) -> None:
    """The second variant rejects every create with a pocket problem that splitting cannot help."""
    mock_faults.docking_preflight_reject_pocket = True
    docking = docking_object(
        client, registered_protein, unregistered_pocket, candidates_of(4), "any-four"
    )

    docking.start(quote=True)

    reason = client.executions.get(docking.id)["statusReason"]
    assert rejection_check_names(reason) == ["input_entity_resolution"]
    assert reason["detail"][0]["detail"].startswith("Failed to resolve pocket")


def test_create_time_rejection_isolates_the_offender_on_mock(
    client, registered_protein, unregistered_pocket, run, mock_faults: MockFaults
) -> None:
    """One ligand the tool rejects is found by splitting, the other seven are docked and nothing is paid for the rest."""
    candidates = candidates_of(8)
    bad_id = candidates.loc[5, "ligand_id"]
    mock_faults.docking_preflight_reject_ligands = {bad_id}

    outcome = dock_with(
        client,
        registered_protein,
        unregistered_pocket,
        run,
        candidates,
        settings=DockingSettings(shard_size=8, max_rejected_fraction=0.2),
    )

    statuses = list(outcome.table["dock_status"])
    assert statuses == ["scored"] * 5 + ["failed"] + ["scored"] * 2
    assert outcome.table.loc[5, "dock_reason"] == "dock_preflight_rejected"
    assert outcome.table["pose_score"].drop(5).between(5.0, 15.0).all()
    rows = docking_executions(client, run)
    rejected = [dto for dto in rows if dto["status"] == "Failed"]
    assert len(rejected) == 4, "the shard and the halves that held the ligand"
    assert all(is_create_rejection(dto["statusReason"]) for dto in rejected)
    assert all(not dto.get("quotationResult") for dto in rejected)
    docked = [dto for dto in rows if dto["status"] != "Failed"]
    assert sorted(len(ligands_of(dto)) for dto in docked) == [1, 2, 4]
    assert bad_id not in {ligand for dto in docked for ligand in ligands_of(dto)}
    assert outcome.committed_cost == pytest.approx(7 * _QUOTE_PER_LIGAND)
    stage = outcome.stages[0]
    assert (stage.n_in, stage.n_out, stage.n_failed) == (8, 7, 1)
    assert stage.reasons == {"dock_preflight_rejected": 1}
    assert "rejected_check:ligand_pdbqt_unsupported_elements=1" in stage.notes
    assert outcome.has_gaps


def test_a_ligand_blocked_only_when_alone_is_set_aside_on_mock(
    client, registered_protein, unregistered_pocket, run, mock_faults: MockFaults
) -> None:
    """A ligand the tool skips in a batch and rejects alone is quarantined in the gap round, after the first round was paid for."""
    candidates = candidates_of(8)
    skipped = candidates.loc[4, "ligand_id"]
    mock_faults.docking_preflight_skip_ligands = {skipped}

    outcome = dock_with(
        client,
        registered_protein,
        unregistered_pocket,
        run,
        candidates,
        settings=DockingSettings(
            shard_size=8, max_gap_rounds=1, max_rejected_fraction=0.2
        ),
    )

    statuses = list(outcome.table["dock_status"])
    assert statuses == ["scored"] * 4 + ["failed"] + ["scored"] * 3
    assert outcome.table.loc[4, "dock_reason"] == "dock_preflight_rejected"
    assert "rejected_check:ligand_disconnected=1" in outcome.stages[0].notes
    assert outcome.committed_cost == pytest.approx(8 * _QUOTE_PER_LIGAND), (
        "the first round is paid for once, and the gap round's create is not quoted"
    )
    detail = outcome.dropped.iloc[0]["detail"]
    assert "ligand_disconnected" in detail


def test_global_rejection_stops_on_mock(
    client, registered_protein, unregistered_pocket, run, mock_faults: MockFaults
) -> None:
    """A rejection that names the pocket stops the call after one create, with nothing confirmed or spent."""
    mock_faults.docking_preflight_reject_pocket = True

    with pytest.raises(StageError) as stopped:
        dock_with(
            client,
            registered_protein,
            unregistered_pocket,
            run,
            candidates_of(8),
            settings=DockingSettings(shard_size=8),
        )

    assert "not specific to single ligands" in stopped.value.user_message
    assert "Failed to resolve pocket" in stopped.value.user_message
    rows = docking_executions(client, run)
    assert len(rows) == 1
    assert rows[0]["status"] == "Failed"
    assert rows[0]["executionId"] in stopped.value.user_message


def test_isolation_is_found_again_without_new_creates_on_mock(
    client, registered_protein, unregistered_pocket, run, mock_faults: MockFaults
) -> None:
    """Calling again with the same run finds the stored rejections by name: nothing is created or confirmed again."""
    candidates = candidates_of(8)
    mock_faults.docking_preflight_reject_ligands = {candidates.loc[2, "ligand_id"]}
    settings = DockingSettings(shard_size=8, max_rejected_fraction=0.2)
    first = dock_with(
        client,
        registered_protein,
        unregistered_pocket,
        run,
        candidates,
        settings=settings,
    )
    before = {dto["executionId"] for dto in docking_executions(client, run)}

    again = dock_with(
        client,
        registered_protein,
        unregistered_pocket,
        run,
        candidates,
        settings=settings,
    )

    assert {dto["executionId"] for dto in docking_executions(client, run)} == before
    pd.testing.assert_frame_equal(first.table, again.table)


def test_mock_resume_with_a_smaller_shard_size_after_a_split_pays_nothing_twice(
    client, registered_protein, unregistered_pocket, run, mock_faults: MockFaults
) -> None:
    """Shards of 4 are the parts that 413 made of shards of 8: they are adopted, not docked again."""
    mock_faults.docking_create_413_above = 4
    candidates = candidates_of(24)
    first = dock_with(
        client,
        registered_protein,
        unregistered_pocket,
        run,
        candidates,
        settings=DockingSettings(shard_size=8),
        max_cost=24 * _QUOTE_PER_LIGAND,
    )
    executions = [dto["executionId"] for dto in docking_executions(client, run)]
    assert len(executions) == 6
    committed = first.committed_cost
    assert committed == pytest.approx(24 * _QUOTE_PER_LIGAND)

    again = dock_with(
        client,
        registered_protein,
        unregistered_pocket,
        run,
        candidates,
        settings=DockingSettings(shard_size=4),
        max_cost=24 * _QUOTE_PER_LIGAND,
    )

    assert [dto["executionId"] for dto in docking_executions(client, run)] == executions
    assert again.committed_cost == pytest.approx(committed)
    assert list(again.table["pose_score"]) == list(first.table["pose_score"])
    assert (again.table["dock_status"] == "scored").all()


def test_mock_resume_with_a_shard_size_that_matches_no_part_is_refused_before_any_create(
    client, registered_protein, unregistered_pocket, run, mock_faults: MockFaults
) -> None:
    """Shards of 6 would dock ligands that parts of 4 paid for: refused, nothing created."""
    mock_faults.docking_create_413_above = 4
    candidates = candidates_of(24)
    dock_with(
        client,
        registered_protein,
        unregistered_pocket,
        run,
        candidates,
        settings=DockingSettings(shard_size=8),
        max_cost=24 * _QUOTE_PER_LIGAND,
    )
    executions = [dto["executionId"] for dto in docking_executions(client, run)]

    with pytest.raises(RunMismatchError, match="paid docking execution"):
        dock_with(
            client,
            registered_protein,
            unregistered_pocket,
            run,
            candidates,
            settings=DockingSettings(shard_size=6),
            max_cost=1000.0,
        )

    assert [dto["executionId"] for dto in docking_executions(client, run)] == executions


def test_mock_going_back_to_a_layout_whose_quotes_were_cancelled_is_refused_after_another_layout_paid(
    client, registered_protein, unregistered_pocket, run
) -> None:
    """Shards of 8 whose quotes were all cancelled do not excuse a second payment once shards of 4 were paid.

    The first call stops on the cap and cancels its quotes, so every execution
    of the shards of 8 is a dead attempt and the shards of 4 may be created and
    paid. A third call with the shards of 8 again finds nothing to adopt under
    its own inputs and a paid execution at the same positions under the other
    ones: it is refused before anything is created, instead of docking the same
    sixteen ligands once more.
    """
    candidates = candidates_of(16)
    with pytest.raises(ApprovalError):
        dock_with(
            client,
            registered_protein,
            unregistered_pocket,
            run,
            candidates,
            settings=DockingSettings(shard_size=8),
            max_cost=0.1,
        )
    assert {dto["status"] for dto in docking_executions(client, run)} == {"Cancelled"}
    paid = dock_with(
        client,
        registered_protein,
        unregistered_pocket,
        run,
        candidates,
        settings=DockingSettings(shard_size=4),
        max_cost=1000.0,
    )
    assert paid.committed_cost == pytest.approx(16 * _QUOTE_PER_LIGAND)
    executions = [dto["executionId"] for dto in docking_executions(client, run)]

    with pytest.raises(RunMismatchError):
        dock_with(
            client,
            registered_protein,
            unregistered_pocket,
            run,
            candidates,
            settings=DockingSettings(shard_size=8),
            max_cost=1000.0,
        )

    assert [dto["executionId"] for dto in docking_executions(client, run)] == executions
    assert {dto["status"] for dto in docking_executions(client, run)} == {
        "Cancelled",
        "Completed",
    }


def test_mock_a_refused_round_keeps_the_scores_of_the_shard_that_is_already_paid(
    client, registered_protein, unregistered_pocket, run
) -> None:
    """Four ligands are docked and paid; adding eight more under a cap that cannot hold them stops the call.

    The partial table of the stop shows the four with the scores the platform
    holds, and only the eight that were not docked as skipped.
    """
    ids = new_ligand_ids(12)
    first = dock_with(
        client,
        registered_protein,
        unregistered_pocket,
        run,
        candidates_of(4, ids[:4]),
        max_cost=10.0,
    )
    paid = first.committed_cost
    assert paid == pytest.approx(4 * _QUOTE_PER_LIGAND)

    with pytest.raises(ApprovalError) as caught:
        dock_with(
            client,
            registered_protein,
            unregistered_pocket,
            run,
            candidates_of(12, ids),
            max_cost=paid + 4 * _QUOTE_PER_LIGAND,
        )

    table = caught.value.outcome.table
    assert list(table["dock_status"]) == ["scored"] * 4 + ["skipped"] * 8
    assert list(table["pose_score"].iloc[:4]) == list(first.table["pose_score"])
    assert table["pose_score"].iloc[4:].isna().all()
    assert len(docking_executions(client, run)) == 1 + 2, (
        "one paid, two cancelled quotes"
    )


def hide_docking_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the platform's execution listing leave out every docking execution.

    The count it reports follows the rows it shows, so the listing is blind, not
    short. A read of one execution by id still finds it.
    """
    real = Executions.list

    def blind(self, **kwargs):
        response = real(self, **kwargs)
        data = [d for d in response["data"] if ":dock:" not in str(d.get("name", ""))]
        return {**response, "data": data, "count": len(data)}

    monkeypatch.setattr(Executions, "list", blind)


def test_a_listing_blind_to_docking_rows_confirms_nothing_on_mock(
    client, registered_protein, unregistered_pocket, run, monkeypatch
) -> None:
    """Rows the listing does not show cannot be counted, so the cap would protect nothing.

    The call stops after quoting, before any confirm, and cancels its quotes.
    """
    hide_docking_rows(monkeypatch)

    with pytest.raises(StageError, match="does not show"):
        dock_with(
            client,
            registered_protein,
            unregistered_pocket,
            run,
            candidates_of(8),
            max_cost=1.7,
        )

    monkeypatch.undo()
    rows = docking_executions(client, run)
    assert len(rows) == 2
    assert {dto["status"] for dto in rows} == {"Cancelled"}
    assert all(dto["startedAt"] is None for dto in rows)


def test_a_paid_run_called_again_under_a_blind_listing_spends_nothing_on_mock(
    client, registered_protein, unregistered_pocket, run, monkeypatch
) -> None:
    """A finished run that is called again while its docking rows are hidden is not docked again."""
    candidates = candidates_of(8)
    first = dock_with(
        client, registered_protein, unregistered_pocket, run, candidates, max_cost=1.7
    )
    assert first.committed_cost == pytest.approx(8 * _QUOTE_PER_LIGAND)
    hide_docking_rows(monkeypatch)

    with pytest.raises(StageError, match="does not show"):
        dock_with(
            client,
            registered_protein,
            unregistered_pocket,
            run,
            candidates,
            max_cost=1.7,
        )

    monkeypatch.undo()
    rows = docking_executions(client, run)
    paid = [dto for dto in rows if dto["status"] == "Completed"]
    assert len(paid) == 2, "the two shards of the first call are the only ones that ran"
    assert {dto["status"] for dto in rows} == {"Completed", "Cancelled"}
