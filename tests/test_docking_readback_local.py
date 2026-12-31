"""Mock-server tests for reading docking scores back by ligand and for the mock's docking results."""

from __future__ import annotations

from pathlib import Path
import uuid

import pandas as pd
import pytest

from deeporigin.drug_discovery import BRD_DATA_DIR, ConstrainedDocking, Ligand, Protein
from deeporigin.drug_discovery.sharded_docking import read_scores
from deeporigin.drug_discovery.structures.ligand import LigandSet
from deeporigin.platform import DeepOriginClient
from deeporigin.platform.executions import quotation_total
from tests.ligand_registration_helpers import new_project_id, new_run_id, run_client
from tests.mock_server.faults import MockFaults

_REFERENCE_LIGAND_ID = "brd-2"
_QUOTE_PER_LIGAND = 0.2
_SCORE_LOW, _SCORE_HIGH = 5.0, 15.0
_WAIT = {"poll_interval": 0.05, "timeout": 60.0}
_PROTEIN_REMOTE_PATH = "testing/brd.pdb"


@pytest.fixture()
def client() -> DeepOriginClient:
    """Return a client of the local mock server, in a project of its own.

    It replaces the shared ``client`` fixture for this module on purpose: these
    tests confirm docking executions, so they must never reach a live platform,
    whatever ``--env`` says.
    """
    return run_client(new_run_id(), new_project_id())


@pytest.fixture()
def registered_protein(client: DeepOriginClient) -> Protein:
    """Register the test protein with the mock platform and return it."""
    protein = Protein.from_file(BRD_DATA_DIR / "brd.pdb")
    protein.remove_water()
    protein.sync(client=client, remote_path=_PROTEIN_REMOTE_PATH)
    return protein


def new_ligand_ids(n: int) -> list[str]:
    """Return ``n`` ligand ids no other test uses (the mock store is shared)."""
    tag = uuid.uuid4().hex[:8]
    return [f"lig-{tag}-{i}" for i in range(n)]


def docking_for(
    client: DeepOriginClient, protein, pocket, ligand_ids: list[str]
) -> ConstrainedDocking:
    """Return a constrained docking of SMILES-only ligands that already have ids."""
    reference_ligand = Ligand.from_sdf(BRD_DATA_DIR / "brd-2.sdf")
    reference_ligand.remote_path = "testing/brd-2.sdf"
    reference_ligand.id = _REFERENCE_LIGAND_ID
    reference_pose = Ligand.from_sdf(BRD_DATA_DIR / "brd-2.sdf")
    reference_pose.remote_path = "testing/docked-pose.sdf"
    reference_pose.id = _REFERENCE_LIGAND_ID
    reference_pose.properties["pose_result_id"] = "pose-from-docking"
    ligands = []
    for ligand_id in ligand_ids:
        ligand = Ligand.from_smiles("CCO")
        ligand.id = ligand_id
        ligands.append(ligand)
    return ConstrainedDocking(
        protein=protein,
        pocket=pocket,
        reference_ligand=reference_ligand,
        reference_pose=reference_pose,
        ligands=LigandSet(ligands=ligands),
        client=client,
    )


def quote(client: DeepOriginClient, protein, pocket, ligand_ids: list[str]) -> str:
    """Create a quote-only docking execution and return its id."""
    docking = docking_for(client, protein, pocket, ligand_ids)
    docking.start(quote=True)
    assert docking.id is not None
    return docking.id


def dock(client: DeepOriginClient, protein, pocket, ligand_ids: list[str]) -> str:
    """Quote, confirm and wait for one docking execution, and return its id."""
    execution_id = quote(client, protein, pocket, ligand_ids)
    assert client.executions.get(execution_id)["status"] == "Quoted"
    client.executions.confirm(execution_id, retry=False)
    client.executions.wait([execution_id], **_WAIT)
    client.executions.wait_for_ingestion(execution_id, timeout=60)
    return execution_id


def read(
    client: DeepOriginClient, protein, ligand_ids: list[str], execution_ids: list[str]
) -> pd.DataFrame:
    """Read the scores of ``ligand_ids`` from ``execution_ids`` for the test protein."""
    return read_scores(
        client,
        ligand_ids=ligand_ids,
        execution_ids=execution_ids,
        protein_id=protein.id,
    )


def test_read_scores_on_mock_one_row_per_ligand(
    client, registered_protein, unregistered_pocket
) -> None:
    """Two executions of different ligand sets: each ligand's score is bound by its id."""
    first, second = new_ligand_ids(3), new_ligand_ids(2)
    run_a = dock(client, registered_protein, unregistered_pocket, first)
    run_b = dock(client, registered_protein, unregistered_pocket, second)

    frame = read(client, registered_protein, first + second, [run_a, run_b])

    assert list(frame["ligand_id"]) == first + second
    owner = dict(zip(frame["ligand_id"], frame["compute_job_id"], strict=True))
    assert {ligand: owner[ligand] for ligand in first} == dict.fromkeys(first, run_a)
    assert {ligand: owner[ligand] for ligand in second} == dict.fromkeys(second, run_b)
    assert frame["pose_score"].between(_SCORE_LOW, _SCORE_HIGH).all()
    assert frame["pose_score"].nunique() == 5, "the score depends on the ligand"
    assert frame["constrained"].astype(bool).all()
    assert frame["pose_id"].notna().all()
    assert (frame["tool_version"].astype(str).str.len() > 0).all()


def test_read_scores_on_mock_picks_the_best_of_two_poses(
    client, registered_protein, unregistered_pocket
) -> None:
    """Each ligand has a best pose and a worse one; the read returns the best."""
    ligands = new_ligand_ids(2)
    run = dock(client, registered_protein, unregistered_pocket, ligands)

    rows = client.results.get(
        filter_dict={"compute_job_id": {"eq": run}, "ligand_id": {"in": ligands}},
        result_type="pose",
        limit=None,
        page_size=1000,
    )["data"]
    frame = read(client, registered_protein, ligands, [run])

    by_ligand: dict[str, list[dict]] = {}
    for row in rows:
        by_ligand.setdefault(row["data"]["ligand_id"], []).append(row["data"])
    assert {ligand: len(poses) for ligand, poses in by_ligand.items()} == dict.fromkeys(
        ligands, 2
    )
    for ligand in ligands:
        best, other = sorted(
            by_ligand[ligand], key=lambda pose: pose["pose_score"], reverse=True
        )
        assert best["best_pose"] is True
        assert other["best_pose"] is False
        assert best["binding_energy"] < other["binding_energy"], "lower is better"
        chosen = frame.set_index("ligand_id").loc[ligand, "pose_score"]
        assert chosen == best["pose_score"]


def test_read_scores_on_mock_ignores_other_executions(
    client, registered_protein, unregistered_pocket
) -> None:
    """A ligand that another execution docked too is read from the run's own execution only."""
    ligands = new_ligand_ids(2)
    own = dock(client, registered_protein, unregistered_pocket, ligands)
    foreign = dock(client, registered_protein, unregistered_pocket, ligands[:1])

    only_own = read(client, registered_protein, ligands, [own])
    only_foreign = read(client, registered_protein, ligands, [foreign])
    both = read(client, registered_protein, ligands, [own, foreign])

    assert set(only_own["compute_job_id"]) == {own}
    assert list(only_foreign["ligand_id"]) == ligands[:1]
    assert set(only_foreign["compute_job_id"]) == {foreign}
    assert len(both) == 2


def test_read_scores_on_mock_marks_free_docked_ligands(
    client, registered_protein, unregistered_pocket, mock_faults: MockFaults
) -> None:
    """A ligand the tool docked without the constraint is read with ``constrained`` false."""
    ligands = new_ligand_ids(3)
    mock_faults.docking_free_dock_ligands = {ligands[1]}
    run = dock(client, registered_protein, unregistered_pocket, ligands)

    frame = read(client, registered_protein, ligands, [run]).set_index("ligand_id")

    assert [bool(frame.loc[ligand, "constrained"]) for ligand in ligands] == [
        True,
        False,
        True,
    ]


def test_mock_failed_ligands_have_no_poses(
    client, registered_protein, unregistered_pocket, mock_faults: MockFaults
) -> None:
    """A ligand the run could not dock has no row at all, and reads as unscored."""
    ligands = new_ligand_ids(3)
    mock_faults.docking_fail_ligands = {ligands[1]}
    run = dock(client, registered_protein, unregistered_pocket, ligands)

    frame = read(client, registered_protein, ligands, [run])
    rows = client.results.get(
        filter_dict={"compute_job_id": {"eq": run}, "ligand_id": {"eq": ligands[1]}},
        result_type="pose",
        limit=None,
    )["data"]

    assert list(frame["ligand_id"]) == [ligands[0], ligands[2]]
    assert rows == [], "a read that names its ligand never falls back to fixture rows"
    assert client.executions.get(run)["status"] == "Completed"


def test_mock_failed_execution_keeps_the_poses_it_published(
    client, registered_protein, unregistered_pocket, mock_faults: MockFaults
) -> None:
    """A run that fails part of the way keeps the scores it published; the rest are gaps."""
    ligands = new_ligand_ids(4)
    mock_faults.docking_fail_execution_after = 2
    run = dock(client, registered_protein, unregistered_pocket, ligands)

    frame = read(client, registered_protein, ligands, [run])
    execution = client.executions.get(run)

    assert execution["status"] == "Failed"
    assert execution["statusReason"]
    assert list(frame["ligand_id"]) == ligands[:2]


def test_mock_quote_scales_with_ligand_count(
    client, registered_protein, unregistered_pocket, mock_faults: MockFaults
) -> None:
    """The quote is the price of one ligand times the number of ligands."""
    totals = {}
    for n in (1, 3, 10):
        execution_id = quote(
            client, registered_protein, unregistered_pocket, new_ligand_ids(n)
        )
        dto = client.executions.get(execution_id)
        assert dto["status"] == "Quoted"
        totals[n] = quotation_total(dto)
        assert dto["quotationResult"]["successfulQuotations"][0]["qty"] == n

    assert totals[1] == pytest.approx(_QUOTE_PER_LIGAND), (
        "one ligand equals the fixture"
    )
    assert totals[3] == pytest.approx(3 * _QUOTE_PER_LIGAND)
    assert totals[10] == pytest.approx(10 * _QUOTE_PER_LIGAND)

    mock_faults.docking_price_per_ligand = 1.5
    execution_id = quote(
        client, registered_protein, unregistered_pocket, new_ligand_ids(4)
    )
    assert quotation_total(client.executions.get(execution_id)) == pytest.approx(6.0)


def test_mock_quoted_shard_publishes_nothing_until_it_is_confirmed(
    client, registered_protein, unregistered_pocket
) -> None:
    """A parked quote has no poses; the poses appear once the shard has run."""
    ligands = new_ligand_ids(2)
    execution_id = quote(client, registered_protein, unregistered_pocket, ligands)

    assert read(client, registered_protein, ligands, [execution_id]).empty

    client.executions.confirm(execution_id, retry=False)
    client.executions.wait([execution_id], **_WAIT)
    client.executions.wait_for_ingestion(execution_id, timeout=60)

    assert (
        list(read(client, registered_protein, ligands, [execution_id])["ligand_id"])
        == ligands
    )


def test_mock_poses_are_not_readable_until_they_are_ingested(
    client, registered_protein, unregistered_pocket
) -> None:
    """A run that has just finished has no readable rows until the results are ingested."""
    ligands = new_ligand_ids(2)
    execution_id = quote(client, registered_protein, unregistered_pocket, ligands)
    client.executions.confirm(execution_id, retry=False)
    client.executions.wait([execution_id], **_WAIT)

    before = read(client, registered_protein, ligands, [execution_id])
    client.executions.wait_for_ingestion(execution_id, timeout=60)
    after = read(client, registered_protein, ligands, [execution_id])

    assert before.empty, "a read before the results are ingested finds nothing"
    assert list(after["ligand_id"]) == ligands


def test_mock_every_pose_names_a_file_of_its_own(
    client, registered_protein, unregistered_pocket, tmp_path
) -> None:
    """Each pose row carries its own file, which the mock serves, so a mis-keyed read shows up."""
    ligands = new_ligand_ids(3)
    first = dock(client, registered_protein, unregistered_pocket, ligands)
    second = dock(client, registered_protein, unregistered_pocket, ligands)

    def pose_files(run: str) -> list[str]:
        rows = client.results.get(
            filter_dict={"compute_job_id": {"eq": run}, "ligand_id": {"in": ligands}},
            result_type="pose",
            limit=None,
            page_size=1000,
        )["data"]
        return [row["data"]["file_path"] for row in rows]

    paths = pose_files(first)
    assert len(paths) == 2 * len(ligands)
    assert len(set(paths)) == len(paths), "one file per pose, not one for all of them"
    assert not set(paths) & set(pose_files(second)), (
        "a ligand docked again in another execution gets another file"
    )
    for index, path in enumerate(paths):
        local = client.files.download(path, local_path=tmp_path / f"{index}.sdf")
        assert Path(local).read_bytes(), "the mock serves the file the row names"


def test_mock_reference_pose_row_is_not_scored(
    client, registered_protein, unregistered_pocket
) -> None:
    """A run also publishes the reference pose, which has no pose score and is never read as one."""
    ligands = new_ligand_ids(2)
    run = dock(client, registered_protein, unregistered_pocket, ligands)

    rows = client.results.get(
        filter_dict={"compute_job_id": {"eq": run}},
        result_type="pose",
        limit=None,
        page_size=1000,
    )["data"]
    frame = read(client, registered_protein, [*ligands, _REFERENCE_LIGAND_ID], [run])

    unscored = [row for row in rows if "pose_score" not in row["data"]]
    assert len(unscored) == 1
    assert unscored[0]["data"]["ligand_id"] == _REFERENCE_LIGAND_ID
    assert len(rows) == 2 * len(ligands) + 1
    assert list(frame["ligand_id"]) == ligands


def test_mock_result_search_pages_and_clamps_like_the_platform(
    client, registered_protein, unregistered_pocket
) -> None:
    """Cursor paging returns every row once, whatever the page size asked for."""
    ligands = new_ligand_ids(3)
    run = dock(client, registered_protein, unregistered_pocket, ligands)
    expected = 2 * len(ligands) + 1

    small_pages = client.results.get(
        filter_dict={"compute_job_id": {"eq": run}},
        result_type="pose",
        limit=None,
        page_size=2,
    )["data"]
    huge_page = client.post_json(
        f"/data-platform/{client.org_key}/result-explorer/search",
        body={
            "filter": {
                "compute_job_id": {"eq": run},
                "result_type": {"eq": "pose"},
            },
            "limit": 5000,
        },
    )

    assert len(small_pages) == expected
    assert len({row["id"] for row in small_pages}) == expected
    assert len(huge_page["data"]) == expected


def test_mock_result_search_filters_by_ligand_execution_protein_and_best_pose(
    client, registered_protein, unregistered_pocket
) -> None:
    """The search honours ``in`` and ``eq`` on ligand, execution and protein, and ``best_pose``."""
    ligands = new_ligand_ids(3)
    run = dock(client, registered_protein, unregistered_pocket, ligands)
    base = {
        "compute_job_id": {"in": [run]},
        "protein_id": {"eq": registered_protein.id},
    }

    def search(**extra: dict) -> list[dict]:
        return client.results.get(
            filter_dict={**base, **extra}, result_type="pose", limit=None
        )["data"]

    assert len(search(ligand_id={"in": ligands[:2]})) == 4
    assert len(search(ligand_id={"eq": ligands[2]})) == 2
    assert len(search(ligand_id={"in": ligands}, best_pose={"eq": True})) == 3
    assert search(ligand_id={"in": ligands}, protein_id={"eq": "another-protein"}) == []
    assert (
        search(ligand_id={"in": ligands}, compute_job_id={"in": ["another-run"]}) == []
    )
    assert search(ligand_id={"in": ["no-such-ligand"]}) == []


def test_mock_result_search_keeps_the_fixture_fallback_for_reads_without_a_ligand(
    client, registered_protein, unregistered_pocket
) -> None:
    """Only a read that names its ligands is exact; one that does not still gets fixture rows."""
    execution_id = quote(
        client, registered_protein, unregistered_pocket, new_ligand_ids(2)
    )

    without_ligand = client.results.get(
        filter_dict={"compute_job_id": {"eq": execution_id}},
        result_type="pose",
        limit=None,
    )["data"]
    # The ligand id of the recorded fixture poses: a read naming it must still be
    # exact, and find nothing for an execution that published nothing.
    with_ligand = client.results.get(
        filter_dict={
            "compute_job_id": {"eq": execution_id},
            "ligand_id": {"in": [_REFERENCE_LIGAND_ID]},
        },
        result_type="pose",
        limit=None,
    )["data"]

    assert without_ligand, "the fallback of earlier tests is unchanged"
    assert with_ligand == []


def test_mock_result_search_clamps_a_page_to_1000_rows(
    client, registered_protein, unregistered_pocket
) -> None:
    """A page holds at most 1,000 rows, however many are asked for, and the cursor goes on."""
    ligands = new_ligand_ids(501)
    run = dock(client, registered_protein, unregistered_pocket, ligands)
    url = f"/data-platform/{client.org_key}/result-explorer/search"
    base = {"compute_job_id": {"eq": run}, "result_type": {"eq": "pose"}}

    first = client.post_json(url, body={"filter": base, "limit": 5000})
    second = client.post_json(
        url,
        body={
            "filter": base,
            "limit": 5000,
            "cursor": first["meta"]["nextCursor"],
        },
    )
    single = client.post_json(url, body={"filter": base, "limit": 0})

    assert len(first["data"]) == 1000
    assert len(second["data"]) == 2 * 501 + 1 - 1000
    assert "nextCursor" not in second["meta"]
    assert len(single["data"]) == 1, "a page is at least one row"


def test_mock_sync_single_ligand_run_publishes_rows_for_its_ligand(
    client, registered_protein, unregistered_pocket
) -> None:
    """A run of one ligand published through the synchronous path also carries that ligand's id."""
    ligand_id = new_ligand_ids(1)[0]
    docking = docking_for(client, registered_protein, unregistered_pocket, [ligand_id])

    poses = docking.run()

    frame = read(client, registered_protein, [ligand_id], [docking.id])
    assert poses is not None
    assert {pose.ligand_id for pose in poses} == {ligand_id}
    assert list(frame["ligand_id"]) == [ligand_id]
