"""Cross-project writes and runs are refused, against the mock server."""

from __future__ import annotations

import itertools
import uuid

import pytest

from deeporigin import projects
from deeporigin.drug_discovery import Admet, Molprops, SecondaryPharmacology
from deeporigin.drug_discovery.docking_common import _pose_record_to_row
from deeporigin.drug_discovery.execution import Execution
from deeporigin.drug_discovery.ligand_results import resolve_client
from deeporigin.drug_discovery.structures.ligand import Ligand, LigandSet
from deeporigin.drug_discovery.structures.pose import Pose, PoseSet
from deeporigin.drug_discovery.structures.prepared_system import PreparedSystem
from deeporigin.drug_discovery.structures.protein import Protein
from deeporigin.exceptions import DeepOriginException
from deeporigin.platform.client import DeepOriginClient
from deeporigin.platform.project_scope import require_same_project

_REFUSED = "Cross-project action refused|This would act on data from project"


@pytest.fixture
def home(client: DeepOriginClient):
    """A client with its own selection, on a fresh project."""
    selected = client.project_id
    mine = DeepOriginClient.from_local(_session=uuid.uuid4().hex)
    mine.project_id = f"home-{uuid.uuid4().hex}"
    yield mine
    assert client.project_id == selected


@pytest.fixture
def other(home):
    return home.for_project(f"other-{uuid.uuid4().hex}")


_CHAINS = itertools.count(5)


def _new_ligand() -> Ligand:
    """A ligand no other test has registered: the mock reuses rows by SMILES."""
    return Ligand.from_smiles("C" * next(_CHAINS) + "OCCN")


def _synced(client: DeepOriginClient) -> Ligand:
    ligand = _new_ligand()
    ligand.sync(client=client)
    return Ligand.from_id(ligand.id, client=client, download=False)


def test_projects_load_switches_and_bound_clients_refuse(home) -> None:
    name = f"load-{uuid.uuid4().hex}"
    pid = projects.create(name, load=False, client=home)

    projects.load(name, client=home)
    assert home.project_id == pid

    with pytest.raises(DeepOriginException, match="is bound to"):
        projects.load(name, client=home.for_project("elsewhere"))


def test_reads_work_through_the_objects_own_client(home, other) -> None:
    ligand = _synced(other)

    assert ligand._client is other
    with pytest.raises(ValueError, match="No pose results"):
        ligand.get_poses()


@pytest.mark.parametrize(
    "write",
    [
        lambda ligand: ligand.update(),
        lambda ligand: ligand.register(),
        lambda ligand: ligand.upload(),
        lambda ligand: LigandSet(ligands=[ligand]).sync(),
    ],
    ids=["update", "register", "upload", "set-sync"],
)
def test_writes_need_an_explicit_client(home, other, write) -> None:
    ligand = _synced(other)

    with pytest.raises(DeepOriginException, match=_REFUSED):
        write(ligand)


def test_a_mixed_set_registers_nothing_elsewhere(home, other) -> None:
    fresh = _new_ligand()
    mixed = LigandSet(ligands=[fresh, _synced(other)])

    for client in (None, home):
        with pytest.raises(DeepOriginException, match=_REFUSED):
            mixed.sync(lazy=True, client=client)

    assert fresh.id is None


def test_runs_refuse_inputs_from_another_project(home, other) -> None:
    job = SecondaryPharmacology(
        ligands=[_synced(other)], method="ligand-ml", client=home
    )

    with pytest.raises(DeepOriginException, match=_REFUSED):
        job.run()

    assert job.id is None


def test_a_bound_client_runs_in_its_project(home, other) -> None:
    job = SecondaryPharmacology(
        ligands=[_synced(other)], method="ligand-ml", client=other
    )

    job.run()

    assert job.dto["projectId"] == other.project_id


def test_objects_stay_behind_after_a_switch(home) -> None:
    ligand = _synced(home)
    home._switch_project(f"next-{uuid.uuid4().hex}")

    with pytest.raises(DeepOriginException, match=_REFUSED):
        ligand.update()


def _quoted(client: DeepOriginClient) -> Admet:
    job = Admet(ligands=[_new_ligand()], client=client)
    job.run(quote=True)
    assert job.status == "Quoted"
    return job


def test_another_projects_run_can_be_cancelled_but_not_confirmed(home) -> None:
    job = _quoted(home)
    home._switch_project(f"next-{uuid.uuid4().hex}")

    with pytest.raises(DeepOriginException, match=_REFUSED):
        job.confirm()
    job.cancel()


def test_a_run_with_no_project_is_not_confirmed(home) -> None:
    job = _quoted(home)
    job._dto = {k: v for k, v in job.dto.items() if k != "projectId"}

    with pytest.raises(DeepOriginException, match="has no project"):
        job.confirm()
    job.cancel()


def test_confirm_only_checks_the_runs_project(home, other) -> None:
    job = _quoted(home)
    job._ligands = [_synced(other)]

    job.confirm()


@pytest.mark.parametrize(
    "duplicate",
    [
        lambda job, other: job.duplicate(client=other),
        lambda job, other: (
            job.client._switch_project(other.project_id),
            job.duplicate(),
        ),
    ],
    ids=["other-client", "after-switch"],
)
def test_a_job_is_not_duplicated_into_another_project(home, other, duplicate) -> None:
    job = _quoted(home)

    with pytest.raises(DeepOriginException, match="duplicated"):
        duplicate(job, other)


@pytest.mark.parametrize(
    "act",
    [
        lambda ligand, home: PoseSet(
            poses=[Pose(ligand_id="l", protein_id="p", project_id=ligand.project_id)]
        ).sync(client=home),
        lambda ligand, home: Molprops(ligands=[ligand], client=home).run(),
        lambda ligand, home: Protein(
            name="p", structure=None, id="p", project_id=ligand.project_id
        ).mark_prepared(client=home),
    ],
    ids=["pose-set-sync", "molprops", "mark-prepared"],
)
def test_other_writes_and_runs_are_refused(home, other, act) -> None:
    with pytest.raises(DeepOriginException, match=_REFUSED):
        act(_synced(other), home)


def test_listing_with_no_project_selects_none_and_cannot_confirm(other) -> None:
    job = _quoted(other)
    unselected = DeepOriginClient.from_local(_session=uuid.uuid4().hex)

    runs = Admet.list(client=unselected)
    mine = next(run for run in runs if run.id == job.id)

    assert unselected.project_id is None and mine.client is unselected
    with pytest.raises(DeepOriginException, match=_REFUSED):
        mine.confirm()
    mine.cancel()


def test_a_duplicate_runs_in_its_own_project(home) -> None:
    _quoted(home).duplicate().run(quote=True)


def test_a_duplicate_keeps_its_source_project(home) -> None:
    copied = _quoted(home).duplicate()
    home._switch_project(f"next-{uuid.uuid4().hex}")

    with pytest.raises(DeepOriginException, match=_REFUSED):
        copied.run(quote=True)


def test_a_prepared_system_stays_in_its_project(home) -> None:
    system = PreparedSystem(
        binding_xml_path="b.xml",
        solvation_xml_path="s.xml",
        system_pdb_path="s.pdb",
        project_id="elsewhere",
    )

    with pytest.raises(DeepOriginException, match=_REFUSED):
        require_same_project(home, [system])


def test_a_remote_file_belongs_to_the_client_that_loaded_it(home) -> None:
    ligand = _new_ligand()
    ligand.upload(client=home)
    loaded = Ligand.from_remote_file(ligand.remote_path, client=home)
    home._switch_project(f"next-{uuid.uuid4().hex}")

    with pytest.raises(DeepOriginException, match=_REFUSED):
        loaded.upload()


def test_a_pose_keeps_the_project_of_its_row() -> None:
    record = {"id": "p1", "project_id": "A", "data": {"ligand_id": "l1"}}

    row = _pose_record_to_row(record, smiles_by_job={}, execution_id=None)

    assert row["project_id"] == "A"


def test_loading_by_id_is_not_limited_to_the_first_100_projects(home) -> None:
    for _ in range(101):
        projects.create(f"load-{uuid.uuid4().hex}", load=False, client=home)
    listed = {row["id"] for row in home.projects.list()["data"]}
    name = f"load-{uuid.uuid4().hex}"
    pid = projects.create(name, load=False, client=home)
    assert pid not in listed
    home._switch_project(f"next-{uuid.uuid4().hex}")

    projects.load(pid, client=home)

    assert home.project_id == pid


@pytest.mark.parametrize("project_id", ["elsewhere", None], ids=["other", "none"])
def test_a_runs_results_are_read_with_its_own_project(home, project_id) -> None:
    selected = home.project_id

    class _Reader(Execution):
        tool_key = "deeporigin.test"

        def get_results(self) -> str | None:
            self.seen = self.client.project_id
            return self.seen

    run = _Reader(client=home)
    run._dto = {"projectId": project_id}

    assert run.get_results() == project_id == run.seen
    assert run.client is home and home.project_id == selected


def test_a_run_with_no_project_loads_without_a_project_filter(home) -> None:
    class _Loaded(Execution):
        tool_key = "deeporigin.test"

        @classmethod
        def from_dto(cls, dto, *, client=None):
            instance = super().from_dto(dto, client=client)
            instance.restored_with = client.project_id
            instance.ligand = Ligand.from_smiles("CCO")
            return instance

    dto = {
        "executionId": "e",
        "status": "Succeeded",
        "tool": {"key": "deeporigin.test", "version": "1"},
    }
    selected = home.project_id

    run = _Loaded.from_dto(dto, client=home)

    assert run.restored_with is None and run.ligand.project_id is None
    assert run.client is home and home.project_id == selected


def test_a_lookup_uses_the_ligands_own_client(home, other) -> None:
    ligand = _synced(other)

    assert resolve_client(None, [ligand]) is other
    assert resolve_client(home, [ligand]) is home
    assert resolve_client(None, [ligand, _new_ligand()]).project_id != other.project_id


def test_a_project_loads_by_name(home) -> None:
    name = f"load-{uuid.uuid4().hex}"
    pid = projects.create(name, load=False, client=home)

    projects.load(name, client=home)

    assert home.project_id == pid
