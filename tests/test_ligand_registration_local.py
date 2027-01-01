"""Mock-server tests for ligand registration."""

from __future__ import annotations

import threading

import pandas as pd
import pytest

from deeporigin.drug_discovery import ligand_registration
from deeporigin.drug_discovery.ligand_registration import (
    find_ligands,
    register_ligands,
)
from deeporigin.exceptions import RegistrationError
from deeporigin.platform import DeepOriginClient
from deeporigin.platform.entities import Entities
from deeporigin.utils.constants import (
    CANDIDATE_REGISTRATION_CREATED,
    CANDIDATE_REGISTRATION_EXISTING,
    CANDIDATE_REGISTRATION_UNRESOLVED,
    LIGAND_TAG_RUN_NAME,
)
from tests.ligand_registration_helpers import (
    ETHANOL,
    ETHANOL_OTHER_SPELLING,
    PLATFORM_ID,
    alcohols,
    create_rows,
    new_project_id,
    new_run_id,
    project_ligands,
    run_client,
)
from tests.mock_server.faults import MockFaults
from tests.mock_server.routers.data_platform import MOCK_DEFAULT_PROJECT_ID

CREATED = CANDIDATE_REGISTRATION_CREATED
EXISTING = CANDIDATE_REGISTRATION_EXISTING
UNRESOLVED = CANDIDATE_REGISTRATION_UNRESOLVED
UNPARSABLE = "this is not a structure"


@pytest.fixture(autouse=True)
def whole_first_chunk(monkeypatch: pytest.MonkeyPatch) -> None:
    """Send the first chunk whole: most tests here script the requests by position.

    The tests of the single-row first chunk put the real value back.
    """
    monkeypatch.setattr(
        ligand_registration, "LIGAND_REGISTRATION_FIRST_CHUNK_ROWS", 10**6
    )


def register(client: DeepOriginClient, candidates: pd.DataFrame, run_id: str, **kwargs):
    """Register ``candidates`` in the client's project."""
    return register_ligands(
        client,
        candidates,
        project_id=client.project_id,
        run_id=run_id,
        **kwargs,
    )


def test_register_round_trip_on_mock(client: DeepOriginClient) -> None:
    """Registered ids resolve through the entities API and the tags carry the session."""
    run_id, project = new_run_id(), new_project_id()
    rc = run_client(run_id, project)
    candidates = alcohols(7)

    outcome = register(rc, candidates, run_id, chunk_size=3)

    assert set(outcome.table["registration"]) == {CREATED}
    assert outcome.table["ligand_id"].is_unique
    for _, row in outcome.table.iterrows():
        assert PLATFORM_ID.match(row["ligand_id"])
        ligand = rc.entities.get_ligand(row["ligand_id"])
        assert ligand["name"] == row["candidate_id"]
        assert ligand["smiles"] == row["structure_key"]
        assert ligand["project_id"] == project
        assert ligand["tags"]["session"] == run_id
        assert ligand["version"] == 1
    assert outcome.stages[0].n_out == 7 and outcome.stages[0].n_failed == 0
    assert "chunks:3" in outcome.stages[0].notes
    assert len(project_ligands(rc)) == 7


def test_permuted_input_keeps_every_id_with_its_own_structure_on_mock() -> None:
    """Read back from the platform, each ligand holds its own candidate's name and structure."""
    run_id, project = new_run_id(), new_project_id()
    rc = run_client(run_id, project)
    candidates = alcohols(6).iloc[[3, 0, 5, 1, 4, 2]].reset_index(drop=True)
    ids = candidates["candidate_id"].tolist()
    assert ids != sorted(ids)  # the table really is out of order
    structure_of = dict(zip(ids, candidates["structure_key"], strict=True))

    outcome = register(rc, candidates, run_id, chunk_size=4)

    assert outcome.table["candidate_id"].tolist() == ids
    assert set(outcome.table["registration"]) == {CREATED}
    assert outcome.table["ligand_id"].is_unique
    for _, row in outcome.table.iterrows():
        ligand = rc.entities.get_ligand(row["ligand_id"])
        assert ligand["name"] == row["candidate_id"]
        assert ligand["smiles"] == structure_of[row["candidate_id"]]
    assert len(project_ligands(rc)) == 6


def test_run_client_session_is_stamped_on_created_ligands() -> None:
    """The run's client writes its session, and the app, into every created ligand."""
    run_id, project = new_run_id(), new_project_id()
    rc = run_client(run_id, project)

    outcome = register(rc, alcohols(3), run_id)

    for ligand_id in outcome.table["ligand_id"]:
        tags = rc.entities.get_ligand(ligand_id)["tags"]
        assert tags == {"app": "python-client", "session": run_id}


def test_register_resumes_after_timeout_on_mock(mock_faults: MockFaults) -> None:
    """A request that landed but timed out is found again: no duplicates, nothing re-sent."""
    run_id, project = new_run_id(), new_project_id()
    rc = run_client(run_id, project)
    candidates = alcohols(6)
    mock_faults.registration_timeout_once = True

    first = register(rc, candidates, run_id)

    assert "timeouts:1" in first.stages[0].notes
    assert set(first.table["registration"]) == {CREATED}
    assert len(project_ligands(rc)) == 6
    assert mock_faults.registration_timeout_once is False

    # arm a failure for the next create request: a second call must not send one
    mock_faults.registration_status_once = 500
    second = register(rc, candidates, run_id)

    assert mock_faults.registration_status_once == 500
    pd.testing.assert_series_equal(first.table["ligand_id"], second.table["ligand_id"])
    assert set(second.table["registration"]) == {CREATED}
    assert len(project_ligands(rc)) == 6


def test_register_resends_after_a_gateway_timeout_that_stored_nothing(
    mock_faults: MockFaults,
) -> None:
    """A 504 that did not store anything is looked up, then the rows are sent again."""
    run_id, project = new_run_id(), new_project_id()
    rc = run_client(run_id, project)
    mock_faults.registration_status_once = 504

    outcome = register(rc, alcohols(4), run_id)

    assert set(outcome.table["registration"]) == {CREATED}
    assert len(project_ligands(rc)) == 4
    assert "timeouts:1" in outcome.stages[0].notes


def test_mock_unparsable_row_is_skipped_and_reported() -> None:
    """The database skips a structure it cannot read; registration reports it."""
    run_id, project = new_run_id(), new_project_id()
    rc = run_client(run_id, project)
    candidates = alcohols(5)
    candidates.loc[2, "structure_key"] = UNPARSABLE

    with pytest.raises(RegistrationError) as info:
        register(rc, candidates, run_id, max_unresolved_fraction=0.0)
    assert info.value.unresolved == 1 and info.value.registered == 4

    outcome = register(rc, candidates, run_id, max_unresolved_fraction=0.5)

    assert outcome.table["registration"].tolist() == [
        CREATED,
        CREATED,
        UNRESOLVED,
        CREATED,
        CREATED,
    ]
    (dropped,) = outcome.dropped.to_dict("records")
    assert dropped["smiles"] == UNPARSABLE
    assert candidates.loc[2, "candidate_id"] in dropped["detail"]
    assert len(project_ligands(rc)) == 4


def test_mock_existing_ligand_is_not_overwritten_when_found() -> None:
    """A ligand the project already has is adopted as it is: name, tags and version stay."""
    run_id, project = new_run_id(), new_project_id()
    rc = run_client(run_id, project)
    owner = run_client(new_run_id(), project)
    candidates = alcohols(3)
    seeded = create_rows(
        owner,
        [candidates.loc[1, "structure_key"]],
        name="a scientist's ligand",
        tags={"note": "keep me"},
    )["data"][0]

    outcome = register(rc, candidates, run_id)

    row = outcome.table.loc[1]
    assert (row["ligand_id"], row["registration"]) == (seeded["id"], EXISTING)
    after = rc.entities.get_ligand(seeded["id"])
    assert after["name"] == "a scientist's ligand"
    assert after["tags"]["note"] == "keep me"
    assert after["tags"]["session"] == owner._session
    assert after["version"] == 1
    assert outcome.table["registration"].tolist() == [CREATED, EXISTING, CREATED]
    assert outcome.n_overwritten == 0


def test_mock_existing_ligand_under_another_spelling_is_adopted_by_canonical_lookup() -> (
    None
):
    """A ligand stored under another spelling is found by its canonical form, not merged."""
    run_id, project = new_run_id(), new_project_id()
    rc = run_client(run_id, project)
    seeded = create_rows(run_client(new_run_id(), project), [ETHANOL_OTHER_SPELLING])[
        "data"
    ][0]
    candidates = pd.DataFrame(
        {
            "candidate_id": ["abcdefgh-000000"],
            "structure_key": [ETHANOL],
            "source": ["s"],
        }
    )

    outcome = register(rc, candidates, run_id)

    assert outcome.table.loc[0, "ligand_id"] == seeded["id"]
    assert outcome.table.loc[0, "registration"] == EXISTING
    assert outcome.n_overwritten == 0
    assert rc.entities.get_ligand(seeded["id"])["version"] == 1
    found = find_ligands(rc, [ETHANOL], project_id=project)
    assert found["matched_on"].tolist() == ["canonical_smiles"]


def test_mock_a_structure_written_another_way_is_found_and_not_merged_into() -> None:
    """The project holds the canonical spelling and the key is another one: adopted, not merged."""
    run_id, project = new_run_id(), new_project_id()
    create_rows(run_client(new_run_id(), project), [ETHANOL], name="THEIR-LIGAND")
    rc = run_client(run_id, project)
    candidates = pd.DataFrame(
        {
            "candidate_id": ["abcdefgh-000000"],
            "structure_key": [ETHANOL_OTHER_SPELLING],
            "source": ["s"],
        }
    )

    found = find_ligands(rc, [ETHANOL_OTHER_SPELLING], project_id=project)
    outcome = register(rc, candidates, run_id)

    assert found["matched_on"].tolist() == ["canonical_smiles"]
    (ligand,) = project_ligands(rc)
    assert (ligand["name"], ligand["version"]) == ("THEIR-LIGAND", 1)
    assert outcome.table["registration"].tolist() == [EXISTING]
    assert outcome.table["ligand_id"].tolist() == [ligand["id"]]
    assert outcome.n_overwritten == 0


def test_mock_a_key_with_an_enhanced_stereo_group_is_found_and_not_merged_into() -> (
    None
):
    """The platform drops the group when it stores a structure, so the look-up does too."""
    plain = "C[C@H](N)CO"
    run_id, project = new_run_id(), new_project_id()
    create_rows(run_client(new_run_id(), project), [plain], name="THEIR-LIGAND")
    rc = run_client(run_id, project)
    candidates = pd.DataFrame(
        {
            "candidate_id": ["abcdefgh-000000"],
            "structure_key": [plain + " |&1:1|"],
            "source": ["s"],
        }
    )

    outcome = register(rc, candidates, run_id)

    (ligand,) = project_ligands(rc)
    assert (ligand["name"], ligand["version"]) == ("THEIR-LIGAND", 1)
    assert outcome.table["registration"].tolist() == [EXISTING]
    assert outcome.n_overwritten == 0


def test_find_ligands_scopes_to_the_project() -> None:
    """Another project's ligands, and the mock's pre-loaded ones, are not found."""
    project_a, project_b = new_project_id(), new_project_id()
    client_a = run_client(new_run_id(), project_a)
    client_b = run_client(new_run_id(), project_b)
    create_rows(client_a, [ETHANOL])

    assert find_ligands(client_a, [ETHANOL], project_id=project_a).shape[0] == 1
    assert find_ligands(client_a, [ETHANOL], project_id=project_b).empty

    fixture = client_b.entities.search_ligands(
        filter_dict={"project_id": MOCK_DEFAULT_PROJECT_ID}, limit=3
    )["data"]
    assert fixture, "the mock should hold pre-loaded ligands"
    structures = sorted({record["canonical_smiles"] for record in fixture})
    assert find_ligands(client_b, structures, project_id=project_b).empty
    in_default = find_ligands(client_b, structures, project_id=MOCK_DEFAULT_PROJECT_ID)
    assert len(in_default) == len(structures)


def test_batch_conflict_fallback_on_mock(mock_faults: MockFaults) -> None:
    """A batch the mock rolls back as a whole is registered row by row."""
    run_id, project = new_run_id(), new_project_id()
    rc = run_client(run_id, project)
    mock_faults.registration_conflict_on_n_rows = 2

    outcome = register(rc, alcohols(5), run_id)

    assert set(outcome.table["registration"]) == {CREATED}
    assert "fallbacks:1" in outcome.stages[0].notes
    assert len(project_ligands(rc)) == 5


def test_one_row_conflict_on_mock_is_looked_up_and_not_sent_again(
    mock_faults: MockFaults,
) -> None:
    """A refused one-row request has nothing to split: it is looked up, not repeated."""
    run_id, project = new_run_id(), new_project_id()
    rc = run_client(run_id, project)
    mock_faults.registration_conflict_on_n_rows = 1

    outcome = register(rc, alcohols(1), run_id, max_unresolved_fraction=1.0)

    assert outcome.table["registration"].tolist() == [UNRESOLVED]
    assert "fallbacks:0" in outcome.stages[0].notes
    assert project_ligands(rc) == []


def test_two_spellings_of_a_new_molecule_roll_back_the_batch_and_merge_one_row() -> (
    None
):
    """The mock's conflict: both spellings in one batch fail it, then one row merges."""
    run_id, project = new_run_id(), new_project_id()
    rc = run_client(run_id, project)
    candidates = pd.DataFrame(
        {
            "candidate_id": ["abcdefgh-000000", "abcdefgh-000001", "abcdefgh-000002"],
            "structure_key": [ETHANOL, ETHANOL_OTHER_SPELLING, "CCCO"],
            "source": ["search:ecfp4"] * 3,
        }
    )

    outcome = register(rc, candidates, run_id, max_workers=1)

    assert "fallbacks:1" in outcome.stages[0].notes
    first, second, third = outcome.table.to_dict("records")
    assert first["registration"] == CREATED and third["registration"] == CREATED
    # the second spelling met the ligand the first one had just made: a merge
    assert second["registration"] == EXISTING
    assert second["ligand_id"] == first["ligand_id"]
    assert outcome.n_overwritten == 1
    assert "shared:1" in outcome.stages[0].notes
    assert len(project_ligands(rc)) == 2


def test_the_lower_candidate_is_created_when_the_request_of_the_other_lands_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Which request the platform handles first does not change which candidate is created."""
    run_id, project = new_run_id(), new_project_id()
    rc = run_client(run_id, project)
    candidates = pd.DataFrame(
        {
            "candidate_id": ["abcdefgh-000000", "abcdefgh-000001"],
            "structure_key": [ETHANOL, ETHANOL_OTHER_SPELLING],
            "source": ["search:ecfp4"] * 2,
        }
    )
    original = ligand_registration._Registrar._post
    other_done = threading.Event()

    def post(self, rows):
        if len(rows) == 1 and rows[0]["smiles"] == ETHANOL:
            assert other_done.wait(20), "the other request never finished"
        try:
            return original(self, rows)
        finally:
            if len(rows) == 1 and rows[0]["smiles"] == ETHANOL_OTHER_SPELLING:
                other_done.set()

    monkeypatch.setattr(ligand_registration._Registrar, "_post", post)

    outcome = register(rc, candidates, run_id, max_workers=2)

    assert outcome.table["registration"].tolist() == [CREATED, EXISTING]
    assert outcome.table["ligand_id"].nunique() == 1
    (ligand,) = project_ligands(rc)
    assert ligand["version"] == 2
    assert outcome.n_overwritten == 1


def test_rerun_with_canonicaliser_mismatch_sends_nothing_on_mock(
    mock_faults: MockFaults,
) -> None:
    """When the database spells a ligand differently, a rerun still finds it and sends nothing."""
    run_id, project = new_run_id(), new_project_id()
    rc = run_client(run_id, project)
    candidates = pd.DataFrame(
        {
            "candidate_id": ["abcdefgh-000000", "abcdefgh-000001"],
            "structure_key": [ETHANOL, "CCCO"],
            "source": ["search:ecfp4"] * 2,
        }
    )
    mock_faults.canonicalizer_mismatch = {ETHANOL}

    first = register(rc, candidates, run_id)

    stored = rc.entities.get_ligand(first.table.loc[0, "ligand_id"])
    assert stored["smiles"] == ETHANOL and stored["canonical_smiles"] != ETHANOL
    # any create request now fails: the rerun must not send one
    mock_faults.registration_status_once = 500
    second = register(rc, candidates, run_id)

    assert mock_faults.registration_status_once == 500
    pd.testing.assert_series_equal(first.table["ligand_id"], second.table["ligand_id"])
    assert set(second.table["registration"]) == {CREATED}
    assert find_ligands(rc, [ETHANOL], project_id=project)["matched_on"].tolist() == [
        "smiles"
    ]


def test_mock_merge_into_existing_ligand_is_not_owned(mock_faults: MockFaults) -> None:
    """A merge into a ligand the lookups missed is existing, counted, and stays existing."""
    run_id, project = new_run_id(), new_project_id()
    rc = run_client(run_id, project)
    # the other spelling is stored with a canonical form that the client does not expect
    mock_faults.canonicalizer_mismatch = {ETHANOL_OTHER_SPELLING}
    seeded = create_rows(
        run_client(new_run_id(), project), [ETHANOL_OTHER_SPELLING], name="theirs"
    )["data"][0]
    assert seeded["canonical_smiles"] != ETHANOL
    candidates = pd.DataFrame(
        {
            "candidate_id": ["abcdefgh-000000"],
            "structure_key": [ETHANOL],
            "source": ["s"],
        }
    )

    first = register(rc, candidates, run_id, allow_merges=True)

    assert first.table.loc[0, "ligand_id"] == seeded["id"]
    assert first.table.loc[0, "registration"] == EXISTING
    assert first.n_overwritten == 1
    merged = rc.entities.get_ligand(seeded["id"])
    assert merged["version"] == 2
    assert merged["name"] == "abcdefgh-000000"
    assert merged["tags"]["session"] == run_id
    assert LIGAND_TAG_RUN_NAME not in merged["tags"]

    # the merge left this run's session on the ligand, which must not make it owned
    # (the look-ups still miss it, so the call merges again and must be allowed to)
    second = register(rc, candidates, run_id, allow_merges=True)
    assert second.table.loc[0, "registration"] == EXISTING
    assert second.table.loc[0, "ligand_id"] == seeded["id"]


def test_annotated_ligand_stays_owned_on_mock() -> None:
    """After the run's name tag is written (a new version), a rerun still owns the ligand."""
    run_id, project = new_run_id(), new_project_id()
    rc = run_client(run_id, project)
    candidates = alcohols(2)
    first = register(rc, candidates, run_id)
    ligand_id = first.table.loc[0, "ligand_id"]

    rc.entities.update_ligand(
        ligand_id, name="run-0001", tags={LIGAND_TAG_RUN_NAME: "run"}
    )
    assert rc.entities.get_ligand(ligand_id)["version"] == 2
    second = register(rc, candidates, run_id)

    assert set(second.table["registration"]) == {CREATED}
    assert second.table.loc[0, "ligand_id"] == ligand_id


def test_headroom_is_checked_before_the_first_write_on_mock() -> None:
    """A headroom that is too small leaves the project empty."""
    run_id, project = new_run_id(), new_project_id()
    rc = run_client(run_id, project)

    with pytest.raises(RegistrationError) as info:
        register(rc, alcohols(4), run_id, ligand_headroom=3)

    assert info.value.remaining == 4
    assert project_ligands(rc) == []


def test_more_than_a_thousand_candidates_register_and_read_back() -> None:
    """A registration larger than one search page and one chunk resolves every row."""
    run_id, project = new_run_id(), new_project_id()
    rc = run_client(run_id, project)
    n = 1105
    candidates = pd.DataFrame(
        {
            "candidate_id": [f"abcdefgh-{i:06d}" for i in range(n)],
            "structure_key": [
                f"{'C' * (1 + i // 20)}{'N' * (1 + i % 20)}O" for i in range(n)
            ],
            "source": ["search:ecfp4"] * n,
        }
    )

    outcome = register(rc, candidates, run_id, chunk_size=1000)

    assert outcome.stages[0].n_out == n
    assert outcome.table["ligand_id"].is_unique
    assert len(project_ligands(rc)) == n
    rerun = register(rc, candidates, run_id)
    pd.testing.assert_series_equal(outcome.table["ligand_id"], rerun.table["ligand_id"])


USERS_NAME = "a scientist's ligand"


def seed_users_ligand(project: str, structure: str) -> dict:
    """Create a ligand of somebody else in the project, with a name and a tag to keep."""
    return create_rows(
        run_client(new_run_id(), project),
        [structure],
        name=USERS_NAME,
        tags={"note": "keep me"},
    )["data"][0]


def users_ligand_is_untouched(rc: DeepOriginClient, ligand_id: str) -> bool:
    """Tell whether the seeded ligand still has its own name, tag and version."""
    stored = rc.entities.get_ligand(ligand_id)
    return (
        stored["name"] == USERS_NAME
        and stored["tags"]["note"] == "keep me"
        and stored["version"] == 1
    )


def one_candidate_of(structure: str) -> pd.DataFrame:
    """Return a table of one candidate for ``structure``."""
    return pd.DataFrame(
        {
            "candidate_id": ["abcdefgh-000000"],
            "structure_key": [structure],
            "source": ["s"],
        }
    )


@pytest.mark.parametrize("answer", [{}, {"data": None}])
def test_an_unusable_lookup_answer_leaves_a_users_ligand_alone_on_mock(
    monkeypatch: pytest.MonkeyPatch, answer: dict
) -> None:
    """An answer that is not a listing stops the call before the mock can merge anything."""
    run_id, project = new_run_id(), new_project_id()
    rc = run_client(run_id, project)
    seeded = seed_users_ligand(project, ETHANOL)
    monkeypatch.setattr(Entities, "search_ligands", lambda self, **kwargs: answer)

    with pytest.raises(RegistrationError, match="not a list of ligands"):
        register(rc, one_candidate_of(ETHANOL), run_id)

    monkeypatch.undo()
    assert users_ligand_is_untouched(rc, seeded["id"])
    assert len(project_ligands(rc)) == 1


def test_a_lookup_blind_to_structures_leaves_a_users_ligand_alone_on_mock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty answers for a structure the project has are caught by asking for a known ligand."""
    run_id, project = new_run_id(), new_project_id()
    rc = run_client(run_id, project)
    seeded = seed_users_ligand(project, ETHANOL)
    real = Entities.search_ligands

    def blind(self, **kwargs):
        by_structure = kwargs.get("smiles_list") is not None or "props" in (
            kwargs.get("filter_dict") or {}
        )
        return {"data": [], "count": 0} if by_structure else real(self, **kwargs)

    monkeypatch.setattr(Entities, "search_ligands", blind)

    with pytest.raises(RegistrationError, match="did not find ligand"):
        register(rc, one_candidate_of(ETHANOL), run_id)

    monkeypatch.undo()
    assert users_ligand_is_untouched(rc, seeded["id"])


def test_a_search_blind_to_everything_costs_one_merge_and_no_more_on_mock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When nothing can reveal the blindness, the chunk that merged is the last one sent."""
    run_id, project = new_run_id(), new_project_id()
    rc = run_client(run_id, project)
    seeded = seed_users_ligand(project, ETHANOL)
    monkeypatch.setattr(
        Entities, "search_ligands", lambda self, **kwargs: {"data": [], "count": 0}
    )
    candidates = pd.DataFrame(
        {
            "candidate_id": ["abcdefgh-000000", "abcdefgh-000001"],
            "structure_key": [ETHANOL, "CCCO"],
            "source": ["s"] * 2,
        }
    )

    with pytest.raises(RegistrationError, match="merged into by a create") as caught:
        register(rc, candidates, run_id, chunk_size=1)

    monkeypatch.undo()
    assert (caught.value.registered, caught.value.unresolved) == (1, 1)
    assert rc.entities.get_ligand(seeded["id"])["version"] == 2
    assert len(project_ligands(rc)) == 1  # the second candidate was never sent


def test_a_create_brings_back_a_ligand_deleted_from_the_project_on_mock(
    mock_faults: MockFaults,
) -> None:
    """A deleted ligand is hidden from the look-up, yet a create matches it and revives it."""
    mock_faults.soft_delete_ligands = True
    run_id, project = new_run_id(), new_project_id()
    rc = run_client(run_id, project)
    seeded = seed_users_ligand(project, ETHANOL)
    rc.entities.delete(entity="ligands", entity_id=seeded["id"])
    assert project_ligands(rc) == []
    assert find_ligands(rc, [ETHANOL], project_id=project).empty

    with pytest.raises(RegistrationError, match="deleted from the project") as caught:
        register(rc, one_candidate_of(ETHANOL), run_id)

    assert (caught.value.registered, caught.value.unresolved) == (1, 0)
    revived = rc.entities.get_ligand(seeded["id"])
    assert revived["deleted"] is False
    assert (revived["version"], revived["name"]) == (3, "abcdefgh-000000")
    assert revived["tags"]["session"] == run_id
    assert "note" not in revived["tags"]
    assert [row["id"] for row in project_ligands(rc)] == [seeded["id"]]


def test_allowing_merges_goes_on_after_a_deleted_ligand_came_back_on_mock(
    mock_faults: MockFaults,
) -> None:
    """The revived ligand is existing, and the next call finds it as it is now."""
    mock_faults.soft_delete_ligands = True
    run_id, project = new_run_id(), new_project_id()
    rc = run_client(run_id, project)
    seeded = seed_users_ligand(project, ETHANOL)
    rc.entities.delete(entity="ligands", entity_id=seeded["id"])

    first = register(rc, one_candidate_of(ETHANOL), run_id, allow_merges=True)

    assert first.table.loc[0, "ligand_id"] == seeded["id"]
    assert first.table.loc[0, "registration"] == EXISTING
    assert first.n_overwritten == 1
    second = register(rc, one_candidate_of(ETHANOL), run_id)
    assert second.table.loc[0, "ligand_id"] == seeded["id"]
    assert second.table.loc[0, "registration"] == EXISTING
    assert second.n_overwritten == 0
    assert rc.entities.get_ligand(seeded["id"])["version"] == 3


def test_a_bare_create_brings_back_a_deleted_ligand_without_overwriting_it_on_mock(
    mock_faults: MockFaults,
) -> None:
    """A raw row with no name and no tags still revives the ligand, and leaves what it has."""
    mock_faults.soft_delete_ligands = True
    project = new_project_id()
    seeded = seed_users_ligand(project, ETHANOL)
    rc = run_client(new_run_id(), project)
    rc.entities.delete(entity="ligands", entity_id=seeded["id"])

    rc.post_json(
        f"/data-platform/{rc.org_key}/ligands/batch/create",
        body={"rows": [{"smiles": ETHANOL, "project_id": project}]},
        retry=False,
    )

    revived = rc.entities.get_ligand(seeded["id"])
    assert revived["deleted"] is False
    assert revived["version"] == 3
    assert (revived["name"], revived["tags"]["note"]) == (USERS_NAME, "keep me")


def test_a_run_registered_again_after_its_ligands_were_deleted_gets_them_back_on_mock(
    mock_faults: MockFaults,
) -> None:
    """Deleting the ligands of a run by hand does not clear them: the same run brings them back."""
    mock_faults.soft_delete_ligands = True
    run_id, project = new_run_id(), new_project_id()
    rc = run_client(run_id, project)
    first = register(rc, one_candidate_of(ETHANOL), run_id)
    ligand_id = first.table.loc[0, "ligand_id"]
    assert first.table.loc[0, "registration"] == CREATED
    rc.entities.delete(entity="ligands", entity_id=ligand_id)

    with pytest.raises(RegistrationError, match="deleted from the project"):
        register(rc, one_candidate_of(ETHANOL), run_id)

    revived = rc.entities.get_ligand(ligand_id)
    assert revived["deleted"] is False
    assert revived["version"] == 3
    assert [row["id"] for row in project_ligands(rc)] == [ligand_id]


def test_the_mock_removes_a_deleted_ligand_unless_told_to_keep_it() -> None:
    """Without the switch a delete removes the record, so a create makes a new ligand."""
    run_id, project = new_run_id(), new_project_id()
    rc = run_client(run_id, project)
    seeded = seed_users_ligand(project, ETHANOL)
    rc.entities.delete(entity="ligands", entity_id=seeded["id"])

    outcome = register(rc, one_candidate_of(ETHANOL), run_id)

    assert outcome.table.loc[0, "registration"] == CREATED
    assert outcome.table.loc[0, "ligand_id"] != seeded["id"]
    assert outcome.n_overwritten == 0
