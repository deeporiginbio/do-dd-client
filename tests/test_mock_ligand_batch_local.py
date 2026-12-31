"""Mock-server tests that pin how the mock's ligand batch create and search behave."""

from __future__ import annotations

import pytest
from rdkit import Chem

from deeporigin.exceptions import DeepOriginException
from tests.ligand_registration_helpers import (
    ETHANOL,
    ETHANOL_OTHER_SPELLING,
    PLATFORM_ID,
    create_rows,
    new_project_id,
    new_run_id,
    project_ligands,
    run_client,
)
from tests.mock_server.faults import MockFaults

UNPARSABLE = "this is not a structure"
PAGE_LIMIT = 1000
MANY = 1203


def distinct_structures(n: int) -> list[str]:
    """Return ``n`` distinct, parsable structures."""
    return [f"{'C' * (1 + i // 20)}{'N' * (1 + i % 20)}" for i in range(n)]


def fill_project(client, structures: list[str]) -> None:
    """Create ``structures`` in the client's project, 600 rows per request."""
    for start in range(0, len(structures), 600):
        create_rows(client, structures[start : start + 600])


def test_mock_batch_create_answers_out_of_order_with_ids_and_meta() -> None:
    """The answer is reversed, echoes names, uses platform-style ids and counts what it did."""
    project = new_project_id()
    rc = run_client(new_run_id(), project)
    rows = [
        {"smiles": s, "name": f"n{i}", "project_id": project}
        for i, s in enumerate(["CCO", "CCCO", "CCCCO"])
    ]

    response = rc.entities.batch_create_ligands(rows=rows, retry=False)

    assert [r["name"] for r in response["data"]] == ["n2", "n1", "n0"]
    assert all(PLATFORM_ID.match(r["id"]) for r in response["data"])
    assert all(r["version"] == 1 for r in response["data"])
    assert response["meta"] == {"inserted": 3, "updated": 0, "already_existed": 0}


def test_mock_batch_create_merges_an_existing_structure_into_a_new_version() -> None:
    """A known structure gets a new version with name and tags overwritten, listed after inserts."""
    project = new_project_id()
    rc = run_client(new_run_id(), project)
    first = rc.entities.batch_create_ligands(
        rows=[{"smiles": "CCO", "name": "old", "project_id": project}], retry=False
    )["data"][0]
    other = run_client(new_run_id(), project)

    response = other.entities.batch_create_ligands(
        rows=[
            {"smiles": "OCC", "name": "new", "project_id": project},
            {"smiles": "CCCO", "name": "fresh", "project_id": project},
        ],
        retry=False,
    )

    assert [r["name"] for r in response["data"]] == ["fresh", "new"]
    merged = response["data"][1]
    assert merged["id"] == first["id"] and merged["version"] == 2
    assert merged["tags"]["session"] == other._session
    assert response["meta"] == {"inserted": 1, "updated": 1, "already_existed": 0}


def test_mock_merge_keeps_the_stored_spelling_of_the_structure() -> None:
    """A merge changes the name and the tags only: the stored text stays what was first sent."""
    project = new_project_id()
    rc = run_client(new_run_id(), project)
    first = create_rows(rc, [ETHANOL], name="old")["data"][0]
    other = run_client(new_run_id(), project)

    merged = create_rows(other, [ETHANOL_OTHER_SPELLING], name="new")["data"][0]

    assert (merged["id"], merged["version"], merged["name"]) == (first["id"], 2, "new")
    assert merged["smiles"] == ETHANOL
    stored = other.entities.get_ligand(first["id"])
    assert (stored["smiles"], stored["name"]) == (ETHANOL, "new")
    assert [r["id"] for r in project_ligands(other)] == [first["id"]]


def test_mock_batch_create_of_unchanged_rows_changes_nothing() -> None:
    """Sending the same rows again returns them as they are: no new version."""
    project = new_project_id()
    rc = run_client(new_run_id(), project)
    rows = [{"smiles": "CCO", "name": "same", "project_id": project}]
    first = rc.entities.batch_create_ligands(rows=rows, retry=False)

    again = rc.entities.batch_create_ligands(rows=rows, retry=False)

    assert again["data"] == first["data"]
    assert again["meta"] == {"inserted": 0, "updated": 0, "already_existed": 1}


def test_mock_batch_create_with_a_duplicate_structure_changes_nothing() -> None:
    """Two spellings of one new molecule in a batch fail it with 409 and store nothing."""
    project = new_project_id()
    rc = run_client(new_run_id(), project)

    with pytest.raises(DeepOriginException) as info:
        create_rows(rc, ["CCCO", ETHANOL, ETHANOL_OTHER_SPELLING])

    assert info.value.http_status == 409
    assert project_ligands(rc) == []


def test_mock_single_create_after_a_batch_create_sees_the_structure() -> None:
    """Every write path of the mock keeps one idea of which structures exist.

    The batch create and the single create share the uniqueness key, so a
    single create of a structure a batch create made is refused, as it is for a
    structure another single create made.
    """
    project = new_project_id()
    rc = run_client(new_run_id(), project)
    create_rows(rc, [ETHANOL])

    with pytest.raises(DeepOriginException) as info:
        rc.entities.create_ligand(smiles=ETHANOL, project_id=project, name="again")

    assert info.value.http_status == 409
    assert len(project_ligands(rc)) == 1


def test_mock_batch_create_skips_what_it_cannot_parse_and_rejects_an_empty_batch() -> (
    None
):
    """An unparsable structure is absent from the answer without an error."""
    project = new_project_id()
    rc = run_client(new_run_id(), project)

    response = create_rows(rc, [ETHANOL, UNPARSABLE, ""])

    assert [r["smiles"] for r in response["data"]] == [ETHANOL]
    with pytest.raises(DeepOriginException) as info:
        rc.entities.batch_create_ligands(rows=[], retry=False)
    assert info.value.http_status == 400


def test_mock_batch_create_keeps_an_explicit_id() -> None:
    """A row that carries its own id keeps it."""
    project = new_project_id()
    rc = run_client(new_run_id(), project)

    response = create_rows(rc, [ETHANOL], id="my-own-id")

    assert response["data"][0]["id"] == "my-own-id"


def test_mock_faults_drop_and_unecho(mock_faults: MockFaults) -> None:
    """The drop and the unechoed faults shorten the answer in their own ways."""
    project = new_project_id()
    rc = run_client(new_run_id(), project)
    mock_faults.registration_drop_canonical = {"CCCO"}
    mock_faults.registration_unechoed = 1

    response = create_rows(rc, [ETHANOL, "CCCO", "CCCCO"])

    assert len(response["data"]) == 1  # one dropped, one stored but not echoed
    assert response["meta"]["inserted"] == 2
    assert {r["smiles"] for r in project_ligands(rc)} == {ETHANOL, "CCCCO"}


def test_mock_drop_fault_also_matches_the_canonical_form_of_a_row(
    mock_faults: MockFaults,
) -> None:
    """A structure listed in its canonical form is skipped when the row spells it another way."""
    project = new_project_id()
    rc = run_client(new_run_id(), project)
    assert Chem.CanonSmiles(ETHANOL_OTHER_SPELLING) == ETHANOL
    mock_faults.registration_drop_canonical = {ETHANOL}

    response = create_rows(rc, [ETHANOL_OTHER_SPELLING, "CCCO"])

    assert [r["smiles"] for r in response["data"]] == ["CCCO"]
    assert [r["smiles"] for r in project_ligands(rc)] == ["CCCO"]


def test_mock_fault_timeout_once_stores_the_rows_then_answers_504(
    mock_faults: MockFaults,
) -> None:
    """The timeout fault applies the insert and then fails, once."""
    project = new_project_id()
    rc = run_client(new_run_id(), project)
    mock_faults.registration_timeout_once = True

    with pytest.raises(DeepOriginException) as info:
        create_rows(rc, [ETHANOL])

    assert info.value.http_status == 504
    assert len(project_ligands(rc)) == 1
    assert len(create_rows(rc, ["CCCO"])["data"]) == 1


def test_mock_fault_status_once_and_conflict_threshold(mock_faults: MockFaults) -> None:
    """The status fault answers once without storing; the threshold fault needs a big batch."""
    project = new_project_id()
    rc = run_client(new_run_id(), project)
    mock_faults.registration_status_once = 503
    mock_faults.registration_conflict_on_n_rows = 3

    with pytest.raises(DeepOriginException) as info:
        create_rows(rc, [ETHANOL])
    assert info.value.http_status == 503
    assert project_ligands(rc) == []
    assert mock_faults.registration_status_once is None

    assert len(create_rows(rc, [ETHANOL, "CCCO"])["data"]) == 2
    with pytest.raises(DeepOriginException) as conflict:
        create_rows(rc, ["CCCCO", "CCCCCO", "CCCCCCO"])
    assert conflict.value.http_status == 409
    assert len(project_ligands(rc)) == 2


def test_mock_canonicalizer_mismatch_changes_only_the_stored_canonical_form(
    mock_faults: MockFaults,
) -> None:
    """The stored text is kept, the canonical form is another valid spelling of the molecule."""
    project = new_project_id()
    rc = run_client(new_run_id(), project)
    mock_faults.canonicalizer_mismatch = {ETHANOL}

    record = create_rows(rc, [ETHANOL])["data"][0]

    assert record["smiles"] == ETHANOL
    assert record["canonical_smiles"] != ETHANOL
    assert Chem.CanonSmiles(record["canonical_smiles"]) == Chem.CanonSmiles(ETHANOL)
    by_canonical = rc.entities.search_ligands(
        filter_dict={"project_id": project},
        smiles_list=[record["canonical_smiles"]],
    )
    assert [r["id"] for r in by_canonical["data"]] == [record["id"]]
    assert (
        rc.entities.search_ligands(
            filter_dict={"project_id": project}, smiles_list=[ETHANOL]
        )["data"]
        == []
    )


def test_mock_search_honours_select_project_and_the_smiles_column() -> None:
    """Search keeps to the selected fields, to the project, and filters on stored text."""
    project, other_project = new_project_id(), new_project_id()
    rc = run_client(new_run_id(), project)
    create_rows(rc, [ETHANOL, "CCCO"])
    create_rows(run_client(new_run_id(), other_project), [ETHANOL])

    selected = rc.entities.search_ligands(
        filter_dict={
            "project_id": project,
            "props": [{"column": "smiles", "op": "in", "value": [ETHANOL]}],
        },
        select=["id", "smiles"],
        limit=None,
    )

    assert [set(r) for r in selected["data"]] == [{"id", "smiles"}]
    assert selected["data"][0]["smiles"] == ETHANOL


def test_mock_search_pages_beyond_one_thousand_rows() -> None:
    """Cursor paging walks past the platform's page limit without losing or repeating rows."""
    project = new_project_id()
    rc = run_client(new_run_id(), project)
    fill_project(rc, distinct_structures(MANY))

    rows = project_ligands(rc)

    assert len(rows) == MANY
    assert len({r["id"] for r in rows}) == MANY


def test_mock_search_page_never_holds_more_than_one_thousand_rows() -> None:
    """A request for a bigger page is cut to the platform's limit and points to the rest."""
    project = new_project_id()
    rc = run_client(new_run_id(), project)
    fill_project(rc, distinct_structures(MANY))

    page = rc.entities.search(
        "ligands", filter_dict={"project_id": project}, limit=5 * PAGE_LIMIT
    )

    assert len(page["data"]) == PAGE_LIMIT
    assert page["count"] == MANY
    assert page["meta"]["nextCursor"] == str(PAGE_LIMIT)


def test_batch_create_retry_switch(mock_faults: MockFaults) -> None:
    """With retry off a transient error surfaces at once; by default the client retries it."""
    project = new_project_id()
    rc = run_client(new_run_id(), project)
    mock_faults.registration_status_once = 503

    with pytest.raises(DeepOriginException) as info:
        create_rows(rc, [ETHANOL])
    assert info.value.http_status == 503
    assert project_ligands(rc) == []

    mock_faults.registration_status_once = 503
    response = rc.entities.batch_create_ligands(
        rows=[{"smiles": ETHANOL, "project_id": project}]
    )
    assert len(response["data"]) == 1
    assert len(project_ligands(rc)) == 1
