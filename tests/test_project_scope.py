"""Tests for the project scope rules on clients, restores and loaded objects."""

from __future__ import annotations

import copy
import logging
import pickle

import pytest

from deeporigin import projects
from deeporigin.drug_discovery.execution import Execution
from deeporigin.drug_discovery.structures.ligand import Ligand, LigandSet
from deeporigin.exceptions import DeepOriginException
from deeporigin.platform.client import DeepOriginClient
from deeporigin.platform.project_scope import require_client_project_id

_CREDENTIALS = {"token": "t", "org_key": "o", "base_url": "http://unit.invalid"}


class _Run(Execution):
    tool_key = "test.tool"


def _dto(project_id: str | None) -> dict:
    return {
        "executionId": "exec-1",
        "projectId": project_id,
        "tool": {"key": _Run.tool_key, "version": "1.0.0"},
    }


@pytest.fixture(autouse=True)
def _fresh_clients():
    DeepOriginClient.close_all()
    yield
    DeepOriginClient.close_all()


@pytest.fixture
def shared() -> DeepOriginClient:
    """A client with no project selected, as notebooks build it."""
    return DeepOriginClient(**_CREDENTIALS)


def test_require_client_project_id_returns_client_value(shared) -> None:
    shared.project_id = "A"
    assert require_client_project_id(shared) == "A"


def test_require_client_project_id_rejects_missing(shared) -> None:
    with pytest.raises(DeepOriginException, match="client.project_id"):
        require_client_project_id(shared)


def test_require_client_project_id_rejects_entity_mismatch(shared) -> None:
    shared.project_id = "A"
    with pytest.raises(DeepOriginException, match="does not match"):
        require_client_project_id(shared, entity_project_id="B")


def test_clients_bound_to_different_projects_are_distinct(shared) -> None:
    a = DeepOriginClient(**_CREDENTIALS, project_id="A")
    b = DeepOriginClient(**_CREDENTIALS, project_id="B")

    assert a is not b and a is not shared
    assert (a.project_id, b.project_id, shared.project_id) == ("A", "B", None)
    assert DeepOriginClient(**_CREDENTIALS, project_id=" A ") is a


def test_shared_client_stays_cached_after_selecting_a_project(shared) -> None:
    shared.project_id = "A"
    assert DeepOriginClient(**_CREDENTIALS) is shared


def test_selecting_a_first_project_is_logged(shared, caplog) -> None:
    with caplog.at_level(logging.WARNING):
        shared.project_id = "A"
    assert "Project changed from none to A" in caplog.text


@pytest.mark.parametrize("value", ["B", None])
def test_assignment_cannot_leave_a_selected_project(shared, value) -> None:
    shared.project_id = "A"
    with pytest.raises(DeepOriginException, match="will not change"):
        shared.project_id = value
    assert shared.project_id == "A"


@pytest.mark.parametrize("value", ["B", None])
def test_bound_client_never_changes_project(value) -> None:
    bound = DeepOriginClient(**_CREDENTIALS, project_id="A")
    with pytest.raises(DeepOriginException):
        bound.project_id = value
    with pytest.raises(DeepOriginException, match="is bound to"):
        bound._switch_project(value)
    assert bound.project_id == "A"


def test_projects_load_switches_the_shared_client(shared, monkeypatch) -> None:
    rows = {"data": [{"id": "A", "name": "a"}, {"id": "B", "name": "b"}]}
    monkeypatch.setattr(shared.projects, "list", lambda: rows)

    projects.load("a", client=shared)
    projects.load("b", client=shared)

    assert shared.project_id == "B"


def test_for_project_leaves_the_caller_and_the_cache_alone(shared) -> None:
    shared.project_id = "A"
    cached = dict(DeepOriginClient._instances)
    shared.tag = "billing-tag"

    scoped = shared.for_project("B")

    assert (scoped.project_id, shared.project_id) == ("B", "A")
    assert DeepOriginClient._instances == cached
    assert scoped.tag == "billing-tag"
    assert scoped.results._c is scoped
    assert scoped._client is shared._client


def test_for_project_follows_a_token_refresh(shared) -> None:
    scoped = shared.for_project("B")
    shared.token = "refreshed"
    assert scoped.token == "refreshed"


def test_closing_a_scoped_client_keeps_the_connection(shared) -> None:
    shared.for_project("B").close()
    assert not shared._client.is_closed


def test_restore_from_another_project_raises(shared) -> None:
    shared.project_id = "A"
    with pytest.raises(DeepOriginException, match="will not change"):
        _Run.from_dto(_dto("B"), client=shared)
    assert shared.project_id == "A"


def test_restore_with_a_scoped_client_leaves_the_caller_alone(shared) -> None:
    shared.project_id = "A"

    run = _Run.from_dto(_dto("B"), client=shared.for_project("B"))

    assert (run.client.project_id, shared.project_id) == ("B", "A")


def test_restore_in_the_selected_project_works(shared) -> None:
    shared.project_id = "A"
    assert _Run.from_dto(_dto("A"), client=shared).client is shared


def test_restore_with_no_project_selected_selects_the_runs(shared) -> None:
    _Run.from_dto(_dto("B"), client=shared)
    assert shared.project_id == "B"


_NO_PROJECT_KEY = {k: v for k, v in _dto(None).items() if k != "projectId"}


@pytest.mark.parametrize("dto", [_dto(None), _NO_PROJECT_KEY])
def test_restore_without_a_project_changes_nothing(shared, dto) -> None:
    shared.project_id = "A"
    _Run.from_dto(dto, client=shared)
    assert shared.project_id == "A"


def test_listing_with_no_project_selects_none(shared, monkeypatch) -> None:
    rows = {"data": [_dto("A"), _dto("B")]}
    monkeypatch.setattr(shared.executions, "list", lambda **_: rows)

    runs = _Run.list(client=shared)

    assert [run.client.project_id for run in runs] == ["A", "B"]
    assert shared.project_id is None


def test_loaded_objects_keep_a_scoped_client(shared, monkeypatch) -> None:
    scoped = shared.for_project("B")
    record = {"id": "lig-1", "smiles": "CCO"}
    monkeypatch.setattr(scoped.entities, "get_ligand", lambda **_: record)

    ligand = Ligand.from_id("lig-1", client=scoped, download=False)

    assert ligand._client is scoped
    assert copy.deepcopy(ligand)._client is scoped
    assert pickle.loads(pickle.dumps(ligand))._client is None


def test_objects_from_the_shared_client_keep_nothing(shared, monkeypatch) -> None:
    record = {"id": "lig-1", "smiles": "CCO"}
    monkeypatch.setattr(shared.entities, "get_ligand", lambda **_: record)

    ligand = Ligand.from_id("lig-1", client=shared, download=False)

    assert ligand._client is None
    assert LigandSet(ligands=[ligand]).ligands[0]._client is None
