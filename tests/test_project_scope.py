"""Tests for the project scope rules on clients, restores and loaded objects."""

from __future__ import annotations

import copy
import logging
import pickle
import threading

import pytest

from deeporigin.drug_discovery.execution import Execution
from deeporigin.drug_discovery.structures.ligand import Ligand
from deeporigin.exceptions import DeepOriginException
from deeporigin.platform.client import DeepOriginClient
from deeporigin.platform.project_scope import adopt_scope, require_client_project_id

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
    with pytest.raises(DeepOriginException, match="projects.load"):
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


@pytest.mark.parametrize("value", [_dto("B") | {"tool": {"key": "other.tool"}}])
def test_a_failed_restore_selects_nothing(shared, value) -> None:
    with pytest.raises(ValueError, match="tool.key|expected"):
        _Run.from_dto(value, client=shared)
    assert shared.project_id is None


def test_a_selection_waits_for_the_one_in_progress(shared) -> None:
    refused: list[str] = []

    def select() -> None:
        try:
            shared.project_id = "B"
        except DeepOriginException:
            refused.append("B")

    with shared._project_lock:
        thread = threading.Thread(target=select)
        thread.start()
        thread.join(0.2)
        assert shared.project_id is None
        shared.project_id = "A"
    thread.join(5)

    assert shared.project_id == "A" and refused == ["B"]


def test_a_getter_stamps_results_but_not_the_runs_inputs(shared) -> None:
    class _Getter(_Run):
        def get_results(self) -> list:
            return [self.held, Ligand.from_smiles("CCN")]

    run = _Getter.from_dto(_dto("A"), client=shared)
    run.held = Ligand.from_smiles("CCO")
    run.held.project_id = "elsewhere"

    held, produced = run.get_results()

    assert (held.project_id, produced.project_id) == ("elsewhere", "A")


def test_env_project_preselection_is_logged(monkeypatch, caplog) -> None:
    monkeypatch.setenv("DO_AUTH_TOKEN", "t")
    monkeypatch.setenv("DO_ORG_KEY", "o")
    monkeypatch.setenv("DO_BASE_URL", _CREDENTIALS["base_url"])
    client = DeepOriginClient.from_env_variables()
    monkeypatch.setenv("DO_PROJECT_ID", "E")

    with caplog.at_level(logging.WARNING):
        assert DeepOriginClient.from_env_variables() is client

    assert "Project changed from none to E" in caplog.text


def test_copies_keep_a_scoped_client_and_pickles_drop_it(shared) -> None:
    ligand = Ligand.from_smiles("CCO")
    adopt_scope(ligand, shared.for_project("B"))

    assert ligand.project_id == "B"
    assert copy.copy(ligand)._client is ligand._client
    assert copy.deepcopy(ligand)._client is ligand._client
    assert pickle.loads(pickle.dumps(ligand))._client is None
