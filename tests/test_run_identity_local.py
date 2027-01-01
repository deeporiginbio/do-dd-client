"""Mock-server tests for the names and the run-scoped listing of a run's executions."""

from __future__ import annotations

from typing import Any

import pytest

from deeporigin.drug_discovery import Enumerator, Ligand, LigandSearch, run_identity
from deeporigin.drug_discovery.run_identity import (
    EXECUTION_STEP_DOCK,
    EXECUTION_STEP_ENUM,
    EXECUTION_STEP_SEARCH,
    execution_name,
    list_run_executions,
    list_runs,
    param_hash,
    select_execution,
)
from deeporigin.exceptions import RunMismatchError
from deeporigin.platform import DeepOriginClient
from deeporigin.platform.constants import TOOL_KEYS_AND_VERSIONS
from tests.ligand_registration_helpers import new_project_id, new_run_id, run_client

_QUOTED = "Quoted"
_COMPLETED = "Completed"
_DOCKING = TOOL_KEYS_AND_VERSIONS["constrained_docking"]
_PARENT_SMILES = "Brc1ccccc1"
_QUERY_SMILES = "CC(=O)Nc1ccc(O)cc1"
_LIGANDS = [{"id": "ligand-1", "smiles": "CCO"}, {"id": "ligand-2", "smiles": "CCN"}]


def _quote_body(name: str | None = None) -> dict[str, Any]:
    """Return the body of a quote-only create of a tool that has no special mock path."""
    body: dict[str, Any] = {
        "inputs": {"ligands": _LIGANDS},
        "outputs": {},
        "metadata": {},
        "approveAmount": -1,
    }
    if name is not None:
        body["name"] = name
    return body


def _create_quote(client: DeepOriginClient, name: str | None = None) -> dict[str, Any]:
    """Create a quote through the SDK, which stamps the client's session on it."""
    return client.executions.create(
        tool_key=_DOCKING["tool_key"],
        tool_version=_DOCKING["tool_version"],
        data=_quote_body(name),
    )


def _create_unstamped(client: DeepOriginClient) -> dict[str, Any]:
    """Create a quote with a raw request that carries no session at all."""
    body = _quote_body(execution_name(new_run_id(), EXECUTION_STEP_DOCK, "r0-s1", {}))
    body["projectId"] = client.project_id
    return client.post_json(
        f"/tools/{client.org_key}/tools/{_DOCKING['tool_key']}/"
        f"{_DOCKING['tool_version']}/executions",
        body=body,
    )


def test_mock_async_create_persists_name_and_the_wrapper_stamps_session() -> None:
    """The quote path keeps the request's name, and every execution keeps its session."""
    run_id, project = new_run_id(), new_project_id()
    rc = run_client(run_id, project)
    name = execution_name(run_id, EXECUTION_STEP_DOCK, "r0-s1", {"ligands": ["a"]})

    created = _create_quote(rc, name)
    unnamed = _create_quote(rc)

    assert created["status"] == _QUOTED
    assert created["name"] == name
    assert created["session"] == run_id
    stored = rc.executions.get(created["executionId"])
    assert stored["name"] == name
    assert stored["session"] == run_id
    assert stored["projectId"] == project
    # Without a name the execution still has none.
    assert unnamed["name"] is None
    assert rc.executions.get(unnamed["executionId"])["name"] is None
    assert rc.executions.get(unnamed["executionId"])["session"] == run_id


def test_mock_session_filter_is_exact() -> None:
    """A session filter returns only that session: not another one, and not an unstamped row."""
    first_run, second_run, project = new_run_id(), new_run_id(), new_project_id()
    first, second = run_client(first_run, project), run_client(second_run, project)
    mine = _create_quote(
        first, execution_name(first_run, EXECUTION_STEP_DOCK, "r0-s1", {})
    )
    theirs = _create_quote(second)
    unstamped = _create_unstamped(first)
    assert "session" not in unstamped

    def listed(**kwargs: Any) -> set[str]:
        response = first.executions.list(
            project_id=project, fetch_all_pages=True, page_size=100, **kwargs
        )
        return {row["executionId"] for row in response["data"]}

    assert listed(session=first_run) == {mine["executionId"]}
    assert listed(session=second_run) == {theirs["executionId"]}
    assert listed(session=new_run_id()) == set()
    # Without a session filter every execution of the project is listed.
    assert listed() == {
        mine["executionId"],
        theirs["executionId"],
        unstamped["executionId"],
    }


def test_list_run_executions_on_mock() -> None:
    """Executions created through real tool classes under a run client are listed back by name."""
    run_id, other_run_id, project = new_run_id(), new_run_id(), new_project_id()
    rc, other = run_client(run_id, project), run_client(other_run_id, project)
    enum_params = {"hit": _PARENT_SMILES, "replace_ix": [3]}
    search_params = {"hit": _QUERY_SMILES, "mode": "ecfp4"}
    enum_name = execution_name(run_id, EXECUTION_STEP_ENUM, "s1", enum_params)
    search_name = execution_name(run_id, EXECUTION_STEP_SEARCH, "ecfp4", search_params)

    enumerator = Enumerator(
        ligand=Ligand.from_smiles(_PARENT_SMILES),
        job_type="SCAFFOLD",
        replace_ix=3,
        client=rc,
    )
    enumerator.name = enum_name
    enumerator.run()
    search = LigandSearch(query=Ligand.from_smiles(_QUERY_SMILES), client=rc)
    search.name = search_name
    search.run()
    # Another run of the project, and an execution that wears our name under another session.
    foreign_enum = Enumerator(
        ligand=Ligand.from_smiles(_PARENT_SMILES),
        job_type="SCAFFOLD",
        replace_ix=3,
        client=other,
    )
    foreign_enum.name = enum_name
    foreign_enum.run()
    _create_quote(other, execution_name(other_run_id, EXECUTION_STEP_DOCK, "r0-s1", {}))
    _create_quote(rc, "an unrelated label")
    _create_quote(rc)

    rows = list_run_executions(rc, run_id=run_id, project_id=project)

    assert sorted(rows["execution_id"]) == sorted([enumerator.id, search.id])
    assert rows["name"].is_unique
    by_step = rows.set_index("step")
    assert by_step.loc[EXECUTION_STEP_ENUM, "name"] == enum_name
    assert by_step.loc[EXECUTION_STEP_ENUM, "execution_id"] == enumerator.id
    assert by_step.loc[EXECUTION_STEP_ENUM, "index"] == "s1"
    assert by_step.loc[EXECUTION_STEP_ENUM, "hash"] == param_hash(enum_params)
    assert by_step.loc[EXECUTION_STEP_SEARCH, "execution_id"] == search.id
    assert by_step.loc[EXECUTION_STEP_SEARCH, "hash"] == param_hash(search_params)
    assert set(rows["status"]) == {_COMPLETED}
    assert rows["started_known"].all()

    adopted = select_execution(
        rows,
        step=EXECUTION_STEP_ENUM,
        index="s1",
        hash=param_hash(enum_params),
        adopt_failed=False,
    )
    assert adopted["execution_id"] == enumerator.id
    with pytest.raises(RunMismatchError):
        select_execution(
            rows,
            step=EXECUTION_STEP_ENUM,
            index="s1",
            hash=param_hash({**enum_params, "replace_ix": [4]}),
        )
    # The other run lists its own execution only: the enumeration that wears the
    # first run's name is neither run's.
    other_rows = list_run_executions(other, run_id=other_run_id, project_id=project)
    assert other_rows["step"].tolist() == [EXECUTION_STEP_DOCK]
    assert foreign_enum.id not in set(other_rows["execution_id"])
    assert foreign_enum.id not in set(rows["execution_id"])


def test_list_runs_on_mock_finds_both_runs_of_a_project() -> None:
    """The listing of runs groups the project's named executions by session."""
    run_id, other_run_id, project = new_run_id(), new_run_id(), new_project_id()
    rc, other = run_client(run_id, project), run_client(other_run_id, project)
    _create_quote(rc, execution_name(run_id, EXECUTION_STEP_DOCK, "r0-s1", {"n": 1}))
    _create_quote(rc, execution_name(run_id, EXECUTION_STEP_DOCK, "r0-s2", {"n": 2}))
    _create_quote(other, execution_name(other_run_id, EXECUTION_STEP_DOCK, "r0-s1", {}))
    _create_quote(rc, "an unrelated label")

    runs = list_runs(rc, project_id=project).set_index("run_id")

    assert set(runs.index) == {run_id, other_run_id}
    assert runs.loc[run_id, "n_executions"] == 2
    assert runs.loc[run_id, "states"] == {_QUOTED: 2}
    assert runs.loc[other_run_id, "n_executions"] == 1
    assert runs.loc[run_id, "run8"] == run_id[:8]
    # Quotes are not committed cost, whatever the mock quotes them at.
    assert runs["committed_cost"].tolist() == [0.0, 0.0]


def test_a_run_whose_executions_span_pages_is_listed_whole(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With one execution a page the listing still returns every one of them.

    The platform serves a listing in pages; a run that saw only the first page
    would create and confirm the work of the others a second time.
    """
    run_id, project = new_run_id(), new_project_id()
    rc = run_client(run_id, project)
    names = [
        execution_name(run_id, EXECUTION_STEP_DOCK, f"r0-s{position}", {"n": position})
        for position in range(3)
    ]
    created = [_create_quote(rc, name)["executionId"] for name in names]
    monkeypatch.setattr(run_identity, "_PAGE_SIZE", 1)

    rows = list_run_executions(rc, run_id=run_id, project_id=project)
    runs = list_runs(rc, project_id=project).set_index("run_id")

    assert sorted(rows["execution_id"]) == sorted(created)
    assert sorted(rows["name"]) == sorted(names)
    assert runs.loc[run_id, "n_executions"] == 3
