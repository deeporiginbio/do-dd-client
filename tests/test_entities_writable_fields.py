"""Unit tests for ligand create/update field filtering."""

from types import SimpleNamespace
from typing import Any

import pytest

from deeporigin.platform.entities import Entities, _writable_ligand_set_fields


def test_writable_ligand_set_fields_strips_molprops_columns() -> None:
    """Molprops-computed ligand columns must not be sent on create/update."""
    payload = {
        "smiles": "CCO",
        "name": "ethanol",
        "formal_charge": 0,
        "molecular_weight": 46.0,
        "hbond_donor_count": 1,
        "hbond_acceptor_count": 1,
        "rotatable_bond_count": 0,
        "tpsa": 20.2,
    }

    filtered = _writable_ligand_set_fields(payload)

    assert filtered == {
        "smiles": "CCO",
        "name": "ethanol",
        "formal_charge": 0,
    }


class _RecordingClient:
    """A client that records the requests `Entities` makes and never sends one."""

    org_key = "org"
    _app = "test-app"
    _session = "test-session"

    def __init__(self) -> None:
        self.requests: list[SimpleNamespace] = []

    def post_json(self, path: str, body: dict[str, Any], **kwargs: Any) -> dict:
        self.requests.append(SimpleNamespace(path=path, body=body, kwargs=kwargs))
        return {"data": []}


@pytest.mark.parametrize(
    ("kwargs", "expected_retry"),
    [({}, True), ({"retry": True}, True), ({"retry": False}, False)],
)
def test_batch_create_ligands_passes_the_retry_switch_to_the_client(
    kwargs: dict[str, bool], expected_retry: bool
) -> None:
    """Batch create retries like any request unless the caller switches that off."""
    client = _RecordingClient()
    entities = Entities(client)  # type: ignore[arg-type]

    entities.batch_create_ligands(rows=[{"smiles": "CCO", "name": "a"}], **kwargs)

    (request,) = client.requests
    assert request.path == "/data-platform/org/ligands/batch/create"
    assert request.kwargs == {"retry": expected_retry}
    (row,) = request.body["rows"]
    assert row["tags"] == {"app": "test-app", "session": "test-session"}
