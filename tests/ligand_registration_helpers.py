"""Helpers shared by the mock-server tests of ligand registration."""

from __future__ import annotations

import re
import uuid

import pandas as pd

from deeporigin.platform import DeepOriginClient

ETHANOL = "CCO"
ETHANOL_OTHER_SPELLING = "OCC"
PLATFORM_ID = re.compile(r"^[0-9A-HJKMNP-TV-Z]{13}$")
"""A platform ligand id: 13 characters of the Crockford base32 alphabet."""


def new_run_id() -> str:
    """Return a run id of the kind a notebook would paste in."""
    return str(uuid.uuid4())


def new_project_id() -> str:
    """Return a project id no other test uses, so each test has an empty project."""
    return "09" + uuid.uuid4().hex[:11].upper()


def run_client(run_id: str, project_id: str) -> DeepOriginClient:
    """Return a client whose session is the run id, as the run's client is built."""
    client = DeepOriginClient.from_local(_session=run_id, retry_backoff_factor=0.0)
    client.project_id = project_id
    return client


def alcohols(n: int, *, prefix: str = "") -> pd.DataFrame:
    """Return ``n`` candidates that are distinct, parsable structures."""
    return pd.DataFrame(
        {
            "candidate_id": [f"{prefix}abcdefgh-{i:06d}" for i in range(n)],
            "structure_key": ["C" * (i + 2) + "O" for i in range(n)],
            "source": ["search:ecfp4"] * n,
        }
    )


def project_ligands(client: DeepOriginClient) -> list[dict]:
    """Return every ligand the mock holds for the client's project."""
    return client.entities.search_ligands(
        filter_dict={"project_id": client.project_id}, limit=None
    )["data"]


def create_rows(client: DeepOriginClient, structures: list[str], **extra) -> dict:
    """Send a raw batch create for ``structures`` in the client's project."""
    rows = [
        {"smiles": smiles, "project_id": client.project_id, **extra}
        for smiles in structures
    ]
    return client.entities.batch_create_ligands(rows=rows, retry=False)
