"""Local mock-server tests for :class:`~deeporigin.drug_discovery.secondary_pharma.SecondaryPharmacology`.

Both execution paths run against the local mock: the ligand-ml path is
served/sync (mirrors Admet); the docking path is a minimal async completion
(mirrors Metabolism's async path) that indexes real result-explorer rows via
``_inject_secondary_pharma_docking_tool_execution_results``, so
``get_results()``/``get_poses()``'s result-explorer branch gets real coverage
here, not just the ``jobOutputs``-fallback branch exercised by the hand-built
DTO tests below. The full Argo submit/poll/complete *timing* is still
integration-only (dev/staging) -- this mock completes near-instantly, it
doesn't simulate a real multi-minute workflow.
"""

from __future__ import annotations

import asyncio
import base64
from collections.abc import Iterator
import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch
import uuid

import pandas as pd
import pytest

from deeporigin.drug_discovery import (
    BRD_DATA_DIR,
    Ligand,
    Panel,
    PanelSelection,
    SecondaryPharmacology,
)
from deeporigin.drug_discovery.ligand_list_file import ligand_rows_from_inputs
from deeporigin.drug_discovery.structures.pose import Pose, PoseSet
from deeporigin.exceptions import DeepOriginException
from deeporigin.platform.constants import (
    TERMINAL_STATES,
    TOOL_KEYS_AND_VERSIONS,
    is_success_status,
)
from deeporigin.plots import WHITE_RED_HAZARD_PALETTE
from deeporigin.utils.constants import (
    INLINE_LIGAND_CAP,
    QUOTE_APPROVE_AMOUNT,
    SYNC_RUN_INGESTION_TIMEOUT_SECONDS,
)
from tests.conftest import check_tool_exists
from tests.mock_server.routers.tools import (
    MOCK_SECONDARY_PHARMA_PANEL,
    MOCK_SECONDARY_PHARMA_PANEL_METHODS,
    MOCK_SECONDARY_PHARMA_PANEL_TYPES,
    MOCK_SECONDARY_PHARMA_PANEL_VERSION,
    MOCK_SECONDARY_PHARMA_POSE_SDF_PATH,
    MOCK_SECONDARY_PHARMA_RECEPTOR_PDB_PATH,
    MOCK_SECONDARY_PHARMA_TOOL_VERSION_MALFORMED_PANEL,
    MOCK_SECONDARY_PHARMA_TOOL_VERSION_UNPUBLISHED_PANEL,
    MOCK_SECONDARY_PHARMA_TOOL_VERSION_UNREGISTERED,
    MOCK_SECONDARY_PHARMA_TOOL_VERSION_WITHOUT_PANEL_VERSION,
    MOCK_SECONDARY_PHARMA_TOOL_VERSION_WITHOUT_UNIPROTS,
    MOCK_SECONDARY_PHARMA_UNPUBLISHED_PANEL_VERSION,
    _synthesize_secondary_pharma_ligand_ml_row,
)

if TYPE_CHECKING:
    from deeporigin.platform.client import DeepOriginClient

_CFG = TOOL_KEYS_AND_VERSIONS["secondary_pharma"]
_PANEL_ACCESSIONS = [accession for accession, _, _ in MOCK_SECONDARY_PHARMA_PANEL]


@pytest.fixture(autouse=True)
def _empty_panel_store(test_server: Any) -> Iterator[None]:
    """Start each test with no stored panel results.

    A run reuses stored cells, so results left by an earlier test would turn a later
    run's own rows into reused ones. Tests that exercise reuse store what they need
    themselves. Does nothing against a real environment.
    """

    def _clear() -> None:
        if test_server is not None:
            test_server._results[:] = [
                rec
                for rec in test_server._results
                if rec.get("tool_key") != _CFG["tool_key"]
            ]

    _clear()
    yield
    _clear()


def _assert_tool_available(client: DeepOriginClient) -> None:
    """Require the mock secondary-pharma definition."""
    assert check_tool_exists(client, _CFG["tool_key"], _CFG["tool_version"])


def _upload_mock_panel_receptor(client: DeepOriginClient) -> None:
    """Stage a panel receptor PDB under the mock ``protected`` org namespace."""
    fixture = Path(__file__).parent / "fixtures" / "1eby.pdb"
    content = fixture.read_bytes()
    files = {
        "file": (fixture.name, content, "application/octet-stream"),
    }
    client._put(f"/files/{MOCK_SECONDARY_PHARMA_RECEPTOR_PDB_PATH}", files=files)


def _definition_enum(client: DeepOriginClient) -> list[str]:
    """UniProt panel enum from the mock tool definition (independent of the class)."""
    definition = client.tools.get(
        tool_key=_CFG["tool_key"],
        tool_version=_CFG["tool_version"],
    )
    return definition["inputs"]["properties"]["uniprots"]["items"]["enum"]


# --- construction & validation -----------------------------------------------


def test_secondary_pharma_construct_copies_definition_enum(
    client: DeepOriginClient,
) -> None:
    """Construction fetches the live tool definition; ``tool_version`` stays pinned."""
    _assert_tool_available(client)
    ligand = Ligand.from_smiles("CCO")
    job = SecondaryPharmacology(ligands=[ligand], method="docking", client=client)

    assert _definition_enum(client) == _PANEL_ACCESSIONS
    assert job.tool_version == "3"
    assert job.method == "docking"
    assert job.uniprots is None


def test_secondary_pharma_panel_lists_accessions_and_gene_names(
    client: DeepOriginClient,
) -> None:
    """``get_panel()`` needs no ligand or instance and returns accession/gene_name rows."""
    _assert_tool_available(client)
    df = SecondaryPharmacology.get_panel(client=client)
    assert list(df["uniprot_id"]) == _PANEL_ACCESSIONS
    assert list(df["gene_name"]) == [gene for _, gene, _ in MOCK_SECONDARY_PHARMA_PANEL]


def test_secondary_pharma_panel_default_truncates_full_does_not(
    client: DeepOriginClient,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A panel larger than the preview size is truncated by default, not with ``full=True``.

    Runs against the mock server's real (4-member) panel -- the only patch is
    the module's own preview-size constant, an internal tuning knob, not
    simulated platform behavior. `client.tools.get()` is never replaced.
    """
    _assert_tool_available(client)
    monkeypatch.setattr(
        "deeporigin.drug_discovery.secondary_pharma._PANEL_PREVIEW_ROWS", 2
    )

    preview = SecondaryPharmacology.get_panel(client=client)
    assert len(preview) == 2
    assert list(preview["uniprot_id"]) == _PANEL_ACCESSIONS[:2]
    assert "2 of 4" in capsys.readouterr().out

    full = SecondaryPharmacology.get_panel(full=True, client=client)
    assert len(full) == len(_PANEL_ACCESSIONS)
    assert list(full["uniprot_id"]) == _PANEL_ACCESSIONS


def test_secondary_pharma_requires_method(client: DeepOriginClient) -> None:
    """``method`` is required; omitting it names both valid values."""
    _assert_tool_available(client)
    ligand = Ligand.from_smiles("CCO")
    with pytest.raises(ValueError, match="docking.*ligand-ml"):
        SecondaryPharmacology(ligands=[ligand], client=client)


def test_secondary_pharma_requires_ligands_unless_self_test(
    client: DeepOriginClient,
) -> None:
    """``ligands`` is required unless ``self_test=True``."""
    _assert_tool_available(client)
    with pytest.raises(ValueError, match="self_test"):
        SecondaryPharmacology(method="docking", client=client)

    job = SecondaryPharmacology(self_test=True, method="ligand-ml", client=client)
    assert job.ligands == []
    assert job.self_test is True


def test_secondary_pharma_self_test_rejects_ligands(client: DeepOriginClient) -> None:
    """``self_test=True`` with ``ligands`` given is rejected, not silently ignored.

    The platform tool discards ``ligands`` for a self_test run (baked
    gefitinib is scored instead) -- passing both would otherwise silently
    drop the caller's ligands with no signal.
    """
    _assert_tool_available(client)
    ligand = Ligand.from_smiles("CCO")
    with pytest.raises(ValueError, match="ignored when self_test"):
        SecondaryPharmacology(
            ligands=[ligand], self_test=True, method="ligand-ml", client=client
        )


def test_secondary_pharma_self_test_rejects_docking(client: DeepOriginClient) -> None:
    """``self_test=True`` with ``method="docking"`` is rejected at construction.

    The platform always routes a self_test run through the served
    ligand-ml path regardless of ``method`` -- a docking-shaped result
    never materializes, so this combination would otherwise silently
    misbehave downstream in ``get_results()``/``watch()`` instead of
    failing clearly up front.
    """
    _assert_tool_available(client)
    with pytest.raises(ValueError, match="self_test=True is not supported"):
        SecondaryPharmacology(self_test=True, method="docking", client=client)


def test_secondary_pharma_uniprots_constructor_rejects_unknown(
    client: DeepOriginClient,
) -> None:
    """An accession outside the live panel enum is rejected at construction."""
    _assert_tool_available(client)
    ligand = Ligand.from_smiles("CCO")
    with pytest.raises(ValueError, match="Unknown"):
        SecondaryPharmacology(
            ligands=[ligand], uniprots=["Q99999"], method="docking", client=client
        )


def test_secondary_pharma_uniprots_setter_validation(client: DeepOriginClient) -> None:
    """Draft ``uniprots`` can be replaced, cleared, or rejected."""
    _assert_tool_available(client)
    ligand = Ligand.from_smiles("CCO")
    job = SecondaryPharmacology(ligands=[ligand], method="docking", client=client)

    job.uniprots = [_PANEL_ACCESSIONS[0]]
    assert job.uniprots == [_PANEL_ACCESSIONS[0]]

    job.uniprots = None
    assert job.uniprots is None

    with pytest.raises(ValueError, match="Unknown"):
        job.uniprots = ["not-an-accession"]
    with pytest.raises(ValueError, match="non-empty"):
        job.uniprots = []
    with pytest.raises(ValueError, match="duplicates"):
        job.uniprots = [_PANEL_ACCESSIONS[0], _PANEL_ACCESSIONS[0]]


def test_secondary_pharma_default_name(client: DeepOriginClient) -> None:
    """An omitted ``name`` is generated from method/ligands/uniprots/self_test."""
    _assert_tool_available(client)
    ligand = Ligand.from_smiles("CCO")

    job = SecondaryPharmacology(ligands=[ligand], method="docking", client=client)
    assert job.name == "SecondaryPharma (docking): 1 ligand vs full panel"

    job2 = SecondaryPharmacology(self_test=True, method="ligand-ml", client=client)
    assert job2.name == "SecondaryPharma (ligand-ml): self-test vs full panel"

    job3 = SecondaryPharmacology(
        ligands=[ligand],
        method="docking",
        uniprots=_PANEL_ACCESSIONS[:2],
        client=client,
    )
    assert "2 panel targets" in job3.name


# --- method gating -------------------------------------------------------------


def test_secondary_pharma_run_rejects_docking_method(client: DeepOriginClient) -> None:
    """``run()`` is ligand-ml only; docking must use ``start()``."""
    _assert_tool_available(client)
    ligand = Ligand.from_smiles("CCO")
    job = SecondaryPharmacology(ligands=[ligand], method="docking", client=client)
    with pytest.raises(ValueError, match="start\\("):
        job.run()


def test_secondary_pharma_start_rejects_ligand_ml_method(
    client: DeepOriginClient,
) -> None:
    """``start()`` is docking only; ligand-ml must use ``run()``."""
    _assert_tool_available(client)
    ligand = Ligand.from_smiles("CCO")
    job = SecondaryPharmacology(ligands=[ligand], method="ligand-ml", client=client)
    with pytest.raises(ValueError, match="run\\("):
        job.start()


@pytest.mark.parametrize(
    "quote_kwargs",
    [{"quote": True}, {"approve_amount": QUOTE_APPROVE_AMOUNT}, {"approve_amount": 0}],
    ids=["quote-true", "quote-sentinel", "zero-amount"],
)
def test_secondary_pharma_start_quote_raises(
    client: DeepOriginClient, quote_kwargs: dict[str, Any]
) -> None:
    """The docking path refuses a quote the same way ``run()`` does.

    Billing is skipped for the tool, not for one method, so a docking quote
    would run the full docking panel -- the more expensive of the two paths.
    """
    _assert_tool_available(client)
    ligand = Ligand.from_smiles("CCO")
    job = SecondaryPharmacology(ligands=[ligand], method="docking", client=client)

    with pytest.raises(ValueError, match="not billed"):
        job.start(**quote_kwargs)

    assert job.id is None
    assert ligand.id is None


def test_secondary_pharma_watch_rejects_ligand_ml_method(
    client: DeepOriginClient,
) -> None:
    """``watch()`` is docking only -- ligand-ml never has an in-flight async job."""
    _assert_tool_available(client)
    ligand = Ligand.from_smiles("CCO")
    job = SecondaryPharmacology(ligands=[ligand], method="ligand-ml", client=client)

    async def _run() -> None:
        with pytest.raises(ValueError, match="run\\("):
            await job.watch()

    asyncio.run(_run())


def test_secondary_pharma_get_poses_rejects_ligand_ml_method(
    client: DeepOriginClient,
) -> None:
    """``get_poses()`` is docking only."""
    _assert_tool_available(client)
    ligand = Ligand.from_smiles("CCO")
    job = SecondaryPharmacology(ligands=[ligand], method="ligand-ml", client=client)
    with pytest.raises(ValueError, match="get_results\\("):
        job.get_poses()


def test_secondary_pharma_get_poses_rejects_self_test(client: DeepOriginClient) -> None:
    """``get_poses()`` refuses a self_test docking run.

    The constructor rejects ``self_test=True`` with ``method="docking"``
    outright (see ``test_secondary_pharma_self_test_rejects_docking``), but
    a legacy execution created before that guard existed can still
    rehydrate via ``from_dto`` into this exact shape -- this test covers
    that path via a hand-built DTO, not the constructor. The platform's
    baked test ligand has no ligand id, so no panel_poses rows are ever
    published for it -- get_poses() would otherwise either raise an opaque
    "no results" error or (if jobOutputs happened to carry the rows) fail
    inside Pose.from_json on the missing ligand_id.
    """
    job = SecondaryPharmacology.from_dto(
        _hand_built_docking_dto(self_test=True), client=client
    )
    with pytest.raises(ValueError, match="self_test"):
        job.get_poses()


def test_secondary_pharma_run_revalidates_mutated_uniprots(
    client: DeepOriginClient,
) -> None:
    """An in-place ``uniprots`` mutation is caught at ``run()``, not just the setter."""
    _assert_tool_available(client)
    ligand = Ligand.from_smiles("CCO")
    job = SecondaryPharmacology(
        ligands=[ligand],
        method="ligand-ml",
        uniprots=[_PANEL_ACCESSIONS[0]],
        client=client,
    )
    job.uniprots.append("not-an-accession")  # bypasses the setter
    with pytest.raises(ValueError, match="Unknown"):
        job.run()


def test_secondary_pharma_run_validates_effort_even_on_ligand_ml(
    client: DeepOriginClient,
) -> None:
    """Out-of-range ``effort`` is rejected on ``run()`` too, not just ``start()``.

    The schema has no conditional relaxation of effort's 1-5 bound for the
    ligand-ml path, so an out-of-range value would otherwise reach the
    platform and fail there instead of locally.
    """
    _assert_tool_available(client)
    ligand = Ligand.from_smiles("CCO")
    job = SecondaryPharmacology(
        ligands=[ligand], method="ligand-ml", effort=9, client=client
    )
    with pytest.raises(DeepOriginException, match="effort"):
        job.run()


def test_secondary_pharma_start_validates_effort_before_any_sync(
    client: DeepOriginClient,
) -> None:
    """Out-of-range ``effort`` is rejected before ligand sync / submission."""
    _assert_tool_available(client)
    ligand = Ligand.from_smiles("CCO")
    job = SecondaryPharmacology(
        ligands=[ligand], method="docking", effort=9, client=client
    )
    with pytest.raises(DeepOriginException, match="effort"):
        job.start()
    assert ligand.id is None, "sync must not have run before the effort check"


def test_secondary_pharma_batch_size_rejects_non_positive(
    client: DeepOriginClient,
) -> None:
    """``batch_size`` must be a positive integer, checked at construction.

    Unlike ``effort``, ``batch_size`` has no setter (read-only after
    construction), so there's no separate "validated again before
    submission" path to test -- construction is the only place it can go
    wrong.
    """
    _assert_tool_available(client)
    ligand = Ligand.from_smiles("CCO")
    with pytest.raises(ValueError, match="batch_size"):
        SecondaryPharmacology(
            ligands=[ligand], method="docking", batch_size=0, client=client
        )
    with pytest.raises(ValueError, match="batch_size"):
        SecondaryPharmacology(
            ligands=[ligand], method="docking", batch_size=-5, client=client
        )


def test_secondary_pharma_repr_names_correct_entry_point(
    client: DeepOriginClient,
) -> None:
    """``repr()`` points at ``run()`` or ``start()`` matching ``method``.

    Both methods are always present on the instance but only one works;
    the repr hint is the notebook-facing cue for which one to call.
    """
    _assert_tool_available(client)
    ligand = Ligand.from_smiles("CCO")

    ml_job = SecondaryPharmacology(ligands=[ligand], method="ligand-ml", client=client)
    assert repr(ml_job).endswith("# call run() to execute synchronously")

    dock_job = SecondaryPharmacology(ligands=[ligand], method="docking", client=client)
    assert repr(dock_job).endswith("# call start() to execute asynchronously")


# --- payload building -----------------------------------------------------------


def test_secondary_pharma_make_inputs_omits_ligands_for_self_test(
    client: DeepOriginClient,
) -> None:
    """``self_test=True`` runs have no ligands, so the ``ligands`` key is omitted.

    (The omission itself is just "no ligands to send" -- ``_make_inputs``
    doesn't special-case ``self_test``; any empty ``self._ligands`` omits
    the key the same way. The constructor is what ties the two together by
    requiring ``self_test`` whenever ``ligands`` is empty.)
    """
    _assert_tool_available(client)
    job = SecondaryPharmacology(self_test=True, method="ligand-ml", client=client)
    inputs = job._make_inputs()
    assert "ligands" not in inputs
    assert inputs["self_test"] is True
    assert inputs["methods"] == ["ligand-ml"]


def test_secondary_pharma_make_inputs_ligand_ml_omits_id_when_unsynced(
    client: DeepOriginClient,
) -> None:
    """Ligand-ml rows omit ``id`` for a ligand with none (never synced).

    Not sent as ``id=None`` -- ``id`` must be a string when present, but
    isn't required at all, so omitting it is the schema-valid option.
    """
    _assert_tool_available(client)
    ligand = Ligand.from_smiles("CCO")
    assert ligand.id is None
    job = SecondaryPharmacology(ligands=[ligand], method="ligand-ml", client=client)
    inputs = job._make_inputs()
    assert inputs["ligands"] == [{"smiles": "CCO"}]
    assert ligand.id is None, "ligand-ml path must not sync/mutate ligands"


def test_secondary_pharma_make_inputs_docking_uses_ligand_id_directly(
    client: DeepOriginClient,
) -> None:
    """Docking rows use ``lig.id``/``lig.smiles`` as-is, assuming a prior sync."""
    _assert_tool_available(client)
    ligand = Ligand.from_smiles("CCO")
    ligand.id = "manually-set-id"
    job = SecondaryPharmacology(ligands=[ligand], method="docking", client=client)
    inputs = job._make_inputs()
    assert inputs["ligands"] == [{"id": "manually-set-id", "smiles": "CCO"}]


def test_secondary_pharma_make_inputs_ligand_ml_above_cap_uses_synced_file(
    client: DeepOriginClient,
) -> None:
    """Above the inline cap, ligand-ml syncs ligands and sends a Ligand list file.

    Preflight requires ``id`` on every file row, so the unsynced-ligand-ml
    shortcut above doesn't apply here.
    """
    _assert_tool_available(client)
    ligands = [Ligand.from_smiles("C" * (i + 1)) for i in range(INLINE_LIGAND_CAP + 1)]
    job = SecondaryPharmacology(ligands=ligands, method="ligand-ml", client=client)
    inputs = job._make_inputs()
    assert "ligands" not in inputs
    assert inputs["ligands_count"] == INLINE_LIGAND_CAP + 1
    rows = ligand_rows_from_inputs(inputs, client=client, label="T")
    assert len(rows) == INLINE_LIGAND_CAP + 1
    assert all(row.get("id") for row in rows)


def test_secondary_pharma_ensure_platform_inputs_syncs_ligands(
    client: DeepOriginClient,
) -> None:
    """``_ensure_platform_inputs`` syncs ligands to the platform."""
    _assert_tool_available(client)
    ligand = Ligand.from_smiles("CCO")
    assert ligand.id is None
    job = SecondaryPharmacology(ligands=[ligand], method="docking", client=client)
    job._ensure_platform_inputs()
    assert ligand.id is not None


def test_secondary_pharma_make_inputs_includes_uniprots_only_when_set(
    client: DeepOriginClient,
) -> None:
    """``uniprots`` is included when restricted, omitted for the whole panel."""
    _assert_tool_available(client)
    ligand = Ligand.from_smiles("CCO")
    job = SecondaryPharmacology(ligands=[ligand], method="docking", client=client)
    assert "uniprots" not in job._make_inputs()

    job.uniprots = [_PANEL_ACCESSIONS[0]]
    assert job._make_inputs()["uniprots"] == [_PANEL_ACCESSIONS[0]]


def test_secondary_pharma_make_payload_includes_batch_size(
    client: DeepOriginClient,
) -> None:
    """``batchSize`` is a top-level payload field (like ``Docking``), not
    nested under ``inputs`` -- defaults to 30, and a custom value round-trips.
    """
    _assert_tool_available(client)
    ligand = Ligand.from_smiles("CCO")
    job = SecondaryPharmacology(ligands=[ligand], method="docking", client=client)
    payload = job._make_payload(approve_amount=None, sync=False)
    assert payload["batchSize"] == 30
    assert "batchSize" not in payload["inputs"]

    job_custom = SecondaryPharmacology(
        ligands=[ligand], method="docking", batch_size=10, client=client
    )
    assert job_custom._make_payload(approve_amount=None, sync=False)["batchSize"] == 10


def test_secondary_pharma_make_payload_sends_batch_size_on_ligand_ml_too(
    client: DeepOriginClient,
) -> None:
    """``batchSize`` is always sent, even on ligand-ml (which never reaches
    the workflow that reads it) -- matches ``Docking``'s always-send
    behavior, kept for a predictable ``from_dto`` round trip."""
    _assert_tool_available(client)
    ligand = Ligand.from_smiles("CCO")
    job = SecondaryPharmacology(ligands=[ligand], method="ligand-ml", client=client)
    assert job._make_payload(approve_amount=None, sync=True)["batchSize"] == 30


# --- ligand-ml run() / get_results() -------------------------------------------


def test_secondary_pharma_run_ligand_ml_returns_dataframe(
    client: DeepOriginClient,
) -> None:
    """Normal ``run()`` on the ligand-ml path returns one row per ligand x panel member."""
    _assert_tool_available(client)
    lig1 = Ligand.from_smiles("CCO")
    lig2 = Ligand.from_smiles("CCN")
    job = SecondaryPharmacology(ligands=[lig1, lig2], method="ligand-ml", client=client)

    df = job.run()

    assert isinstance(df, pd.DataFrame)
    assert len(df) == 2 * len(_PANEL_ACCESSIONS)
    assert job.status == "Completed"
    assert job.id is not None
    for col in (
        "ligand_id",
        "uniprot_id",
        "gene_name",
        "ligand_smiles",
        "p_active",
    ):
        assert col in df.columns
    assert "p_affinity" not in df.columns
    assert set(df["method"]) == {"ligand-ml"}

    # Ligands started unsynced, but get_results() backfills a real id once
    # they're synced post-hoc -- not a fabricated placeholder.
    assert lig1.id is not None
    assert lig2.id is not None
    assert set(df["ligand_id"]) == {lig1.id, lig2.id}
    expected = _synthesize_secondary_pharma_ligand_ml_row(
        smiles="CCO",
        ligand_id=None,
        uniprot_id=_PANEL_ACCESSIONS[0],
        gene_name=MOCK_SECONDARY_PHARMA_PANEL[0][1],
    )
    row = df[
        (df["ligand_smiles"] == "CCO") & (df["uniprot_id"] == _PANEL_ACCESSIONS[0])
    ].iloc[0]
    # p_affinity is hidden regardless of which the platform set; when the
    # platform set p_affinity (not p_active), p_active is NaN here.
    if expected["p_active"] is None:
        assert pd.isna(row["p_active"])
    else:
        assert row["p_active"] == expected["p_active"]


def test_secondary_pharma_run_ligand_ml_filters_uniprots(
    client: DeepOriginClient,
) -> None:
    """Restricting ``uniprots`` restricts the returned rows to that subset."""
    _assert_tool_available(client)
    ligand = Ligand.from_smiles("CCO")
    job = SecondaryPharmacology(
        ligands=[ligand],
        method="ligand-ml",
        uniprots=[_PANEL_ACCESSIONS[0]],
        client=client,
    )
    df = job.run()
    assert len(df) == 1
    assert df.iloc[0]["uniprot_id"] == _PANEL_ACCESSIONS[0]


def test_secondary_pharma_run_ligand_ml_self_test_uses_full_panel(
    client: DeepOriginClient,
) -> None:
    """``self_test=True`` scores the baked ligand against the whole panel."""
    _assert_tool_available(client)
    job = SecondaryPharmacology(self_test=True, method="ligand-ml", client=client)
    df = job.run()
    assert len(df) == len(_PANEL_ACCESSIONS)
    assert set(df["uniprot_id"]) == set(_PANEL_ACCESSIONS)


@pytest.mark.parametrize(
    "quote_kwargs",
    [{"quote": True}, {"approve_amount": QUOTE_APPROVE_AMOUNT}, {"approve_amount": 0}],
    ids=["quote-true", "quote-sentinel", "zero-amount"],
)
def test_secondary_pharma_run_quote_raises(
    client: DeepOriginClient, quote_kwargs: dict[str, Any]
) -> None:
    """A quote request raises instead of submitting.

    This tool is not billed, so the platform would run the submission rather
    than price it -- scoring the whole panel for a caller who only asked what
    it would cost.
    """
    _assert_tool_available(client)
    ligand = Ligand.from_smiles("CCO")
    job = SecondaryPharmacology(ligands=[ligand], method="ligand-ml", client=client)

    with pytest.raises(ValueError, match="not billed"):
        job.run(**quote_kwargs)

    # Nothing was submitted, so nothing was registered.
    assert ligand.id is None


def test_secondary_pharma_get_results_ligand_ml_missing_rows_raises(
    client: DeepOriginClient,
) -> None:
    """A DTO with no ``ligand_ml_predictions`` rows raises, not returns empty."""
    _assert_tool_available(client)
    ligand = Ligand.from_smiles("CCO")
    job = SecondaryPharmacology(ligands=[ligand], method="ligand-ml", client=client)
    empty_dto = {
        "executionId": "fake-id",
        "tool": {"key": _CFG["tool_key"], "version": "1"},
        "jobOutputs": {"ligand_ml_predictions": []},
    }
    with pytest.raises(DeepOriginException, match="ligand_ml_predictions"):
        job.get_results(empty_dto)


# --- from_dto / duplicate --------------------------------------------------------


def test_secondary_pharma_from_dto_round_trip_ligand_ml(
    client: DeepOriginClient,
) -> None:
    """``from_dto`` restores ligands/method/effort/self_test/uniprots that ran."""
    _assert_tool_available(client)
    ligand = Ligand.from_smiles("CCO")
    job = SecondaryPharmacology(
        ligands=[ligand],
        method="ligand-ml",
        uniprots=[_PANEL_ACCESSIONS[0]],
        client=client,
    )
    job.run()
    assert job.dto is not None

    restored = SecondaryPharmacology.from_dto(job.dto, client=client)
    assert restored.id == job.id
    assert restored.method == "ligand-ml"
    assert restored.self_test is False
    assert restored.ligands[0].smiles == "CCO"
    assert restored.uniprots == (_PANEL_ACCESSIONS[0],)
    assert isinstance(restored.uniprots, tuple)
    with pytest.raises(AttributeError, match="execution id"):
        restored.uniprots = [_PANEL_ACCESSIONS[1]]


def _hand_built_docking_dto(
    *,
    self_test: bool = False,
    batch_size: int | None = None,
    batch_size_in_metadata_only: bool = False,
) -> dict:
    """A docking-path execution DTO, since local mock never completes one for real."""
    inputs: dict = {
        "methods": ["docking"],
        "effort": 3,
        "self_test": self_test,
        "uniprots": list(_PANEL_ACCESSIONS[:2]),
    }
    if not self_test:
        inputs["ligands"] = [{"id": "lig-1", "smiles": "CCO"}]
    dto: dict = {
        "executionId": "docking-hand-built",
        "status": "Completed",
        "tool": {"key": _CFG["tool_key"], "version": "2.0.2"},
        "userInputs": inputs,
    }
    if batch_size is not None:
        if batch_size_in_metadata_only:
            dto["metadata"] = {"batchSize": batch_size}
        else:
            dto["batchSize"] = batch_size
    return dto


def test_secondary_pharma_from_dto_docking(client: DeepOriginClient) -> None:
    """``from_dto`` on a docking-path DTO restores method/effort/uniprots correctly."""
    restored = SecondaryPharmacology.from_dto(_hand_built_docking_dto(), client=client)
    assert restored.method == "docking"
    assert restored.effort == 3
    assert restored.self_test is False
    assert restored.uniprots == tuple(_PANEL_ACCESSIONS[:2])
    assert restored.ligands[0].smiles == "CCO"
    assert restored.batch_size == 30, "no batchSize anywhere in the DTO -- defaults"


def test_secondary_pharma_from_dto_restores_batch_size(
    client: DeepOriginClient,
) -> None:
    """``batch_size`` is restored from the top-level ``batchSize`` field, or
    ``metadata.batchSize`` as a fallback for an older execution record."""
    restored = SecondaryPharmacology.from_dto(
        _hand_built_docking_dto(batch_size=12), client=client
    )
    assert restored.batch_size == 12

    restored_from_meta = SecondaryPharmacology.from_dto(
        _hand_built_docking_dto(batch_size=7, batch_size_in_metadata_only=True),
        client=client,
    )
    assert restored_from_meta.batch_size == 7


def test_secondary_pharma_from_dto_self_test_has_no_ligands(
    client: DeepOriginClient,
) -> None:
    """A self_test DTO (no ``ligands`` in userInputs) rehydrates to an empty list."""
    restored = SecondaryPharmacology.from_dto(
        _hand_built_docking_dto(self_test=True), client=client
    )
    assert restored.ligands == []
    assert restored.self_test is True


def test_secondary_pharma_duplicate_after_from_dto_makes_uniprots_writable(
    client: DeepOriginClient,
) -> None:
    """``duplicate()`` fetches the definition so a rehydrated draft can set ``uniprots``."""
    _assert_tool_available(client)
    restored = SecondaryPharmacology.from_dto(_hand_built_docking_dto(), client=client)
    # restored already has an execution id, so the id-already-set guard fires
    # first (same precedence as Admet.properties) -- not the "no definition"
    # branch, which only matters for an id-less draft.
    with pytest.raises(AttributeError, match="execution id"):
        restored.uniprots = [_PANEL_ACCESSIONS[0]]

    copy = restored.duplicate()
    assert copy.id is None
    copy.uniprots = [_PANEL_ACCESSIONS[0]]
    assert copy.uniprots == [_PANEL_ACCESSIONS[0]]


# --- docking path: real local mock completion -----------------------------------


def test_secondary_pharma_docking_start_sync_get_results_and_poses(
    client: DeepOriginClient,
) -> None:
    """Full docking round trip against the local mock's minimal async completion.

    Exercises ``_load_panel_pose_rows``'s primary (result-explorer) branch for
    real -- via ``result_type="panelpose"`` -- not just the ``jobOutputs``
    fallback exercised by the hand-built DTO tests above. The mock completes
    near-instantly (0.1s); it stands in for "the workflow finished", not for
    real Argo submit/poll timing, which stays integration-only.
    """
    _assert_tool_available(client)
    client.files.upload(
        local_path=BRD_DATA_DIR / "brd-2.sdf",
        remote_path=MOCK_SECONDARY_PHARMA_POSE_SDF_PATH,
    )
    _upload_mock_panel_receptor(client)

    ligand = Ligand.from_smiles("CCO")
    job = SecondaryPharmacology(ligands=[ligand], method="docking", client=client)
    job.start()
    assert job.id is not None
    assert ligand.id is not None, "start() syncs the ligand before submitting"
    synced_ligand_id = ligand.id

    job.wait(poll_interval=0.05, timeout=10.0)

    assert job.status in TERMINAL_STATES
    assert is_success_status(job.status)

    # Production-like: async DTO has empty jobOutputs; rows live in result-explorer.
    dto = job.dto or {}
    assert (dto.get("jobOutputs") or {}).get("panel_poses") == []

    df = job.get_results()
    assert isinstance(df, pd.DataFrame)
    assert len(df) == len(_PANEL_ACCESSIONS)
    assert set(df["uniprot_id"]) == set(_PANEL_ACCESSIONS)
    assert set(df["ligand_id"]) == {synced_ligand_id}
    for col in (
        "pose_score",
        "binding_energy",
        "file_path",
        "gene_name",
        "pdb_id",
        "receptor_file_path",
        "structure_sha256",
        "panel_version",
    ):
        assert col in df.columns
    assert set(df["method"]) == {"docking"}

    poses = job.get_poses()
    assert isinstance(poses, PoseSet)
    assert len(poses) == len(_PANEL_ACCESSIONS)
    for pose in poses:
        assert isinstance(pose, Pose)
        assert pose.ligand_id == synced_ligand_id
        assert pose.local_path is not None, "get_poses() downloads the SDF"
        assert pose.smiles is not None
        receptor = pose.props.get("receptor_local_path")
        assert receptor is not None, "get_poses() downloads the panel receptor"
        assert Path(receptor).is_file()


def test_secondary_pharma_show_panel_pose_renders(client: DeepOriginClient) -> None:
    """``show_panel_pose()`` builds a viewer holding the panel receptor and the labeled pose.

    Only the notebook display is replaced; the viewer HTML is the real thing.
    """
    job = _completed_docking_job(client)
    ligand = job.ligands[0]
    accession, gene, _pdb = MOCK_SECONDARY_PHARMA_PANEL[0]
    receptor_text = (Path(__file__).parent / "fixtures" / "1eby.pdb").read_text(
        encoding="utf-8"
    )
    receptor_b64 = base64.b64encode(receptor_text.encode("utf-8")).decode("ascii")

    with patch(
        "deeporigin.utils.notebook.render_html",
        side_effect=lambda html, **kwargs: html,
    ):
        by_accession = job.show_panel_pose(ligand_id=ligand.id, uniprot_id=accession)
        by_gene = job.show_panel_pose(ligand=ligand, gene_name=gene)

    for html in (by_accession, by_gene):
        assert "visualizeDockedLigands" in html
        assert receptor_b64 in html, "the panel receptor is in the viewer"
    assert f"{gene} (" in by_gene, "the pose is labeled with its target"


def test_secondary_pharma_show_panel_pose_matches_unsynced_ligand_by_smiles(
    client: DeepOriginClient,
) -> None:
    """A ligand rebuilt from SMILES (no id), as after reloading a run, still finds its pose."""
    job = _completed_docking_job(client)
    rebuilt = Ligand.from_smiles(job.ligands[0].smiles)
    assert rebuilt.id is None
    _accession, gene, _pdb = MOCK_SECONDARY_PHARMA_PANEL[0]

    with patch(
        "deeporigin.utils.notebook.render_html",
        side_effect=lambda html, **kwargs: html,
    ):
        html = job.show_panel_pose(ligand=rebuilt, gene_name=gene)
        assert "visualizeDockedLigands" in html
        with pytest.raises(ValueError, match="No panel poses"):
            job.show_panel_pose(ligand=Ligand.from_smiles("CCCCN"), gene_name=gene)


def test_secondary_pharma_show_panel_pose_ligand_lookup_errors(
    client: DeepOriginClient,
) -> None:
    """Ligand arguments must agree, and an ambiguous SMILES points at ``ligand_id``."""
    job = _completed_docking_job(client)
    synced = job.ligands[0]
    _accession, gene, _pdb = MOCK_SECONDARY_PHARMA_PANEL[0]

    with pytest.raises(ValueError, match="does not match ligand.id"):
        job.show_panel_pose(ligand_id="OTHER", ligand=synced, gene_name=gene)
    with pytest.raises(ValueError, match="Provide ligand_id or a ligand"):
        job.show_panel_pose(gene_name=gene)
    with pytest.raises(ValueError, match="Pass ligand_id from get_results"):
        job.show_panel_pose(ligand=Ligand.from_smiles("CCCCN"), gene_name=gene)

    def _twin(rows: list[dict]) -> None:
        source = next(row for row in rows if row["gene_name"] == gene)
        rows.append({**source, "ligand_id": "TWIN"})

    with _with_mutated_rows(_twin):
        with pytest.raises(ValueError, match="Several ligands share this SMILES"):
            job.show_panel_pose(
                ligand=Ligand.from_smiles(synced.smiles), gene_name=gene
            )


def test_secondary_pharma_show_panel_pose_needs_exactly_one_matching_pose(
    client: DeepOriginClient,
) -> None:
    """The target is named once, and must match a pose from this run."""
    job = _completed_docking_job(client)
    ligand_id = job.ligands[0].id
    accession, gene, _pdb = MOCK_SECONDARY_PHARMA_PANEL[0]

    with pytest.raises(ValueError, match="exactly one of uniprot_id or gene_name"):
        job.show_panel_pose(ligand_id=ligand_id)
    with pytest.raises(ValueError, match="exactly one of uniprot_id or gene_name"):
        job.show_panel_pose(ligand_id=ligand_id, uniprot_id=accession, gene_name=gene)
    with pytest.raises(ValueError, match="No panel poses"):
        job.show_panel_pose(ligand_id=ligand_id, gene_name="NOT-A-GENE")


def test_secondary_pharma_show_panel_pose_requires_receptor_file_path(
    client: DeepOriginClient,
) -> None:
    """``show_panel_pose()`` fails clearly when receptor metadata is absent."""
    _assert_tool_available(client)
    ligand = Ligand.from_smiles("CCO")
    job = SecondaryPharmacology(ligands=[ligand], method="docking", client=client)
    row = {
        "ligand_id": "L1",
        "uniprot_id": _PANEL_ACCESSIONS[0],
        "file_path": MOCK_SECONDARY_PHARMA_POSE_SDF_PATH,
    }
    with (
        patch.object(
            job,
            "_panel_pose_row",
            return_value=row,
        ),
        pytest.raises(DeepOriginException, match="receptor_file_path"),
    ):
        job.show_panel_pose(ligand_id="L1", uniprot_id=_PANEL_ACCESSIONS[0])


def _completed_docking_job(
    client: DeepOriginClient, *, recompute: bool = False, **job_kwargs: Any
) -> SecondaryPharmacology:
    """Run a docking job to completion on the local mock, receptor and SDF staged."""
    _assert_tool_available(client)
    client.files.upload(
        local_path=BRD_DATA_DIR / "brd-2.sdf",
        remote_path=MOCK_SECONDARY_PHARMA_POSE_SDF_PATH,
    )
    _upload_mock_panel_receptor(client)
    job = SecondaryPharmacology(
        ligands=[Ligand.from_smiles("CCO")],
        method="docking",
        client=client,
        **job_kwargs,
    )
    job.start(recompute=recompute)
    job.wait(poll_interval=0.05, timeout=10.0)
    assert is_success_status(job.status)
    return job


def _with_mutated_rows(mutate):
    """Patch ``_load_panel_pose_rows`` so its real rows pass through ``mutate``."""
    from deeporigin.drug_discovery import secondary_pharma

    real = secondary_pharma._load_panel_pose_rows

    def _wrapped(*args, **kwargs):
        rows = real(*args, **kwargs)
        mutate(rows)
        return rows

    return patch.object(secondary_pharma, "_load_panel_pose_rows", _wrapped)


def test_secondary_pharma_get_poses_row_without_receptor_still_returns_pose(
    client: DeepOriginClient,
) -> None:
    """A row with an absent or null ``receptor_file_path`` yields a pose without one."""
    job = _completed_docking_job(client)

    def _strip(rows: list[dict]) -> None:
        for i, row in enumerate(rows):
            if i % 2:
                row["receptor_file_path"] = None
            else:
                row.pop("receptor_file_path", None)

    with _with_mutated_rows(_strip):
        poses = job.get_poses()

    assert len(poses) == len(_PANEL_ACCESSIONS)
    assert all("receptor_local_path" not in pose.props for pose in poses)


def test_secondary_pharma_get_poses_rejects_receptor_digest_mismatch(
    client: DeepOriginClient,
) -> None:
    """Receptor bytes that don't match ``structure_sha256`` are rejected clearly."""
    job = _completed_docking_job(client)

    def _bad_digest(rows: list[dict]) -> None:
        for row in rows:
            row["structure_sha256"] = "0" * 64

    with _with_mutated_rows(_bad_digest):
        with pytest.raises(DeepOriginException, match="digest mismatch"):
            job.get_poses()
        # Opt-out still hands back the pose and receptor.
        poses = job.get_poses(verify_receptor_digest=False)
    assert all(Path(p.props["receptor_local_path"]).is_file() for p in poses)


def test_secondary_pharma_get_poses_digest_check_ignores_case(
    client: DeepOriginClient,
) -> None:
    """A correct ``structure_sha256`` written in uppercase is not a mismatch."""
    job = _completed_docking_job(client)
    receptor = (Path(__file__).parent / "fixtures" / "1eby.pdb").read_bytes()

    def _upper_digest(rows: list[dict]) -> None:
        for row in rows:
            row["structure_sha256"] = hashlib.sha256(receptor).hexdigest().upper()

    with _with_mutated_rows(_upper_digest):
        poses = job.get_poses()
    assert all(Path(p.props["receptor_local_path"]).is_file() for p in poses)


@pytest.mark.parametrize(
    "bad_path",
    [
        "protected/../secrets/x.pdb",
        "protected\\..\\x.pdb",
        "someorg/panels/v1/x.pdb",
        "protected/%2e%2e/x.pdb",
        "protected/panels/v1/x?y",
        "protected/panels/v1/x#frag",
        "protected/a\x00b.pdb",
    ],
)
def test_secondary_pharma_get_poses_rejects_unsafe_receptor_path(
    client: DeepOriginClient, bad_path: str
) -> None:
    """A receptor path outside ``protected/`` or with ``..`` is refused, not fetched."""
    job = _completed_docking_job(client)

    def _bad_path(rows: list[dict]) -> None:
        for row in rows:
            row["receptor_file_path"] = bad_path

    with (
        _with_mutated_rows(_bad_path),
        patch.object(PoseSet, "download", side_effect=AssertionError("downloaded")),
    ):
        # Refused before any pose file is downloaded.
        with pytest.raises(DeepOriginException, match="Invalid panel file path"):
            job.get_poses()


def test_secondary_pharma_get_poses_redownloads_corrupted_cached_receptor(
    client: DeepOriginClient,
) -> None:
    """A cached receptor that fails its digest check is re-downloaded once."""
    job = _completed_docking_job(client)
    first = job.get_poses()
    cached = Path(first[0].props["receptor_local_path"])
    good_bytes = (Path(__file__).parent / "fixtures" / "1eby.pdb").read_bytes()
    assert cached.read_bytes() == good_bytes

    cached.write_bytes(b"corrupted")
    second = job.get_poses()

    assert Path(second[0].props["receptor_local_path"]) == cached
    assert cached.read_bytes() == good_bytes


def test_secondary_pharma_get_results_rejects_self_test_docking(
    client: DeepOriginClient,
) -> None:
    """A rehydrated self_test docking run gets a clear error from ``get_results()``."""
    job = SecondaryPharmacology.from_dto(
        _hand_built_docking_dto(self_test=True), client=client
    )
    with pytest.raises(ValueError, match="self_test"):
        job.get_results()


def test_secondary_pharma_backfill_keeps_api_supplied_ligand_ids(
    client: DeepOriginClient,
) -> None:
    """Backfill fills missing ids from SMILES but never overwrites an existing one."""
    _assert_tool_available(client)
    ligand = Ligand.from_smiles("CCO")
    ligand.id = "local-id"  # already synced, so backfill's sync is a no-op
    job = SecondaryPharmacology(ligands=[ligand], method="ligand-ml", client=client)

    with_ids = pd.DataFrame(
        {
            "ligand_smiles": [ligand.smiles, ligand.smiles, "C"],
            "ligand_id": ["api-id", None, None],
        }
    )
    out = job._backfill_ligand_ids(with_ids)
    assert out["ligand_id"].tolist()[:2] == ["api-id", "local-id"]
    assert pd.isna(out["ligand_id"].iloc[2]), "unmatched SMILES stays missing"

    no_ids = pd.DataFrame({"ligand_smiles": [ligand.smiles]})
    assert job._backfill_ligand_ids(no_ids)["ligand_id"].tolist() == ["local-id"]


# --- list(): project scoping through a real tool subclass ------------------------


def test_secondary_pharma_list_and_from_last_run_are_scoped_to_the_client_project(
    client: DeepOriginClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``list()`` and ``from_last_run()`` return only this project's runs, newest first.

    Runs real ligand-ml executions through the local mock server under two
    projects (one bound client each) and lists them back, covering
    ``Execution.list()``'s project scoping through a real tool subclass.
    """
    _assert_tool_available(client)
    project_a = f"scope-a-{uuid.uuid4().hex}"
    project_b = f"scope-b-{uuid.uuid4().hex}"

    def run_in(project_id: str) -> str:
        job = SecondaryPharmacology(
            ligands=[Ligand.from_smiles("CCO")],
            method="ligand-ml",
            client=client.for_project(project_id),
        )
        job.run()
        assert job.id is not None
        return job.id

    first_in_a, second_in_a, only_in_b = (
        run_in(project_a),
        run_in(project_a),
        run_in(project_b),
    )

    in_a = client.for_project(project_a)
    listed = SecondaryPharmacology.list(client=in_a)
    assert [job.id for job in listed] == [second_in_a, first_in_a]
    assert all(job.method == "ligand-ml" for job in listed)
    # The newest run overall is in the other project; this project's newest wins.
    assert SecondaryPharmacology.from_last_run(client=in_a).id == second_in_a

    in_b = client.for_project(project_b)
    assert [job.id for job in SecondaryPharmacology.list(client=in_b)] == [only_in_b]
    assert SecondaryPharmacology.from_last_run(client=in_b).id == only_in_b

    # With no project set there is nothing to scope to, so everything is listed.
    monkeypatch.setattr(client, "_project_id", None)
    everything = {job.id for job in SecondaryPharmacology.list(client=client)}
    assert {first_in_a, second_in_a, only_in_b} <= everything
    assert SecondaryPharmacology.from_last_run(client=client).id == only_in_b


# --- get_undocked_ligands() / get_missing_pairs() ---------------------------


def test_secondary_pharma_undocked_ligands_and_missing_pairs_after_reload(
    client: DeepOriginClient,
) -> None:
    """Both gap-checks find a ligand added after a real docking run completed.

    Regression: on a reloaded (``from_id``) unrestricted run, ``uniprots`` and
    ``_allowed_uniprots`` are both unset, so ``_expected_panel_pairs()`` used
    to collapse to an empty set and ``get_missing_pairs()`` silently reported
    nothing missing regardless of the actual gap.
    """
    _assert_tool_available(client)
    client.files.upload(
        local_path=BRD_DATA_DIR / "brd-2.sdf",
        remote_path=MOCK_SECONDARY_PHARMA_POSE_SDF_PATH,
    )

    docked_ligand = Ligand.from_smiles("CCO")
    job = SecondaryPharmacology(
        ligands=[docked_ligand], method="docking", client=client
    )
    job.start()
    job.wait(poll_interval=0.05, timeout=10.0)
    assert is_success_status(job.status)

    # Nothing missing yet -- the one ligand is fully docked against the panel.
    assert job.get_undocked_ligands() is None
    assert job.get_missing_pairs() is None

    reloaded = SecondaryPharmacology.from_id(job.id, client=client)
    undocked_ligand = Ligand.from_smiles("c1ccccc1", name="benzene")
    undocked_ligand.id = "not-actually-docked"
    reloaded._ligands.append(undocked_ligand)

    undocked = reloaded.get_undocked_ligands()
    assert undocked is not None
    assert [lig.id for lig in undocked.ligands] == [undocked_ligand.id]

    missing = reloaded.get_missing_pairs()
    assert missing is not None
    assert {uniprot for _lig, uniprot in missing} == set(_PANEL_ACCESSIONS)
    assert {lig.id for lig, _uniprot in missing} == {undocked_ligand.id}


# --- run history: the panel a run actually used ----------------------------------


def test_secondary_pharma_results_stamp_the_panel_version(
    client: DeepOriginClient,
) -> None:
    """Loading a run's results notes the panel it ran against; the request is untouched."""
    job = _completed_docking_job(client)
    reloaded = SecondaryPharmacology.from_id(job.id, client=client)

    assert reloaded.panel_version is None, "not known until results are loaded"
    reloaded.get_results()
    assert reloaded.panel_version == MOCK_SECONDARY_PHARMA_PANEL_VERSION
    assert reloaded.uniprots is None, "what was asked for is left as asked"


def test_secondary_pharma_ligand_ml_runs_have_no_panel_version(
    client: DeepOriginClient,
) -> None:
    """Ligand-ml results don't name a panel version, so there is nothing to stamp."""
    _assert_tool_available(client)
    job = SecondaryPharmacology(
        ligands=[Ligand.from_smiles("CCO")], method="ligand-ml", client=client
    )
    job.run()
    assert job.panel_version is None


def test_secondary_pharma_gap_checks_use_the_panel_the_run_used(
    client: DeepOriginClient,
) -> None:
    """A panel that grew later isn't a gap, because the run's own version is used.

    Runs whose results don't name a version can only fall back to the live
    panel, so they do see the new target as missing.
    """
    job = _completed_docking_job(client)
    reloaded = SecondaryPharmacology.from_id(job.id, client=client)
    added_later = "Q99999"
    grown_panel = [*_definition_enum(client), added_later]

    with patch.object(
        SecondaryPharmacology, "_fetch_definition_uniprots", return_value=grown_panel
    ):
        assert reloaded.get_missing_pairs() is None

        def _unversioned(rows: list[dict]) -> None:
            for row in rows:
                row.pop("panel_version", None)

        legacy = SecondaryPharmacology.from_id(job.id, client=client)
        with _with_mutated_rows(_unversioned):
            legacy_missing = legacy.get_missing_pairs()

    assert legacy.panel_version is None
    assert legacy_missing is not None
    assert {uniprot for _ligand, uniprot in legacy_missing} == {added_later}


def test_secondary_pharma_rows_from_two_panel_versions_are_an_error(
    client: DeepOriginClient,
) -> None:
    """Rows from two panel versions can't belong to one run, so reading them is an error."""
    job = _completed_docking_job(client)

    def _mix(rows: list[dict]) -> None:
        rows[0]["panel_version"] = "mock-panel-v2"

    with _with_mutated_rows(_mix):
        reloaded = SecondaryPharmacology.from_id(job.id, client=client)
        with pytest.raises(DeepOriginException, match="more than one panel version"):
            reloaded.get_results()


def test_secondary_pharma_get_panel_by_version(client: DeepOriginClient) -> None:
    """``get_panel(panel_version=...)`` returns exactly that version's members."""
    panel = SecondaryPharmacology.get_panel(
        panel_version=MOCK_SECONDARY_PHARMA_PANEL_VERSION, full=True, client=client
    )
    assert list(panel["uniprot_id"]) == _PANEL_ACCESSIONS
    assert list(panel["gene_name"]) == [
        gene for _, gene, _ in MOCK_SECONDARY_PHARMA_PANEL
    ]


@pytest.mark.parametrize("failure", [OSError("disk full"), KeyboardInterrupt()])
def test_panel_file_cache_write_leaves_no_partial_file(
    client: DeepOriginClient, failure: BaseException
) -> None:
    """A failed or interrupted cache write leaves neither the target nor a temp file."""
    from deeporigin.drug_discovery import secondary_pharma
    from deeporigin.utils.env import _ensure_do_folder

    remote = f"protected/panels/{MOCK_SECONDARY_PHARMA_PANEL_VERSION}/members.json"
    dest = _ensure_do_folder() / remote
    dest.unlink(missing_ok=True)

    with patch.object(secondary_pharma.os, "replace", side_effect=failure):
        expected = (
            KeyboardInterrupt
            if isinstance(failure, KeyboardInterrupt)
            else DeepOriginException
        )
        with pytest.raises(expected):
            secondary_pharma._download_protected_panel_file(client, remote)

    assert not dest.exists()
    assert not list(dest.parent.glob("*.tmp"))


def test_panel_file_download_refuses_symlinked_cache_dir(
    client: DeepOriginClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A symlink under ~/.deeporigin cannot redirect panel-file writes outside it."""
    from deeporigin.drug_discovery import secondary_pharma

    home = tmp_path / "home"
    outside = tmp_path / "outside"
    (home / ".deeporigin").mkdir(parents=True)
    outside.mkdir()
    (home / ".deeporigin" / "protected").symlink_to(outside, target_is_directory=True)
    monkeypatch.setattr(Path, "home", lambda: home)

    with pytest.raises(DeepOriginException, match="could not be cached"):
        secondary_pharma._download_protected_panel_file(
            client, "protected/panels/v1/members.json"
        )

    assert list(outside.rglob("*")) == []


def test_secondary_pharma_get_panel_by_version_rejects_bad_and_unknown_versions(
    client: DeepOriginClient,
) -> None:
    """An unsafe or oversized version is a clean error; an unknown one leaves no cache behind."""
    from deeporigin.utils.env import _ensure_do_folder

    for bad in ("../secrets", "", "a/b", "x?y#z", ".hidden"):
        with pytest.raises(DeepOriginException, match="Invalid panel"):
            SecondaryPharmacology.get_panel(panel_version=bad, client=client)
    with pytest.raises(DeepOriginException):
        SecondaryPharmacology.get_panel(panel_version="a" * 400, client=client)

    with pytest.raises(DeepOriginException, match="Panel catalog unavailable"):
        SecondaryPharmacology.get_panel(panel_version="mock-panel-v404", client=client)
    assert not (
        _ensure_do_folder() / "protected" / "panels" / "mock-panel-v404"
    ).exists()


def test_secondary_pharma_get_panel_recovers_from_a_corrupt_cached_catalog(
    client: DeepOriginClient,
) -> None:
    """A truncated cached catalog is fetched again instead of failing forever."""
    from deeporigin.utils.env import _ensure_do_folder

    version = MOCK_SECONDARY_PHARMA_PANEL_VERSION
    SecondaryPharmacology.get_panel(panel_version=version, full=True, client=client)
    cached = _ensure_do_folder() / "protected" / "panels" / version / "members.json"
    cached.write_text('{"members": [{"uniprot')

    panel = SecondaryPharmacology.get_panel(
        panel_version=version, full=True, client=client
    )
    assert list(panel["uniprot_id"]) == _PANEL_ACCESSIONS
    assert json.loads(cached.read_text())["members"], "the cache was repaired"


def test_secondary_pharma_duplicate_forgets_the_panel_version(
    client: DeepOriginClient,
) -> None:
    """A duplicated draft hasn't run yet, so it carries no panel version."""
    job = _completed_docking_job(client)
    job.get_results()
    assert job.panel_version == MOCK_SECONDARY_PHARMA_PANEL_VERSION
    assert job.duplicate().panel_version is None


def test_secondary_pharma_new_execution_id_forgets_the_panel_version(
    client: DeepOriginClient,
) -> None:
    """Re-syncing the same execution keeps its panel version; a new execution drops it."""
    job = _completed_docking_job(client)
    job.get_results()
    assert job.panel_version == MOCK_SECONDARY_PHARMA_PANEL_VERSION

    job.update_from_dto(dict(job._dto))
    assert job.panel_version == MOCK_SECONDARY_PHARMA_PANEL_VERSION

    job.update_from_dto({**job._dto, "executionId": "another-execution"})
    assert job.panel_version is None


# --- plot() -----------------------------------------------------------------


def test_secondary_pharma_plot_ligand_ml_labels_by_ligand_name(
    client: DeepOriginClient,
) -> None:
    """Heatmap rows are labeled by ligand name, not the raw SMILES, and dedupe."""
    _assert_tool_available(client)
    named = Ligand.from_smiles("CCO", name="ethanol")
    unnamed = Ligand.from_smiles("CCN")
    job = SecondaryPharmacology(
        ligands=[named, unnamed], method="ligand-ml", client=client
    )
    job.run()

    # run() backfills a real id for the unnamed ligand too -- plot() falls
    # back to a short id suffix for it, not a bare "ligand 1" placeholder.
    assert unnamed.id is not None

    with patch("deeporigin.plots.show") as mock_show:
        job.plot()
        mock_show.assert_called_once()
        figure = mock_show.call_args[0][0]
        row_labels = set(figure.y_range.factors)
        assert row_labels == {"ethanol", f"...{unnamed.id[-6:]}"}
        assert not any(label.startswith("CC") for label in row_labels), (
            "row labels must not be raw SMILES"
        )


def _rect_color_mapper(figure):
    """The LinearColorMapper driving a plot_grid_heatmap figure's cell fill."""
    renderer = next(r for r in figure.renderers if r.glyph.__class__.__name__ == "Rect")
    return renderer.glyph.fill_color["transform"]


def test_secondary_pharma_plot_docking_heatmap_metric_choice(
    client: DeepOriginClient,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Docking's plot() defaults to a binding_energy heatmap; metric= switches it.

    Both metrics use the same white-to-red hazard palette as ligand-ml's
    plot()
    """
    _assert_tool_available(client)
    client.files.upload(
        local_path=BRD_DATA_DIR / "brd-2.sdf",
        remote_path=MOCK_SECONDARY_PHARMA_POSE_SDF_PATH,
    )
    ligand = Ligand.from_smiles("CCO")
    job = SecondaryPharmacology(ligands=[ligand], method="docking", client=client)
    job.start()
    job.wait(poll_interval=0.05, timeout=10.0)
    assert is_success_status(job.status)

    with patch("deeporigin.plots.show") as mock_show:
        job.plot()
        mock_show.assert_called_once()
        figure = mock_show.call_args[0][0]
        assert "binding energy" in figure.title.text
        mapper = _rect_color_mapper(figure)
        assert mapper.palette == list(reversed(WHITE_RED_HAZARD_PALETTE))
        assert (mapper.low, mapper.high) != (0.0, 1.0), "auto-scaled, not fixed"

    with patch("deeporigin.plots.show") as mock_show:
        job.plot(metric="pose_score")
        mock_show.assert_called_once()
        figure = mock_show.call_args[0][0]
        mapper = _rect_color_mapper(figure)
        assert mapper.palette == WHITE_RED_HAZARD_PALETTE
        assert (mapper.low, mapper.high) != (0.0, 1.0), "auto-scaled, not fixed"
        assert "pose score" in figure.title.text

    # clim= overrides the auto-scaled range for whichever metric is active,
    # and out-of-range real values are visibly noted, not silently clipped.
    real_pose_score = job.get_results()["pose_score"].iloc[0]
    narrow_clim = (real_pose_score + 0.001, real_pose_score + 0.002)
    with patch("deeporigin.plots.show") as mock_show:
        job.plot(metric="pose_score", clim=narrow_clim)
        figure = mock_show.call_args[0][0]
        mapper = _rect_color_mapper(figure)
        assert (mapper.low, mapper.high) == narrow_clim
        out = capsys.readouterr().out
        # Every panel target's real pose_score falls outside this
        # deliberately narrow window -- at least the one it was built
        # around, guaranteed.
        assert "pose_score value(s)" in out
        assert f"({narrow_clim[0]}, {narrow_clim[1]})" in out


# --- fetch_results (reads across executions) -------------------------------------


def test_secondary_pharma_fetch_results_ligand_ml_reads_indexed_rows(
    client: DeepOriginClient,
) -> None:
    """``fetch_results`` reads a past ligand-ml run's rows back by ligand id.

    Uses its own SMILES: the result store is shared across this module's runs
    and ligands dedupe by canonical SMILES, so a shared one would make this
    cross-execution count depend on test order. The ligand is deliberately not
    synced by hand -- ``run()`` must do it, or the published rows carry no
    ``ligand_id`` and nothing is findable here afterwards.

    The row-count assertion is what guards that sync: ``get_results`` backfills
    ``ligand.id`` from the echoed SMILES whether or not the run synced, so the
    id alone proves nothing.
    """
    _assert_tool_available(client)
    ligand = Ligand.from_smiles("CCCCO")
    SecondaryPharmacology(ligands=[ligand], method="ligand-ml", client=client).run()
    assert ligand.id is not None

    df = SecondaryPharmacology.fetch_results(ligand, method="ligand-ml", client=client)

    assert len(df) == len(_PANEL_ACCESSIONS)
    assert set(df["method"]) == {"ligand-ml"}
    assert set(df["ligand_id"]) == {ligand.id}
    assert set(df["uniprot_id"]) == set(_PANEL_ACCESSIONS)
    assert "p_affinity" not in df.columns
    assert df.columns[0] == "method"
    # A one-method answer carries the other method's columns as NaN, so a
    # caller can read the same names whatever came back. Covers the docking
    # detail fields too, not just its headline scores.
    for col in (
        "pose_score",
        "binding_energy",
        "best_pose",
        "file_path",
        "receptor_file_path",
        "structure_sha256",
        "pdb_id",
        "pocket_center",
        "effort",
        "box_size_x",
    ):
        assert col in df.columns, f"{col} missing from a ligand-ml-only answer"
        assert df[col].isna().all()


def test_secondary_pharma_fetch_results_spans_methods(
    client: DeepOriginClient,
) -> None:
    """With no ``method``, one table carries both methods' rows for a ligand."""
    docking_job = _completed_docking_job(client)
    ligand = docking_job.ligands[0]
    SecondaryPharmacology(ligands=[ligand], method="ligand-ml", client=client).run()
    assert ligand.id is not None

    df = SecondaryPharmacology.fetch_results(ligand, client=client)

    assert set(df["method"]) == {"docking", "ligand-ml"}
    assert set(df["ligand_id"]) == {ligand.id}
    # Each method keeps its own measurements; the other method's are absent.
    assert df.loc[df["method"] == "ligand-ml", "pose_score"].isna().all()
    assert df.loc[df["method"] == "docking", "pose_score"].notna().all()


def test_secondary_pharma_fetch_results_unsynced_ligand_returns_empty_frame(
    client: DeepOriginClient,
) -> None:
    """A ligand with no platform id contributes no filter keys, so the table is empty."""
    _assert_tool_available(client)

    df = SecondaryPharmacology.fetch_results(
        Ligand.from_smiles("CCOCCN"), client=client
    )

    assert df.empty
    for col in ("method", "ligand_id", "uniprot_id"):
        assert col in df.columns


def test_secondary_pharma_run_waits_for_result_ingestion(
    client: DeepOriginClient,
) -> None:
    """A ligand's rows are readable by :meth:`fetch_results` as soon as run() returns.

    The mock hides a sync run's rows until an ingestion wait has seen the run
    complete, as dev does, so this fails if ``run()`` stops waiting.
    """
    _assert_tool_available(client)
    ligand = Ligand.from_smiles("CCCCCO")
    SecondaryPharmacology(ligands=[ligand], method="ligand-ml", client=client).run()

    assert not SecondaryPharmacology.fetch_results(ligand, client=client).empty


# --- ligand-ml get_results() source precedence -----------------------------------


def test_secondary_pharma_get_results_ligand_ml_payload_fills_what_the_index_lacks(
    client: DeepOriginClient,
) -> None:
    """The index's latest row wins a cell; the payload supplies cells it lacks.

    Ligand-ml is served, so its response carries every row before indexing has
    necessarily caught up. A cell already indexed reads as the index's latest
    result; a cell the index does not hold yet is filled from the payload.
    """
    _assert_tool_available(client)
    ligand = Ligand.from_smiles("CCO")
    _ligand_ml_job(ligand, client, uniprots=[_PANEL_ACCESSIONS[0]]).run()

    def _payload_row(accession: str, gene: str) -> dict:
        row = _synthesize_secondary_pharma_ligand_ml_row(
            smiles="CCO",
            ligand_id=ligand.id,
            uniprot_id=accession,
            gene_name=gene,
        )
        row["p_active"] = 0.123456  # distinguishable from any stored value
        return row

    job = _ligand_ml_job(ligand, client)
    df = job.get_results(
        {
            "executionId": "payload-only",
            "status": "Completed",
            "tool": {"key": _CFG["tool_key"], "version": "1"},
            "jobOutputs": {
                "ligand_ml_predictions": [
                    _payload_row(*MOCK_SECONDARY_PHARMA_PANEL[0][:2]),
                    _payload_row(*MOCK_SECONDARY_PHARMA_PANEL[1][:2]),
                ]
            },
        }
    )

    by_member = df.set_index("uniprot_id")["p_active"]
    assert by_member[_PANEL_ACCESSIONS[0]] != 0.123456, "the stored row wins its cell"
    assert by_member[_PANEL_ACCESSIONS[1]] == 0.123456
    assert not df.duplicated(["ligand_id", "uniprot_id"]).any()
    assert _PANEL_ACCESSIONS[2] not in set(df["uniprot_id"])


def test_secondary_pharma_get_results_ligand_ml_falls_back_to_explorer(
    client: DeepOriginClient,
) -> None:
    """A run whose payload no longer carries rows still reads from the index."""
    _assert_tool_available(client)
    ligand = Ligand.from_smiles("CCO")
    job = SecondaryPharmacology(ligands=[ligand], method="ligand-ml", client=client)
    job.run()

    df = job.get_results(
        {
            "executionId": job.id,
            "tool": {"key": _CFG["tool_key"], "version": "1"},
            "jobOutputs": {"ligand_ml_predictions": []},
        }
    )

    assert len(df) == len(_PANEL_ACCESSIONS)
    assert set(df["method"]) == {"ligand-ml"}
    assert "p_affinity" not in df.columns
    assert "id" not in df.columns, "the index's row key is not part of this output"


def test_secondary_pharma_fetch_results_latest_wins(
    client: DeepOriginClient,
) -> None:
    """Running a ligand twice returns one row per panel member, the newer one.

    Results accumulate rather than replace, so without ``latest`` the caller
    gets a row per run per panel member.
    """
    _assert_tool_available(client)
    ligand = Ligand.from_smiles("CCCCCCO")
    for _ in range(2):
        # recompute: a plain rerun would reuse every stored cell and write no new row.
        SecondaryPharmacology(ligands=[ligand], method="ligand-ml", client=client).run(
            recompute=True
        )

    keys = ["method", "ligand_id", "uniprot_id"]
    history = SecondaryPharmacology.fetch_results(ligand, latest=False, client=client)
    latest = SecondaryPharmacology.fetch_results(ligand, client=client)

    assert not history.empty
    assert len(history) == 2 * len(latest)
    assert not latest.duplicated(subset=keys).any()
    assert sorted(latest["measured_at"]) == sorted(
        history.groupby(keys)["measured_at"].max()
    )


def test_secondary_pharma_fetch_results_latest_wins_on_docking(
    client: DeepOriginClient,
) -> None:
    """Docking rows dedupe to the newest run too, not just ligand-ml ones.

    The two paths publish through different mock builders, so a ``measured_at``
    on one is no evidence for the other: without it the ``latest`` filter has no
    column to rank by and skips itself, returning the whole history instead.
    """
    first = _completed_docking_job(client)
    # Same SMILES, so the same ligand runs twice; recompute, or the second reuses.
    _completed_docking_job(client, recompute=True)
    ligand = first.ligands[0]

    keys = ["method", "ligand_id", "uniprot_id"]
    history = SecondaryPharmacology.fetch_results(
        ligand, method="docking", latest=False, client=client
    )
    latest = SecondaryPharmacology.fetch_results(
        ligand, method="docking", client=client
    )

    assert "measured_at" in latest.columns
    assert len(history) > len(latest)
    assert not latest.duplicated(subset=keys).any()
    assert sorted(latest["measured_at"]) == sorted(
        history.groupby(keys)["measured_at"].max()
    )


# --- reuse of stored results ------------------------------------------------------


def _ligand_ml_job(
    ligand: Ligand, client: DeepOriginClient, **kwargs: Any
) -> SecondaryPharmacology:
    return SecondaryPharmacology(
        ligands=[ligand], method="ligand-ml", client=client, **kwargs
    )


def _computed_rows(client: DeepOriginClient, job: SecondaryPharmacology) -> list[dict]:
    """The rows one execution scored itself, straight from its ``jobOutputs``."""
    return client.executions.get(job.id)["jobOutputs"]["ligand_ml_predictions"]


def test_secondary_pharma_run_reuses_stored_cells(client: DeepOriginClient) -> None:
    """A rerun scores nothing yet returns the whole table, from the stored cells."""
    _assert_tool_available(client)
    ligand = Ligand.from_smiles("CCCCCCCO")
    first = _ligand_ml_job(ligand, client)
    first.run()
    assert len(_computed_rows(client, first)) == len(_PANEL_ACCESSIONS)

    second = _ligand_ml_job(ligand, client)
    df = second.run()

    assert _computed_rows(client, second) == []
    assert set(df["uniprot_id"]) == set(_PANEL_ACCESSIONS)
    assert len(df) == len(_PANEL_ACCESSIONS)
    assert set(df["method"]) == {"ligand-ml"}
    assert "recompute" not in client.executions.get(second.id)["userInputs"]


def test_secondary_pharma_run_scores_only_missing_members(
    client: DeepOriginClient,
) -> None:
    """Widening ``uniprots`` scores the new members and reuses the stored one."""
    _assert_tool_available(client)
    ligand = Ligand.from_smiles("CCCCCCCCO")
    _ligand_ml_job(ligand, client, uniprots=[_PANEL_ACCESSIONS[0]]).run()

    job = _ligand_ml_job(ligand, client)
    df = job.run()

    assert {r["uniprot_id"] for r in _computed_rows(client, job)} == set(
        _PANEL_ACCESSIONS[1:]
    )
    assert set(df["uniprot_id"]) == set(_PANEL_ACCESSIONS)
    assert not df.duplicated(["ligand_id", "uniprot_id"]).any()


def test_secondary_pharma_recompute_scores_every_cell(
    client: DeepOriginClient,
) -> None:
    """``recompute=True`` is sent to the tool and scores stored cells again."""
    _assert_tool_available(client)
    ligand = Ligand.from_smiles("CCCCCCCCCO")
    _ligand_ml_job(ligand, client).run()

    job = _ligand_ml_job(ligand, client)
    df = job.run(recompute=True)

    assert len(_computed_rows(client, job)) == len(_PANEL_ACCESSIONS)
    assert len(df) == len(_PANEL_ACCESSIONS)
    assert client.executions.get(job.id)["userInputs"]["recompute"] is True
    assert SecondaryPharmacology.from_id(job.id, client=client)._recompute is True


def test_secondary_pharma_reuse_respects_uniprots(client: DeepOriginClient) -> None:
    """Reused cells are limited to the run's own ``uniprots``."""
    _assert_tool_available(client)
    ligand = Ligand.from_smiles("CCCCCCCCCCO")
    _ligand_ml_job(ligand, client).run()

    df = _ligand_ml_job(ligand, client, uniprots=[_PANEL_ACCESSIONS[0]]).run()

    assert df["uniprot_id"].tolist() == [_PANEL_ACCESSIONS[0]]


def test_secondary_pharma_empty_load_needs_a_run_that_found_everything_stored(
    client: DeepOriginClient,
) -> None:
    """No rows of its own is a reuse only when the run says it computed nothing."""
    from deeporigin.drug_discovery import secondary_pharma

    ligand = Ligand.from_smiles("CCCCCCCCCCCO")
    _ligand_ml_job(ligand, client).run()
    job = _ligand_ml_job(ligand, client)
    job.run()

    def _nothing() -> list[dict]:
        raise secondary_pharma._NoRowsError(title="missing", message="none")

    served = {"status": "Completed", "jobOutputs": {"ligand_ml_predictions": []}}
    assert len(job._run_rows(_nothing, dto=served)) == len(_PANEL_ACCESSIONS)

    # The response named no rows at all, so the read failed: not a reuse.
    with pytest.raises(secondary_pharma._NoRowsError):
        job._run_rows(_nothing, dto={"status": "Completed", "jobOutputs": {}})
    # A run that did not succeed never reads as one that found everything stored.
    with pytest.raises(secondary_pharma._NoRowsError):
        job._run_rows(_nothing, dto={**served, "status": "Failed"})
    # recompute wrote every cell itself, so an empty read is an error.
    job._recompute = True
    with pytest.raises(secondary_pharma._NoRowsError):
        job._run_rows(_nothing, dto=served)


def test_secondary_pharma_docking_rerun_reuses_poses(client: DeepOriginClient) -> None:
    """A docking rerun docks nothing, yet its table, poses and gap checks cover every cell."""
    first = _completed_docking_job(client)
    second = _completed_docking_job(client)

    own = client.results.get(
        compute_job_id=second.id, result_type="panelpose", limit=None
    )
    assert own["data"] == [], "the rerun should have docked nothing itself"

    df = second.get_results()
    assert set(df["uniprot_id"]) == set(_PANEL_ACCESSIONS)
    assert not df.duplicated(["ligand_id", "uniprot_id"]).any()
    assert second.get_missing_pairs() is None
    assert second.get_undocked_ligands() is None
    assert len(second.get_poses()) == len(_PANEL_ACCESSIONS)
    assert first.get_results().shape[0] == len(_PANEL_ACCESSIONS)


def test_secondary_pharma_docking_recompute_docks_every_cell(
    client: DeepOriginClient,
) -> None:
    """``start(recompute=True)`` is sent to the tool, which docks stored cells again."""
    _completed_docking_job(client)
    again = _completed_docking_job(client, recompute=True)

    own = client.results.get(
        compute_job_id=again.id, result_type="panelpose", limit=None
    )
    assert len(own["data"]) == len(_PANEL_ACCESSIONS)
    assert client.executions.get(again.id)["userInputs"]["recompute"] is True


def test_secondary_pharma_start_rejects_an_unknown_keyword(
    client: DeepOriginClient,
) -> None:
    """A misspelt ``recompute`` fails instead of silently reusing stored results."""
    job = SecondaryPharmacology(
        ligands=[Ligand.from_smiles("CCO")], method="docking", client=client
    )
    with pytest.raises(TypeError):
        job.start(recomptue=True)


def test_secondary_pharma_reuse_ignores_a_target_left_out_of_the_panel(
    client: DeepOriginClient, test_server: Any
) -> None:
    """A stored cell for a target no longer in the panel is not part of the run's table."""
    if test_server is None:
        pytest.skip("seeds the local mock's result store")
    _assert_tool_available(client)
    ligand = Ligand.from_smiles("CCCCCCCCCCCCCO")
    _ligand_ml_job(ligand, client).run()
    # A row for a target the panel no longer lists, stored by an earlier run.
    stale = dict(
        next(
            rec
            for rec in test_server._results
            if rec.get("result_type") == "ligandmlprediction"
        )
    )
    stale["data"] = {**stale["data"], "uniprot_id": "P99999", "gene_name": "GONE"}
    test_server._results.append(stale)

    df = _ligand_ml_job(ligand, client).run()

    assert "P99999" not in set(df["uniprot_id"])
    assert set(df["uniprot_id"]) == set(_PANEL_ACCESSIONS)
    # fetch_results is the way to read it, and still can.
    everything = SecondaryPharmacology.fetch_results(ligand, client=client)
    assert "P99999" in set(everything["uniprot_id"])


def test_secondary_pharma_reads_the_index_once_per_run_object(
    client: DeepOriginClient,
) -> None:
    """Repeated reads of one run reuse the stored rows already fetched."""
    _assert_tool_available(client)
    ligand = Ligand.from_smiles("CCCCCCCCCCCCCCO")
    _ligand_ml_job(ligand, client).run()
    job = _ligand_ml_job(ligand, client)
    job.run()  # reuses every cell, so it reads the index

    with patch.object(
        SecondaryPharmacology,
        "_fetch_frame",
        wraps=SecondaryPharmacology._fetch_frame,
    ) as spy:
        job.get_results()
        job.get_results()

    assert spy.call_count == 0, "the run's own read already cached the stored rows"


def test_secondary_pharma_docking_wait_returns_after_the_rows_are_indexed(
    client: DeepOriginClient,
) -> None:
    """The mock holds a docking run's rows back until ingested; ``wait()`` outlasts that."""
    job = _completed_docking_job(client)

    df = job.get_results()

    assert set(df["uniprot_id"]) == set(_PANEL_ACCESSIONS)


def test_secondary_pharma_docking_wait_gives_ingestion_only_the_time_left(
    client: DeepOriginClient,
) -> None:
    """``timeout`` bounds the ingestion wait too; with none it waits the full default."""
    job = _completed_docking_job(client)
    ingestion = client.executions
    with patch.object(
        ingestion, "wait_for_ingestion", wraps=ingestion.wait_for_ingestion
    ) as spy:
        job.wait(poll_interval=0.05, timeout=60.0)
        job.wait(poll_interval=0.05)

    bounded, unbounded = (call.kwargs["timeout"] for call in spy.call_args_list)
    assert 0.0 <= bounded <= 60.0
    assert unbounded == SYNC_RUN_INGESTION_TIMEOUT_SECONDS


def test_secondary_pharma_docking_rerun_with_an_uncomputable_cell_still_reads(
    client: DeepOriginClient, test_server: Any
) -> None:
    """A succeeded rerun that wrote no rows returns the stored cells, gaps included.

    A cell whose dock failed has no row anywhere, so it is a gap for
    ``get_missing_pairs`` to report, not an unreadable run.
    """
    from deeporigin.drug_discovery import secondary_pharma

    if test_server is None:
        pytest.skip("seeds the local mock's result store")
    _completed_docking_job(client)
    gap = _PANEL_ACCESSIONS[-1]
    test_server._results[:] = [
        rec
        for rec in test_server._results
        if rec.get("data", {}).get("uniprot_id") != gap
    ]
    job = _completed_docking_job(client, recompute=False)
    job._stored_cache = None  # the run above stored the gap again; drop it below
    test_server._results[:] = [
        rec
        for rec in test_server._results
        if rec.get("data", {}).get("uniprot_id") != gap
    ]

    def _nothing() -> list[dict]:
        raise secondary_pharma._NoRowsError(title="missing", message="none")

    rows = job._run_rows(_nothing, dto={"status": "Completed"})

    assert {row["uniprot_id"] for row in rows} == set(_PANEL_ACCESSIONS[:-1])
    assert {uniprot for _lig, uniprot in job.get_missing_pairs() or []} == {gap}


def test_secondary_pharma_docking_run_mixes_new_and_stored_cells(
    client: DeepOriginClient,
) -> None:
    """Widening ``uniprots`` docks only the new members and reuses the stored one."""
    _completed_docking_job(client, uniprots=[_PANEL_ACCESSIONS[0]])
    job = _completed_docking_job(client)

    own = client.results.get(
        compute_job_id=job.id, result_type="panelpose", limit=None
    )["data"]
    assert {r["data"]["uniprot_id"] for r in own} == set(_PANEL_ACCESSIONS[1:])
    df = job.get_results()
    assert set(df["uniprot_id"]) == set(_PANEL_ACCESSIONS)
    assert not df.duplicated(["ligand_id", "uniprot_id"]).any()
    row = job._panel_pose_row(
        ligand_id=job.ligands[0].id, uniprot_id=_PANEL_ACCESSIONS[0]
    )
    assert row["file_path"], "a reused cell's pose can be located like any other"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (True, True),
        ("true", True),
        (" TRUE ", True),
        (False, False),
        ("false", False),
        (None, False),
        (1, False),
    ],
)
def test_secondary_pharma_recompute_input_is_read_as_the_tool_reads_it(
    value: Any, expected: bool
) -> None:
    from deeporigin.drug_discovery.secondary_pharma import _recompute_input

    assert _recompute_input(value) is expected


def test_secondary_pharma_table_has_the_same_columns_computed_or_reused(
    client: DeepOriginClient,
) -> None:
    """Reuse changes which rows a table holds, not its columns."""
    ligand = Ligand.from_smiles("CCCCCCCCCCCCCCCO")
    computed = _ligand_ml_job(ligand, client).run()
    reused = _ligand_ml_job(ligand, client).run()
    assert list(reused.columns) == list(computed.columns)

    first = _completed_docking_job(client)
    again = _completed_docking_job(client)
    assert list(again.get_results().columns) == list(first.get_results().columns)


def test_secondary_pharma_table_follows_the_runs_ligand_order(
    client: DeepOriginClient,
) -> None:
    """Rows come out ligand by ligand in the order given, however they were stored."""
    ligand_a = Ligand.from_smiles("CCCCCCCCCCCCCCCCO")
    ligand_b = Ligand.from_smiles("CCCCCCCCCCCCCCCCCO")
    _ligand_ml_job(ligand_b, client).run()  # b is stored first, a is computed now

    job = SecondaryPharmacology(
        ligands=[ligand_a, ligand_b], method="ligand-ml", client=client
    )
    df = job.run()

    assert df["ligand_id"].tolist() == [ligand_a.id] * len(_PANEL_ACCESSIONS) + [
        ligand_b.id
    ] * len(_PANEL_ACCESSIONS)
    assert df["uniprot_id"].tolist()[: len(_PANEL_ACCESSIONS)] == _PANEL_ACCESSIONS


def test_secondary_pharma_panel_members_are_looked_up_once_per_run_object(
    client: DeepOriginClient,
) -> None:
    """Reading a rehydrated run again does not fetch the tool definition again."""
    ligand = Ligand.from_smiles("CCCCCCCCCCCCCCCCCCO")
    job = _ligand_ml_job(ligand, client)
    job.run()
    reloaded = SecondaryPharmacology.from_id(job.id, client=client)

    with patch.object(
        SecondaryPharmacology,
        "_fetch_definition_uniprots",
        wraps=reloaded._fetch_definition_uniprots,
    ) as fetch:
        reloaded.get_results()
        reloaded.get_results()

    assert fetch.call_count <= 1


def test_secondary_pharma_failed_start_leaves_recompute_unset(
    client: DeepOriginClient,
) -> None:
    """A ``start(recompute=True)`` that raises before submitting changes nothing."""
    job = SecondaryPharmacology(
        ligands=[Ligand.from_smiles("CCO")], method="ligand-ml", client=client
    )
    with pytest.raises(ValueError, match="use run"):
        job.start(recompute=True)
    assert job._recompute is False


def test_secondary_pharma_stored_rows_are_read_again_after_a_project_switch(
    client: DeepOriginClient,
) -> None:
    """The stored-rows cache belongs to one project, so a switch reads again."""
    ligand = Ligand.from_smiles("CCCCCCCCCCCCCCCCCCCO")
    _ligand_ml_job(ligand, client).run()
    job = _ligand_ml_job(ligand, client)
    job.run()
    members = job._members()

    original = client.project_id
    with patch.object(
        SecondaryPharmacology,
        "_fetch_frame",
        wraps=SecondaryPharmacology._fetch_frame,
    ) as spy:
        try:
            job._stored_rows(members)
            job._stored_rows(members)
            assert spy.call_count == 0, "same project: served from the cache"
            client._switch_project("another-project")
            job._stored_rows(members)
        finally:
            client._switch_project(original)

    assert spy.call_count == 1


# Panel catalog and PanelSelection. The mock panel is EGFR and BRAF (kinases, both
# methods), SRC (membrane receptor, docking only) and CYP1A2 (CYP, both methods).
_EGFR, _BRAF, _SRC, _CYP1A2 = _PANEL_ACCESSIONS


def test_get_panel_keeps_its_two_columns_on_both_paths(
    client: DeepOriginClient,
) -> None:
    """The catalog's extra member metadata does not leak into ``get_panel()``."""
    current = SecondaryPharmacology.get_panel(full=True, client=client)
    versioned = SecondaryPharmacology.get_panel(
        panel_version=MOCK_SECONDARY_PHARMA_PANEL_VERSION, full=True, client=client
    )
    assert list(current.columns) == ["uniprot_id", "gene_name"]
    assert current.to_csv() == versioned.to_csv()


def test_panel_selection_composes_and_is_accepted_as_uniprots(
    client: DeepOriginClient,
) -> None:
    """Every kinase except EGFR, plus SRC, gives the same inputs as its accessions."""
    selection = Panel.search(family="kinase", client=client) - Panel.get(
        "EGFR", client=client
    ) | Panel.get("src", client=client)
    assert selection.uniprots == [_BRAF, _SRC]

    ligand = Ligand.from_smiles("CCO")
    from_selection = SecondaryPharmacology(
        ligands=[ligand], method="docking", uniprots=selection, client=client
    )
    from_list = SecondaryPharmacology(
        ligands=[ligand], method="docking", uniprots=[_BRAF, _SRC], client=client
    )
    assert from_selection._make_inputs() == from_list._make_inputs()

    from_list.uniprots = Panel.get(_EGFR, client=client)
    assert from_list.uniprots == [_EGFR]


def test_an_empty_panel_selection_is_not_the_whole_panel(
    client: DeepOriginClient,
) -> None:
    """A set expression that matched nothing must not widen to every member."""
    nothing = Panel.get("EGFR", client=client) - Panel.get("EGFR", client=client)
    assert len(nothing) == 0
    with pytest.raises(ValueError, match="selection is empty"):
        SecondaryPharmacology(
            ligands=[Ligand.from_smiles("CCO")],
            method="docking",
            uniprots=nothing,
            client=client,
        )


def test_panel_list_matches_the_catalog_of_that_version(
    client: DeepOriginClient,
) -> None:
    """``Panel.list(version=...)`` returns that version's members and metadata."""
    frame = Panel.list(MOCK_SECONDARY_PHARMA_PANEL_VERSION, client=client).to_frame()
    assert list(frame.columns) == [
        "uniprot_id",
        "gene_name",
        "type",
        "pdb_id",
        "receptor_file_path",
        "methods",
    ]
    assert list(frame["uniprot_id"]) == _PANEL_ACCESSIONS
    assert list(frame["pdb_id"]) == [pdb for _, _, pdb in MOCK_SECONDARY_PHARMA_PANEL]
    assert list(frame["type"]) == [
        MOCK_SECONDARY_PHARMA_PANEL_TYPES[a] for a in _PANEL_ACCESSIONS
    ]
    assert list(frame["methods"]) == [
        MOCK_SECONDARY_PHARMA_PANEL_METHODS[a] for a in _PANEL_ACCESSIONS
    ]
    assert frame["receptor_file_path"][0] == (
        f"protected/panels/{MOCK_SECONDARY_PHARMA_PANEL_VERSION}/1M17.pdb"
    )


def test_panel_families_agree_on_the_current_and_versioned_paths(
    client: DeepOriginClient,
) -> None:
    """Family counts are the same whether the panel is named or current."""
    current = Panel.families(client=client)
    versioned = Panel.families(
        version=MOCK_SECONDARY_PHARMA_PANEL_VERSION, client=client
    )
    assert current.to_dict("records") == [
        {"type": "Enzyme (kinase)", "members": 2},
        {"type": "Enzyme (CYP)", "members": 1},
        {"type": "Membrane receptor", "members": 1},
    ]
    assert current.equals(versioned)


def test_panel_search_filters_by_method_query_and_family(
    client: DeepOriginClient,
) -> None:
    """Each filter narrows the panel; together they intersect."""
    assert Panel.search(method="ligand-ml", client=client).uniprots == [
        _EGFR,
        _BRAF,
        _CYP1A2,
    ]
    assert Panel.search(method="docking", client=client).uniprots == _PANEL_ACCESSIONS
    assert Panel.search("braf", client=client).uniprots == [_BRAF]
    assert Panel.search("p00", client=client).uniprots == [_EGFR]
    assert Panel.search("receptor", client=client).uniprots == [_SRC]
    assert Panel.search("r", family="kinase", client=client).uniprots == [_EGFR, _BRAF]
    assert len(Panel.search("no such member", client=client)) == 0
    assert (
        Panel.search(family="kinase", client=client)
        & Panel.search(method="docking", client=client)
    ).uniprots == [_EGFR, _BRAF]


def test_panel_get_rejects_an_unknown_member(client: DeepOriginClient) -> None:
    """A name the panel does not hold is an error, not an empty selection."""
    with pytest.raises(DeepOriginException, match="No panel member"):
        Panel.get("hERG", client=client)


def test_panel_selection_renders_as_a_preview_and_as_a_table(
    client: DeepOriginClient,
) -> None:
    """A plain REPL shows a count and preview; Jupyter shows the table."""
    selection = Panel.list(client=client)
    assert repr(selection) == "PanelSelection(4 members: EGFR, BRAF, SRC, CYP1A2)"
    assert repr(PanelSelection()) == "PanelSelection(0 members)"
    html = selection._repr_html_()
    assert "<table" in html and "Enzyme (kinase)" in html
    assert [member["gene_name"] for member in selection] == [
        "EGFR",
        "BRAF",
        "SRC",
        "CYP1A2",
    ]


def test_an_earlier_panel_version_lists_members_and_structures_only(
    client: DeepOriginClient,
) -> None:
    """Family and methods are known for the panel the tool definition names."""
    version = "mock-panel-v0"
    body = json.dumps(
        {
            "members": [
                {
                    "uniprot_id": _EGFR,
                    "gene_name": "EGFR",
                    "pdb_id": "1M17",
                    "path": f"protected/panels/{version}/1M17.pdb",
                }
            ]
        }
    ).encode()
    client._put(
        f"/files/protected/panels/{version}/members.json",
        files={"file": ("members.json", body)},
    )

    frame = Panel.list(version, client=client).to_frame()
    assert list(frame["uniprot_id"]) == [_EGFR]
    assert list(frame["pdb_id"]) == ["1M17"]
    assert frame["type"].isna().all()
    with pytest.raises(DeepOriginException, match="not recorded"):
        Panel.families(version=version, client=client)
    with pytest.raises(DeepOriginException, match="not recorded"):
        Panel.search(family="kinase", version=version, client=client)
    with pytest.raises(DeepOriginException, match="not recorded"):
        Panel.search(method="docking", version=version, client=client)


def test_a_tool_version_that_does_not_describe_its_panel_lists_names_only(
    client: DeepOriginClient,
) -> None:
    """Tool versions from before ``x-panel-members`` still list their members."""
    old = MOCK_SECONDARY_PHARMA_TOOL_VERSION_WITHOUT_PANEL_VERSION
    frame = Panel.list(tool_version=old, client=client).to_frame()
    assert list(frame["uniprot_id"]) == _PANEL_ACCESSIONS
    assert frame["type"].isna().all()
    assert frame["pdb_id"].isna().all()
    with pytest.raises(DeepOriginException, match="not recorded"):
        Panel.families(tool_version=old, client=client)


def test_panel_annotations_drop_what_is_malformed() -> None:
    """One bad member entry is dropped; the others keep their family and methods."""
    from deeporigin.drug_discovery.secondary_pharma import _panel_annotations

    good = {"type": "Enzyme (kinase)", "methods": ["docking"]}
    schema = {"x-panel-version": "v1", "x-panel-members": {_EGFR: good, _BRAF: None}}
    definition = {"inputs": {"properties": {"uniprots": schema}}}
    assert _panel_annotations(definition) == ({_EGFR: good}, "v1")
    assert _panel_annotations(None) == ({}, None)
    assert _panel_annotations({"inputs": []}) == ({}, None)


def test_a_submitted_run_refuses_a_new_selection_before_reading_it(
    client: DeepOriginClient,
) -> None:
    """A submitted run's members are fixed, whatever is assigned."""
    job = SecondaryPharmacology(
        ligands=[Ligand.from_smiles("CCO")], method="docking", client=client
    )
    job._id = "submitted"
    nothing = Panel.get("EGFR", client=client) - Panel.get("EGFR", client=client)
    with pytest.raises(AttributeError, match="execution id is already set"):
        job.uniprots = nothing


def test_a_malformed_panel_description_lists_names_only(
    client: DeepOriginClient,
) -> None:
    """Annotations of the wrong type are ignored rather than raising a raw error."""
    frame = Panel.list(
        tool_version=MOCK_SECONDARY_PHARMA_TOOL_VERSION_MALFORMED_PANEL, client=client
    ).to_frame()
    assert list(frame["uniprot_id"]) == _PANEL_ACCESSIONS
    assert frame["type"].isna().all()
    assert frame["pdb_id"].isna().all()


def test_the_current_panel_lists_without_structures_when_its_catalog_is_missing(
    client: DeepOriginClient,
) -> None:
    """Family and methods need the tool definition only, not the panel catalog."""
    kw = {
        "tool_version": MOCK_SECONDARY_PHARMA_TOOL_VERSION_UNPUBLISHED_PANEL,
        "client": client,
    }
    assert Panel.families(**kw)["members"].sum() == len(_PANEL_ACCESSIONS)
    kinases = Panel.search(family="kinase", **kw)
    assert kinases.uniprots == [_EGFR, _BRAF]
    assert kinases.to_frame()["pdb_id"].isna().all()
    with pytest.raises(DeepOriginException, match="Panel catalog unavailable"):
        Panel.list(MOCK_SECONDARY_PHARMA_UNPUBLISHED_PANEL_VERSION, **kw)


def test_a_panel_version_lists_when_the_tool_definition_cannot_be_read(
    client: DeepOriginClient,
) -> None:
    """A panel version's own catalog is enough to list its members and structures."""
    kw = {
        "tool_version": MOCK_SECONDARY_PHARMA_TOOL_VERSION_UNREGISTERED,
        "client": client,
    }
    with pytest.raises(DeepOriginException):
        Panel.list(**kw)
    frame = Panel.list(MOCK_SECONDARY_PHARMA_PANEL_VERSION, **kw).to_frame()
    assert list(frame["uniprot_id"]) == _PANEL_ACCESSIONS
    assert frame["pdb_id"].notna().all()
    assert frame["type"].isna().all()
    with pytest.raises(DeepOriginException, match="not recorded"):
        Panel.families(version=MOCK_SECONDARY_PHARMA_PANEL_VERSION, **kw)


def test_a_definition_without_the_uniprots_input_is_reported_as_such(
    client: DeepOriginClient,
) -> None:
    """The current panel raises the same error as ``get_panel``; a version still lists."""
    kw = {
        "tool_version": MOCK_SECONDARY_PHARMA_TOOL_VERSION_WITHOUT_UNIPROTS,
        "client": client,
    }
    with pytest.raises(ValueError, match="uniprots") as from_panel:
        Panel.list(**kw)
    with pytest.raises(ValueError) as from_get_panel:
        SecondaryPharmacology.get_panel(**kw)
    assert str(from_panel.value) == str(from_get_panel.value)
    frame = Panel.list(MOCK_SECONDARY_PHARMA_PANEL_VERSION, **kw).to_frame()
    assert list(frame["uniprot_id"]) == _PANEL_ACCESSIONS
    assert frame["type"].isna().all()


def test_selections_share_no_member_data(client: DeepOriginClient) -> None:
    """Changing a record read from one selection leaves every selection as it was."""
    first = Panel.list(client=client)
    second = first | PanelSelection()
    next(iter(first))["methods"].append("changed")
    first.to_frame()["methods"].iloc[0].append("changed")
    assert next(iter(first))["methods"] == ["docking", "ligand-ml"]
    assert next(iter(second))["methods"] == ["docking", "ligand-ml"]


def test_filters_that_match_nothing_give_an_empty_selection(
    client: DeepOriginClient,
) -> None:
    """A family nobody has, combined with a method, is empty, not an error."""
    assert (
        len(Panel.search(family="no such family", method="docking", client=client)) == 0
    )


def test_panel_selection_membership_is_by_accession(client: DeepOriginClient) -> None:
    """``in`` answers for an accession and for a member record."""
    kinases = Panel.search(family="kinase", client=client)
    assert _EGFR in kinases
    assert _SRC not in kinases
    assert next(iter(kinases)) in kinases


def test_secondary_pharma_pose_by_accession_gene_ligand_and_id(
    client: DeepOriginClient,
) -> None:
    """Every way of naming the pair returns its pose with the verified receptor."""
    job = _completed_docking_job(client)
    ligand = job.ligands[0]
    accession, gene, _pdb = MOCK_SECONDARY_PHARMA_PANEL[0]
    rebuilt = Ligand.from_smiles(ligand.smiles)
    assert rebuilt.id is None

    found = [
        job.pose(ligand, accession),
        job.pose(ligand, gene),
        job.pose(ligand.id, accession),
        job.pose(rebuilt, gene),
    ]
    for poses in found:
        assert isinstance(poses, PoseSet)
        assert len(poses) == 1
        pose = poses[0]
        assert pose.ligand_id == ligand.id
        assert pose.best_pose is True
        assert pose.local_path is not None
        assert Path(pose.props["receptor_local_path"]).is_file()
    assert len({p[0].binding_energy for p in found}) == 1


def test_secondary_pharma_pose_names_the_missing_pair(
    client: DeepOriginClient,
) -> None:
    """A pair with no pose raises with the ligand and protein named."""
    job = _completed_docking_job(client)
    ligand = job.ligands[0]
    with pytest.raises(ValueError, match=f"{ligand.id}.*NOT-A-GENE"):
        job.pose(ligand, "NOT-A-GENE")
    with pytest.raises(ValueError, match="No panel poses") as by_smiles:
        job.pose(Ligand.from_smiles("CCCCN"), MOCK_SECONDARY_PHARMA_PANEL[0][1])
    assert "as ligand" in str(by_smiles.value)
    assert "ligand_id from" not in str(by_smiles.value), "pose() has no ligand_id"


def test_secondary_pharma_pose_returns_every_pose_of_the_pair(
    client: DeepOriginClient,
) -> None:
    """Several poses for a pair all come back, each carrying its ``best_pose`` flag."""
    job = _completed_docking_job(client)
    ligand = job.ligands[0]
    accession, _gene, _pdb = MOCK_SECONDARY_PHARMA_PANEL[0]

    def _add_runner_up(rows: list[dict]) -> None:
        source = next(row for row in rows if row["uniprot_id"] == accession)
        rows.append({**source, "best_pose": False})

    with _with_mutated_rows(_add_runner_up):
        poses = job.pose(ligand, accession)

    assert [p.best_pose for p in poses] == [True, False]
    assert all(Path(p.props["receptor_local_path"]).is_file() for p in poses)


def test_secondary_pharma_pose_rejects_unsafe_receptor_path(
    client: DeepOriginClient,
) -> None:
    """``pose()`` routes receptor paths through the same check as ``get_poses()``."""
    job = _completed_docking_job(client)

    def _bad_path(rows: list[dict]) -> None:
        for row in rows:
            row["receptor_file_path"] = "protected/../secrets/x.pdb"

    with (
        _with_mutated_rows(_bad_path),
        patch.object(PoseSet, "download", side_effect=AssertionError("downloaded")),
    ):
        with pytest.raises(DeepOriginException, match="Invalid panel file path"):
            job.pose(job.ligands[0], MOCK_SECONDARY_PHARMA_PANEL[0][0])


def test_secondary_pharma_pose_reads_rows_once_per_finished_run(
    client: DeepOriginClient,
) -> None:
    """Ten lookups read the result rows once; an explicit ``dto`` reads them again."""
    job = _completed_docking_job(client)
    ligand = job.ligands[0]
    reads: list[int] = []

    with _with_mutated_rows(lambda rows: reads.append(len(rows))):
        for _ in range(10):
            for _accession, gene, _pdb in MOCK_SECONDARY_PHARMA_PANEL:
                job.pose(ligand, gene)
        assert len(reads) == 1
        job.pose(ligand, MOCK_SECONDARY_PHARMA_PANEL[0][1], dto=job.dto)
        assert len(reads) == 2


def test_secondary_pharma_pose_rejects_ligand_ml_method(
    client: DeepOriginClient,
) -> None:
    """``pose()`` is docking only."""
    _assert_tool_available(client)
    job = SecondaryPharmacology(
        ligands=[Ligand.from_smiles("CCO")], method="ligand-ml", client=client
    )
    with pytest.raises(ValueError, match="get_results\\("):
        job.pose(job.ligands[0], "EGFR")


def test_secondary_pharma_pose_rejects_receptor_digest_mismatch(
    client: DeepOriginClient,
) -> None:
    """``pose()`` always verifies the receptor against ``structure_sha256``."""
    job = _completed_docking_job(client)

    def _bad_digest(rows: list[dict]) -> None:
        for row in rows:
            row["structure_sha256"] = "0" * 64

    with _with_mutated_rows(_bad_digest):
        with pytest.raises(DeepOriginException, match="digest mismatch"):
            job.pose(job.ligands[0], MOCK_SECONDARY_PHARMA_PANEL[0][0])


def test_secondary_pharma_pose_refreshes_a_stale_status_before_caching(
    client: DeepOriginClient,
) -> None:
    """A local status that isn't terminal is refreshed, so the finished run is reused."""
    job = _completed_docking_job(client)
    ligand = job.ligands[0]
    gene = MOCK_SECONDARY_PHARMA_PANEL[0][1]
    finished_status = job.status
    reads: list[int] = []

    with _with_mutated_rows(lambda rows: reads.append(len(rows))):
        job.status = "Running"
        job.pose(ligand, gene)
        assert job.status == finished_status
        job.pose(ligand, gene)
        job.pose(ligand, gene)
    assert len(reads) == 1


def test_secondary_pharma_pose_rereads_once_when_reused_rows_miss_the_pair(
    client: DeepOriginClient,
) -> None:
    """Rows cached before the results were fully indexed don't hide a pair for good."""
    job = _completed_docking_job(client)
    ligand = job.ligands[0]
    (_acc_a, gene_a, _), (_acc_b, gene_b, _) = MOCK_SECONDARY_PHARMA_PANEL[:2]
    # What an early read of a finished run can hold: one target's rows missing.
    job._lookup_rows = (
        job.id,
        [row for row in job._load_rows() if row["gene_name"] != gene_b],
    )
    reads: list[int] = []

    with _with_mutated_rows(lambda rows: reads.append(len(rows))):
        assert len(job.pose(ligand, gene_a)) == 1
        assert reads == [], "a pair found in reused rows costs no read"
        assert len(job.pose(ligand, gene_b)) == 1
        assert len(reads) == 1, "a miss on reused rows reads again"
        job.pose(ligand, gene_b)
        job.pose(ligand, gene_a)
        assert len(reads) == 1, "the fresh rows replace the reused ones"
        with pytest.raises(ValueError, match="No panel poses"):
            job.pose(ligand, "NOT-A-GENE")
    assert len(reads) == 2, "an unknown protein costs one extra read"


def test_secondary_pharma_pose_results_belong_to_the_runs_project(
    client: DeepOriginClient,
) -> None:
    """Like the ``get_*`` getters, ``pose()`` stamps what it returns with the run's project."""
    job = _completed_docking_job(client)
    project_id = job._run_project()
    assert project_id

    def _other_project(rows: list[dict]) -> None:
        for row in rows:
            row["project_id"] = "ANOTHER-PROJECT"

    with _with_mutated_rows(_other_project):
        poses = job.pose(job.ligands[0], MOCK_SECONDARY_PHARMA_PANEL[0][1])
    assert {p.project_id for p in poses} == {project_id}


def test_secondary_pharma_pose_refuses_a_protein_that_names_several_targets(
    client: DeepOriginClient,
) -> None:
    """A gene name shared by two accessions is an error; the accession still works."""
    job = _completed_docking_job(client)
    ligand = job.ligands[0]
    accession, gene, _pdb = MOCK_SECONDARY_PHARMA_PANEL[0]

    def _share_gene(rows: list[dict]) -> None:
        source = next(row for row in rows if row["uniprot_id"] == accession)
        rows.append({**source, "uniprot_id": "P00000"})

    with _with_mutated_rows(_share_gene):
        with pytest.raises(ValueError, match="several targets.*P00000"):
            job.pose(ligand, gene)
        assert len(job.pose(ligand, accession)) == 1
        assert len(job.pose(ligand, "P00000")) == 1


def test_secondary_pharma_pose_ambiguous_smiles_points_at_the_ligand_argument(
    client: DeepOriginClient,
) -> None:
    """Two ligands with one SMILES can't be told apart without an id."""
    job = _completed_docking_job(client)
    synced = job.ligands[0]
    gene = MOCK_SECONDARY_PHARMA_PANEL[0][1]

    def _twin(rows: list[dict]) -> None:
        source = next(row for row in rows if row["gene_name"] == gene)
        rows.append({**source, "ligand_id": "TWIN"})

    with _with_mutated_rows(_twin):
        with pytest.raises(
            ValueError, match="Pass a ligand id from get_results\\(\\) as ligand"
        ):
            job.pose(Ligand.from_smiles(synced.smiles), gene)
        assert len(job.pose(synced.id, gene)) == 1


def test_secondary_pharma_pose_rejects_self_test(client: DeepOriginClient) -> None:
    """A legacy self_test docking run publishes no panel poses, so ``pose()`` says so."""
    job = SecondaryPharmacology.from_dto(
        _hand_built_docking_dto(self_test=True), client=client
    )
    with pytest.raises(ValueError, match="self_test"):
        job.pose("L1", "EGFR")


def test_secondary_pharma_pose_reloaded_and_duplicated_runs_start_uncached(
    client: DeepOriginClient,
) -> None:
    """A reloaded run reads its rows afresh; a duplicate has no run to read from."""
    job = _completed_docking_job(client)
    ligand_id = job.ligands[0].id
    gene = MOCK_SECONDARY_PHARMA_PANEL[0][1]
    job.pose(ligand_id, gene)
    reads: list[int] = []

    reloaded = SecondaryPharmacology.from_dto(job.dto, client=client)
    with _with_mutated_rows(lambda rows: reads.append(len(rows))):
        reloaded.pose(ligand_id, gene)
        reloaded.pose(ligand_id, gene)
    assert len(reads) == 1

    with pytest.raises(ValueError, match="no execution ID"):
        job.duplicate().pose(ligand_id, gene)
