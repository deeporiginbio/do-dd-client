"""Tools-related routes for the mock server.

Covers ``/tools/...`` endpoints: tool definitions, clusters, and tool
executions (list / get / cancel / confirm / run).  All runnable work goes
through ``POST /tools/{org}/tools/{tool_key}/{tool_version}/executions``;
there is no longer a legacy ``/functions`` route.
"""

from __future__ import annotations

from collections.abc import Callable
import copy
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import random
import string
from typing import Any
import uuid

from fastapi import APIRouter, HTTPException, Request
from packaging.version import InvalidVersion, Version

from deeporigin.utils.constants import (
    IMPORT_DATASET_RESULT_LANE_MIN_VERSION,
    INLINE_LIGAND_CAP,
    METABOLISM_WORKFLOW_LIGAND_THRESHOLD,
)

from ..constants import MOCK_BULK_DOCKING_EXECUTION_ID
from ..faults import MOCK_FAULTS
from .data_platform import (
    MOCK_CANONICAL_PROTEIN_FILE_PATH,
    MOCK_CANONICAL_PROTEIN_ID,
    MOCK_DEFAULT_PROJECT_ID,
    _base_canonical_protein_record,
    _canonicalize_smiles,
    _make_ligand_record,
    mock_crystal_poses_from_selection,
    register_mock_prepared_protein,
)

_MOCK_METABOLISM_ENZYMES: tuple[str, ...] = (
    "CYP1A2",
    "CYP2A6",
    "CYP2B6",
    "CYP2C8",
    "CYP2C9",
    "CYP2C19",
    "CYP2D6",
    "CYP2E1",
    "CYP3A4",
)

RBFE_TEMPLATE_EXECUTION_ID = "a5484958-059f-4b1b-ba2c-664adf23e8e8"
RBFE_NOHUP_FIXTURE_PATH = (
    Path("files")
    / "tool-runs"
    / RBFE_TEMPLATE_EXECUTION_ID
    / "workflow-mock"
    / "binding_nohup.out"
)

# Top-level workflow stage windows (fraction of mock execution duration).
_RBFE_STAGE_PREPARE = (0.00, 0.12)
_RBFE_STAGE_KONNEKTOR = (0.12, 0.20)
_RBFE_STAGE_BUILD_PAIRS = (0.20, 0.28)
_RBFE_STAGE_PAIR_PIPELINE = (0.28, 1.00)

MOCK_POSE_REGISTRATION_FAIL_NAME = "mock-pose-registration-fail"
"""SDF record name that makes a mock pose registration run end ``Failed``.

The run fails before data platform creates its execution row, so
``executions/search`` never returns one for it.
"""

MOCK_POSE_INGESTION_FAIL_NAME = "mock-pose-ingestion-fail"
"""SDF record name whose run completes while its data-platform row ends ``Failed``."""

MOCK_POSE_REGISTRATION_FAIL_REASON = "Mock pose registration failed."
"""``statusReason`` set on a mock pose registration run that fails."""

MOCK_LIGAND_SEARCH_FAIL_LIGAND_ID = "mock-ligand-search-fail"
"""Query ``ligand_id`` that makes a mock ligand search end ``Failed``."""

MOCK_LIGAND_SEARCH_NO_POINTER_LIGAND_ID = "mock-ligand-search-no-pointer"
"""Query ``ligand_id`` whose mock search completes without a results pointer row."""

MOCK_LIGAND_SEARCH_STALL_LIGAND_ID = "mock-ligand-search-stall"
"""Query ``ligand_id`` whose queued mock search stays ``Running`` indefinitely."""

MOCK_LIGAND_SEARCH_FAIL_REASON = "Mock ligand search failed."
"""``statusReason`` set on a mock ligand search that fails."""

MOCK_LIGAND_SEARCH_HITS_PER_LIBRARY = 30
"""Hits each searched library can return before ``threshold`` and ``limit`` apply."""

MOCK_LIGAND_SEARCH_CSV_COLUMNS = (
    "row_id",
    "smiles",
    "inchikey",
    "library",
    "vendor_name",
    "vendor_catalog_id",
    "vendor_url",
    "price_usd",
    "supplier_risk",
    "result_type",
    "reaction_rules",
    "score",
    "score_is_lower_bound",
    "match_size",
    "vendor_molecular_weight",
    "vendor_logp",
    "vendor_tpsa",
    "hbd",
    "hba",
    "rotatable_bonds",
    "heavy_atoms",
)
"""Columns of the mock results CSV, in the tool's order.

Written out here rather than imported from the SDK, so a column the SDK renames
or drops is caught by tests that compare the two."""

MOCK_ENUMERATOR_AVAILABLE_PRODUCTS = 60
"""Distinct products a mock enumeration can return once ``target_count`` is set.

A request without ``target_count`` keeps the two fixed products the mock has
always returned, so tests written before the input existed are unchanged.
"""

MOCK_ENUMERATOR_ANALOGUE_DELIVERY = (4, 5)
"""Fraction of ``target_count`` an ANALOGUE run delivers, as ``(numerator, denominator)``.

The served tool bounds an ANALOGUE run before it de-duplicates its products, so
it returns fewer rows than requested while more products are still reachable,
and the run then reports ``cap_hit`` false. The mock short-delivers by a fixed
fraction so a test cannot assume exact delivery."""

_MOCK_ENUMERATOR_FRAGMENTS: tuple[str, ...] = (
    "C",
    "CC",
    "CCC",
    "C(C)C",
    "O",
    "N",
    "F",
    "Cl",
    "C#N",
    "OC",
    "NC",
    "C(F)(F)F",
    "C=O",
    "C(=O)O",
    "CO",
    "S",
)

_MOCK_ENUMERATOR_REACTION_FRAGMENTS: tuple[str, ...] = (
    "c1ccccc1",
    "c1ccncc1",
    "c1ccc(F)cc1",
    "c1ccc(C)cc1",
    "c1ccoc1",
    "c1ccsc1",
    "c1cc[nH]c1",
    "c1ccc(OC)cc1",
)
"""Partners a mock REACTION enumeration couples to the parent.

Kept apart from the MMP fragments so that a capped REACTION run and a capped
MMP run on one parent return different molecules, as the served tool does."""
"""Small fragments the mock attaches to a parent; the first atom is the attachment."""

MOCK_POSE_REJECTED_NAME = "mock-pose-rejected"
"""SDF record name whose pose the mock leaves out of result-explorer.

The run still completes, as when the platform rejects a row while storing it.
"""

# Endpoint enum for mock ``deeporigin.admet-properties`` (tool definition + omit-all).
MOCK_ADMET_ENDPOINTS: tuple[str, ...] = (
    "hERG_classification",
    "PPB_regression",
    "Fu_regression",
    "AMES_classification",
    "DILI_classification",
    "Caco-2_regression",
    "CL_regression",
    "CYP450_3A4_Inhibitor_classification",
    "BBB_classification",
    "mdck_regression",
    "PAMPA_classification",
    "HIA_classification",
    "Pgp_inhibitor_classification",
    "VD_regression",
    "CYP450_1A2_Inhibitor_classification",
    "CYP450_2D6_Inhibitor_classification",
    "CYP450_2C9_Inhibitor_classification",
    "CYP450_3A4_Substrate_classification",
    "OCT2_substrate_classification",
    "Resp_classification",
    "SKIN_classification",
    "Genotoxicity_classification",
    "Pgp_substrate_classification",
    "OCT2_inhibitor_classification",
    "CYP450_1A2_Substrate_classification",
    "CYP450_2A6_Inhibitor_classification",
    "CYP450_2A6_Substrate_classification",
    "CYP450_2B6_Inhibitor_classification",
    "CYP450_2B6_Substrate_classification",
    "CYP450_2C8_Inhibitor_classification",
    "CYP450_2C8_Substrate_classification",
    "CYP450_2C19_Inhibitor_classification",
    "CYP450_2C19_Substrate_classification",
    "CYP450_2C9_Substrate_classification",
    "CYP450_2D6_Substrate_classification",
    "CYP450_2E1_Inhibitor_classification",
    "CYP450_2E1_Substrate_classification",
    "HIA_regression",
    "HOB_f20_classification",
    "HOB_f30_classification",
    "HOB_f50_classification",
    "fg_regression",
    "fh_calc_regression",
    "fh_exp_regression",
    "AOT_mice_regression",
    "AOT_rat_regression",
    "Carcinogenicity_classification",
    "AChE_inhibition_classification",
    "Ototoxicity_classification",
    "EI_classification",
    "eye_corr_classification",
    "ARE_classification",
    "ATAD5_classification",
    "HSE_classification",
    "SR_MMP_classification",
    "SR_p53_classification",
    "BCF_regression",
    "IGC50_regression",
    "LC50DM_regression",
    "LC50FM_regression",
)

# Panel enum for mock ``deeporigin.secondary-pharma`` (tool definition uniprots
# enum). Real accessions/gene names/PDB ids from
# tools/secondary-pharma/panel/manifest.json.
MOCK_SECONDARY_PHARMA_PANEL: tuple[tuple[str, str, str], ...] = (
    ("P00533", "EGFR", "1M17"),
    ("P15056", "BRAF", "2FB8"),
    ("P12931", "SRC", "1YOM"),
)

# Baked self_test ligand (gefitinib), matching the real tool's description.
_MOCK_SECONDARY_PHARMA_SELF_TEST_SMILES = (
    "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"
)

# Fixed remote path for mock panel-pose SDFs. The mock server seeds the file at
# startup (_seed_secondary_pharma_panel_catalog in tests/mock_server/server.py);
# every synthesized panel_poses row points here so PoseSet.download() has
# something real to fetch.
MOCK_SECONDARY_PHARMA_POSE_SDF_PATH = "testing/mock-secondary-pharma-pose.sdf"
MOCK_SECONDARY_PHARMA_PANEL_VERSION = "mock-panel-v1"
MOCK_SECONDARY_PHARMA_RECEPTOR_PDB_PATH = (
    f"protected/panels/{MOCK_SECONDARY_PHARMA_PANEL_VERSION}/mock/mock-receptor.pdb"
)
_MOCK_SECONDARY_PHARMA_RECEPTOR_FIXTURE = (
    Path(__file__).resolve().parents[2] / "fixtures" / "1eby.pdb"
)
MOCK_SECONDARY_PHARMA_RECEPTOR_SHA256 = hashlib.sha256(
    _MOCK_SECONDARY_PHARMA_RECEPTOR_FIXTURE.read_bytes()
).hexdigest()


def _synthesize_structure_report_row(
    *,
    pdb_id: str | None,
    protein_id: str | None,
    has_file: bool,
) -> dict[str, Any]:
    """Build one synthetic ``structure_reports`` row for the mock server."""
    if has_file and pdb_id:
        metadata_source = "file_header+rcsb"
    elif pdb_id and not has_file:
        metadata_source = "rcsb"
    else:
        metadata_source = "file_header"
    row: dict[str, Any] = {
        "metadata_source": metadata_source,
        "field_status": {
            "organism": "value",
            "method": "value",
            "resolution": "value",
            "coverage": "value" if has_file else "unknown",
            "rfree": "value",
            "inhibitor": "value",
        },
        "resolution_score": 0.75,
        "coverage_score": 0.9 if has_file else 0.0,
        "rfree_score": 0.8,
        "inhibitor_score": 1.0,
        "method_score": 0.95,
        "organism_score": 1.0,
        "weighted_score": 0.82,
        "grade": "A",
        "coverage": 0.9 if has_file else None,
        "has_ligand": True,
        "method": "X-RAY DIFFRACTION",
        "method_class": "x-ray",
        "organism": "Homo sapiens",
        "organism_class": "human",
        "pdb_id": pdb_id,
        "protein_id": protein_id,
        "resolution": 1.5,
        "rfree": 0.2,
    }
    if has_file:
        row["source_sha256"] = "a" * 64
    return row


def _synthesize_uniprot_candidate(
    *,
    pdb_id: str,
    recommended: bool,
    grade: str,
    weighted_score: float,
) -> dict[str, Any]:
    """Build one synthetic UniProt discovery ``candidates`` row."""
    return {
        "coverage_score": 0.9,
        "field_status": {
            "coverage": "value",
            "inhibitor": "value",
            "method": "value",
            "organism": "value",
            "resolution": "value",
            "rfree": "value",
        },
        "grade": grade,
        "inhibitor_score": 1.0,
        "method_score": 0.95,
        "organism_score": 1.0,
        "pdb_id": pdb_id,
        "recommended": recommended,
        "resolution_score": 0.75,
        "rfree_score": 0.8,
        "weighted_score": weighted_score,
        "coverage": 0.9,
        "has_ligand": True,
        "method": "X-RAY DIFFRACTION",
        "method_class": "x-ray",
        "organism": "Homo sapiens",
        "organism_class": "human",
        "resolution": 1.5,
        "rfree": 0.2,
    }


def _synthesize_uniprot_discovery_outputs(accession: str) -> dict[str, Any]:
    """Build ``jobOutputs`` for UniProt discovery.

    Accession ``P99999`` yields an empty candidate list for empty-import tests.
    """
    normalized = accession.strip().upper()
    if normalized == "P99999":
        return {"uniprot_accession": normalized, "candidates": []}
    return {
        "uniprot_accession": normalized,
        "candidates": [
            _synthesize_uniprot_candidate(
                pdb_id="1M17",
                recommended=True,
                grade="A",
                weighted_score=0.9,
            ),
            _synthesize_uniprot_candidate(
                pdb_id="4WR2",
                recommended=False,
                grade="B",
                weighted_score=0.7,
            ),
        ],
    }


def _rbfe_ts(start_dt: datetime, duration_s: float, fraction: float) -> str:
    """Return an ISO-8601 UTC timestamp at *fraction* of the mock run."""
    when = start_dt + timedelta(seconds=duration_s * fraction)
    return when.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _rbfe_pair_count(user_inputs: dict[str, Any], steps: list[str]) -> int:
    """Return the number of pair-pipeline branches for this RBFE request."""
    if "konnektor" in steps:
        poses = user_inputs.get("poses") or []
        return max(1, len(poses) - 1) if len(poses) > 1 else 1
    if "system-prep" in steps:
        pairs = user_inputs.get("pairs") or []
        return max(1, len(pairs))
    prepared = user_inputs.get("prepared_systems") or []
    return max(1, len(prepared))


def _rbfe_pair_sub_windows(
    *, run_system_prep: bool, run_rbfe: bool
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    """Return (system_prep, resolve, rbfe_e2e) windows within the pair-pipeline span."""
    if run_system_prep:
        return (0.28, 0.45), (0.45, 0.55), (0.55, 1.00)
    # Skipped system-prep: resolve starts immediately after pair-pipeline begins.
    return (0.28, 0.28), (0.28, 0.40), (0.40, 1.00)


def _rbfe_stage_status(
    fraction: float,
    start: float,
    end: float,
    *,
    skipped: bool = False,
) -> str | None:
    """Map elapsed fraction to a node status, or ``None`` before the pop-up time."""
    if fraction < start:
        return None
    if skipped:
        return "Skipped"
    if fraction >= end:
        return "Succeeded"
    return "Running"


def _rbfe_leaf_node(
    *,
    node_id: str,
    display_name: str,
    fraction: float,
    start: float,
    end: float,
    start_dt: datetime,
    duration_s: float,
    skipped: bool = False,
    tool_complete: int | None = None,
) -> dict[str, Any]:
    """Build one v2 progress-tree leaf node."""
    status = _rbfe_stage_status(fraction, start, end, skipped=skipped)
    if status is None:
        raise ValueError("leaf node requested before pop-up time")

    node: dict[str, Any] = {
        "id": node_id,
        "displayName": display_name,
        "status": status,
        "message": None,
        "progress": "1/1" if status == "Succeeded" else "0/1",
        "startedAt": _rbfe_ts(start_dt, duration_s, start),
    }
    if status in ("Succeeded", "Skipped"):
        node["finishedAt"] = _rbfe_ts(
            start_dt, duration_s, end if not skipped else start
        )
    else:
        node["finishedAt"] = None

    if tool_complete is not None:
        node["toolProgress"] = {"complete": tool_complete}

    if skipped and status == "Skipped":
        node["message"] = "when 'false == true' evaluated false"

    return node


def build_rbfe_progress_tree(
    *,
    execution_id: str,
    user_inputs: dict[str, Any],
    start_dt: datetime,
    duration_s: float,
    fraction: float,
) -> dict[str, Any]:
    """Build a synthetic v2 RBFE workflow progress tree for the mock server.

    Stages mirror ``platform-toolbox/tools/rbfe/workflow/workflow.yaml``. Children
    pop up as ``fraction`` advances. The RBFE simulation leaf exposes ramping
    ``toolProgress.complete`` (0–100), not the legacy top-level ``complete`` key.

    Args:
        execution_id: Tools execution UUID.
        user_inputs: RBFE ``userInputs`` from the execution DTO.
        start_dt: Mock run start time (confirm time).
        duration_s: Mock RBFE duration in seconds.
        fraction: Elapsed fraction in ``[0, 1]``.

    Returns:
        Root ``ExecutionProgressNode`` dict suitable for ``progressReport``.
    """
    frac = max(0.0, min(1.0, fraction))
    steps_raw = user_inputs.get("steps") or ["rbfe"]
    steps = list(steps_raw) if isinstance(steps_raw, list) else ["rbfe"]
    run_konnektor = "konnektor" in steps
    run_system_prep = "system-prep" in steps
    run_rbfe = "rbfe" in steps
    n_pairs = _rbfe_pair_count(user_inputs, steps)

    wf_suffix = execution_id.replace("-", "")[:12]
    root_id = f"workflow-{wf_suffix}"
    seq = 0

    def _next_id() -> str:
        nonlocal seq
        seq += 1
        return f"{root_id}-{seq}"

    children: list[dict[str, Any]] = []

    prep_start, prep_end = _RBFE_STAGE_PREPARE
    if frac >= prep_start:
        children.append(
            _rbfe_leaf_node(
                node_id=_next_id(),
                display_name="prepare-inputs",
                fraction=frac,
                start=prep_start,
                end=prep_end,
                start_dt=start_dt,
                duration_s=duration_s,
            )
        )

    konn_start, konn_end = _RBFE_STAGE_KONNEKTOR
    if frac >= konn_start:
        children.append(
            _rbfe_leaf_node(
                node_id=_next_id(),
                display_name="run-konnektor",
                fraction=frac,
                start=konn_start,
                end=konn_end,
                start_dt=start_dt,
                duration_s=duration_s,
                skipped=not run_konnektor,
            )
        )

    build_start, build_end = _RBFE_STAGE_BUILD_PAIRS
    if frac >= build_start:
        children.append(
            _rbfe_leaf_node(
                node_id=_next_id(),
                display_name="build-pair-list",
                fraction=frac,
                start=build_start,
                end=build_end,
                start_dt=start_dt,
                duration_s=duration_s,
            )
        )

    pair_start, pair_end = _RBFE_STAGE_PAIR_PIPELINE
    sp_win, resolve_win, rbfe_win = _rbfe_pair_sub_windows(
        run_system_prep=run_system_prep,
        run_rbfe=run_rbfe,
    )

    prepared_list = user_inputs.get("prepared_systems") or []
    if frac >= pair_start:
        for pair_idx in range(n_pairs):
            ps_json: dict[str, Any] = {}
            if isinstance(prepared_list, list) and pair_idx < len(prepared_list):
                item = prepared_list[pair_idx]
                if isinstance(item, dict):
                    ps_json = item
            pair_display = (
                f"pair-pipeline(0:index:{pair_idx},ligand1:{{}},ligand2:{{}},"
                f"prepared_system:{json.dumps(ps_json, separators=(',', ':'))})"
            )
            pair_children: list[dict[str, Any]] = []

            sp_start, sp_end = sp_win
            if run_system_prep or frac >= sp_start:
                sp_status = _rbfe_stage_status(
                    frac, sp_start, sp_end, skipped=not run_system_prep
                )
                if sp_status is not None:
                    pair_children.append(
                        _rbfe_leaf_node(
                            node_id=_next_id(),
                            display_name="system-prep-task",
                            fraction=frac,
                            start=sp_start,
                            end=sp_end,
                            start_dt=start_dt,
                            duration_s=duration_s,
                            skipped=not run_system_prep,
                        )
                    )

            res_start, res_end = resolve_win
            if run_rbfe:
                res_status = _rbfe_stage_status(frac, res_start, res_end)
                if res_status is not None:
                    pair_children.append(
                        _rbfe_leaf_node(
                            node_id=_next_id(),
                            display_name="resolve-prepared-system",
                            fraction=frac,
                            start=res_start,
                            end=res_end,
                            start_dt=start_dt,
                            duration_s=duration_s,
                        )
                    )

            rbfe_start, rbfe_end = rbfe_win
            if run_rbfe:
                rbfe_status = _rbfe_stage_status(frac, rbfe_start, rbfe_end)
                if rbfe_status is not None:
                    if rbfe_status == "Succeeded":
                        complete_val = 100
                    elif rbfe_status == "Running":
                        span = rbfe_end - rbfe_start
                        complete_val = (
                            int(min(99.0, ((frac - rbfe_start) / span) * 100.0))
                            if span > 0
                            else 0
                        )
                    else:
                        complete_val = 0
                    pair_children.append(
                        _rbfe_leaf_node(
                            node_id=_next_id(),
                            display_name="rbfe-e2e-task",
                            fraction=frac,
                            start=rbfe_start,
                            end=rbfe_end,
                            start_dt=start_dt,
                            duration_s=duration_s,
                            tool_complete=complete_val,
                        )
                    )

            pair_status = "Succeeded" if frac >= pair_end else "Running"
            if frac < pair_start:
                pair_status = "Pending"
            pair_node: dict[str, Any] = {
                "id": _next_id(),
                "displayName": pair_display,
                "status": pair_status,
                "message": None,
                "progress": "1/1" if pair_status == "Succeeded" else "0/1",
                "startedAt": _rbfe_ts(start_dt, duration_s, pair_start),
                "finishedAt": _rbfe_ts(start_dt, duration_s, pair_end)
                if pair_status == "Succeeded"
                else None,
                "children": pair_children,
            }
            children.append(pair_node)

    root_status = "Succeeded" if frac >= 1.0 else "Running"
    completed_top = sum(
        1
        for stage_end in (prep_end, konn_end, build_end, pair_end)
        if frac >= stage_end
    )
    return {
        "id": root_id,
        "displayName": root_id,
        "status": root_status,
        "message": None,
        "progress": f"{completed_top}/3",
        "startedAt": _rbfe_ts(start_dt, duration_s, 0.0),
        "finishedAt": _rbfe_ts(start_dt, duration_s, 1.0) if frac >= 1.0 else None,
        "children": children,
    }


def _find_progress_nodes(
    node: dict[str, Any], *, display_prefix: str
) -> list[dict[str, Any]]:
    """Collect nodes whose ``displayName`` equals or starts with *display_prefix*."""
    found: list[dict[str, Any]] = []
    name = node.get("displayName")
    if isinstance(name, str) and (
        name == display_prefix or name.startswith(f"{display_prefix}(")
    ):
        found.append(node)
    for child in node.get("children") or []:
        if isinstance(child, dict):
            found.extend(_find_progress_nodes(child, display_prefix=display_prefix))
    return found


def _generate_resource_id() -> str:
    """Generate a random resource ID.

    Returns:
        A random 20-character alphanumeric string.
    """
    chars = string.ascii_lowercase + string.digits
    return "".join(random.choice(chars) for _ in range(20))


def _replace_ids_in_outputs(
    obj: object, protein_id: str | None = None, ligand_id: str | None = None
) -> object:
    """Recursively replace protein/ligand ID values in tool ``jobOutputs``.

    Handles both ``ligand_id`` and ``ligand1_id`` keys so that the same fixture
    works for both the legacy and the current sysprep schemas.

    Args:
        obj: The object to traverse (dict, list, or scalar).
        protein_id: The protein ID to use for replacement (optional).
        ligand_id: The ligand ID to use for replacement (optional).

    Returns:
        A copy of obj with protein_id and ligand_id values replaced.
    """
    if isinstance(obj, dict):
        result = {}
        for key, value in obj.items():
            if key == "protein_id" and protein_id is not None:
                result[key] = protein_id
            elif key in ("ligand_id", "ligand1_id") and ligand_id is not None:
                result[key] = ligand_id
            else:
                result[key] = _replace_ids_in_outputs(
                    value, protein_id=protein_id, ligand_id=ligand_id
                )
        return result
    elif isinstance(obj, list):
        return [
            _replace_ids_in_outputs(item, protein_id=protein_id, ligand_id=ligand_id)
            for item in obj
        ]
    return obj


def _normalize_execution(execution: dict[str, Any]) -> dict[str, Any]:
    """Normalize an execution to ensure all required fields are present.

    Args:
        execution: The execution dictionary to normalize.

    Returns:
        A normalized execution dictionary with all required fields.
    """
    normalized = execution.copy()
    for field in ("startedAt", "completedAt", "billingTransaction", "quotationResult"):
        if field not in normalized:
            normalized[field] = None
    return normalized


def _legacy_outputs_to_job_outputs(legacy: dict[str, Any]) -> Any:
    """Pull ``jobOutputs`` from a fixture, falling back to legacy ``functionOutputs``.

    Older fixtures are still recorded with the ``functionOutputs`` key from
    when tool executions were called function runs.  This helper hides that
    detail so the rest of the mock server only deals with ``jobOutputs``.
    """
    if "jobOutputs" in legacy:
        return legacy["jobOutputs"]
    return legacy.get("functionOutputs")


def _legacy_quotation(legacy: dict[str, Any]) -> dict[str, Any] | None:
    """Return ``quotationResult`` from a recorded fixture if present."""
    quotation = legacy.get("quotationResult")
    return quotation if isinstance(quotation, dict) else None


def _stable_unit_float(seed: str, suffix: str) -> float:
    """Deterministic float in ``[0.0, 1.0)`` derived from ``(seed, suffix)``.

    Used by the combined-molprops mock to synthesize stable per-ligand values
    keyed by SMILES so the same request always returns the same numbers.
    """
    digest = hashlib.md5(f"{seed}|{suffix}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16) / 0x1_0000_0000


def _stable_log_value(seed: str, suffix: str, *, low: float, high: float) -> float:
    """Deterministic float in ``[low, high)`` derived from ``(seed, suffix)``."""
    return round(low + _stable_unit_float(seed, suffix) * (high - low), 6)


_CONSTRAINED_DOCKING_TOOL_KEY = "deeporigin.constrained-docking"
_DOCKING_SCORE_LOW = 5.0
_DOCKING_SCORE_HIGH = 15.0
_DOCKING_OTHER_POSE_PENALTY = 1.5


_HTTP_TOO_LARGE = 413
_HTTP_GATEWAY_TIMEOUT = 504
_HTTP_CONFLICT = 409


def _raise_docking_create_too_large(body: dict[str, Any]) -> None:
    """Refuse a constrained docking create that has too many ligands (fault).

    Args:
        body: The create request's body.

    Raises:
        HTTPException: With status 413 when ``docking_create_413_above`` is set
            and the request has more ligands than that. Nothing is stored.
    """
    limit = MOCK_FAULTS.docking_create_413_above
    ligands = (body.get("inputs") or {}).get("ligands") or []
    if limit is not None and len(ligands) > limit:
        raise HTTPException(
            status_code=_HTTP_TOO_LARGE,
            detail="injected fault: the request is too large",
        )


_PREFLIGHT_REJECTION_CODE = "SubmissionFailed"
_PREFLIGHT_UNPROCESSABLE = 422
_PREFLIGHT_LIGAND_CHECK = "ligand_pdbqt_unsupported_elements"
_PREFLIGHT_LIGAND_DETAIL = "Ligand contains unsupported element for PDBQT docking."
_PREFLIGHT_POCKET_CHECK = "input_entity_resolution"
_PREFLIGHT_POCKET_DETAIL = "Failed to resolve pocket: it is not available."
_PREFLIGHT_DISCONNECTED_CHECK = "ligand_disconnected"


def _preflight_problem(check_name: str, detail: str) -> dict[str, Any]:
    """Build one problem of a create-time rejection, in the shape the tool reports.

    Args:
        check_name: The stable name of the check that failed.
        detail: The message of the problem.

    Returns:
        A problem with ``type``, ``title`` (the check name with spaces and
        title case), ``status``, ``detail`` and ``check_name``.
    """
    return {
        "type": "about:blank",
        "title": check_name.replace("_", " ").title(),
        "status": _PREFLIGHT_UNPROCESSABLE,
        "detail": detail,
        "check_name": check_name,
    }


def _docking_preflight_problems(body: dict[str, Any]) -> list[dict[str, Any]]:
    """List the problems the tool's input checks report for a docking create (fault).

    Args:
        body: The create request's body.

    Returns:
        One problem for each ligand of the request that is listed in
        ``docking_preflight_reject_ligands`` (by id or by SMILES), and one about
        the pocket when ``docking_preflight_reject_pocket`` is set. Like the
        tool's own message for an unsupported element, the ligand's problem does
        not name the ligand. A request of exactly one ligand that is listed in
        ``docking_preflight_skip_ligands`` adds a problem that does name it, as
        the tool's check for a disconnected ligand does. Empty when no fault
        applies.
    """
    problems: list[dict[str, Any]] = []
    if MOCK_FAULTS.docking_preflight_reject_pocket:
        problems.append(
            _preflight_problem(_PREFLIGHT_POCKET_CHECK, _PREFLIGHT_POCKET_DETAIL)
        )
    listed = MOCK_FAULTS.docking_preflight_reject_ligands
    rows = [
        row
        for row in (body.get("inputs") or {}).get("ligands") or []
        if isinstance(row, dict)
    ]
    for row in rows:
        if row.get("id") in listed or row.get("smiles") in listed:
            problems.append(
                _preflight_problem(_PREFLIGHT_LIGAND_CHECK, _PREFLIGHT_LIGAND_DETAIL)
            )
    if (
        len(rows) == 1
        and rows[0].get("id") in MOCK_FAULTS.docking_preflight_skip_ligands
    ):
        problems.append(
            _preflight_problem(
                _PREFLIGHT_DISCONNECTED_CHECK,
                f"Ligand {rows[0]['id']} has multiple disconnected fragments "
                "and was skipped.",
            )
        )
    return problems


def _reject_docking_create(
    stored: dict[str, Any], result: dict[str, Any], body: dict[str, Any]
) -> bool:
    """Turn a stored docking create into a rejection by the tool's input checks (fault).

    Like the platform, the execution is stored ``Failed`` before it is quoted
    (it has no quotation), with a status reason that carries the problems, and
    the create still answers with it as an ordinary response.

    Args:
        stored: The execution as stored; changed in place.
        result: The create response; changed in place.
        body: The create request's body.

    Returns:
        Whether the create was rejected.
    """
    problems = _docking_preflight_problems(body)
    if not problems:
        return False
    reason = {
        "code": _PREFLIGHT_REJECTION_CODE,
        "message": " ".join(problem["detail"] for problem in problems),
        "detail": problems,
    }
    for execution in (stored, result):
        execution["status"] = "Failed"
        execution["statusReason"] = copy.deepcopy(reason)
        execution["quotationResult"] = None
    return True


def _is_async_docking_create(tool_key: str, body: dict[str, Any]) -> bool:
    """Say whether a create request is an asynchronous constrained docking run.

    Args:
        tool_key: The tool of the request.
        body: The request's body.

    Returns:
        ``True`` for constrained docking without the ``sync`` input.
    """
    inputs = body.get("inputs") or {}
    return tool_key == _CONSTRAINED_DOCKING_TOOL_KEY and inputs.get("sync") is not True


def _scale_docking_quotation(quotation: dict[str, Any], n_ligands: int) -> None:
    """Scale a one-ligand docking quote to ``n_ligands`` ligands, in place.

    The price of one ligand is the fixture's, or
    ``MOCK_FAULTS.docking_price_per_ligand`` when that is set. Quantities and
    totals (also the ones of the pricing records) follow the ligand count.
    """
    n_ligands = max(n_ligands, 1)
    override = MOCK_FAULTS.docking_price_per_ligand
    for row in quotation.get("successfulQuotations", []):
        price_each = override if override is not None else row.get("priceEach", 0)
        row["priceEach"] = price_each
        row["qty"] = n_ligands
        row["priceTotal"] = round(price_each * n_ligands, 6)
        for record in row.get("pricingRecords", []):
            record["priceEach"] = price_each
            record["qty"] = n_ligands
            record["totalPrice"] = round(price_each * n_ligands, 6)


def _docking_ligand_score(ligand_id: str) -> float:
    """Deterministic score of the best pose of a ligand, in 5..15 (higher is better)."""
    return round(
        _DOCKING_SCORE_LOW
        + _stable_unit_float(ligand_id, "pose_score")
        * (_DOCKING_SCORE_HIGH - _DOCKING_SCORE_LOW),
        6,
    )


def _pose_file_path(
    *,
    protein_id: str | None,
    execution_id: str,
    ligand_id: str,
    is_best: bool,
) -> str:
    """Return the remote path of one published pose.

    Args:
        protein_id: The protein the run docked against.
        execution_id: The execution publishing the pose.
        ligand_id: The ligand the pose belongs to.
        is_best: Whether it is the ligand's best pose.

    Returns:
        A path no other pose of the mock uses.
    """
    protein = protein_id or "protein"
    return (
        f"docking/{protein}/{execution_id}/"
        f"{ligand_id}-{'best' if is_best else 'alt'}.sdf"
    )


def _constrained_docking_pose_rows(
    *,
    ligand_rows: list[dict[str, Any]],
    template: dict[str, Any],
    protein_id: str | None,
    effort: Any,
    execution_id: str,
) -> tuple[list[dict[str, Any]], bool]:
    """Build the pose rows a constrained docking run publishes, one set per ligand.

    Each ligand that publishes gets its best pose and one other pose. The score
    comes from the ligand id (higher is better), the energy is the negative of
    the score (lower is better), and the flag ``constrained`` is false for the
    ligands in ``MOCK_FAULTS.docking_free_dock_ligands``. Every pose names a
    file of its own, built from the protein, the execution, the ligand and which
    of the two poses it is, so that a caller that downloads the chosen pose of
    each ligand cannot pass a test by reading one file for all of them.

    Args:
        ligand_rows: The ``ligands`` rows of the execution's inputs.
        template: A pose row whose other fields every published row copies.
        protein_id: The protein the run docked against.
        effort: The effort input of the run.
        execution_id: The execution publishing the rows.

    Returns:
        The pose rows, and whether the run ends ``Failed`` (the fault
        ``docking_fail_execution_after``).
    """
    ids = [
        row["id"]
        for row in ligand_rows
        if isinstance(row, dict)
        and isinstance(row.get("id"), str)
        and row["id"] not in MOCK_FAULTS.docking_fail_ligands
        and row["id"] not in MOCK_FAULTS.docking_preflight_skip_ligands
    ]
    smiles = {
        row["id"]: row.get("smiles")
        for row in ligand_rows
        if isinstance(row, dict) and isinstance(row.get("id"), str)
    }
    stop_after = MOCK_FAULTS.docking_fail_execution_after
    if stop_after is not None:
        ids = ids[:stop_after]
    rows: list[dict[str, Any]] = []
    for ligand_id in ids:
        best_score = _docking_ligand_score(ligand_id)
        for is_best in (True, False):
            score = best_score - (0.0 if is_best else _DOCKING_OTHER_POSE_PENALTY)
            row = {
                **template,
                "ligand_id": ligand_id,
                "protein_id": protein_id,
                "file_path": _pose_file_path(
                    protein_id=protein_id,
                    execution_id=execution_id,
                    ligand_id=ligand_id,
                    is_best=is_best,
                ),
                "pose_score": round(score, 6),
                "binding_energy": round(-score, 6),
                "best_pose": is_best,
                "constrained": ligand_id not in MOCK_FAULTS.docking_free_dock_ligands,
                "effort": effort,
            }
            if smiles.get(ligand_id):
                row["ligand_smiles"] = smiles[ligand_id]
            rows.append(row)
    return rows, stop_after is not None


def _konnektor_edges(
    names: list[str],
    *,
    network_type: str,
) -> list[dict[str, str]]:
    """Build mock Konnektor edges for ``names`` (Pose ids, in input order)."""
    if len(names) < 2:
        return []
    if network_type == "star":
        hub = names[0]
        return [{"source": hub, "target": target} for target in names[1:]]
    if network_type == "cyclic":
        return [
            {"source": names[i], "target": names[(i + 1) % len(names)]}
            for i in range(len(names))
        ]
    return [{"source": names[i], "target": names[i + 1]} for i in range(len(names) - 1)]


def _synthesize_molprops_row(
    *, smiles: str, ligand_id: str, requested: list[str]
) -> dict[str, Any]:
    """Build a synthetic combined-molprops output row for one ligand.

    Includes only the output keys for properties named in ``requested``
    (``deeporigin.mol-props-combined`` input enum).
    """
    row: dict[str, Any] = {"ligand_id": ligand_id}
    seed = smiles or ligand_id
    if "logd" in requested:
        row["logD"] = _stable_log_value(seed, "logd", low=-2.0, high=6.0)
    if "logp" in requested:
        row["logP"] = _stable_log_value(seed, "logp", low=-2.0, high=6.0)
    if "logs" in requested:
        row["logS"] = _stable_log_value(seed, "logs", low=-6.0, high=0.0)
    if "pains" in requested:
        row["has_pains"] = False
        row["pains_fragments"] = []
    if "molecular_weight" in requested:
        row["molecular_weight"] = round(
            50.0 + 200.0 * _stable_unit_float(seed, "mw"), 3
        )
    if "hbond_donor_count" in requested:
        row["hbond_donor_count"] = int(_stable_unit_float(seed, "hbd") * 5)
    if "hbond_acceptor_count" in requested:
        row["hbond_acceptor_count"] = int(_stable_unit_float(seed, "hba") * 8)
    if "rotatable_bond_count" in requested:
        row["rotatable_bond_count"] = int(_stable_unit_float(seed, "rot") * 10)
    if "tpsa" in requested:
        row["tpsa"] = round(10.0 + 140.0 * _stable_unit_float(seed, "tpsa"), 3)
    if "rule_of_5_violations" in requested:
        row["rule_of_5_violations"] = int(_stable_unit_float(seed, "ro5") * 5) % 5
    if "sa_score" in requested:
        row["sa_score"] = round(1.0 + 9.0 * _stable_unit_float(seed, "sa"), 4)
    if "fraction_csp3" in requested:
        row["fraction_csp3"] = round(_stable_unit_float(seed, "fcsp3"), 4)
    return row


MOCK_ADMET_FAILURE_SMILES = ("ClC(Cl)(Cl)C(Cl)(Cl)Cl", "ClC(Cl)(Cl)Cl")
"""SMILES the mock admet tool predicts nothing for (recorded as ``admet_failures`` rows).

Tests share one mock store, so each test uses its own entry."""
MOCK_ADMET_NOW_VERSION = "v0.0.0-mock"
"""admet-now tag the mock records on ``admet_failures`` rows."""


def _synthesize_admet_prediction_row(
    *, smiles: str, ligand_id: str, requested: list[str]
) -> dict[str, Any]:
    """Build a synthetic admet-properties prediction row for one ligand."""

    row: dict[str, Any] = {"smiles": smiles, "ligand_id": ligand_id}
    seed = smiles or ligand_id
    for prop in requested:
        if prop.endswith("_classification"):
            row[prop] = round(_stable_unit_float(seed, prop), 6)
        elif prop.endswith("_regression"):
            row[prop] = _stable_log_value(seed, prop, low=0.1, high=100.0)
        else:
            row[prop] = round(_stable_unit_float(seed, prop), 6)
    return row


def _synthesize_secondary_pharma_ligand_ml_row(
    *, smiles: str, ligand_id: str | None, uniprot_id: str, gene_name: str
) -> dict[str, Any]:
    """Build a synthetic ligand-ml prediction row for one ligand x panel member.

    Alternates classification/regression by a stable hash of the pair (rather
    than always picking one), matching the schema's "exactly one of p_active /
    p_affinity is set per row" contract.
    """
    seed = f"{smiles or ligand_id}:{uniprot_id}"
    is_classification = int(_stable_unit_float(seed, "kind") * 2) == 0
    row: dict[str, Any] = {
        "ligand_id": ligand_id,
        "uniprot_id": uniprot_id,
        "gene_name": gene_name,
        "ligand_smiles": smiles,
        "type": "Enzyme (kinase)",
        "p_active": round(_stable_unit_float(seed, "active"), 6)
        if is_classification
        else None,
        "p_affinity": None
        if is_classification
        else _stable_log_value(seed, "affinity", low=4.0, high=10.0),
    }
    return row


def _synthesize_secondary_pharma_panel_pose_row(
    *,
    ligand_id: str,
    smiles: str,
    uniprot_id: str,
    gene_name: str,
    pdb_id: str,
    effort: int,
    project_id: str | None = None,
) -> dict[str, Any]:
    """Build a synthetic panel_poses row for one ligand x panel member (docking path).

    ``file_path`` always points at ``MOCK_SECONDARY_PHARMA_POSE_SDF_PATH`` --
    real content for that path is uploaded by whichever test needs a real
    ``get_poses()`` download, not synthesized per row. ``project_id`` mirrors
    the owning execution's ``projectId`` so a project-scoped
    ``client.results.get()`` (every real notebook creates a project first)
    can actually find these rows -- the real upload pipeline attributes
    published rows to a project the same way every other tool's results do.
    """
    seed = f"{smiles or ligand_id}:{uniprot_id}"
    return {
        "project_id": project_id,
        "best_pose": True,
        "binding_energy": _stable_log_value(
            seed, "binding_energy", low=-12.0, high=-4.0
        ),
        "box_size_x": 27.0,
        "box_size_y": 27.0,
        "box_size_z": 27.0,
        "effort": effort,
        "file_path": MOCK_SECONDARY_PHARMA_POSE_SDF_PATH,
        "gene_name": gene_name,
        "ligand_id": ligand_id,
        "ligand_smiles": smiles,
        "pdb_id": pdb_id,
        "pocket_center": [0.0, 0.0, 0.0],
        "pose_score": round(_stable_unit_float(seed, "pose_score"), 6),
        "panel_version": MOCK_SECONDARY_PHARMA_PANEL_VERSION,
        "receptor_file_path": MOCK_SECONDARY_PHARMA_RECEPTOR_PDB_PATH,
        "structure_sha256": MOCK_SECONDARY_PHARMA_RECEPTOR_SHA256,
        "type": "Enzyme (kinase)",
        "uniprot_id": uniprot_id,
    }


def _synthesize_metabolism_outputs(
    *, smiles: str, ligand_id: str | None
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build synthetic metabolism ``sites`` and ``molecules`` for one ligand.

    Emits every atom per DOSOM CYP isoform and one molecule row with
    ``confidence_tier``.
    """

    from rdkit import Chem

    seed = smiles or (ligand_id or "")
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    n_atoms = mol.GetNumAtoms() if mol is not None else 3
    sites: list[dict[str, Any]] = []
    for enzyme in _MOCK_METABOLISM_ENZYMES:
        for atom_index in range(n_atoms):
            rank = atom_index
            probability = max(
                0.0,
                min(
                    1.0,
                    round(
                        0.95
                        - 0.05 * rank
                        + 0.04 * _stable_unit_float(seed, f"{enzyme}:{atom_index}"),
                        6,
                    ),
                ),
            )
            sites.append(
                {
                    "ligand_id": ligand_id,
                    "smiles": smiles,
                    "atom_index": atom_index,
                    "enzyme": enzyme,
                    "probability": probability,
                }
            )
    tier_idx = int(_stable_unit_float(seed, "tier") * 3) % 3
    molecules = [
        {
            "ligand_id": ligand_id,
            "smiles": smiles,
            "confidence_tier": ("high", "medium", "low")[tier_idx],
        }
    ]
    return sites, molecules


def _mock_enumerator_attachments(mol: Any, fragments: tuple[str, ...]) -> list[Any]:
    """Return every valid product of attaching one fragment to ``mol``.

    Each fragment of ``fragments`` is bonded to each atom that still carries a
    hydrogen, in atom order, and the result is kept only when RDKit can
    sanitize it.

    Args:
        mol: A sanitized RDKit molecule.
        fragments: SMILES of the fragments to attach, in a fixed order.

    Returns:
        The sanitized products, in a fixed order.
    """
    from rdkit import Chem

    products: list[Any] = []
    for atom in mol.GetAtoms():
        if atom.GetTotalNumHs() == 0:
            continue
        for fragment in fragments:
            combined = Chem.RWMol(Chem.CombineMols(mol, Chem.MolFromSmiles(fragment)))
            combined.AddBond(atom.GetIdx(), mol.GetNumAtoms(), Chem.BondType.SINGLE)
            try:
                Chem.SanitizeMol(combined)
            except ValueError:
                continue
            products.append(combined.GetMol())
    return products


def _mock_enumerator_pool(
    parent_smiles: str,
    size: int,
    fragments: tuple[str, ...] = _MOCK_ENUMERATOR_FRAGMENTS,
) -> list[str]:
    """Return up to ``size`` distinct, valid, deterministic products of a parent.

    Fragments are attached to the parent first, then to the products found so
    far, until there are enough. Every product is a canonical SMILES that RDKit
    parsed, and the parent itself is never returned. An unparsable parent is
    replaced by methane so the mock still answers. RDKit's own log lines for the
    attachments it rejects are silenced.

    Args:
        parent_smiles: SMILES of the parent ligand.
        size: Number of products wanted.
        fragments: SMILES of the fragments to attach; the MMP set by default.

    Returns:
        Distinct canonical SMILES; shorter than ``size`` only when the parent
        cannot be extended.
    """
    from rdkit import Chem, rdBase

    with rdBase.BlockLogs():
        parent = Chem.MolFromSmiles(parent_smiles) or Chem.MolFromSmiles("C")
        seen = {Chem.MolToSmiles(parent)}
        pool: list[str] = []
        current = [parent]
        while current and len(pool) < size:
            following = []
            for mol in current:
                for product in _mock_enumerator_attachments(mol, fragments):
                    key = Chem.MolToSmiles(product)
                    if key in seen:
                        continue
                    seen.add(key)
                    pool.append(key)
                    following.append(product)
                    if len(pool) == size:
                        return pool
            current = following
        return pool


def _mock_enumerator_descriptors(smiles: str) -> dict[str, Any]:
    """Return the RDKit descriptor columns of one product, computed from its SMILES.

    The served tool enriches every row from the molecule it wrote there, so the
    mock does the same: a test that filters on a descriptor then filters real
    chemistry. A product RDKit cannot parse gets empty values rather than a
    number that does not describe it.

    Args:
        smiles: SMILES of the product in that row.

    Returns:
        A value per column of ``ENUMERATOR_RDKIT_DESCRIPTOR_COLUMNS``.
    """
    from rdkit import Chem
    from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {
            "molecular_weight": "",
            "hbond_donor_count": "",
            "hbond_acceptor_count": "",
            "logp": "",
            "tpsa": "",
            "rotatable_bond_count": "",
        }
    return {
        "molecular_weight": round(Descriptors.MolWt(mol), 3),
        "hbond_donor_count": rdMolDescriptors.CalcNumHBD(mol),
        "hbond_acceptor_count": rdMolDescriptors.CalcNumHBA(mol),
        "logp": round(Crippen.MolLogP(mol), 3),
        "tpsa": round(rdMolDescriptors.CalcTPSA(mol), 3),
        "rotatable_bond_count": rdMolDescriptors.CalcNumRotatableBonds(mol),
    }


def _mock_enumerator_seed(inputs: dict[str, Any], execution_id: str) -> int:
    """Resolve the sampling seed of one mock enumeration.

    A seed the caller sent is used as it stands, 0 included. When none was sent
    the tool derives one from the execution id, so two unseeded runs sample
    differently; the mock derives it the same way.

    Args:
        inputs: The request ``inputs``.
        execution_id: Id of the execution being built.

    Returns:
        The seed to hand to ``random.Random``.
    """
    seed = inputs.get("seed")
    if seed is not None:
        return int(seed)
    digest = hashlib.sha256(execution_id.encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def _mock_enumerator_delivery(job_type: str, target: int) -> int:
    """Return how many products a job type delivers for ``target``.

    SCAFFOLD and REACTION fill the request while products remain; ANALOGUE
    short-delivers by ``MOCK_ENUMERATOR_ANALOGUE_DELIVERY``, as the served tool
    does when it bounds the run before de-duplicating.

    Args:
        job_type: ``SCAFFOLD``, ``ANALOGUE`` or ``REACTION``.
        target: The requested ``target_count``.

    Returns:
        The number of products to take from the pool.
    """
    if job_type != "ANALOGUE":
        return target
    numerator, denominator = MOCK_ENUMERATOR_ANALOGUE_DELIVERY
    return target * numerator // denominator


def _mock_enumerator_products(
    job_type: str, inputs: dict[str, Any], smiles: str, execution_id: str
) -> tuple[list[str], bool]:
    """Choose the products a mock enumeration returns and whether it reached its target.

    Without ``target_count`` the original two products are returned. With it,
    products are taken from the up to ``MOCK_ENUMERATOR_AVAILABLE_PRODUCTS``
    reachable products of the parent, which for REACTION are coupled from a
    separate partner set. ANALOGUE delivers fewer products than requested even
    when more are reachable, and a REACTION run on a single site keeps its
    partners in their own order whatever the seed. ``cap_hit`` says only that
    the run reached ``target_count``, so a short run reports ``False`` while
    products are left over.

    Args:
        job_type: ``SCAFFOLD``, ``ANALOGUE`` or ``REACTION``.
        inputs: The request ``inputs`` (``target_count`` and ``seed`` optional).
        smiles: SMILES of the parent ligand.
        execution_id: Id of the execution, used when no seed was sent.

    Returns:
        The product SMILES in row order, and the ``cap_hit`` flag.
    """
    target_count = inputs.get("target_count")
    if target_count is None:
        if job_type == "REACTION":
            return ["c1ccc(-c2ccccc2)cc1", "c1ccc(-c2ccncc2)cc1"], False
        return ["Cc1ccccc1", "CCc1ccccc1"], False

    is_reaction = job_type == "REACTION"
    fragments = (
        _MOCK_ENUMERATOR_REACTION_FRAGMENTS
        if is_reaction
        else _MOCK_ENUMERATOR_FRAGMENTS
    )
    pool = _mock_enumerator_pool(smiles, MOCK_ENUMERATOR_AVAILABLE_PRODUCTS, fragments)
    target = int(target_count)
    wanted = min(_mock_enumerator_delivery(job_type, target), len(pool))
    if is_reaction and len(inputs.get("reaction_sites") or []) < 2:
        products = pool[:wanted]
    else:
        seed = _mock_enumerator_seed(inputs, execution_id)
        products = random.Random(seed).sample(pool, wanted)
    return products, len(products) >= target


def create_tools_router(
    *,
    executions: dict[str, dict[str, Any]],
    execution_start_times: dict[str, datetime],
    confirmation_rejections: dict[str, dict[str, Any]],
    mock_execution_durations: dict[str, float],
    docking_speed: float,
    fixtures_dir: Path,
    load_fixture: Callable[[str], dict[str, Any]],
    results: list[dict[str, Any]],
    user_logs: dict[str, dict[str, Any]],
    file_storage: dict[str, bytes],
    proteins: dict[str, dict[str, Any]],
    ligands: dict[str, dict[str, Any]],
    execution_subjects: dict[str, dict[str, Any]],
) -> APIRouter:
    """Create a router for tools-related endpoints.

    Args:
        executions: In-memory storage for executions.
        execution_start_times: Mapping of execution ID to start time.
        confirmation_rejections: Billing rejection reasons by org for confirm calls.
        mock_execution_durations: Tool-specific mock durations in seconds.
        docking_speed: Dockings per second for bulk-docking simulations.
        fixtures_dir: Directory where fixture files are stored.
        load_fixture: Callable to load fixture data by name.
        results: Shared result-explorer record list; tool executions that
            produce outputs will inject records here so they are visible
            via the result-explorer search endpoint.
        user_logs: Shared user_logs store keyed by row id.
        file_storage: In-memory file bytes keyed by remote path.
        proteins: Shared proteins store for registering prepared outputs.

    Returns:
        APIRouter instance with tools-related routes.
    """
    router = APIRouter()
    # Constrained docking executions that end Failed with no pose rows
    # (``MOCK_FAULTS.docking_zero_pose_fail``), by execution id.
    zero_pose_execution_ids: set[str] = set()
    # Execution id -> SDF record indexes left out of result-explorer.
    rejected_pose_record_indexes: dict[str, set[int]] = {}
    # Queued ligand-search execution id -> result row published on completion
    # (``None`` for a run that completes without publishing one).
    ligand_search_pending_rows: dict[str, dict[str, Any] | None] = {}
    # Queued ligand-search execution ids that never complete.
    ligand_search_stalled: set[str] = set()

    # -- helper closures (capture shared state) --------------------------------

    def _load_progress_reports(tool_key: str) -> list[dict[str, Any] | None]:
        """Load progress reports for a tool."""
        if tool_key == "deeporigin.abfe-e2e-workflow":
            fixture_path = fixtures_dir / "abfe" / "progress-reports.json"
        else:
            fixture_path = fixtures_dir / tool_key / "progress-reports.json"

        if not fixture_path.exists():
            return []

        with open(fixture_path) as f:
            return json.load(f)

    def _ligand_count(user_inputs: dict[str, Any]) -> int:
        """Count ligands from bulk-docking ``userInputs`` (``ligands`` or ``smiles_list``)."""
        ligands = user_inputs.get("ligands") or []
        smiles_list = user_inputs.get("smiles_list") or []
        if ligands:
            return len(ligands)
        if smiles_list:
            return len(smiles_list)
        return 1

    def _get_bulk_docking_progress_report(
        execution: dict[str, Any], execution_id: str
    ) -> dict[str, Any] | None:
        """Update bulk-docking execution progress and return ``progressReport`` JSON."""
        status = execution.get("status")

        if status == "Completed":
            existing = execution.get("progressReport")
            if isinstance(existing, dict) and "complete" in existing:
                return existing
            report = {"complete": 100}
            execution["progressReport"] = report
            return report

        if status in ("Failed", "Cancelled"):
            return None

        if status != "Running":
            return None

        if execution_id not in execution_start_times:
            return None

        user_inputs = execution.get("userInputs", {})
        n_ligands = max(1, _ligand_count(user_inputs))

        speed = docking_speed if docking_speed > 0 else 0.5
        duration_seconds = n_ligands / speed

        start_time = execution_start_times[execution_id]
        now = datetime.now(timezone.utc)
        elapsed_seconds = (now - start_time).total_seconds()

        if duration_seconds <= 0:
            complete = 100
        else:
            complete = int(min(100.0, (elapsed_seconds / duration_seconds) * 100.0))

        if complete >= 100:
            execution["status"] = "Completed"
            ts = now.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
            execution["completedAt"] = ts
            execution["updatedAt"] = ts
            execution["progressReport"] = {"complete": 100}
            return execution["progressReport"]

        execution["progressReport"] = {"complete": complete}
        execution["updatedAt"] = now.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
        return execution["progressReport"]

    def _get_rbfe_progress_report(
        execution: dict[str, Any], execution_id: str
    ) -> dict[str, Any] | None:
        """Simulate RBFE v2 workflow progress tree until the mock run completes."""
        status = execution.get("status")
        user_inputs = execution.get("userInputs") or {}
        if not isinstance(user_inputs, dict):
            user_inputs = {}

        duration = mock_execution_durations.get("deeporigin.rbfe", 5.0)
        start_time = execution_start_times.get(execution_id)

        if status == "Succeeded":
            cached = execution.get("progressReport")
            if isinstance(cached, dict) and cached.get("displayName"):
                return cached
            if start_time is None:
                start_time = datetime.now(timezone.utc)
            report = build_rbfe_progress_tree(
                execution_id=str(execution_id),
                user_inputs=user_inputs,
                start_dt=start_time,
                duration_s=duration,
                fraction=1.0,
            )
            execution["progressReport"] = report
            return report

        if status in ("Failed", "Cancelled"):
            return None

        if status != "Running" or start_time is None:
            return None

        now = datetime.now(timezone.utc)
        elapsed_seconds = (now - start_time).total_seconds()
        fraction = min(1.0, elapsed_seconds / duration) if duration > 0 else 1.0

        if elapsed_seconds >= duration:
            execution["status"] = "Succeeded"
            ts = now.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
            execution["completedAt"] = ts
            execution["updatedAt"] = ts
            _inject_rbfe_tool_execution_results(execution)
            report = build_rbfe_progress_tree(
                execution_id=str(execution_id),
                user_inputs=user_inputs,
                start_dt=start_time,
                duration_s=duration,
                fraction=1.0,
            )
            execution["progressReport"] = report
            return report

        report = build_rbfe_progress_tree(
            execution_id=str(execution_id),
            user_inputs=user_inputs,
            start_dt=start_time,
            duration_s=duration,
            fraction=fraction,
        )
        execution["progressReport"] = report
        execution["updatedAt"] = now.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
        return report

    def _get_progress_report(
        execution: dict[str, Any], tool_key: str
    ) -> dict[str, Any] | str | None:
        """Get progress report for an execution based on elapsed time."""
        status = execution.get("status")
        execution_id = execution.get("executionId")

        if tool_key == "deeporigin.bulk-docking":
            bulk = _get_bulk_docking_progress_report(execution, execution_id)
            return bulk

        if tool_key == "deeporigin.rbfe":
            return _get_rbfe_progress_report(execution, execution_id)

        if status == "Completed":
            progress_reports = _load_progress_reports(tool_key)
            if progress_reports:
                final_report = progress_reports[-1]
                return json.dumps(final_report) if final_report is not None else None
            return None

        if status in ("Failed", "Cancelled"):
            return json.dumps({})

        if status != "Running":
            return None

        if execution_id not in execution_start_times:
            return None

        start_time = execution_start_times[execution_id]
        now = datetime.now(timezone.utc)
        elapsed_seconds = (now - start_time).total_seconds()

        duration = mock_execution_durations.get(tool_key, 300.0)

        if elapsed_seconds >= duration:
            execution["status"] = "Completed"
            execution["completedAt"] = now.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
            execution["updatedAt"] = now.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
            if tool_key == "deeporigin.import-dataset":
                _finalize_import_dataset_csv_workflow(execution)
            if tool_key in (
                "deeporigin.docking",
                "deeporigin.constrained-docking",
            ):
                _inject_docking_tool_execution_results(execution)
                # As on the sync paths: the rows land in the data platform a
                # moment after the run finishes, so a caller that reads them
                # without waiting for the ingestion finds none.
                _defer_results_until_ingested(execution)
            if tool_key == "deeporigin.draco":
                _inject_patent_tool_execution_results(execution)
            if tool_key == "deeporigin.metabolism":
                _inject_metabolism_tool_execution_results(execution)
            if tool_key == "deeporigin.admet-properties":
                _inject_admet_tool_execution_results(execution)
            if tool_key == "deeporigin.ligand-search":
                _complete_queued_ligand_search(execution)
            if tool_key == "deeporigin.secondary-pharma":
                _inject_secondary_pharma_docking_tool_execution_results(execution)
            progress_reports = _load_progress_reports(tool_key)
            if progress_reports:
                final_report = progress_reports[-1]
                return json.dumps(final_report) if final_report is not None else None
            return None

        progress_ratio = min(elapsed_seconds / duration, 1.0)

        progress_reports = _load_progress_reports(tool_key)
        if not progress_reports:
            return None

        max_index = len(progress_reports) - 1
        index = int(progress_ratio * max_index)
        index = max(0, min(index, max_index))

        progress_report = progress_reports[index]
        return json.dumps(progress_report) if progress_report is not None else None

    def _create_execution_dto(
        *,
        tool_key: str,
        tool_version: str,
        org_key: str,
        body: dict[str, Any],
    ) -> dict[str, Any]:
        """Create an execution DTO dynamically."""
        now = datetime.now(timezone.utc)
        timestamp = now.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"

        execution_id = str(uuid.uuid4())

        approve_amount = body.get("approveAmount", 0)
        if approve_amount is None:
            approve_amount = 0

        # Negative (SDK quote=True → -1) or 0: park as Quoted. Positive
        # approveAmount is not implemented in the mock.
        if approve_amount <= 0:
            status = "Quoted"
        else:
            raise NotImplementedError(
                "approveAmount > 0 is not yet implemented in mock server"
            )

        execution: dict[str, Any] = {
            "executionId": execution_id,
            "createdAt": timestamp,
            "updatedAt": timestamp,
            "resourceId": _generate_resource_id(),
            "status": status,
            "userInputs": body.get("inputs", {}),
            "userOutputs": body.get("outputs", {}),
            "metadata": body.get("metadata", {}),
            "approveAmount": approve_amount,
            "jobOutputs": None,
            "resourcesUsed": None,
            "resourcesRequested": None,
            "progressReport": None,
            "statusReason": None,
            "name": body.get("name"),
            "orgKey": org_key,
            "tool": {"key": tool_key, "version": tool_version},
            "type": "ToolExecution",
        }
        proj = body.get("projectId")
        if proj is not None:
            execution["projectId"] = proj

        tool_fixture_dir = fixtures_dir / tool_key
        if tool_fixture_dir.exists():
            quotation_result_path = tool_fixture_dir / "quotation-result.json"
            if quotation_result_path.exists():
                try:
                    execution["quotationResult"] = load_fixture(
                        f"{tool_key}/quotation-result"
                    )
                except FileNotFoundError:
                    pass
                else:
                    if tool_key == _CONSTRAINED_DOCKING_TOOL_KEY:
                        execution["quotationResult"] = copy.deepcopy(
                            execution["quotationResult"]
                        )
                        _scale_docking_quotation(
                            execution["quotationResult"],
                            len((body.get("inputs") or {}).get("ligands") or []),
                        )

            if approve_amount > 0:
                billing_transaction_path = tool_fixture_dir / "billing-transaction.json"
                if billing_transaction_path.exists():
                    try:
                        execution["billingTransaction"] = load_fixture(
                            f"{tool_key}/billing-transaction"
                        )
                    except FileNotFoundError:
                        pass

        execution["cluster"] = {"id": str(uuid.uuid4())}

        execution["startedAt"] = None
        execution["completedAt"] = None

        return execution

    def _create_blocking_run_dto(
        *,
        org_key: str,
        tool_key: str,
        tool_version: str,
        body: dict[str, Any],
    ) -> dict[str, Any]:
        """Build a synchronous Completed execution DTO for a single ``run_tool`` POST.

        Used for tools whose ``sync=True`` mock path completes the execution
        in one POST: docking (single ligand), pocket-finder, system-prep.
        """
        now = datetime.now(timezone.utc)
        ts = now.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
        eid = str(uuid.uuid4())
        approve_amount = body.get("approveAmount", 0) or 0
        execution: dict[str, Any] = {
            "executionId": eid,
            "createdAt": ts,
            "updatedAt": ts,
            "resourceId": _generate_resource_id(),
            "status": "Completed",
            "userInputs": body.get("inputs", {}),
            "userOutputs": body.get("outputs", {}),
            "metadata": body.get("metadata", {}),
            "approveAmount": approve_amount,
            "jobOutputs": None,
            "resourcesUsed": None,
            "resourcesRequested": None,
            "progressReport": json.dumps({"complete": 100}),
            "statusReason": None,
            "name": body.get("name"),
            "orgKey": org_key,
            "tool": {"key": tool_key, "version": tool_version},
            "type": "ToolExecution",
            "startedAt": ts,
            "completedAt": ts,
        }
        if body.get("projectId") is not None:
            execution["projectId"] = body["projectId"]
        tdir = fixtures_dir / tool_key
        if tdir.exists():
            qr = tdir / "quotation-result.json"
            if qr.exists():
                try:
                    execution["quotationResult"] = load_fixture(
                        f"{tool_key}/quotation-result"
                    )
                except FileNotFoundError:
                    pass
        execution["cluster"] = {"id": str(uuid.uuid4())}
        return execution

    def _build_protonation_outputs(
        *, smiles: str, ph: float, filter_percentage: float
    ) -> dict[str, Any]:
        """Return the synthetic ``jobOutputs`` for a protonation tool execution."""
        expected_smiles = "C=CCCn1cc(-c2cccc(C(=O)N(C)C)c2)c2cc[nH]c2c1=O"
        if smiles != expected_smiles:
            return {
                "smiles": smiles,
                "pH": ph,
                "filter_percentage": filter_percentage,
                "protonation_states": {
                    "smiles_list": [smiles],
                    "concentration_list": [99.93319834034459],
                },
            }
        if ph < 8:
            return {
                "smiles": expected_smiles,
                "pH": ph,
                "filter_percentage": filter_percentage,
                "protonation_states": {
                    "smiles_list": [expected_smiles],
                    "concentration_list": [99.93319834034459],
                },
            }
        return {
            "smiles": expected_smiles,
            "pH": ph,
            "filter_percentage": filter_percentage,
            "protonation_states": {
                "smiles_list": [
                    "C=CCCn1cc(-c2cccc(C(=O)N(C)C)c2)c2cc[n-]c2c1=O",
                    expected_smiles,
                ],
                "concentration_list": [
                    79.69080764827427,
                    20.309192281585123,
                ],
            },
        }

    def _build_pose_registration_execution(
        *,
        org_key: str,
        tool_key: str,
        tool_version: str,
        body: dict[str, Any],
    ) -> dict[str, Any]:
        """Build a synchronous ImportTool execution that registers one pose row."""
        execution = _create_blocking_run_dto(
            org_key=org_key,
            tool_key=tool_key,
            tool_version=tool_version,
            body=body,
        )
        inputs = body.get("inputs", {}) or {}
        if inputs.get("process_pdb") or inputs.get("register_protein"):
            # Mirror create_protein: every sync maps to the canonical mock row
            # so local tests keep stable IDs while still exercising the tool path.
            created = MOCK_CANONICAL_PROTEIN_ID not in proteins
            base = proteins.get(
                MOCK_CANONICAL_PROTEIN_ID, _base_canonical_protein_record()
            )
            record = copy.deepcopy(base)
            record["id"] = MOCK_CANONICAL_PROTEIN_ID
            record["file_path"] = MOCK_CANONICAL_PROTEIN_FILE_PATH
            record["deleted"] = False
            if inputs.get("protein_name"):
                record["protein_name"] = str(inputs["protein_name"])
            if inputs.get("pdb_id"):
                record["pdb_id"] = str(inputs["pdb_id"])
            if inputs.get("uniprot_accession"):
                record["uniprot_accession"] = str(inputs["uniprot_accession"])
            if inputs.get("tags") is not None:
                record["tags"] = inputs["tags"]
            proteins[MOCK_CANONICAL_PROTEIN_ID] = record
            protein_row: dict[str, Any] = {
                "id": MOCK_CANONICAL_PROTEIN_ID,
                "protein_id": MOCK_CANONICAL_PROTEIN_ID,
                "file_path": MOCK_CANONICAL_PROTEIN_FILE_PATH,
                "created": created,
            }
            if inputs.get("protein_name"):
                protein_row["name"] = str(inputs["protein_name"])
            if inputs.get("pdb_id"):
                protein_row["pdb_id"] = str(inputs["pdb_id"])
            execution["jobOutputs"] = {"proteins": [protein_row]}
            return execution

        if inputs.get("process_csv"):
            import csv
            import io

            from rdkit import Chem

            file_path = str(inputs.get("file_path") or "")
            project_id = body.get("projectId") or execution.get("projectId")
            ligand_rows: list[dict[str, Any]] = []
            invalid_count = 0
            raw = file_storage.get(file_path)
            if raw:
                reader = csv.DictReader(io.StringIO(raw.decode("utf-8")))
                for idx, row in enumerate(reader):
                    smiles = str(row.get("smiles") or "")
                    stripped = smiles.strip()
                    if not stripped or Chem.MolFromSmiles(stripped) is None:
                        invalid_count += 1
                        continue
                    canonical = Chem.MolToSmiles(Chem.MolFromSmiles(stripped))
                    lid: str | None = None
                    for record in ligands.values():
                        if record.get("canonical_smiles") == canonical:
                            lid = str(record["id"])
                            break
                    if lid is None:
                        extra: dict[str, Any] = {
                            "name": row.get("name") or "",
                            "project_id": project_id or MOCK_DEFAULT_PROJECT_ID,
                        }
                        raw_tags = row.get("tags")
                        if raw_tags:
                            import json

                            try:
                                parsed = json.loads(str(raw_tags))
                            except json.JSONDecodeError:
                                parsed = None
                            if isinstance(parsed, dict):
                                extra["tags"] = parsed
                        record = _make_ligand_record(stripped, extra)
                        ligands[record["id"]] = record
                        lid = str(record["id"])
                    ligand_rows.append(
                        {
                            "id": lid,
                            "smiles": stripped,
                            "record_index": idx,
                        }
                    )
            if invalid_count:
                log_id = uuid.uuid4().hex
                eid = str(execution.get("executionId") or "")
                user_logs[log_id] = {
                    "id": log_id,
                    "execution_id": eid,
                    "log_level": "error",
                    "message": (
                        f"Import: {invalid_count} ligand(s) had invalid SMILES."
                    ),
                    "date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[
                        :-3
                    ]
                    + "Z",
                }
            if not ligand_rows:
                if invalid_count:
                    execution["status"] = "Failed"
                    execution["statusReason"] = {
                        "code": "Failed",
                        "message": (
                            f"Import: {invalid_count} ligand(s) had invalid SMILES."
                        ),
                    }
                    execution["jobOutputs"] = {"ligands": []}
                    return execution
                for idx in range(8):
                    ligand_rows.append(
                        {
                            "id": f"lig-csv-record-{idx}",
                            "smiles": "CCO",
                            "record_index": idx,
                        }
                    )
            execution["jobOutputs"] = {"ligands": ligand_rows}
            return execution

        if inputs.get("process_sdf"):
            from rdkit import Chem

            register_poses = bool(inputs.get("register_poses"))
            file_path = str(inputs.get("file_path") or "")
            project_id = body.get("projectId") or execution.get("projectId")
            ligand_rows: list[dict[str, Any]] = []
            record_names: dict[int, str] = {}
            raw = file_storage.get(file_path)
            if raw:
                supplier = Chem.SDMolSupplier()
                supplier.SetData(raw)
                for idx, mol in enumerate(supplier):
                    if mol is None:
                        continue
                    record_name = mol.GetProp("_Name") if mol.HasProp("_Name") else ""
                    record_names[idx] = record_name
                    canonical = Chem.MolToSmiles(mol)
                    lid: str | None = None
                    existing: dict[str, Any] | None = None
                    for record in ligands.values():
                        if record.get("canonical_smiles") == canonical:
                            existing = record
                            lid = str(record["id"])
                            break
                    if lid is None:
                        name = mol.GetProp("_Name") if mol.HasProp("_Name") else ""
                        extra: dict[str, Any] = {
                            "name": name,
                            "project_id": project_id or MOCK_DEFAULT_PROJECT_ID,
                        }
                        if inputs.get("tags") is not None:
                            extra["tags"] = inputs["tags"]
                        record = _make_ligand_record(canonical, extra)
                        ligands[record["id"]] = record
                        existing = record
                        lid = str(record["id"])
                    mol_file = file_path
                    if existing is not None:
                        stored = existing.get("mol_file")
                        if stored:
                            mol_file = str(stored)
                    ligand_rows.append(
                        {
                            "id": lid,
                            "mol_file": mol_file,
                            "record_index": idx,
                        }
                    )
            if not ligand_rows:
                brd_dir = Path(__file__).resolve().parents[3] / "src" / "data" / "brd"
                brd_ids = [p.stem for p in sorted(brd_dir.glob("brd-*.sdf"))]
                if len(brd_ids) < 8:
                    brd_ids = sorted(k for k in ligands if str(k).startswith("brd-"))
                for idx in range(8):
                    lid = (
                        brd_ids[idx] if idx < len(brd_ids) else f"lig-sdf-record-{idx}"
                    )
                    ligand_rows.append(
                        {
                            "id": lid,
                            "mol_file": file_path,
                            "record_index": idx,
                        }
                    )
            job_outputs: dict[str, Any] = {"ligands": ligand_rows}
            if register_poses:
                pose_rows = []
                protein_id = inputs.get("protein_id")
                for row in ligand_rows:
                    record_index = row["record_index"]
                    pose_row = {
                        "file_path": f"{file_path}#record-{record_index}",
                        "ligand_id": row["id"],
                        "origin": str(inputs.get("origin") or "registered"),
                        "record_index": record_index,
                    }
                    if protein_id is not None:
                        pose_row["protein_id"] = str(protein_id)
                    pose_rows.append(pose_row)
                job_outputs["poses"] = pose_rows
            eid = execution.get("executionId")
            if register_poses and MOCK_POSE_REGISTRATION_FAIL_NAME in (
                record_names.values()
            ):
                execution["status"] = "Failed"
                execution["statusReason"] = MOCK_POSE_REGISTRATION_FAIL_REASON
                execution["jobOutputs"] = {}
                execution["dataPlatformRowMissing"] = True
                return execution
            execution["jobOutputs"] = job_outputs
            if register_poses:
                if eid:
                    execution["dataPlatformRowId"] = str(uuid.uuid4())
                    execution["dataPlatformStatus"] = (
                        "Failed"
                        if MOCK_POSE_INGESTION_FAIL_NAME in record_names.values()
                        else "DataIngesting"
                    )
                    rejected = {
                        idx
                        for idx, name in record_names.items()
                        if name == MOCK_POSE_REJECTED_NAME
                    }
                    if rejected:
                        rejected_pose_record_indexes[str(eid)] = rejected
            return execution

        if not inputs.get("register_pose"):
            execution["jobOutputs"] = {"poses": []}
            return execution

        ligand_id = str(inputs.get("ligand_id") or "")
        file_path = str(inputs.get("file_path") or "")
        origin = str(inputs.get("origin") or "registered")
        pose_row: dict[str, Any] = {
            "id": f"pose-{uuid.uuid4().hex[:12]}",
            "file_path": file_path,
            "ligand_id": ligand_id,
            "origin": origin,
        }
        protein_id = inputs.get("protein_id")
        if protein_id is not None:
            pose_row["protein_id"] = str(protein_id)
        execution["jobOutputs"] = {"poses": [pose_row]}
        eid = execution.get("executionId")
        if eid:
            _inject_result_explorer_records_from_outputs(
                tool_key=tool_key,
                tool_version=tool_version,
                execution_id=eid,
                job_outputs={"poses": [pose_row]},
                project_id=body.get("projectId") or execution.get("projectId"),
            )
        return execution

    def _build_protonation_execution(
        *, org_key: str, tool_key: str, tool_version: str, body: dict[str, Any]
    ) -> dict[str, Any]:
        """Build a synchronous protonation execution DTO with realistic outputs."""
        execution = _create_blocking_run_dto(
            org_key=org_key,
            tool_key=tool_key,
            tool_version=tool_version,
            body=body,
        )

        inputs = body.get("inputs", body.get("params", {})) or {}
        ligand_in = inputs.get("ligand") or {}
        smiles = (
            ligand_in.get("smiles") if isinstance(ligand_in, dict) else None
        ) or inputs.get("smiles", "")
        ph = float(inputs.get("pH", 7.4))
        filter_percentage = float(inputs.get("filter_percentage", 1))

        if execution.get("quotationResult") is None:
            try:
                fixture = load_fixture(
                    "tool-runs/deeporigin.mol-props-protonation/"
                    "d9309dc3b122fc636e63c88a2dbf0b32f04cb23a5557affb9f1bb577ec6e5ffb"
                )
            except FileNotFoundError:
                fixture = None
            if isinstance(fixture, dict):
                quotation = _legacy_quotation(fixture)
                if quotation is not None:
                    execution["quotationResult"] = quotation

        execution["jobOutputs"] = _build_protonation_outputs(
            smiles=smiles, ph=ph, filter_percentage=filter_percentage
        )
        return execution

    def _build_molprops_execution(
        *, org_key: str, tool_key: str, tool_version: str, body: dict[str, Any]
    ) -> dict[str, Any]:
        """Build a synchronous molprops execution DTO with fixture-backed outputs.

        Looks up a recorded fixture by hash for the given tool key; if the
        fixture is found it copies the legacy ``functionOutputs`` (a list of
        per-ligand rows) into ``jobOutputs`` and re-keys ``ligand_id`` to
        match the inputs that were actually sent.
        """
        from deeporigin.utils.hashing import (
            hash_dict,
            normalize_tool_execution_body,
        )

        execution = _create_blocking_run_dto(
            org_key=org_key,
            tool_key=tool_key,
            tool_version=tool_version,
            body=body,
        )

        normalized_body = normalize_tool_execution_body(body)
        body_hash = hash_dict(normalized_body)

        try:
            fixture = load_fixture(f"tool-runs/{tool_key}/{body_hash}")
        except FileNotFoundError as e:
            raise FileNotFoundError(
                f"No fixture found for tool '{tool_key}' with request hash "
                f"'{body_hash}'. Please create a fixture at: "
                f"tool-runs/{tool_key}/{body_hash}.json"
            ) from e

        fixture = copy.deepcopy(fixture)
        outputs = _legacy_outputs_to_job_outputs(fixture)
        if isinstance(outputs, list):
            inputs = body.get("inputs", {})
            ligands = inputs.get("ligands") or []
            ligand_ids: list[str] = []
            for lig in ligands:
                if isinstance(lig, dict) and lig.get("id") is not None:
                    ligand_ids.append(str(lig["id"]))
            if ligand_ids and len(ligand_ids) == len(outputs):
                for row, lid in zip(outputs, ligand_ids, strict=True):
                    if isinstance(row, dict):
                        row["ligand_id"] = lid

        execution["jobOutputs"] = outputs
        quotation = _legacy_quotation(fixture)
        if quotation is not None:
            execution["quotationResult"] = quotation
        return execution

    def _admet_ligands_from_inputs(inputs: dict[str, Any]) -> list[dict[str, Any]]:
        """Resolve ligand dict rows from inline ``ligands`` or ``ligands_file``."""

        ligands_in = inputs.get("ligands") or []
        if not ligands_in:
            remote = inputs.get("ligands_file")
            if isinstance(remote, str) and remote.strip():
                key = remote.strip().lstrip("/")
                raw = file_storage.get(key) or file_storage.get(remote.strip())
                if raw is not None:
                    try:
                        parsed = json.loads(raw.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        parsed = []
                    if isinstance(parsed, list):
                        ligands_in = parsed
        if not ligands_in:
            project = inputs.get("project")
            if isinstance(project, dict):
                target_id = project.get("id")
                if target_id is not None:
                    target = str(target_id)
                    for record in ligands.values():
                        if not isinstance(record, dict) or record.get("deleted"):
                            continue
                        pid = record.get("project_id")
                        if pid is not None and str(pid) != target:
                            continue
                        if pid is None and target != MOCK_DEFAULT_PROJECT_ID:
                            continue
                        smiles = record.get("smiles") or record.get("canonical_smiles")
                        if not smiles:
                            continue
                        row: dict[str, Any] = {"smiles": str(smiles)}
                        lid = record.get("id")
                        if lid is not None:
                            row["id"] = str(lid)
                        ligands_in.append(row)
        return [lig for lig in ligands_in if isinstance(lig, dict)]

    def _admet_prediction_rows_from_inputs(
        inputs: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Synthesize ADMET prediction rows for resolved tool inputs."""

        requested_raw = inputs.get("properties")
        if isinstance(requested_raw, list) and requested_raw:
            requested = [p for p in requested_raw if isinstance(p, str)]
        else:
            requested = list(MOCK_ADMET_ENDPOINTS)

        rows: list[dict[str, Any]] = []
        ligands_in = _admet_ligands_from_inputs(inputs)
        for i, lig in enumerate(ligands_in):
            smiles = str(lig.get("smiles") or "")
            if smiles in MOCK_ADMET_FAILURE_SMILES:
                continue
            lid = str(lig.get("id") if lig.get("id") is not None else i)
            rows.append(
                _synthesize_admet_prediction_row(
                    smiles=smiles,
                    ligand_id=lid,
                    requested=requested,
                )
            )
        return rows

    def _admet_failure_rows_from_inputs(
        inputs: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Return ``admet_failures`` rows for ligands the mock predicts nothing for."""

        requested_raw = inputs.get("properties")
        if isinstance(requested_raw, list) and requested_raw:
            requested = [p for p in requested_raw if isinstance(p, str)]
        else:
            requested = list(MOCK_ADMET_ENDPOINTS)
        return [
            {
                "ligand_id": str(lig["id"]),
                "method": str(inputs.get("method") or "togo"),
                "admet_now_version": MOCK_ADMET_NOW_VERSION,
                "properties": requested,
            }
            for lig in _admet_ligands_from_inputs(inputs)
            if lig.get("smiles") in MOCK_ADMET_FAILURE_SMILES
            and lig.get("id") is not None
        ]

    def _inject_admet_result_explorer_records(
        *,
        tool_key: str,
        tool_version: str,
        execution_id: str,
        job_outputs: dict[str, Any],
    ) -> None:
        """Mirror ADMET ``admet_properties`` and ``admet_failures`` into result-explorer."""

        if any(
            r.get("compute_job_id") == execution_id
            and r.get("result_type") in ("admetproperty", "admetfailure")
            for r in results
        ):
            return

        for failure in job_outputs.get("admet_failures") or []:
            results.append(
                {
                    "id": "08" + str(uuid.uuid4()).replace("-", "").upper()[:11],
                    "tool_key": tool_key,
                    "tool_version": tool_version,
                    "result_type": "admetfailure",
                    "data": {
                        "ligand_id": failure["ligand_id"],
                        "admetfailures": [dict(failure)],
                    },
                    "compute_job_id": execution_id,
                    "ligand_id": failure["ligand_id"],
                    "measured_at": datetime.now(timezone.utc).isoformat(),
                }
            )
        items = job_outputs.get("admet_properties")
        if not isinstance(items, list):
            return
        for item in items:
            if not isinstance(item, dict):
                continue
            ligand_id = item.get("ligand_id")
            results.append(
                {
                    "id": "08" + str(uuid.uuid4()).replace("-", "").upper()[:11],
                    "tool_key": tool_key,
                    "tool_version": tool_version,
                    "result_type": "admetproperty",
                    "data": {
                        "ligand_id": ligand_id,
                        "admetproperties": [dict(item)],
                    },
                    "compute_job_id": execution_id,
                    "ligand_id": ligand_id,
                    "measured_at": datetime.now(timezone.utc).isoformat(),
                }
            )

    def _inject_admet_tool_execution_results(execution: dict[str, Any]) -> None:
        """Index ADMET rows in result-explorer for a completed async run."""

        eid = execution.get("executionId")
        tool = execution.get("tool") or {}
        tkey = str(tool.get("key") or "deeporigin.admet-properties")
        tool_version = str(tool.get("version") or "0.0.0")
        if not eid:
            return

        user_inputs = execution.get("userInputs") or {}
        if not isinstance(user_inputs, dict):
            user_inputs = {}
        rows = _admet_prediction_rows_from_inputs(user_inputs)
        job_outputs = {
            "admet_properties": rows,
            "admet_failures": _admet_failure_rows_from_inputs(user_inputs),
        }
        execution["jobOutputs"] = {"admet_properties": []}
        _inject_admet_result_explorer_records(
            tool_key=tkey,
            tool_version=tool_version,
            execution_id=str(eid),
            job_outputs=job_outputs,
        )

    def _build_admet_async_execution(
        *, org_key: str, tool_key: str, tool_version: str, body: dict[str, Any]
    ) -> dict[str, Any]:
        """Build a Running async ``deeporigin.admet-properties`` execution DTO."""

        now = datetime.now(timezone.utc)
        ts = now.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
        eid = str(uuid.uuid4())
        approve_amount = body.get("approveAmount", 0) or 0
        execution: dict[str, Any] = {
            "executionId": eid,
            "createdAt": ts,
            "updatedAt": ts,
            "resourceId": _generate_resource_id(),
            "status": "Running",
            "userInputs": body.get("inputs", {}),
            "userOutputs": body.get("outputs", {}),
            "metadata": body.get("metadata", {}),
            "approveAmount": approve_amount,
            "jobOutputs": None,
            "resourcesUsed": None,
            "resourcesRequested": None,
            "progressReport": json.dumps({"complete": 0}),
            "statusReason": None,
            "name": body.get("name"),
            "orgKey": org_key,
            "tool": {"key": tool_key, "version": tool_version},
            "type": "ToolExecution",
            "startedAt": ts,
            "completedAt": None,
            "quotationResult": {
                "anyFailed": False,
                "failedQuotations": [],
                "successfulQuotations": [],
            },
        }
        if body.get("projectId") is not None:
            execution["projectId"] = body["projectId"]
        return execution

    def _build_admet_properties_execution(
        *, org_key: str, tool_key: str, tool_version: str, body: dict[str, Any]
    ) -> dict[str, Any]:
        """Build a synchronous ``deeporigin.admet-properties`` execution DTO."""

        execution = _create_blocking_run_dto(
            org_key=org_key,
            tool_key=tool_key,
            tool_version=tool_version,
            body=body,
        )

        inputs = body.get("inputs", {}) or {}
        rows = _admet_prediction_rows_from_inputs(inputs)

        execution["jobOutputs"] = {
            "admet_properties": rows,
            "admet_failures": _admet_failure_rows_from_inputs(inputs),
        }
        n_billable = max(len(rows), 1)
        price_each = 1.0
        price_total = float(n_billable) * price_each
        execution["quotationResult"] = {
            "anyFailed": False,
            "failedQuotations": [],
            "successfulQuotations": [
                {
                    "status": "OK",
                    "itemCode": "DO_TOGO",
                    "orgId": org_key,
                    "qty": n_billable,
                    "priceEach": price_each,
                    "priceTotal": price_total,
                    "pricingRecordType": "regular",
                    "pricingRecords": [
                        {
                            "itemKey": "DO_TOGO",
                            "itemName": "ADMET Properties prediction",
                            "priceEach": price_each,
                            "totalPrice": price_total,
                            "qty": n_billable,
                            "tierQtyFrom": 0,
                            "tierQtyTo": 0,
                        }
                    ],
                }
            ],
        }
        return execution

    def _build_secondary_pharma_ligand_ml_execution(
        *, org_key: str, tool_key: str, tool_version: str, body: dict[str, Any]
    ) -> dict[str, Any]:
        """Build a synchronous ``deeporigin.secondary-pharma`` (ligand-ml) execution DTO."""

        execution = _create_blocking_run_dto(
            org_key=org_key,
            tool_key=tool_key,
            tool_version=tool_version,
            body=body,
        )

        inputs = body.get("inputs", {}) or {}
        if inputs.get("self_test"):
            ligands_in: list[dict[str, Any]] = [
                {
                    "id": "self-test-gefitinib",
                    "smiles": _MOCK_SECONDARY_PHARMA_SELF_TEST_SMILES,
                }
            ]
        else:
            ligands_in = inputs.get("ligands") or []

        requested_uniprots = inputs.get("uniprots") or None
        panel = [
            (accession, gene, pdb_id)
            for accession, gene, pdb_id in MOCK_SECONDARY_PHARMA_PANEL
            if requested_uniprots is None or accession in requested_uniprots
        ]

        rows: list[dict[str, Any]] = []
        for lig in ligands_in:
            if not isinstance(lig, dict):
                continue
            smiles = str(lig.get("smiles") or "")
            lid = lig.get("id")
            for accession, gene, _pdb_id in panel:
                rows.append(
                    _synthesize_secondary_pharma_ligand_ml_row(
                        smiles=smiles,
                        ligand_id=lid,
                        uniprot_id=accession,
                        gene_name=gene,
                    )
                )

        execution["jobOutputs"] = {"ligand_ml_predictions": rows}
        execution["quotationResult"] = {
            "anyFailed": False,
            "failedQuotations": [],
            "successfulQuotations": [
                {
                    "status": "OK",
                    "itemCode": "DO_SECONDARY_PHARMA",
                    "orgId": org_key,
                    "qty": max(len(ligands_in), 1),
                    "priceEach": 1.0,
                    "priceTotal": float(max(len(ligands_in), 1)),
                    "pricingRecordType": "regular",
                    "pricingRecords": [
                        {
                            "itemKey": "DO_SECONDARY_PHARMA",
                            "itemName": "Secondary Pharmacology ligand-ml scoring",
                            "priceEach": 1.0,
                            "totalPrice": float(max(len(ligands_in), 1)),
                            "qty": max(len(ligands_in), 1),
                            "tierQtyFrom": 0,
                            "tierQtyTo": 0,
                        }
                    ],
                }
            ],
        }
        return execution

    def _secondary_pharma_docking_ligands_and_panel(
        inputs: dict[str, Any],
    ) -> tuple[list[dict[str, Any]], list[tuple[str, str, str]]]:
        """Resolve ligands (self_test-aware) and the requested panel subset."""
        if inputs.get("self_test"):
            ligands_in: list[dict[str, Any]] = [
                {
                    "id": None,
                    "smiles": _MOCK_SECONDARY_PHARMA_SELF_TEST_SMILES,
                }
            ]
        else:
            ligands_in = [
                lig for lig in (inputs.get("ligands") or []) if isinstance(lig, dict)
            ]

        requested_uniprots = inputs.get("uniprots") or None
        panel = [
            (accession, gene, pdb_id)
            for accession, gene, pdb_id in MOCK_SECONDARY_PHARMA_PANEL
            if requested_uniprots is None or accession in requested_uniprots
        ]
        return ligands_in, panel

    def _build_secondary_pharma_docking_execution(
        *, org_key: str, tool_key: str, tool_version: str, body: dict[str, Any]
    ) -> dict[str, Any]:
        """Build a Running async ``deeporigin.secondary-pharma`` (docking) execution DTO."""
        now = datetime.now(timezone.utc)
        ts = now.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
        eid = str(uuid.uuid4())
        approve_amount = body.get("approveAmount", 0) or 0
        execution: dict[str, Any] = {
            "executionId": eid,
            "createdAt": ts,
            "updatedAt": ts,
            "resourceId": _generate_resource_id(),
            "status": "Running",
            "userInputs": body.get("inputs", {}),
            "userOutputs": body.get("outputs", {}),
            "metadata": body.get("metadata", {}),
            "approveAmount": approve_amount,
            "jobOutputs": None,
            "resourcesUsed": None,
            "resourcesRequested": None,
            "progressReport": json.dumps({"complete": 0}),
            "statusReason": None,
            "name": body.get("name"),
            "orgKey": org_key,
            "tool": {"key": tool_key, "version": tool_version},
            "type": "ToolExecution",
            "startedAt": ts,
            "completedAt": None,
            "quotationResult": {
                "anyFailed": False,
                "failedQuotations": [],
                "successfulQuotations": [],
            },
        }
        if body.get("projectId") is not None:
            execution["projectId"] = body["projectId"]
        return execution

    def _inject_secondary_pharma_docking_tool_execution_results(
        execution: dict[str, Any],
    ) -> None:
        """Index synthesized panel_poses rows in result-explorer for a completed async run.

        Matches production async workflow behavior: panel poses are published
        to the data platform, not echoed in ``jobOutputs`` (mirrors
        ``_inject_metabolism_tool_execution_results``).
        """
        eid = execution.get("executionId")
        tool = execution.get("tool") or {}
        tkey = str(tool.get("key") or "deeporigin.secondary-pharma")
        tool_version = str(tool.get("version") or "0.0.0")
        if not eid:
            return

        user_inputs = execution.get("userInputs") or {}
        if not isinstance(user_inputs, dict):
            user_inputs = {}
        ligands_in, panel = _secondary_pharma_docking_ligands_and_panel(user_inputs)
        effort = int(user_inputs.get("effort") or 1)
        project_id = execution.get("projectId")

        # Real platform behavior (images/secondary-pharma/src/upload_panel_poses.py):
        # rows with no ligand_id are filtered out before publishing to
        # result-explorer -- the baked self_test ligand has no id (run.jl),
        # so a self_test docking run publishes zero panel_poses rows. No
        # index fallback here (unlike the ligand-ml builder): a fallback
        # would mask that real, currently-unsupported combination.
        rows: list[dict[str, Any]] = []
        for lig in ligands_in:
            raw_id = lig.get("id")
            if raw_id is None:
                continue
            smiles = str(lig.get("smiles") or "")
            lid = str(raw_id)
            for accession, gene, pdb_id in panel:
                rows.append(
                    _synthesize_secondary_pharma_panel_pose_row(
                        ligand_id=lid,
                        smiles=smiles,
                        uniprot_id=accession,
                        gene_name=gene,
                        pdb_id=pdb_id,
                        effort=effort,
                        project_id=project_id,
                    )
                )

        execution["jobOutputs"] = {"panel_poses": []}
        _inject_result_explorer_records_from_outputs(
            tool_key=tkey,
            tool_version=tool_version,
            execution_id=str(eid),
            job_outputs={"panel_poses": rows},
        )

    def _metabolism_job_outputs_from_inputs(
        inputs: dict[str, Any],
    ) -> dict[str, list[dict[str, Any]]]:
        """Synthesize metabolism ``sites`` / ``molecules`` from stored inputs."""
        ligands_in = inputs.get("ligands") or []
        if not ligands_in:
            remote = inputs.get("ligands_file")
            if isinstance(remote, str) and remote.strip():
                key = remote.strip().lstrip("/")
                raw = file_storage.get(key) or file_storage.get(remote.strip())
                if raw is not None:
                    try:
                        parsed = json.loads(raw.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        parsed = []
                    if isinstance(parsed, list):
                        ligands_in = parsed
        sites: list[dict[str, Any]] = []
        molecules: list[dict[str, Any]] = []
        for lig in ligands_in:
            if not isinstance(lig, dict):
                continue
            smiles = str(lig.get("smiles") or "")
            raw_id = lig.get("id")
            ligand_id = str(raw_id) if raw_id is not None else None
            lig_sites, lig_mols = _synthesize_metabolism_outputs(
                smiles=smiles,
                ligand_id=ligand_id,
            )
            sites.extend(lig_sites)
            molecules.extend(lig_mols)
        return {"sites": sites, "molecules": molecules}

    def _inject_metabolism_result_explorer_records(
        *,
        tool_key: str,
        tool_version: str,
        execution_id: str,
        job_outputs: dict[str, Any],
    ) -> None:
        """Mirror metabolism ``sites`` / ``molecules`` into result-explorer."""
        if any(
            r.get("compute_job_id") == execution_id
            and r.get("result_type") in ("metabolismsite", "metabolismmolecule")
            for r in results
        ):
            return

        for output_key, result_type in (
            ("sites", "metabolismsite"),
            ("molecules", "metabolismmolecule"),
        ):
            items = job_outputs.get(output_key)
            if not isinstance(items, list):
                continue
            for item in items:
                if not isinstance(item, dict):
                    continue
                results.append(
                    {
                        "id": "08" + str(uuid.uuid4()).replace("-", "").upper()[:11],
                        "tool_key": tool_key,
                        "tool_version": tool_version,
                        "result_type": result_type,
                        "data": dict(item),
                        "compute_job_id": execution_id,
                    }
                )

    def _inject_metabolism_tool_execution_results(
        execution: dict[str, Any],
    ) -> None:
        """Index metabolism rows in result-explorer for a completed async run.

        Matches production async workflow behavior: sites/molecules are
        published to the data platform, not echoed in ``jobOutputs``.
        """
        eid = execution.get("executionId")
        tool = execution.get("tool") or {}
        tkey = str(tool.get("key") or "deeporigin.metabolism")
        tool_version = str(tool.get("version") or "0.0.0")
        if not eid:
            return

        user_inputs = execution.get("userInputs") or {}
        if not isinstance(user_inputs, dict):
            user_inputs = {}
        job_outputs = _metabolism_job_outputs_from_inputs(user_inputs)
        # Async path: leave jobOutputs empty so the client must use
        # result-explorer (same shape as a finished platform workflow run).
        execution["jobOutputs"] = {"sites": [], "molecules": []}
        _inject_metabolism_result_explorer_records(
            tool_key=tkey,
            tool_version=tool_version,
            execution_id=str(eid),
            job_outputs=job_outputs,
        )

    def _build_metabolism_execution(
        *, org_key: str, tool_key: str, tool_version: str, body: dict[str, Any]
    ) -> dict[str, Any]:
        """Build a synchronous ``deeporigin.metabolism`` execution DTO."""

        execution = _create_blocking_run_dto(
            org_key=org_key,
            tool_key=tool_key,
            tool_version=tool_version,
            body=body,
        )

        inputs = body.get("inputs", {}) or {}
        job_outputs = _metabolism_job_outputs_from_inputs(inputs)
        execution["jobOutputs"] = job_outputs
        eid = execution.get("executionId")
        if eid:
            _inject_metabolism_result_explorer_records(
                tool_key=tool_key,
                tool_version=tool_version,
                execution_id=str(eid),
                job_outputs=job_outputs,
            )
        execution["quotationResult"] = {
            "anyFailed": False,
            "failedQuotations": [],
            "successfulQuotations": [],
        }
        return execution

    def _finalize_import_dataset_csv_workflow(execution: dict[str, Any]) -> None:
        """Simulate MQ ingest for workflow ``csv_path`` import-dataset runs."""
        if execution.get("workflowCsvIngestApplied"):
            return
        inputs = execution.get("userInputs") or {}
        csv_path = inputs.get("csv_path")
        if not csv_path:
            return
        execution_id = str(execution.get("executionId") or "")
        if not execution_id:
            return
        project_id = execution.get("projectId") or MOCK_DEFAULT_PROJECT_ID
        dp_row_id = str(uuid.uuid4())
        execution["dataPlatformRowId"] = dp_row_id
        execution["dataPlatformStatus"] = "DataIngesting"

        import csv
        import io

        raw = file_storage.get(str(csv_path))
        if raw:
            reader = csv.DictReader(io.StringIO(raw.decode("utf-8")))
            for row in reader:
                smiles = str(row.get("smiles") or "")
                if not smiles.strip():
                    continue
                canonical = _canonicalize_smiles(smiles)
                lid: str | None = None
                for record in ligands.values():
                    if record.get("canonical_smiles") == canonical:
                        lid = str(record["id"])
                        break
                if lid is None:
                    extra: dict[str, Any] = {
                        "name": row.get("name") or "",
                        "project_id": project_id,
                    }
                    record = _make_ligand_record(smiles, extra)
                    ligands[record["id"]] = record
                    lid = str(record["id"])
                subject_id = str(uuid.uuid4())
                execution_subjects[subject_id] = {
                    "id": subject_id,
                    "execution_id": dp_row_id,
                    "entity_type": "ligand",
                    "entity_canonical_id": lid,
                    "deleted": False,
                    "project_id": project_id,
                }
        execution["workflowCsvIngestApplied"] = True
        execution["jobOutputs"] = {
            "records_imported": len(
                [
                    s
                    for s in execution_subjects.values()
                    if s.get("execution_id") == dp_row_id
                ]
            ),
            "batches": 1,
        }

    def _is_protein_csv_import(inputs: dict[str, Any]) -> bool:
        """Return True when an import-dataset mapper targets protein fields."""
        mapper = inputs.get("mapper") or []
        return any(
            str(item.get("json-path", "")).startswith("proteins.")
            for item in mapper
            if isinstance(item, dict)
        )

    def _protein_zip_entries(zip_key: Any) -> dict[str, bytes]:
        """Return the uploaded protein zip's files by basename, first match winning.

        Mirrors import-dataset: entries are matched by file name at any depth.
        """
        import io
        import zipfile

        raw = file_storage.get(str(zip_key)) if zip_key else None
        if not raw:
            return {}
        entries: dict[str, bytes] = {}
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            for info in archive.infolist():
                if not info.is_dir():
                    entries.setdefault(
                        info.filename.rsplit("/", 1)[-1], archive.read(info)
                    )
        return entries

    def _register_zip_protein(
        name: str,
        data: bytes,
        *,
        protein_name: str | None,
        project_id: str,
    ) -> str | None:
        """Register one zip structure as import-dataset 4.x does; return its protein id.

        A structure without ``ATOM``/``HETATM`` lines is rejected (None), as the
        tool rejects files it can't read. The file is stored at
        ``entities/proteins/<sha256><ext>``. A project protein with the same
        content is reused and keeps its name; the content hash stands in for
        the tool's coordinate hash.
        """
        import hashlib

        if not any(line.startswith((b"ATOM", b"HETATM")) for line in data.splitlines()):
            return None
        digest = hashlib.sha256(data).hexdigest()
        suffix = ("." + name.rsplit(".", 1)[-1].lower()) if "." in name else ".pdb"
        canonical = f"entities/proteins/{digest}{suffix}"
        for record in proteins.values():
            if (
                record.get("project_id") == project_id
                and not record.get("deleted")
                and record.get("structure_hash") == digest
            ):
                return str(record["id"])
        file_storage[canonical] = data
        record = _base_canonical_protein_record()
        protein_id = "10" + uuid.uuid4().hex[:11].upper()
        record.update(
            {
                "id": protein_id,
                "project_id": project_id,
                "protein_name": protein_name or name.rsplit(".", 1)[0],
                "pdb_id": None,
                "uniprot_accession": None,
                "external_id": None,
                "fasta_sequence": None,
                "file_path": canonical,
                "structure_hash": digest,
            }
        )
        proteins[protein_id] = record
        return protein_id

    def _ingest_import_dataset_protein_csv(execution: dict[str, Any]) -> None:
        """Simulate a workflow protein folder import as soon as it is submitted.

        Header keys and cells are stripped as the import tool does. Rows are
        mapped through ``inputs.mapper``, and each row's ``file_path`` names a
        file in the ``protein_zip_path`` zip, matched by basename. As in
        import-dataset, registrations are cached by that name, so rows naming
        the same file share one protein. A row whose file is missing or has no
        atoms is still imported, as a protein with only its name, as the tool
        does on dev.

        The run ends ``Completed`` with the data-platform row still
        ``DataIngesting`` for one read, so a waiter needs one SSE wake to see it
        finish. A CSV with no rows ends the run ``Failed`` with a
        ``statusReason``.
        """
        import csv
        import io

        inputs = execution.get("userInputs") or {}
        project_id = execution.get("projectId") or MOCK_DEFAULT_PROJECT_ID
        column_to_attr = {
            str(item["field"]): str(item["json-path"]).split(".", 1)[1]
            for item in inputs.get("mapper") or []
            if isinstance(item, dict)
            and str(item.get("json-path", "")).startswith("proteins.")
            and item.get("field")
        }
        zip_entries = _protein_zip_entries(inputs.get("protein_zip_path"))
        raw = file_storage.get(str(inputs.get("csv_path")))
        csv_rows = (
            [
                {
                    key.strip(): (value or "").strip()
                    for key, value in raw_row.items()
                    if key is not None
                }
                for raw_row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
            ]
            if raw
            else []
        )

        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
        execution["completedAt"] = ts
        execution["updatedAt"] = ts
        execution["workflowCsvIngestApplied"] = True
        if not csv_rows:
            execution["status"] = "Failed"
            execution["statusReason"] = "No importable protein rows in the CSV."
            return

        registered_by_name: dict[str, str | None] = {}
        for csv_row in csv_rows:
            mapped = {
                attr: csv_row.get(column, "") for column, attr in column_to_attr.items()
            }
            protein_name = mapped.get("protein_name") or None
            name = mapped.get("file_path", "").replace("\\", "/").rsplit("/", 1)[-1]
            if name not in registered_by_name:
                data = zip_entries.get(name)
                registered_by_name[name] = (
                    _register_zip_protein(
                        name, data, protein_name=protein_name, project_id=project_id
                    )
                    if data is not None
                    else None
                )
            if registered_by_name[name] is not None:
                continue
            record = _base_canonical_protein_record()
            protein_id = "10" + uuid.uuid4().hex[:11].upper()
            record.update(
                {
                    "id": protein_id,
                    "project_id": project_id,
                    "protein_name": protein_name,
                    "pdb_id": None,
                    "uniprot_accession": None,
                    "external_id": None,
                    "fasta_sequence": None,
                    "file_path": None,
                }
            )
            proteins[protein_id] = record

        execution["status"] = "Completed"
        execution["dataPlatformStatus"] = "DataIngesting"
        execution["jobOutputs"] = {"records_imported": len(csv_rows), "batches": 1}

    def _build_import_dataset_workflow_csv_execution(
        *,
        org_key: str,
        tool_key: str,
        tool_version: str,
        body: dict[str, Any],
    ) -> dict[str, Any]:
        """Async import-dataset execution for large ``csv_path`` workflow imports."""
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
        eid = str(uuid.uuid4())
        approve_amount = body.get("approveAmount", 0) or 0
        execution: dict[str, Any] = {
            "executionId": eid,
            "createdAt": ts,
            "updatedAt": ts,
            "resourceId": _generate_resource_id(),
            "status": "Running",
            "userInputs": body.get("inputs", {}),
            "userOutputs": body.get("outputs", {}),
            "metadata": body.get("metadata", {}),
            "approveAmount": approve_amount,
            "jobOutputs": None,
            "resourcesUsed": None,
            "resourcesRequested": None,
            "progressReport": json.dumps({"complete": 0}),
            "statusReason": None,
            "name": body.get("name"),
            "orgKey": org_key,
            "tool": {"key": tool_key, "version": tool_version},
            "type": "ToolExecution",
            "startedAt": ts,
            "completedAt": None,
            "quotationResult": {
                "anyFailed": False,
                "failedQuotations": [],
                "successfulQuotations": [],
            },
        }
        if body.get("projectId") is not None:
            execution["projectId"] = body["projectId"]
        return execution

    def _build_metabolism_async_execution(
        *, org_key: str, tool_key: str, tool_version: str, body: dict[str, Any]
    ) -> dict[str, Any]:
        """Build a Running async ``deeporigin.metabolism`` execution DTO."""
        now = datetime.now(timezone.utc)
        ts = now.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
        eid = str(uuid.uuid4())
        approve_amount = body.get("approveAmount", 0) or 0
        execution: dict[str, Any] = {
            "executionId": eid,
            "createdAt": ts,
            "updatedAt": ts,
            "resourceId": _generate_resource_id(),
            "status": "Running",
            "userInputs": body.get("inputs", {}),
            "userOutputs": body.get("outputs", {}),
            "metadata": body.get("metadata", {}),
            "approveAmount": approve_amount,
            "jobOutputs": None,
            "resourcesUsed": None,
            "resourcesRequested": None,
            "progressReport": json.dumps({"complete": 0}),
            "statusReason": None,
            "name": body.get("name"),
            "orgKey": org_key,
            "tool": {"key": tool_key, "version": tool_version},
            "type": "ToolExecution",
            "startedAt": ts,
            "completedAt": None,
            "quotationResult": {
                "anyFailed": False,
                "failedQuotations": [],
                "successfulQuotations": [],
            },
        }
        if body.get("projectId") is not None:
            execution["projectId"] = body["projectId"]
        return execution

    def _build_combined_molprops_execution(
        *, org_key: str, tool_key: str, tool_version: str, body: dict[str, Any]
    ) -> dict[str, Any]:
        """Build a synchronous ``deeporigin.mol-props-combined`` execution DTO.

        Synthesizes one ``molprops`` row per input ligand containing the output
        keys for every property requested in ``inputs.molprops``. Per-ligand
        scalar values are derived deterministically from the SMILES so repeat
        calls with the same payload return the same numbers (without needing
        a recorded fixture). Returns the full execution DTO with both
        ``jobOutputs`` (wrapped under ``molprops``, matching the combined
        tool's output schema) and a synthetic ``quotationResult`` priced at a
        flat per-(ligand × property) rate.
        """
        execution = _create_blocking_run_dto(
            org_key=org_key,
            tool_key=tool_key,
            tool_version=tool_version,
            body=body,
        )

        inputs = body.get("inputs", {}) or {}
        ligands_in = inputs.get("ligands") or []
        requested = [p for p in (inputs.get("molprops") or []) if isinstance(p, str)]

        rows: list[dict[str, Any]] = []
        for i, lig in enumerate(ligands_in):
            if not isinstance(lig, dict):
                continue
            smiles = str(lig.get("smiles") or "")
            lid = str(lig.get("id") if lig.get("id") is not None else i)
            rows.append(
                _synthesize_molprops_row(
                    smiles=smiles, ligand_id=lid, requested=requested
                )
            )

        execution["jobOutputs"] = {"molprops": rows}

        n_billable = len(rows) * len(requested)
        if n_billable > 0:
            price_each = 0.02
            price_total = round(price_each * n_billable, 6)
            execution["quotationResult"] = {
                "anyFailed": False,
                "failedQuotations": [],
                "successfulQuotations": [
                    {
                        "status": "OK",
                        "itemCode": "DO_MOLPROPS",
                        "orgId": org_key,
                        "qty": n_billable,
                        "priceEach": price_each,
                        "priceTotal": price_total,
                        "pricingRecordType": "regular",
                        "pricingRecords": [
                            {
                                "itemKey": "DO_MOLPROPS",
                                "itemName": "Molecular Properties (combined)",
                                "priceEach": price_each,
                                "totalPrice": price_total,
                                "qty": n_billable,
                                "tierQtyFrom": 0,
                                "tierQtyTo": 0,
                            }
                        ],
                    }
                ],
            }

        return execution

    def _synthesize_available_reactions(smiles: str) -> list[dict[str, Any]]:
        """Return deterministic AVAILABLE_REACTIONS hits for a parent SMILES."""
        return [
            {
                "reaction_id": "suzuki",
                "reaction_name": "Suzuki Coupling",
                "reactant_role": "core_halide",
                "atom_indices": [0, 1],
            },
            {
                "reaction_id": "buchwald_hartwig",
                "reaction_name": "Buchwald-Hartwig",
                "reactant_role": "core_halide",
                "atom_indices": [0, 1],
            },
        ]

    def _synthesize_enumerator_csv(
        *,
        job_type: str,
        inputs: dict[str, Any],
        smiles: str,
        parent_ligand_id: str,
        products: list[str],
    ) -> str:
        """Build a descriptor-enriched enumerator ``results.csv`` for MMP / REACTION.

        ``products`` are the product SMILES, one row each, numbered from 1.
        """
        import csv
        import io

        from deeporigin.utils.constants import (
            ENUMERATOR_RDKIT_DESCRIPTOR_COLUMNS,
            ENUMERATOR_RESULTS_CSV_COLUMNS,
        )

        columns = list(ENUMERATOR_RESULTS_CSV_COLUMNS) + list(
            ENUMERATOR_RDKIT_DESCRIPTOR_COLUMNS
        )
        is_reaction = job_type == "REACTION"
        enumeration_mode = "REACTION" if is_reaction else "MMP"
        reaction_sites = inputs.get("reaction_sites") or []
        first_site = reaction_sites[0] if reaction_sites else {}

        rows: list[dict[str, Any]] = []
        for i, product in enumerate(products, start=1):
            row: dict[str, Any] = {c: "" for c in columns}
            row["row_id"] = i
            row["smiles"] = product
            row["parent_smiles"] = smiles
            row["enumeration_mode"] = enumeration_mode
            row["parent_ligand_id"] = parent_ligand_id
            row["job_type"] = job_type
            if is_reaction:
                row["reaction_id"] = first_site.get("reaction_id", "")
                row["reactant_role"] = first_site.get("reactant_role", "")
                row["atom_indices"] = json.dumps(first_site.get("atom_indices", []))
                row["building_block_id"] = f"EN300-{i:04d}"
            else:
                row["replace_ix"] = json.dumps(inputs.get("replace_ix", []))
                row["radius"] = inputs.get("radius", 1)
                row["max_fragment_size"] = inputs.get("max_fragment_size", 10)
            for key, value in _mock_enumerator_descriptors(product).items():
                row[key] = value
            rows.append(row)

        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
        return buffer.getvalue()

    def _build_enumerator_execution(
        *, org_key: str, tool_key: str, tool_version: str, body: dict[str, Any]
    ) -> dict[str, Any]:
        """Build a synchronous ``deeporigin.enumerator`` execution DTO.

        For ``AVAILABLE_REACTIONS`` it returns inline ``available_reactions`` and
        writes no CSV. For the MMP modes (``SCAFFOLD`` / ``ANALOGUE``) and
        ``REACTION`` it writes a descriptor-enriched ``results.csv`` into the
        mock file store and returns an ``enumeration_results`` row pointing at it.
        """
        execution = _create_blocking_run_dto(
            org_key=org_key,
            tool_key=tool_key,
            tool_version=tool_version,
            body=body,
        )
        eid = execution["executionId"]
        inputs = body.get("inputs", {}) or {}
        job_type = str(inputs.get("job_type") or "")
        ligand_in = inputs.get("ligand") or {}
        smiles = str(ligand_in.get("smiles") or "")
        parent_ligand_id = str(ligand_in.get("id") or "")

        if job_type == "AVAILABLE_REACTIONS":
            execution["jobOutputs"] = {
                "available_reactions": _synthesize_available_reactions(smiles),
            }
            return execution

        products, cap_hit = _mock_enumerator_products(job_type, inputs, smiles, eid)
        csv_text = _synthesize_enumerator_csv(
            job_type=job_type,
            inputs=inputs,
            smiles=smiles,
            parent_ligand_id=parent_ligand_id,
            products=products,
        )
        csv_path = f"tool-runs/{eid}/results.csv"
        file_storage[csv_path] = csv_text.encode("utf-8")

        row: dict[str, Any] = {
            "parent_smiles": smiles,
            "cap_hit": cap_hit,
            "csv_file_path": csv_path,
        }
        if parent_ligand_id:
            row["parent_ligand_id"] = parent_ligand_id
        execution["jobOutputs"] = {"enumeration_results": [row]}
        return execution

    def _mock_search_hit_smiles(library: str, mode: str, k: int) -> str:
        """Return the structure of the ``k``-th mock hit of a library.

        Every search returns the same chain of structures, in the same order,
        except an ECFP4 search of the REAL library: its hits are a fixed
        reordering of that chain in which the last third is another scaffold, so
        two modes overlap in part (20 of 30 structures) and each also finds some
        the other does not.
        """
        if library != "enamine_real_synthons" or mode != "ECFP4":
            return f"{'C' * (k + 1)}C(=O)Nc1ccc(O)cc1"
        j = (k * 7) % MOCK_LIGAND_SEARCH_HITS_PER_LIBRARY
        shared = MOCK_LIGAND_SEARCH_HITS_PER_LIBRARY * 2 // 3
        if j >= shared:
            return f"{'C' * (j - shared + 1)}C(=O)Nc1ccc(N)cc1"
        return f"{'C' * (j + 1)}C(=O)Nc1ccc(O)cc1"

    def _mock_inchikey(smiles: str) -> str:
        """Return the key of a mock hit, derived from the structure beside it.

        One structure has one key, whichever library or mode returned it, as on
        the platform: a caller that joins or de-duplicates hits on the key then
        sees the same overlap here as there.
        """
        digest = hashlib.sha256(smiles.encode()).digest()
        block = "".join(string.ascii_uppercase[byte % 26] for byte in digest[:14])
        return f"{block}-UHFFFAOYSA-N"

    def _synthesize_ligand_search_hits(inputs: dict[str, Any]) -> list[dict[str, Any]]:
        """Return ranked mock hits for a ``deeporigin.ligand-search`` request.

        Each requested library contributes up to
        ``MOCK_LIGAND_SEARCH_HITS_PER_LIBRARY`` hits with descending scores.
        REAL hits below ``threshold`` are dropped (onepot hits are not, as in
        the tool), the rest are merged and ranked best first, and ``limit`` is
        applied once to the merged list. ``price_usd`` and ``supplier_risk``
        are filled in for onepot (catalog) hits only, as the tool does.
        """
        from deeporigin.utils.constants import (
            LIGAND_SEARCH_DEFAULT_LIBRARIES,
            LIGAND_SEARCH_DEFAULT_LIMIT,
            LIGAND_SEARCH_DEFAULT_THRESHOLD,
        )

        libraries = list(inputs.get("libraries") or LIGAND_SEARCH_DEFAULT_LIBRARIES)
        threshold = float(inputs.get("threshold", LIGAND_SEARCH_DEFAULT_THRESHOLD))
        limit = int(inputs.get("limit", LIGAND_SEARCH_DEFAULT_LIMIT))
        mode = str(inputs.get("fingerprint") or "")
        hits: list[dict[str, Any]] = []
        for lib_index, library in enumerate(libraries):
            if (
                library == "enamine_real_synthons"
                and mode in MOCK_FAULTS.search_empty_modes
            ):
                continue
            for k in range(MOCK_LIGAND_SEARCH_HITS_PER_LIBRARY):
                score = round(0.98 - 0.01 * k - 0.001 * lib_index, 3)
                # The tool applies the threshold to REAL only.
                if library == "enamine_real_synthons" and score < threshold:
                    continue
                smiles = _mock_search_hit_smiles(library, mode, k)
                hit = {
                    "smiles": smiles,
                    "inchikey": _mock_inchikey(smiles),
                    "library": library,
                    "vendor_name": "Mock Vendor",
                    "vendor_catalog_id": "",
                    "result_type": (
                        "catalog" if library == "onepot" else "reconstructed"
                    ),
                    "score": score,
                }
                if library == "onepot":
                    # Only a catalog hit has a supplier to price: a
                    # reconstructed product leaves both columns blank.
                    hit["price_usd"] = round(10.0 + k, 2)
                    hit["supplier_risk"] = "low" if k % 2 == 0 else "medium"
                hits.append(hit)
        hits.sort(key=lambda h: -h["score"])
        return hits[:limit] if limit < len(hits) else hits

    def _ligand_search_csv_and_pointer(
        *, eid: str, inputs: dict[str, Any]
    ) -> tuple[str, dict[str, Any]]:
        """Build the results CSV text and its ``similarity_search_results`` row."""
        import csv
        import io

        from deeporigin.utils.constants import (
            LIGAND_SEARCH_DEFAULT_FINGERPRINT,
            LIGAND_SEARCH_DEFAULT_LIBRARIES,
            LIGAND_SEARCH_DEFAULT_LIMIT,
        )

        libraries = list(inputs.get("libraries") or LIGAND_SEARCH_DEFAULT_LIBRARIES)
        limit = int(inputs.get("limit", LIGAND_SEARCH_DEFAULT_LIMIT))
        hits = _synthesize_ligand_search_hits(inputs)

        # Ask for one more than the limit would allow to tell a truncated
        # result from one that exactly fills it.
        uncapped = _synthesize_ligand_search_hits({**inputs, "limit": 10**6})
        cap_hit = len(uncapped) > limit

        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=list(MOCK_LIGAND_SEARCH_CSV_COLUMNS))
        writer.writeheader()
        for i, hit in enumerate(hits, start=1):
            writer.writerow(
                {c: hit.get(c, "") for c in MOCK_LIGAND_SEARCH_CSV_COLUMNS}
                | {"row_id": i}
            )

        search_mode = (
            str(inputs.get("fingerprint") or LIGAND_SEARCH_DEFAULT_FINGERPRINT)
            if "enamine_real_synthons" in libraries
            else "ONEPOT"
        )
        pointer: dict[str, Any] = {
            "search_mode": search_mode,
            "csv_file_path": f"tool-runs/{eid}/results.csv",
            "row_count": len(hits),
            "cap_hit": cap_hit,
            "libraries": ",".join(libraries),
        }
        query_ligand_id = (inputs.get("query") or {}).get("ligand_id")
        if query_ligand_id:
            pointer["query_ligand_id"] = str(query_ligand_id)
        return buffer.getvalue(), pointer

    def _build_ligand_search_execution(
        *, org_key: str, tool_key: str, tool_version: str, body: dict[str, Any]
    ) -> dict[str, Any]:
        """Build a ``deeporigin.ligand-search`` execution DTO.

        Routes the way the tool does, whatever ``sync`` says (the platform
        ignores it): a search that includes ``enamine_real_synthons`` is queued,
        returned ``Running`` with no ``jobOutputs``, and completes after its mock
        duration by publishing one result row; any other search is direct,
        returned ``Completed`` with the tool's result summary body as
        ``jobOutputs``. Both write the results CSV into the mock file store.

        A query ``ligand_id`` of ``MOCK_LIGAND_SEARCH_FAIL_LIGAND_ID`` ends
        ``Failed``; ``MOCK_LIGAND_SEARCH_NO_POINTER_LIGAND_ID`` completes
        without naming a results file; a queued search with
        ``MOCK_LIGAND_SEARCH_STALL_LIGAND_ID`` never completes.

        Raises:
            HTTPException: 400 when ``limit`` is outside what
                ``_validate_ligand_search_limit`` accepts.
        """
        execution = _create_blocking_run_dto(
            org_key=org_key,
            tool_key=tool_key,
            tool_version=tool_version,
            body=body,
        )
        eid = execution["executionId"]
        inputs = body.get("inputs", {}) or {}
        _validate_ligand_search_limit(inputs)
        query_ligand_id = (inputs.get("query") or {}).get("ligand_id")

        if query_ligand_id == MOCK_LIGAND_SEARCH_FAIL_LIGAND_ID:
            execution["status"] = "Failed"
            execution["statusReason"] = MOCK_LIGAND_SEARCH_FAIL_REASON
            execution["jobOutputs"] = {}
            return execution

        libraries = list(inputs.get("libraries") or ["enamine_real_synthons"])
        queued = "enamine_real_synthons" in libraries
        no_pointer = query_ligand_id == MOCK_LIGAND_SEARCH_NO_POINTER_LIGAND_ID

        csv_text, pointer = _ligand_search_csv_and_pointer(eid=eid, inputs=inputs)
        file_storage[pointer["csv_file_path"]] = csv_text.encode("utf-8")

        if queued:
            if query_ligand_id == MOCK_LIGAND_SEARCH_STALL_LIGAND_ID:
                ligand_search_stalled.add(eid)
            execution["status"] = "Running"
            execution["completedAt"] = None
            execution["progressReport"] = json.dumps({"complete": 0})
            execution["jobOutputs"] = None
            ligand_search_pending_rows[eid] = None if no_pointer else pointer
            return execution

        if no_pointer:
            execution["jobOutputs"] = {}
            return execution
        # The tool's result summary, which the platform stores verbatim.
        execution["jobOutputs"] = {
            "results_csv": pointer["csv_file_path"],
            "results_meta": pointer["csv_file_path"].replace(
                "results.csv", "results.meta.json"
            ),
            "row_count": pointer["row_count"],
            "truncated": pointer["cap_hit"],
            "search_mode": pointer["search_mode"],
            "libraries": [
                {"library_id": lib, "hit_count": 0, "warning": None}
                for lib in libraries
            ],
            "query_ligand_id": pointer.get("query_ligand_id"),
        }
        return execution

    def _validate_ligand_search_limit(inputs: dict[str, Any]) -> None:
        """Reject a ``limit`` the ligand-search manifest rejects.

        The mock models a ceiling of 100,000 (1,000 when only Onepot is
        searched); it is not checked against a deployed tool, so this mock
        cannot show drift against one.
        """
        limit = inputs.get("limit", 1000)
        libraries = inputs.get("libraries") or ["enamine_real_synthons"]
        ceiling = 1000 if set(libraries) == {"onepot"} else 100_000
        if not isinstance(limit, int) or isinstance(limit, bool):
            raise HTTPException(status_code=400, detail="limit must be an integer")
        if not 1 <= limit <= ceiling:
            raise HTTPException(
                status_code=400,
                detail=f"limit must be between 1 and {ceiling}, got {limit}",
            )

    def _complete_queued_ligand_search(execution: dict[str, Any]) -> None:
        """Finish a queued ligand search: publish its result row, if it has one.

        A queued run never sets ``jobOutputs``; its one result row reaches
        result-explorer only once data platform has ingested it.
        """
        eid = str(execution["executionId"])
        pointer = ligand_search_pending_rows.pop(eid, None)
        if pointer is None:
            return
        _inject_result_explorer_records_from_outputs(
            tool_key="deeporigin.ligand-search",
            tool_version=str((execution.get("tool") or {}).get("version", "0.0.0")),
            execution_id=eid,
            job_outputs={"similarity_search_results": [pointer]},
            project_id=execution.get("projectId"),
        )
        _defer_results_until_ingested(execution)

    def _inject_result_explorer_records_from_outputs(
        *,
        tool_key: str,
        tool_version: str,
        execution_id: str,
        job_outputs: object,
        project_id: str | None = None,
    ) -> None:
        """Mirror tool ``jobOutputs`` into ``results`` (the result-explorer pool)."""
        if not isinstance(job_outputs, dict):
            return

        if tool_key == "deeporigin.protein-prep":
            protein_prep_output_types = {
                "protein": "preparedprotein",
                "poses": "pose",
                "pockets": "pocket",
            }
            for output_key, result_type in protein_prep_output_types.items():
                output_value = job_outputs.get(output_key)
                if output_value is None:
                    continue
                items = (
                    output_value if isinstance(output_value, list) else [output_value]
                )
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    data = dict(item)
                    record = {
                        "id": str(
                            data.get("id")
                            or ("08" + str(uuid.uuid4()).replace("-", "").upper()[:11])
                        ),
                        "tool_key": tool_key,
                        "tool_version": tool_version,
                        "result_type": result_type,
                        "data": data,
                        "compute_job_id": execution_id,
                    }
                    if project_id is not None:
                        record["project_id"] = project_id
                    results.append(record)
            return

        # Secondary pharma publishes a different result type per method, which
        # output_key_map's one-entry-per-tool shape cannot express. A ligand-ml
        # run carries no panel_poses, so this runs before the lookup below
        # returns early on the missing key.
        if tool_key == "deeporigin.secondary-pharma":
            predictions = job_outputs.get("ligand_ml_predictions")
            for item in predictions if isinstance(predictions, list) else []:
                if not isinstance(item, dict):
                    continue
                ml_record: dict[str, Any] = {
                    "id": "08" + str(uuid.uuid4()).replace("-", "").upper()[:11],
                    "tool_key": tool_key,
                    "tool_version": tool_version,
                    "result_type": "ligandmlprediction",
                    "data": dict(item),
                    "compute_job_id": execution_id,
                    "measured_at": datetime.now(timezone.utc).isoformat(),
                }
                if project_id is not None:
                    ml_record["project_id"] = project_id
                results.append(ml_record)

        output_key_map: dict[str, tuple[str, str]] = {
            "deeporigin.pocketfinder": ("pockets", "pocket"),
            "deeporigin.pocket-finder": ("pockets", "pocket"),
            "deeporigin.docking": ("poses", "pose"),
            "deeporigin.constrained-docking": ("poses", "pose"),
            "deeporigin.import-dataset": ("poses", "pose"),
            "deeporigin.system-prep": ("system", "preparedsystem"),
            "deeporigin.draco": ("do_patent_molecules", "dopatentmolecule"),
            "deeporigin.structure-report": (
                "structure_reports",
                "structurereport",
            ),
            "deeporigin.secondary-pharma": ("panel_poses", "panelpose"),
            "deeporigin.ligand-search": (
                "similarity_search_results",
                "similaritysearchresult",
            ),
        }

        entry = output_key_map.get(tool_key)
        if not entry:
            return

        output_key, result_type = entry
        output_value = job_outputs.get(output_key)
        if output_value is None:
            return

        items = output_value if isinstance(output_value, list) else [output_value]
        # For docking poses: mark the first pose per ligand as best_pose=True so
        # that the mock's top-level equality filter (best_pose == True) works.
        best_pose_seen: set[str] = set()
        for item in items:
            data = dict(item)
            extra: dict[str, Any] = {}
            if result_type == "pose":
                if "best_pose" not in data:
                    ligand_key = str(data.get("ligand_id") or "")
                    is_best = ligand_key not in best_pose_seen
                    data["best_pose"] = is_best
                    best_pose_seen.add(ligand_key)
                extra["best_pose"] = data["best_pose"]
            record = {
                "id": str(
                    data.get("id")
                    or ("08" + str(uuid.uuid4()).replace("-", "").upper()[:11])
                ),
                "tool_key": tool_key,
                "tool_version": tool_version,
                "result_type": result_type,
                "data": data,
                "compute_job_id": execution_id,
                "measured_at": datetime.now(timezone.utc).isoformat(),
                **extra,
            }
            if project_id is not None:
                record["project_id"] = project_id
            results.append(record)

        if tool_key == "deeporigin.constrained-docking":
            reference_pose = job_outputs.get("reference_pose")
            if isinstance(reference_pose, dict):
                ref_record: dict[str, Any] = {
                    "id": "08" + str(uuid.uuid4()).replace("-", "").upper()[:11],
                    "tool_key": tool_key,
                    "tool_version": tool_version,
                    "result_type": result_type,
                    "data": dict(reference_pose),
                    "compute_job_id": execution_id,
                }
                if project_id is not None:
                    ref_record["project_id"] = project_id
                results.append(ref_record)

    def _defer_results_until_ingested(execution: dict[str, Any]) -> None:
        """Hide a sync run's result rows until data platform reports them ingested.

        As on dev, a sync run returns as soon as the tool finishes, while its
        result rows land in data platform a moment later. The data-platform row
        reads ``DataIngesting`` once and ``Completed`` after that, and
        result-explorer hides the run's rows until a read has returned
        ``Completed``, so a caller that reads results without waiting finds none.
        """
        execution["dataPlatformStatus"] = "DataIngesting"
        execution["resultsHiddenUntilIngested"] = True

    def _serve_pose_files(rows: list[dict[str, Any]], *, source: Any) -> None:
        """Make every published pose downloadable, with the bytes of the fixture pose.

        Each row names a file of its own, so the mock has to serve each of them:
        the content is the one of the recorded pose the rows were built from.

        Args:
            rows: The published pose rows.
            source: The ``file_path`` of the recorded pose, if it has one.
        """
        if not isinstance(source, str):
            return
        fixture_file = fixtures_dir / "files" / source.lstrip("/")
        if not fixture_file.is_file():
            return
        content = fixture_file.read_bytes()
        for row in rows:
            path = row.get("file_path") if isinstance(row, dict) else None
            if isinstance(path, str):
                file_storage.setdefault(path, content)

    def _inject_docking_tool_execution_results(execution: dict[str, Any]) -> None:
        """Mirror docking fixture poses into ``results`` when an execution completes."""
        eid = execution.get("executionId")
        tool = execution.get("tool") or {}
        tkey = tool.get("key")
        tool_version = tool.get("version", "0.0.0")
        if not eid or tkey not in (
            "deeporigin.docking",
            "deeporigin.constrained-docking",
        ):
            return
        if any(r.get("compute_job_id") == eid for r in results):
            return

        fixture = copy.deepcopy(load_fixture("tool-runs/deeporigin.docking/run"))
        outputs = _legacy_outputs_to_job_outputs(fixture)
        if not isinstance(outputs, dict):
            return

        user_inputs = execution.get("userInputs", {})
        protein = (
            user_inputs.get("protein", {}) if isinstance(user_inputs, dict) else {}
        )
        protein_id = protein.get("id") if isinstance(protein, dict) else None
        ligand_id = None
        ligands_list = user_inputs.get("ligands") or []
        if (
            isinstance(ligands_list, list)
            and ligands_list
            and isinstance(ligands_list[0], dict)
        ):
            ligand_id = ligands_list[0].get("id")
        outputs = _replace_ids_in_outputs(
            outputs, protein_id=protein_id, ligand_id=ligand_id
        )
        if tkey == "deeporigin.constrained-docking":
            poses = outputs.get("poses")
            ligand_rows = (
                [row for row in ligands_list if isinstance(row, dict) and row.get("id")]
                if isinstance(ligands_list, list)
                else []
            )
            if isinstance(poses, list) and poses and ligand_rows:
                # Publish rows for the real ligands of the run, not the first
                # ligand's id on every row.
                outputs["poses"], failed = _constrained_docking_pose_rows(
                    ligand_rows=ligand_rows,
                    template=poses[0],
                    protein_id=protein_id,
                    effort=user_inputs.get("effort", 1),
                    execution_id=eid,
                )
                _serve_pose_files(outputs["poses"], source=poses[0].get("file_path"))
                if failed:
                    execution["status"] = "Failed"
                    execution["statusReason"] = {
                        "code": "ExecutionFailed",
                        "message": "injected fault: the run stopped part of the way",
                    }
                if eid in zero_pose_execution_ids:
                    outputs["poses"] = []
                    execution["status"] = "Failed"
                    execution["statusReason"] = {
                        "code": "ExecutionFailed",
                        "message": "injected fault: the run failed as a whole",
                    }
            elif isinstance(poses, list):
                for pose in poses:
                    if isinstance(pose, dict):
                        pose.setdefault("constrained", True)
                        pose.setdefault("effort", user_inputs.get("effort", 1))
                        pose.setdefault("best_pose", True)
            reference = (
                user_inputs.get("reference", {})
                if isinstance(user_inputs, dict)
                else {}
            )
            ref_pose = reference.get("pose", {}) if isinstance(reference, dict) else {}
            ref_ligand = (
                reference.get("ligand", {}) if isinstance(reference, dict) else {}
            )
            if isinstance(ref_pose, dict) and ref_pose.get("file_path"):
                reference_pose_output: dict[str, Any] = {
                    "file_path": ref_pose["file_path"],
                    "ligand_id": ref_ligand.get("id")
                    if isinstance(ref_ligand, dict)
                    else None,
                    "protein_id": protein_id,
                }
                ref_smiles = (
                    ref_ligand.get("smiles") if isinstance(ref_ligand, dict) else None
                )
                if ref_smiles:
                    reference_pose_output["smiles"] = ref_smiles
                outputs["reference_pose"] = reference_pose_output
        execution["jobOutputs"] = outputs
        _inject_result_explorer_records_from_outputs(
            tool_key=tkey,
            tool_version=tool_version,
            execution_id=eid,
            job_outputs=outputs,
        )

    def _inject_pocketfinder_tool_execution_results(
        execution: dict[str, Any],
    ) -> None:
        """Mirror pocket-finder fixture outputs into ``results`` for tool executions."""
        eid = execution.get("executionId")
        tool = execution.get("tool") or {}
        tkey = tool.get("key")
        tool_version = tool.get("version", "0.0.0")
        if not eid or tkey != "deeporigin.pocket-finder":
            return
        if any(r.get("compute_job_id") == eid for r in results):
            return

        fixture = copy.deepcopy(load_fixture("tool-runs/deeporigin.pocketfinder/run"))
        outputs = _legacy_outputs_to_job_outputs(fixture)
        if not isinstance(outputs, dict):
            return

        user_inputs = execution.get("userInputs", {})
        protein = (
            user_inputs.get("protein", {}) if isinstance(user_inputs, dict) else {}
        )
        protein_id = protein.get("id") if isinstance(protein, dict) else None
        pockets = outputs.get("pockets")
        if isinstance(pockets, list):
            for p in pockets:
                if isinstance(p, dict) and protein_id is not None:
                    p["protein_id"] = protein_id
        execution["jobOutputs"] = outputs
        _inject_result_explorer_records_from_outputs(
            tool_key=tkey,
            tool_version=tool_version,
            execution_id=eid,
            job_outputs=outputs,
        )

    def _inject_patent_tool_execution_results(execution: dict[str, Any]) -> None:
        """Mirror patent fixture outputs into ``results`` for tool executions."""
        eid = execution.get("executionId")
        tool = execution.get("tool") or {}
        tkey = tool.get("key")
        tool_version = tool.get("version", "0.0.0")
        if not eid or tkey != "deeporigin.draco":
            return
        if any(r.get("compute_job_id") == eid for r in results):
            return

        fixture = copy.deepcopy(load_fixture("tool-runs/deeporigin.draco/run"))
        outputs = _legacy_outputs_to_job_outputs(fixture)
        if not isinstance(outputs, dict):
            return

        execution["jobOutputs"] = outputs
        _inject_result_explorer_records_from_outputs(
            tool_key=tkey,
            tool_version=tool_version,
            execution_id=eid,
            job_outputs=outputs,
        )

    def _inject_sysprep_tool_execution_results(execution: dict[str, Any]) -> None:
        """Mirror system-prep fixture outputs into ``results`` for tool executions."""
        eid = execution.get("executionId")
        tool = execution.get("tool") or {}
        tkey = tool.get("key")
        tool_version = tool.get("version", "0.0.0")
        if not eid or tkey != "deeporigin.system-prep":
            return
        if any(r.get("compute_job_id") == eid for r in results):
            return

        user_inputs = execution.get("userInputs", {})
        if not isinstance(user_inputs, dict):
            user_inputs = {}
        fixture_name = "tool-runs/deeporigin.system-prep/run"
        if (
            user_inputs.get("ligand2") is not None
            or user_inputs.get("pose2") is not None
        ):
            fixture_name = "tool-runs/deeporigin.system-prep/run-rbfe"
        fixture = copy.deepcopy(load_fixture(fixture_name))
        outputs = _legacy_outputs_to_job_outputs(fixture)
        if not isinstance(outputs, dict):
            return

        protein = user_inputs.get("protein", {})
        protein_id = protein.get("id") if isinstance(protein, dict) else None
        ligand1 = user_inputs.get("ligand1") or {}
        ligand1_id = ligand1.get("id") if isinstance(ligand1, dict) else None
        ligand2 = user_inputs.get("ligand2") or {}
        ligand2_id = ligand2.get("id") if isinstance(ligand2, dict) else None
        pose1 = user_inputs.get("pose1") or {}
        pose1_id = pose1.get("id") if isinstance(pose1, dict) else None
        pose2 = user_inputs.get("pose2") or {}
        pose2_id = pose2.get("id") if isinstance(pose2, dict) else None
        system = outputs.get("system")
        if isinstance(system, dict):
            if protein_id is not None:
                system["protein_id"] = protein_id
            if ligand1_id is not None:
                system["ligand1_id"] = ligand1_id
            elif pose1_id is not None:
                system["ligand1_id"] = pose1_id
                system["pose1_id"] = pose1_id
                system["ligand1_pose_id"] = pose1_id
            if ligand2_id is not None:
                system["ligand2_id"] = ligand2_id
            elif pose2_id is not None:
                system["ligand2_id"] = pose2_id
                system["pose2_id"] = pose2_id
                system["ligand2_pose_id"] = pose2_id
        execution["jobOutputs"] = outputs
        _inject_result_explorer_records_from_outputs(
            tool_key=tkey,
            tool_version=tool_version,
            execution_id=eid,
            job_outputs=outputs,
        )

    def _apply_mock_pocket_metadata(
        pockets: list[Any],
        *,
        find_pockets: str | None,
        prepared_protein_id: str,
        selection: object,
    ) -> None:
        """Attach toolbox Pocket.origin metadata on mocked prepare pockets."""
        extract_component_id: str | None = None
        if isinstance(selection, dict):
            decisions = selection.get("decisions")
            if isinstance(decisions, dict):
                for component_id, decision in decisions.items():
                    if (
                        str(component_id).startswith("ligand:")
                        and str(decision) == "extract"
                    ):
                        extract_component_id = str(component_id)
                        break
        for pocket in pockets:
            if not isinstance(pocket, dict):
                continue
            if prepared_protein_id:
                pocket["protein_id"] = prepared_protein_id
            if find_pockets == "novel":
                pocket.setdefault("origin", "novel")
            elif find_pockets == "from-crystal-ligand":
                pocket["origin"] = "from-crystal-ligand"
                if extract_component_id:
                    pocket.setdefault("component_id", extract_component_id)
                    pocket.setdefault("ligand_name", extract_component_id)

    def _inject_mark_prepared_outputs(execution: dict[str, Any]) -> None:
        """PATCH an in-memory protein for protein-prep ``action: mark_prepared``."""
        eid = execution.get("executionId")
        user_inputs = execution.get("userInputs", {})
        protein_in = (
            user_inputs.get("protein") if isinstance(user_inputs, dict) else None
        )
        protein_id = protein_in.get("id") if isinstance(protein_in, dict) else None
        if not eid or not protein_id:
            execution["status"] = "Failed"
            execution["statusReason"] = {
                "message": "mark_prepared requires protein.id",
            }
            execution["jobOutputs"] = {}
            return
        record = proteins.get(str(protein_id))
        if record is None:
            execution["status"] = "Failed"
            execution["statusReason"] = {"message": f"Protein {protein_id!r} not found"}
            execution["jobOutputs"] = {}
            return
        already = record.get("state") == "prepared"
        if already:
            preparation = record.get("preparation")
            updated = False
        else:
            now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
            preparation = {
                "source": "mark_prepared",
                "marked_at": now,
                "execution_id": str(eid),
            }
            record["state"] = "prepared"
            record["preparation"] = preparation
            updated = True
        execution["jobOutputs"] = {
            "mark": {
                "id": str(protein_id),
                "state": "prepared",
                "updated": updated,
                "preparation": preparation,
            }
        }

    def _protein_prep_missing_crystal_residue(user_inputs: object) -> str | None:
        """Return a crystal ``ligand_id`` absent from the Selection, else ``None``.

        Mirrors the platform's ``SubmissionFailed`` when ``from-crystal-ligand``
        names a residue the structure does not contain. Residue names come from
        Selection ligand ids (``ligand:<resname>:<chain>:<resseq>``).
        """
        if not isinstance(user_inputs, dict):
            return None
        if user_inputs.get("action") != "prepare":
            return None
        if user_inputs.get("find_pockets") != "from-crystal-ligand":
            return None
        crystal = user_inputs.get("crystal_ligand")
        ligand_id = crystal.get("ligand_id") if isinstance(crystal, dict) else None
        if not ligand_id:
            return None
        selection = user_inputs.get("selection")
        decisions = (
            selection.get("decisions") if isinstance(selection, dict) else None
        ) or {}
        resnames = {
            str(component_id).split(":")[1]
            for component_id in decisions
            if str(component_id).startswith("ligand:")
            and len(str(component_id).split(":")) > 1
        }
        return None if str(ligand_id) in resnames else str(ligand_id)

    def _inject_protein_prep_tool_execution_results(
        execution: dict[str, Any],
    ) -> None:
        """Mirror protein-prep fixture outputs into ``results`` for tool executions."""
        eid = execution.get("executionId")
        tool = execution.get("tool") or {}
        tkey = tool.get("key")
        tool_version = tool.get("version", "0.0.0")
        if not eid or tkey != "deeporigin.protein-prep":
            return
        if any(r.get("compute_job_id") == eid for r in results):
            return

        user_inputs = execution.get("userInputs", {})
        action = user_inputs.get("action") if isinstance(user_inputs, dict) else None
        if action == "mark_prepared":
            _inject_mark_prepared_outputs(execution)
            return
        missing_residue = _protein_prep_missing_crystal_residue(user_inputs)
        if missing_residue is not None:
            execution["status"] = "Failed"
            execution["statusReason"] = {
                "code": "SubmissionFailed",
                "detail": {
                    "detail": (
                        f"no residue named {missing_residue!r} found in the "
                        "protein structure"
                    )
                },
            }
            execution["jobOutputs"] = {}
            return
        fixture_name = (
            "tool-runs/deeporigin.protein-prep/recommend"
            if action == "recommend"
            else "tool-runs/deeporigin.protein-prep/run"
        )
        fixture = copy.deepcopy(load_fixture(fixture_name))
        outputs = _legacy_outputs_to_job_outputs(fixture)
        if not isinstance(outputs, dict):
            return

        pdb_id = user_inputs.get("pdb_id") if isinstance(user_inputs, dict) else None
        protein_out = outputs.get("protein")
        if isinstance(protein_out, dict):
            registered = register_mock_prepared_protein(
                proteins,
                execution_id=str(eid),
                pdb_id=str(pdb_id) if pdb_id is not None else None,
            )
            protein_out["id"] = registered["protein_id"]
            protein_out.pop("protein_id", None)
            parent_id = (
                user_inputs.get("protein", {}).get("id")
                if isinstance(user_inputs, dict)
                and isinstance(user_inputs.get("protein"), dict)
                else None
            )
            if parent_id:
                protein_out["parent_id"] = str(parent_id)
            if pdb_id is not None:
                protein_out["pdb_id"] = pdb_id
            loops = (
                user_inputs.get("model_missing_loops")
                if isinstance(user_inputs, dict)
                else None
            )
            protein_out.setdefault(
                "model_missing_loops",
                True if loops is None else bool(loops),
            )
        prepared_protein_id = (
            str(protein_out.get("id"))
            if isinstance(protein_out, dict) and protein_out.get("id")
            else ""
        )
        poses = mock_crystal_poses_from_selection(
            ligands,
            execution_id=str(eid),
            prepared_protein_id=prepared_protein_id,
            selection=user_inputs.get("selection")
            if isinstance(user_inputs, dict)
            else None,
        )
        if poses:
            outputs["poses"] = poses
        find_pockets = (
            user_inputs.get("find_pockets") if isinstance(user_inputs, dict) else None
        )
        if find_pockets in {"novel", "from-crystal-ligand"}:
            pocket_fixture = copy.deepcopy(
                load_fixture("tool-runs/deeporigin.pocketfinder/run")
            )
            pocket_outputs = _legacy_outputs_to_job_outputs(pocket_fixture) or {}
            pockets = pocket_outputs.get("pockets") or []
            _apply_mock_pocket_metadata(
                pockets,
                find_pockets=find_pockets,
                prepared_protein_id=prepared_protein_id,
                selection=user_inputs.get("selection")
                if isinstance(user_inputs, dict)
                else None,
            )
            outputs["pockets"] = pockets
        execution["jobOutputs"] = outputs
        _inject_result_explorer_records_from_outputs(
            tool_key=tkey,
            tool_version=tool_version,
            execution_id=eid,
            job_outputs=outputs,
            project_id=execution.get("projectId"),
        )

    def _inject_rbfe_user_logs(execution_id: str) -> None:
        """Append captured RBFE user_logs rows scoped to *execution_id*."""
        fixture_path = fixtures_dir / "user_logs-rbfe-a5484958.json"
        if not fixture_path.is_file():
            return
        with open(fixture_path) as f:
            rows = json.load(f)
        if not isinstance(rows, list):
            return
        for row in rows:
            if not isinstance(row, dict):
                continue
            new_row = copy.deepcopy(row)
            row_id = "0AE" + str(uuid.uuid4()).replace("-", "").upper()[:11]
            new_row["id"] = row_id
            new_row["execution_id"] = execution_id
            user_logs[row_id] = new_row

    def _inject_rbfe_binding_nohup(execution_id: str) -> None:
        """Serve ``binding_nohup.out`` for dynamic RBFE execution ids."""
        template_path = fixtures_dir / RBFE_NOHUP_FIXTURE_PATH
        if not template_path.is_file():
            return
        remote_path = f"tool-runs/{execution_id}/workflow-mock/binding_nohup.out"
        file_storage[remote_path] = template_path.read_bytes()

    def _inject_rbfe_tool_execution_results(execution: dict[str, Any]) -> None:
        """Append RBFE result-explorer rows captured from a successful dev run."""
        eid = execution.get("executionId")
        tool = execution.get("tool") or {}
        tkey = tool.get("key")
        tool_version = tool.get("version", "0.0.0")
        if not eid or tkey != "deeporigin.rbfe":
            return
        if any(r.get("compute_job_id") == eid for r in results):
            return

        template = copy.deepcopy(
            load_fixture("tool-runs/deeporigin.rbfe/result-template")
        )
        template["compute_job_id"] = eid
        template["tool_key"] = tkey
        template["tool_version"] = tool_version
        template["id"] = "08" + str(uuid.uuid4()).replace("-", "").upper()[:11]

        user_inputs = execution.get("userInputs", {})
        if not isinstance(user_inputs, dict):
            user_inputs = {}
        data = template.get("data")
        if isinstance(data, dict):
            ps_list = user_inputs.get("prepared_systems") or []
            if isinstance(ps_list, list) and ps_list and isinstance(ps_list[0], dict):
                ps0 = ps_list[0]
                for key in (
                    "ligand1_id",
                    "ligand2_id",
                    "pose1_id",
                    "pose2_id",
                    "protein_id",
                ):
                    if ps0.get(key) is not None:
                        data[key] = ps0[key]
        if isinstance(data, dict) and "cycleclosureresults" not in data:
            data["cycleclosureresults"] = [
                {
                    "pose_id": data.get("pose1_id") or "pose-1",
                    "ligand_id": data.get("ligand1_id") or "lig-1",
                    "dG": -10.0,
                    "unit": "kcal/mol",
                },
            ]
        results.append(template)
        executions[eid] = execution
        _inject_rbfe_user_logs(str(eid))
        _inject_rbfe_binding_nohup(str(eid))

    # -- route handlers --------------------------------------------------------

    @router.get("/tools/health")
    def tools_health() -> dict[str, str]:
        """Health check for the tools service."""
        return {"status": "ok"}

    @router.get("/tools/protected/tools/definitions")
    def list_tools(request: Request) -> Any:
        """List tool definitions like tools-service after DDOS-8228.

        ``Accept: application/json;v=2.0`` answers ``{count, data}``, paged by
        ``page``/``pageSize`` and filtered by ``filter`` (``enabled`` only).
        Without it (v1) the answer is a bare array of the enabled versions.
        """
        tools = [
            {
                "key": "test-tool",
                "name": "Test Tool",
                "version": "1.0.0",
                "enabled": True,
                "inputs": {},
                "executors": [],
                "description": "Test tool description",
                "billingParser": {},
                "toolManifestVersion": "1.0.0",
            },
            {
                "key": "deeporigin.docking",
                "name": "Docking Tool",
                "version": "1.0.0",
                "enabled": True,
                "inputs": {},
                "executors": [],
                "description": "Docking tool description",
                "billingParser": {},
                "toolManifestVersion": "1.0.0",
            },
            {
                "key": "deeporigin.docking",
                "name": "Docking Tool",
                "version": "0.9.0",
                "enabled": False,
                "inputs": {},
                "executors": [],
                "description": "Docking tool description",
                "billingParser": {},
                "toolManifestVersion": "1.0.0",
            },
        ]
        query = request.query_params
        flt = json.loads(query["filter"]) if "filter" in query else {}
        if "application/json;v=2.0" not in request.headers.get("accept", ""):
            flt.setdefault("enabled", True)
            return [t for t in tools if t["enabled"] is flt["enabled"]]
        if "enabled" in flt:
            tools = [t for t in tools if t["enabled"] is flt["enabled"]]
        page = int(query.get("page", 0))
        page_size = int(query.get("pageSize", 100))
        return {
            "count": len(tools),
            "data": tools[page * page_size : (page + 1) * page_size],
        }

    @router.get("/tools/protected/tools/{tool_key}/definitions")
    def get_tool_by_key(tool_key: str) -> dict[str, Any]:
        """Get tool definitions by key."""
        if tool_key == "nonexistent-tool":
            return {"data": []}
        return {
            "data": [
                {
                    "key": tool_key,
                    "name": f"Tool {tool_key}",
                    "version": "1.0.0",
                }
            ]
        }

    @router.get("/tools/protected/tools/{tool_key}/{tool_version}/definitions")
    def get_tool_by_key_and_version(tool_key: str, tool_version: str) -> dict[str, Any]:
        """Get a single tool definition by key and version."""
        if tool_key == "nonexistent-tool":
            raise HTTPException(status_code=404, detail="Tool not found")
        enabled = tool_key != "disabled-tool"
        if tool_key == "deeporigin.admet-properties":
            return {
                "key": tool_key,
                "name": "deeporigin-admet-properties",
                "version": tool_version,
                "enabled": enabled,
                "toolManifestVersion": "1.0.0",
                "description": "Mock admet-properties tool definition",
                "inputs": {
                    "properties": {
                        "properties": {
                            "items": {
                                "enum": list(MOCK_ADMET_ENDPOINTS),
                                "type": "string",
                            },
                            "minItems": 1,
                            "type": "array",
                            "uniqueItems": True,
                        }
                    }
                },
            }
        if tool_key == "deeporigin.secondary-pharma":
            return {
                "key": tool_key,
                "name": "deeporigin-secondary-pharma",
                "version": tool_version,
                "enabled": enabled,
                "toolManifestVersion": "5",
                "description": "Mock secondary-pharma tool definition",
                "inputs": {
                    "properties": {
                        "uniprots": {
                            "items": {
                                "enum": [
                                    accession
                                    for accession, _, _ in MOCK_SECONDARY_PHARMA_PANEL
                                ],
                                "type": "string",
                            },
                            "type": "array",
                            "x-enum-display-names": {
                                accession: gene
                                for accession, gene, _ in MOCK_SECONDARY_PHARMA_PANEL
                            },
                        }
                    }
                },
            }
        if tool_key == "deeporigin.metabolism":
            return {
                "key": tool_key,
                "name": "deeporigin-metabolism",
                "version": tool_version,
                "enabled": enabled,
                "toolManifestVersion": "6",
                "description": "Mock metabolism tool definition",
                "inputs": {
                    "properties": {
                        "ligands": {
                            "type": "array",
                            "minItems": 1,
                        }
                    }
                },
            }
        return {
            "key": tool_key,
            "name": f"Tool {tool_key}",
            "version": tool_version,
            "inputs": {},
            "executors": [],
            "description": "Mock tool definition",
            "toolManifestVersion": "1.0.0",
            "enabled": enabled,
        }

    @router.get("/tools/{org_key}/clusters")
    async def list_clusters(org_key: str, request: Request) -> dict[str, Any]:
        """List clusters."""
        if org_key == "empty-org":
            return {
                "data": [],
                "pagination": {"count": 0},
            }
        return {
            "data": [
                {
                    "id": "cluster-dev-1",
                    "hostname": "dev-cluster.example.com",
                    "name": "Dev Cluster",
                },
                {
                    "id": "cluster-prod-1",
                    "hostname": "prod-cluster.example.com",
                    "name": "Prod Cluster",
                },
            ],
            "pagination": {"count": 2},
        }

    @router.get("/tools/{org_key}/tools/executions")
    def list_executions(
        org_key: str,
        page: int = 0,
        pageSize: int = 100,
        limit: int = 100,
        filter: str | None = None,
    ) -> dict[str, Any]:
        """List tool executions."""
        filter_dict = None
        requested_tool_key = None
        requested_statuses = None
        project_id_filter_set = False
        project_id_filter_value: str | None = None

        if filter:
            filter_dict = json.loads(filter)
            if "tool" in filter_dict:
                tool_filter = filter_dict["tool"]
                if (
                    "toolManifest" in tool_filter
                    and "key" in tool_filter["toolManifest"]
                ):
                    requested_tool_key = tool_filter["toolManifest"]["key"]
                elif "key" in tool_filter:
                    requested_tool_key = tool_filter["key"]

            if "status" in filter_dict:
                status_filter = filter_dict["status"]
                if "$in" in status_filter:
                    requested_statuses = status_filter["$in"]

            if "projectId" in filter_dict:
                project_id_filter_set = True
                project_id_filter_value = filter_dict["projectId"]

        created_after_gt: str | None = None
        if filter_dict and "createdAt" in filter_dict:
            ca_filter = filter_dict["createdAt"]
            if isinstance(ca_filter, dict) and ca_filter.get("$gt") is not None:
                created_after_gt = str(ca_filter["$gt"])

        all_executions = list(executions.values())

        filtered_executions = [
            exec for exec in all_executions if exec.get("orgKey") == org_key
        ]

        if requested_tool_key:
            filtered_executions = [
                exec
                for exec in filtered_executions
                if exec.get("tool", {}).get("key") == requested_tool_key
            ]

        if requested_statuses:
            filtered_executions = [
                exec
                for exec in filtered_executions
                if exec.get("status") in requested_statuses
            ]

        if project_id_filter_set:
            if project_id_filter_value is None:
                filtered_executions = [
                    exec
                    for exec in filtered_executions
                    if exec.get("projectId") is None
                ]
            else:
                filtered_executions = [
                    exec
                    for exec in filtered_executions
                    if exec.get("projectId") == project_id_filter_value
                ]

        if filter_dict and "session" in filter_dict:
            # Exact, as on the platform: an execution created without a session
            # is not returned for a session filter.
            session_filter_value = filter_dict["session"]
            filtered_executions = [
                exec
                for exec in filtered_executions
                if exec.get("session") == session_filter_value
            ]

        if MOCK_FAULTS.listing_hidden_name_parts:
            hidden = MOCK_FAULTS.listing_hidden_name_parts
            filtered_executions = [
                exec
                for exec in filtered_executions
                if not any(part in str(exec.get("name", "")) for part in hidden)
            ]

        if filter_dict and "correlationId" in filter_dict:
            correlation_filter_value = filter_dict["correlationId"]
            filtered_executions = [
                exec
                for exec in filtered_executions
                if exec.get("correlationId") == correlation_filter_value
            ]

        if created_after_gt is not None:

            def _parse_created_at(value: str) -> datetime:
                normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
                parsed = datetime.fromisoformat(normalized)
                if parsed.tzinfo is None:
                    parsed = parsed.replace(tzinfo=timezone.utc)
                return parsed.astimezone(timezone.utc)

            threshold = _parse_created_at(created_after_gt)
            filtered_executions = [
                exec
                for exec in filtered_executions
                if exec.get("createdAt")
                and _parse_created_at(str(exec["createdAt"])) > threshold
            ]

        if filter_dict and "metadata" in filter_dict:
            metadata_filter = filter_dict["metadata"]
            if metadata_filter.get("$exists") is True:
                filtered_executions = [
                    exec
                    for exec in filtered_executions
                    if exec.get("metadata") is not None
                ]

        filtered_executions.sort(key=lambda x: x.get("createdAt", ""), reverse=True)

        page_size = pageSize if pageSize else limit
        start_idx = page * page_size
        end_idx = start_idx + page_size
        paginated_executions = filtered_executions[start_idx:end_idx]

        normalized_executions = [
            _normalize_execution(exec.copy()) for exec in paginated_executions
        ]

        return {
            "count": len(filtered_executions),
            "data": normalized_executions,
        }

    @router.get("/tools/{org_key}/tools/executions/{execution_id}")
    def get_execution(org_key: str, execution_id: str) -> dict[str, Any]:
        """Get execution by ID."""
        if execution_id not in executions:
            raise HTTPException(
                status_code=404, detail=f"Execution {execution_id} not found"
            )

        execution = executions[execution_id].copy()
        if execution_id in execution_start_times:
            start_time = execution_start_times[execution_id]
            execution["startedAt"] = (
                start_time.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
            )
            now = datetime.now(timezone.utc)
            execution["updatedAt"] = now.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"

        tool_key = execution.get("tool", {}).get("key")
        if tool_key:
            progress_report = _get_progress_report(execution, tool_key)
            execution["progressReport"] = progress_report

        executions[execution_id] = execution

        return _normalize_execution(execution)

    @router.patch("/tools/{org_key}/tools/executions/{execution_id}:cancel")
    def cancel_execution(org_key: str, execution_id: str) -> dict[str, Any]:
        """Cancel an execution."""
        if execution_id not in executions:
            raise HTTPException(
                status_code=404, detail=f"Execution {execution_id} not found"
            )

        execution = executions[execution_id]
        execution["status"] = "Cancelled"

        now = datetime.now(timezone.utc)
        execution["updatedAt"] = now.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"

        executions[execution_id] = execution

        return _normalize_execution(execution.copy())

    def _docking_confirm_fault_or_refusal(
        execution: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Apply the confirm rules that are particular to constrained docking.

        A confirm acts only on an execution that is still ``Quoted``, so a
        second confirm of the same execution is refused. Whether the real
        platform refuses it too is assumed, not verified. The
        mock reads the status and then changes it without a lock, so two
        confirms that arrive at the very same moment could both pass. The
        faults ``docking_confirm_status_once`` and
        ``docking_confirm_noop_once`` come first.

        Args:
            execution: The stored execution being confirmed.

        Returns:
            The response to send when the confirm does not go on (a no-op
            confirm answers 200 with the execution unchanged), or ``None`` when
            it goes on.

        Raises:
            HTTPException: With the status of ``docking_confirm_status_once``
                (once), or 409 when the execution is not ``Quoted``.
        """
        status = MOCK_FAULTS.docking_confirm_status_once
        if status is not None:
            MOCK_FAULTS.docking_confirm_status_once = None
            raise HTTPException(status_code=status, detail="injected fault")
        if MOCK_FAULTS.docking_confirm_noop_once:
            MOCK_FAULTS.docking_confirm_noop_once = False
            return _normalize_execution(execution.copy())
        if execution.get("status") != "Quoted":
            raise HTTPException(
                status_code=_HTTP_CONFLICT,
                detail="the execution is not quoted",
            )
        return None

    @router.patch("/tools/{org_key}/tools/executions/{execution_id}:confirm")
    def confirm_execution(org_key: str, execution_id: str) -> dict[str, Any]:
        """Confirm an execution."""
        if execution_id not in executions:
            raise HTTPException(
                status_code=404, detail=f"Execution {execution_id} not found"
            )

        execution = executions[execution_id]
        tool_key = (execution.get("tool") or {}).get("key")
        if tool_key == _CONSTRAINED_DOCKING_TOOL_KEY:
            early = _docking_confirm_fault_or_refusal(execution)
            if early is not None:
                return early
        if org_key in confirmation_rejections:
            execution["status"] = "InsufficientFunds"
            execution["statusReason"] = copy.deepcopy(confirmation_rejections[org_key])
            return _normalize_execution(execution.copy())

        execution["status"] = "Running"

        now = datetime.now(timezone.utc)
        execution_start_times[execution_id] = now
        execution["startedAt"] = now.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
        execution["updatedAt"] = now.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"

        tool_key = (execution.get("tool") or {}).get("key")
        if tool_key == "deeporigin.protein-prep":
            execution["status"] = "Completed"
            execution["completedAt"] = execution["updatedAt"]
            _inject_protein_prep_tool_execution_results(execution)

        executions[execution_id] = execution

        return _normalize_execution(execution.copy())

    def _create_bulk_docking_quote(
        *,
        org_key: str,
        tool_key: str,
        tool_version: str,
        body: dict[str, Any],
    ) -> dict[str, Any]:
        """Build a Quoted execution DTO for bulk-docking from the captured fixture.

        Loads the reference quote fixture (1 ligand) and scales the
        quotation quantities and totals by the number of ligands in the
        request payload.

        Args:
            org_key: Organisation key from the URL path.
            tool_key: Tool key (``deeporigin.bulk-docking``).
            tool_version: Tool version from the URL path.
            body: Raw POST body.

        Returns:
            A complete execution DTO with ``status="Quoted"`` and a
            correctly-scaled ``quotationResult``.
        """
        fixture = copy.deepcopy(load_fixture("tool-runs/deeporigin.bulk-docking/quote"))

        inputs = body.get("inputs", {})
        num_ligands = len(inputs.get("ligands", []))
        if num_ligands < 1:
            num_ligands = 1

        now = datetime.now(timezone.utc)
        timestamp = now.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"

        fixture["executionId"] = MOCK_BULK_DOCKING_EXECUTION_ID
        fixture["createdAt"] = timestamp
        fixture["updatedAt"] = timestamp
        fixture["resourceId"] = _generate_resource_id()
        fixture["orgKey"] = org_key
        fixture["userInputs"] = inputs
        fixture["userOutputs"] = body.get("outputs", {})
        fixture["metadata"] = body.get("metadata", {})
        fixture["approveAmount"] = 0
        fixture["tool"] = {"key": tool_key, "version": tool_version}

        quotation = fixture.get("quotationResult", {})
        for sq in quotation.get("successfulQuotations", []):
            price_each = sq.get("priceEach", 0)
            sq["qty"] = num_ligands
            sq["priceTotal"] = round(price_each * num_ligands, 6)
            for pr in sq.get("pricingRecords", []):
                pr["qty"] = num_ligands
                pr["totalPrice"] = round(pr.get("priceEach", 0) * num_ligands, 6)

        for field in ("startedAt", "completedAt"):
            fixture.setdefault(field, None)

        return fixture

    async def _run_tool(
        org_key: str, tool_key: str, tool_version: str, request: Request
    ) -> dict[str, Any]:
        """Run a tool and return its execution DTO (see :func:`run_tool`)."""
        body = await request.json()

        approve_amount = body.get("approveAmount", 0)
        if approve_amount is None:
            approve_amount = 0

        inputs = body.get("inputs", {}) or {}
        n_lig = len(inputs.get("ligands") or [])
        # Explicit approveAmount <= 0 means quote-only (SDK uses -1 after
        # DDOS-7765; 0 kept for older callers/fixtures).
        quote_only = (
            "approveAmount" in body
            and body.get("approveAmount") is not None
            and body.get("approveAmount") <= 0
        )
        # docking and pocket-finder declare ``sync`` inside ``inputs`` (matches
        # the toolbox tool-definitions and how the platform estimator reads it).
        if (
            tool_key == "deeporigin.docking"
            and inputs.get("sync") is True
            and n_lig == 1
            and not quote_only
        ):
            execution = _create_blocking_run_dto(
                org_key=org_key,
                tool_key=tool_key,
                tool_version=tool_version,
                body=body,
            )
            eid = execution["executionId"]
            executions[eid] = execution
            _inject_docking_tool_execution_results(execution)
            _defer_results_until_ingested(execution)
            return _normalize_execution(execution)
        if (
            tool_key == "deeporigin.constrained-docking"
            and inputs.get("sync") is True
            and n_lig == 1
            and not quote_only
        ):
            execution = _create_blocking_run_dto(
                org_key=org_key,
                tool_key=tool_key,
                tool_version=tool_version,
                body=body,
            )
            eid = execution["executionId"]
            executions[eid] = execution
            _inject_docking_tool_execution_results(execution)
            _defer_results_until_ingested(execution)
            return _normalize_execution(execution)
        if (
            tool_key == "deeporigin.pocket-finder"
            and inputs.get("sync") is True
            and not quote_only
        ):
            execution = _create_blocking_run_dto(
                org_key=org_key,
                tool_key=tool_key,
                tool_version=tool_version,
                body=body,
            )
            eid = execution["executionId"]
            executions[eid] = execution
            _inject_pocketfinder_tool_execution_results(execution)
            _defer_results_until_ingested(execution)
            return _normalize_execution(execution)
        if tool_key == "deeporigin.system-prep" and body.get("sync") is True:
            execution = _create_blocking_run_dto(
                org_key=org_key,
                tool_key=tool_key,
                tool_version=tool_version,
                body=body,
            )
            eid = execution["executionId"]
            executions[eid] = execution
            _inject_sysprep_tool_execution_results(execution)
            return _normalize_execution(execution)
        if tool_key == "deeporigin.protein-prep" and not quote_only:
            execution = _create_blocking_run_dto(
                org_key=org_key,
                tool_key=tool_key,
                tool_version=tool_version,
                body=body,
            )
            eid = execution["executionId"]
            executions[eid] = execution
            _inject_protein_prep_tool_execution_results(execution)
            return _normalize_execution(execution)
        if tool_key == "deeporigin.konnektor":
            if quote_only:
                execution = _create_execution_dto(
                    tool_key=tool_key,
                    tool_version=tool_version,
                    org_key=org_key,
                    body=body,
                )
                executions[execution["executionId"]] = execution
                return _normalize_execution(execution)
            if body.get("sync") is True:
                execution = _create_blocking_run_dto(
                    org_key=org_key,
                    tool_key=tool_key,
                    tool_version=tool_version,
                    body=body,
                )
                inputs = body.get("inputs", {}) or {}
                network_type = str(inputs.get("network_type") or "mst")
                names = [
                    str(row["id"])
                    for row in inputs.get("poses") or []
                    if isinstance(row, dict) and row.get("id")
                ]
                edges = _konnektor_edges(names, network_type=network_type)
                eid = execution["executionId"]
                is_connected = len(names) <= 1 or len(edges) >= len(names) - 1
                html_path = f"tool-runs/{eid}/network.html"
                file_storage[html_path] = b"<html><body>Konnektor network</body></html>"
                execution["jobOutputs"] = {
                    "ligand_network": {
                        "edges": edges,
                        "is_connected": is_connected,
                        "network_file": f"tool-runs/{eid}/network.json",
                        "network_html_file": html_path,
                    },
                }
                executions[execution["executionId"]] = execution
                return _normalize_execution(execution)
        if tool_key == "deeporigin.structure-report":
            if quote_only:
                execution = _create_execution_dto(
                    tool_key=tool_key,
                    tool_version=tool_version,
                    org_key=org_key,
                    body=body,
                )
                executions[execution["executionId"]] = execution
                return _normalize_execution(execution)
            if body.get("sync") is True:
                execution = _create_blocking_run_dto(
                    org_key=org_key,
                    tool_key=tool_key,
                    tool_version=tool_version,
                    body=body,
                )
                inputs = body.get("inputs", {}) or {}
                protein_in = inputs.get("protein")
                pdb_raw = inputs.get("pdb_id")
                pdb_id = (
                    str(pdb_raw).upper()
                    if isinstance(pdb_raw, str) and pdb_raw.strip()
                    else None
                )
                protein_id = None
                has_file = False
                if isinstance(protein_in, dict):
                    has_file = bool(protein_in.get("file_path"))
                    if protein_in.get("id") is not None:
                        protein_id = str(protein_in["id"])
                execution["jobOutputs"] = {
                    "structure_reports": [
                        _synthesize_structure_report_row(
                            pdb_id=pdb_id,
                            protein_id=protein_id,
                            has_file=has_file,
                        )
                    ]
                }
                eid = execution["executionId"]
                executions[eid] = execution
                _inject_result_explorer_records_from_outputs(
                    tool_key=tool_key,
                    tool_version=tool_version,
                    execution_id=eid,
                    job_outputs=execution.get("jobOutputs"),
                )
                return _normalize_execution(execution)
        if tool_key == "deeporigin.uniprot-discovery":
            if quote_only:
                execution = _create_execution_dto(
                    tool_key=tool_key,
                    tool_version=tool_version,
                    org_key=org_key,
                    body=body,
                )
                executions[execution["executionId"]] = execution
                return _normalize_execution(execution)
            if body.get("sync") is True:
                execution = _create_blocking_run_dto(
                    org_key=org_key,
                    tool_key=tool_key,
                    tool_version=tool_version,
                    body=body,
                )
                inputs = body.get("inputs", {}) or {}
                accession_raw = inputs.get("uniprot_accession")
                accession = (
                    str(accession_raw).strip() if isinstance(accession_raw, str) else ""
                )
                execution["jobOutputs"] = _synthesize_uniprot_discovery_outputs(
                    accession
                )
                eid = execution["executionId"]
                executions[eid] = execution
                return _normalize_execution(execution)
        if tool_key == "deeporigin.ligand-search":
            # No quote branch: the platform runs a ligand search as soon as it
            # is submitted, whatever approveAmount says, so it never parks as
            # Quoted.
            execution = _build_ligand_search_execution(
                org_key=org_key,
                tool_key=tool_key,
                tool_version=tool_version,
                body=body,
            )
            eid = execution["executionId"]
            executions[eid] = execution
            if execution["status"] == "Running" and eid not in ligand_search_stalled:
                execution_start_times[eid] = datetime.now(timezone.utc)
            return _normalize_execution(execution)
        if tool_key == "deeporigin.enumerator" and body.get("sync") is True:
            execution = _build_enumerator_execution(
                org_key=org_key,
                tool_key=tool_key,
                tool_version=tool_version,
                body=body,
            )
            executions[execution["executionId"]] = execution
            return _normalize_execution(execution)
        if tool_key == "deeporigin.import-dataset" and "result_lane" in (
            body.get("inputs") or {}
        ):
            # import-dataset's input schema has ``additionalProperties: false``;
            # ``result_lane`` was added in IMPORT_DATASET_RESULT_LANE_MIN_VERSION.
            # A partial pin runs the newest release in its line (``"4"`` is the
            # latest 4.x), so it is compared on the segments it names.
            try:
                pinned = Version(tool_version).release
                minimum = Version(IMPORT_DATASET_RESULT_LANE_MIN_VERSION).release
                accepts_lane = pinned >= minimum[: len(pinned)]
            except InvalidVersion:
                accepts_lane = False
            if not accepts_lane:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"import-dataset {tool_version} does not accept input "
                        "'result_lane'"
                    ),
                )
        if tool_key == "deeporigin.import-dataset" and body.get("sync") is True:
            execution = _build_pose_registration_execution(
                org_key=org_key,
                tool_key=tool_key,
                tool_version=tool_version,
                body=body,
            )
            eid = execution["executionId"]
            executions[eid] = execution
            job_outputs = execution.get("jobOutputs")
            rejected = rejected_pose_record_indexes.pop(str(eid), set())
            if rejected and isinstance(job_outputs, dict):
                job_outputs = {
                    **job_outputs,
                    "poses": [
                        row
                        for row in job_outputs.get("poses") or []
                        if row.get("record_index") not in rejected
                    ],
                }
            _inject_result_explorer_records_from_outputs(
                tool_key=tool_key,
                tool_version=tool_version,
                execution_id=eid,
                job_outputs=job_outputs,
            )
            return _normalize_execution(execution)
        if tool_key == "deeporigin.import-dataset" and body.get("sync") is not True:
            inputs = body.get("inputs") or {}
            if inputs.get("csv_path"):
                execution = _build_import_dataset_workflow_csv_execution(
                    org_key=org_key,
                    tool_key=tool_key,
                    tool_version=tool_version,
                    body=body,
                )
                eid = execution["executionId"]
                executions[eid] = execution
                execution_start_times[eid] = datetime.now(timezone.utc)
                if _is_protein_csv_import(inputs):
                    _ingest_import_dataset_protein_csv(execution)
                return _normalize_execution(execution)
        if tool_key == "deeporigin.mol-props-protonation":
            execution = _build_protonation_execution(
                org_key=org_key,
                tool_key=tool_key,
                tool_version=tool_version,
                body=body,
            )
            executions[execution["executionId"]] = execution
            return _normalize_execution(execution)
        if tool_key == "deeporigin.admet-properties":
            inputs = body.get("inputs") or {}
            n_ligands = len(inputs.get("ligands") or [])
            has_file = bool(inputs.get("ligands_file"))
            has_project = isinstance(inputs.get("project"), dict) and (
                inputs.get("project") or {}
            ).get("id")
            sync_inline = (
                body.get("sync") is True
                and not has_file
                and not has_project
                and n_ligands <= INLINE_LIGAND_CAP
            )
            if sync_inline:
                execution = _build_admet_properties_execution(
                    org_key=org_key,
                    tool_key=tool_key,
                    tool_version=tool_version,
                    body=body,
                )
                if quote_only:
                    execution["status"] = "Quoted"
                    execution["jobOutputs"] = None
                    execution["approveAmount"] = body.get("approveAmount")
                    execution["startedAt"] = None
                    execution["completedAt"] = None
                    execution["progressReport"] = None
                    quoted = _build_admet_properties_execution(
                        org_key=org_key,
                        tool_key=tool_key,
                        tool_version=tool_version,
                        body=body,
                    )
                    execution["quotationResult"] = quoted.get("quotationResult")
                else:
                    # Production indexes inline-run predictions too.
                    _inject_admet_result_explorer_records(
                        tool_key=tool_key,
                        tool_version=tool_version,
                        execution_id=execution["executionId"],
                        job_outputs=execution["jobOutputs"],
                    )
                executions[execution["executionId"]] = execution
                return _normalize_execution(execution)
            execution = _build_admet_async_execution(
                org_key=org_key,
                tool_key=tool_key,
                tool_version=tool_version,
                body=body,
            )
            if quote_only:
                execution["status"] = "Quoted"
                execution["jobOutputs"] = None
                execution["approveAmount"] = body.get("approveAmount")
                execution["startedAt"] = None
                execution["completedAt"] = None
                execution["progressReport"] = None
                quoted = _build_admet_properties_execution(
                    org_key=org_key,
                    tool_key=tool_key,
                    tool_version=tool_version,
                    body={**body, "sync": True},
                )
                execution["quotationResult"] = quoted.get("quotationResult")
            eid = execution["executionId"]
            executions[eid] = execution
            if not quote_only:
                execution_start_times[eid] = datetime.now(timezone.utc)
            return _normalize_execution(execution)
        if tool_key == "deeporigin.secondary-pharma" and inputs.get("methods") == [
            "ligand-ml"
        ]:
            execution = _build_secondary_pharma_ligand_ml_execution(
                org_key=org_key,
                tool_key=tool_key,
                tool_version=tool_version,
                body=body,
            )
            # No quote branch: the tool is registered with billingCode __SKIP,
            # and the create handler runs a skipped-billing submission straight
            # away whatever approveAmount says, so it never parks as Quoted.
            executions[execution["executionId"]] = execution
            # As on dev, a served run's rows also reach result-explorer, so
            # fetch_results() can read them back across executions.
            _inject_result_explorer_records_from_outputs(
                tool_key=tool_key,
                tool_version=tool_version,
                execution_id=execution["executionId"],
                job_outputs=execution.get("jobOutputs"),
            )
            _defer_results_until_ingested(execution)
            return _normalize_execution(execution)
        if tool_key == "deeporigin.secondary-pharma" and inputs.get("methods") == [
            "docking"
        ]:
            execution = _build_secondary_pharma_docking_execution(
                org_key=org_key,
                tool_key=tool_key,
                tool_version=tool_version,
                body=body,
            )
            eid = execution["executionId"]
            executions[eid] = execution
            execution_start_times[eid] = datetime.now(timezone.utc)
            return _normalize_execution(execution)
        if tool_key == "deeporigin.metabolism":
            n_ligands = len((body.get("inputs") or {}).get("ligands") or [])
            # Sync small batches complete in one POST; async or large batches poll.
            if (
                body.get("sync") is True
                and n_ligands < METABOLISM_WORKFLOW_LIGAND_THRESHOLD
            ):
                execution = _build_metabolism_execution(
                    org_key=org_key,
                    tool_key=tool_key,
                    tool_version=tool_version,
                    body=body,
                )
                executions[execution["executionId"]] = execution
                return _normalize_execution(execution)
            execution = _build_metabolism_async_execution(
                org_key=org_key,
                tool_key=tool_key,
                tool_version=tool_version,
                body=body,
            )
            eid = execution["executionId"]
            executions[eid] = execution
            execution_start_times[eid] = datetime.now(timezone.utc)
            return _normalize_execution(execution)
        if tool_key == "deeporigin.mol-props-combined":
            execution = _build_combined_molprops_execution(
                org_key=org_key,
                tool_key=tool_key,
                tool_version=tool_version,
                body=body,
            )
            if quote_only:
                execution["status"] = "Quoted"
                execution["jobOutputs"] = None
                execution["approveAmount"] = body.get("approveAmount")
                execution["startedAt"] = None
                execution["completedAt"] = None
                execution["progressReport"] = None
            executions[execution["executionId"]] = execution
            return _normalize_execution(execution)
        if tool_key.startswith("deeporigin.mol-props-"):
            execution = _build_molprops_execution(
                org_key=org_key,
                tool_key=tool_key,
                tool_version=tool_version,
                body=body,
            )
            executions[execution["executionId"]] = execution
            return _normalize_execution(execution)
        if tool_key == "deeporigin.bulk-docking" and approve_amount <= 0:
            execution = _create_bulk_docking_quote(
                org_key=org_key,
                tool_key=tool_key,
                tool_version=tool_version,
                body=body,
            )
        else:
            execution = _create_execution_dto(
                tool_key=tool_key,
                tool_version=tool_version,
                org_key=org_key,
                body=body,
            )

        execution_id = execution["executionId"]
        if tool_key == "deeporigin.bulk-docking":
            # New quote replaces any prior run; drop stale confirm/start times.
            execution_start_times.pop(execution_id, None)
        executions[execution_id] = execution

        return _normalize_execution(execution)

    @router.post("/tools/{org_key}/tools/{tool_key}/{tool_version}/executions")
    async def run_tool(
        org_key: str, tool_key: str, tool_version: str, request: Request
    ) -> dict[str, Any]:
        """Run a tool, storing its correlation id and session on the execution.

        Like tools-service, the execution keeps the ``x-correlation-id`` header
        as ``correlationId`` and the body's ``session``; the SDK finds a create
        whose response was lost by both. Stamped here, once, because
        ``_run_tool`` returns from many branches.
        """
        body = await request.json()
        is_docking_create = _is_async_docking_create(tool_key, body)
        if is_docking_create:
            _raise_docking_create_too_large(body)
        result = await _run_tool(org_key, tool_key, tool_version, request)
        identity = {
            "correlationId": request.headers.get("x-correlation-id"),
            "session": body.get("session"),
        }
        identity = {key: value for key, value in identity.items() if value}
        stored = executions.get(result.get("executionId"))
        if stored is not None:
            stored.update(identity)
        result.update(identity)
        if (
            is_docking_create
            and stored is not None
            and not _reject_docking_create(stored, result, body)
        ):
            _apply_docking_create_faults(result["executionId"])
        return result

    def _apply_docking_create_faults(execution_id: str) -> None:
        """Apply the faults that act after a constrained docking execution is stored.

        Args:
            execution_id: The execution that was just created.

        Raises:
            HTTPException: With status 504 when ``docking_create_timeout_once``
                is set (once): the execution exists but its response is lost.
        """
        if MOCK_FAULTS.docking_zero_pose_fail > 0:
            MOCK_FAULTS.docking_zero_pose_fail -= 1
            zero_pose_execution_ids.add(execution_id)
        if MOCK_FAULTS.docking_create_timeout_once:
            MOCK_FAULTS.docking_create_timeout_once = False
            raise HTTPException(
                status_code=_HTTP_GATEWAY_TIMEOUT,
                detail="injected fault: timeout",
            )

    return router
