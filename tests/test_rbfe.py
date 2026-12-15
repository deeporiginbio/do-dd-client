"""Unit tests for :mod:`deeporigin.drug_discovery.rbfe`."""

from __future__ import annotations

from unittest.mock import MagicMock

import pandas as pd
import pytest

from deeporigin.drug_discovery.execution import Execution
from deeporigin.drug_discovery.rbfe import (
    RBFE,
    RBFEParams,
    _cycle_closure_results_dataframe,
    _ligand_from_pair_input,
    _pose_from_pair_input,
    _rbfe_results_dataframe,
)
from deeporigin.drug_discovery.structures.ligand import Ligand
from deeporigin.drug_discovery.structures.pose import Pose
from deeporigin.drug_discovery.structures.prepared_system import PreparedSystem
from deeporigin.drug_discovery.structures.protein import Protein
from deeporigin.exceptions import DeepOriginException
from deeporigin.platform.client import DeepOriginClient
from deeporigin.platform.constants import TOOL_KEYS_AND_VERSIONS


def test_ligand_from_pair_input_uses_remote_file_without_id(
    client: DeepOriginClient,
    brd_ligand: Ligand,
) -> None:
    """File-only pair refs rehydrate via Ligand.from_remote_file."""
    remote = brd_ligand.remote_path
    assert remote is not None

    ligand = _ligand_from_pair_input({"file_path": remote}, client=client)

    assert ligand.remote_path == remote
    assert ligand.smiles == brd_ligand.smiles


def test_pose_from_pair_input_rehydrates_pose_ref() -> None:
    """_pose_from_pair_input rebuilds Pose kwargs from RBFE pair payloads."""
    pose = _pose_from_pair_input(
        {
            "id": "pose-2",
            "file_path": "testing/l2.sdf",
            "ligand_id": "lig-2",
            "name": "pose b",
            "smiles": "CCN",
            "protein_id": "prot-1",
        }
    )
    assert pose.id == "pose-2"
    assert pose.remote_path == "testing/l2.sdf"
    assert pose.ligand_id == "lig-2"
    assert pose.name == "pose b"


def test_pose_from_pair_input_requires_id_or_file_path() -> None:
    """_pose_from_pair_input rejects empty pose references."""
    with pytest.raises(ValueError, match="id.*file_path"):
        _pose_from_pair_input({})


def test_rbfe_from_dto_rehydrates_pose_pairs(client: DeepOriginClient) -> None:
    """from_dto restores explicit pose1/pose2 pairs for combined RBFE runs."""
    fake_dto = {
        "executionId": "exec-pairs",
        "status": "Succeeded",
        "tool": {
            "key": TOOL_KEYS_AND_VERSIONS["rbfe"]["tool_key"],
            "version": "0.1.0",
        },
        "userInputs": {
            "steps": ["system-prep", "rbfe"],
            "protein": {"id": "prot-1", "file_path": "testing/brd.pdb"},
            "pairs": [
                {
                    "pose1": {
                        "id": "pose-1",
                        "file_path": "testing/l1.sdf",
                        "ligand_id": "lig-1",
                    },
                    "pose2": {
                        "id": "pose-2",
                        "file_path": "testing/l2.sdf",
                        "ligand_id": "lig-2",
                    },
                }
            ],
        },
    }
    rbfe = RBFE.from_dto(fake_dto, client=client)
    assert len(rbfe.pairs) == 1
    pose1, pose2 = rbfe.pairs[0]
    assert pose1.id == "pose-1"
    assert pose2.id == "pose-2"
    assert pose1.remote_path == "testing/l1.sdf"
    assert pose2.remote_path == "testing/l2.sdf"


def test_rbfe_from_dto_rehydrates_legacy_ligand_pairs(
    client: DeepOriginClient,
    brd_ligand: Ligand,
    brd_ligand_brd3: Ligand,
) -> None:
    """Legacy ligand1/ligand2 pair payloads are converted to Pose stubs."""
    remote1 = brd_ligand.remote_path
    remote2 = brd_ligand_brd3.remote_path
    assert remote1 is not None and remote2 is not None
    fake_dto = {
        "executionId": "exec-legacy",
        "status": "Succeeded",
        "tool": {
            "key": TOOL_KEYS_AND_VERSIONS["rbfe"]["tool_key"],
            "version": "0.1.0",
        },
        "userInputs": {
            "steps": ["system-prep", "rbfe"],
            "protein": {"id": "prot-1", "file_path": "testing/brd.pdb"},
            "pairs": [
                {
                    "ligand1": {"id": brd_ligand.id, "file_path": remote1},
                    "ligand2": {"id": brd_ligand_brd3.id, "file_path": remote2},
                }
            ],
        },
    }
    rbfe = RBFE.from_dto(fake_dto, client=client)
    assert len(rbfe.pairs) == 1
    pose1, pose2 = rbfe.pairs[0]
    assert isinstance(pose1, Pose)
    assert pose1.id == brd_ligand.id
    assert pose1.remote_path == remote1
    assert pose2.id == brd_ligand_brd3.id
    assert pose2.remote_path == remote2


def _konnektor_pose(n: int) -> Pose:
    """Registered pose stub for Konnektor-mode RBFE tests."""
    return Pose(ligand_id=f"lig-{n}", id=f"pose-{n}", remote_path=f"testing/p{n}.sdf")


def test_rbfe_poses_build_params() -> None:
    """Konnektor steps build poses[], network_type, and prep flags."""
    protein = Protein(name="p", id="prot-1", remote_path="testing/brd.pdb")
    rbfe = RBFE(
        protein=protein,
        poses=[_konnektor_pose(1), _konnektor_pose(2), _konnektor_pose(3)],
        network_type="star",
        retain_waters=False,
        padding=1.5,
    )
    params = rbfe._build_params()
    assert params["steps"] == ["konnektor", "system-prep", "rbfe"]
    assert params["protein"]["file_path"] == "testing/brd.pdb"
    assert params["poses"][0] == {"id": "pose-1", "file_path": "testing/p1.sdf"}
    assert len(params["poses"]) == 3
    assert "ligands" not in params
    assert params["network_type"] == "star"
    assert "pairs" not in params
    assert params["padding"] == pytest.approx(1.5)
    assert "binding" in params


def test_rbfe_poses_cycle_closure_build_params() -> None:
    """Anchor inputs append cycle-closure and serialize pose-keyed fep_abfe."""
    protein = Protein(name="p", id="prot-1", remote_path="testing/brd.pdb")
    anchor = {"pose_id": "pose-1", "dG": -10.0, "std": 0.3, "abfe_result_id": "r-1"}
    rbfe = RBFE(
        protein=protein,
        poses=[_konnektor_pose(1), _konnektor_pose(2), _konnektor_pose(3)],
        fep_abfe=[anchor],
    )
    params = rbfe._build_params()
    assert params["steps"] == [
        "konnektor",
        "system-prep",
        "rbfe",
        "cycle-closure",
    ]
    assert params["fep_abfe"] == [anchor]


def test_rbfe_cycle_closure_requires_anchor() -> None:
    """cycle-closure without anchors is rejected at construction."""
    protein = Protein(name="p", id="prot-1", remote_path="testing/brd.pdb")
    rbfe = RBFE(protein=protein, poses=[_konnektor_pose(1), _konnektor_pose(2)])
    rbfe.steps = ["konnektor", "system-prep", "rbfe", "cycle-closure"]
    with pytest.raises(ValueError, match="exp_abfe or fep_abfe is required"):
        rbfe._validate_step_inputs()


def test_rbfe_exp_abfe_build_params() -> None:
    """exp_abfe anchors append cycle-closure and serialize exp_abfe only."""
    protein = Protein(name="p", id="prot-1", remote_path="testing/brd.pdb")
    rbfe = RBFE(
        protein=protein,
        poses=[_konnektor_pose(1), _konnektor_pose(2)],
        exp_abfe=[{"pose_id": "pose-1", "dG": -9.0}],
    )
    params = rbfe._build_params()
    assert "cycle-closure" in params["steps"]
    assert params["exp_abfe"] == [{"pose_id": "pose-1", "dG": -9.0}]
    assert "fep_abfe" not in params


def test_rbfe_prepared_systems_with_anchors_send_prepared_systems() -> None:
    """["rbfe", "cycle-closure"] still sends the prepared systems."""
    rbfe = RBFE(
        prepared_systems=[_sample_prepared_system()],
        fep_abfe=[{"pose_id": "pose-1", "dG": -9.0}],
    )
    params = rbfe._build_params()
    assert params["steps"] == ["rbfe", "cycle-closure"]
    assert len(params["prepared_systems"]) == 1


def test_rbfe_explicit_system_prep_only_steps() -> None:
    """steps=["system-prep"] prepares pairs without FEP blocks."""
    protein = Protein(name="p", id="prot-1", remote_path="testing/brd.pdb")
    rbfe = RBFE(
        protein=protein,
        pairs=[(_konnektor_pose(1), _konnektor_pose(2))],
        steps=["system-prep"],
    )
    params = rbfe._build_params()
    assert params["steps"] == ["system-prep"]
    assert params["pairs"][0]["pose1"]["id"] == "pose-1"
    assert params["add_H_atoms"] is True
    assert "binding" not in params


def test_rbfe_explicit_steps_without_cycle_closure_reject_anchors() -> None:
    """Anchors with explicit steps lacking cycle-closure raise instead of vanishing."""
    protein = Protein(name="p", id="prot-1", remote_path="testing/brd.pdb")
    with pytest.raises(ValueError, match="need 'cycle-closure' in steps"):
        RBFE(
            protein=protein,
            pairs=[(_konnektor_pose(1), _konnektor_pose(2))],
            fep_abfe=[{"pose_id": "pose-1", "dG": -9.0}],
            steps=["system-prep", "rbfe"],
        )


def test_rbfe_rejects_ligands_as_poses() -> None:
    """Passing Ligands where Poses are expected fails at construction."""
    from beartype.roar import BeartypeCallHintParamViolation

    protein = Protein(name="p", id="prot-1", remote_path="testing/brd.pdb")
    ligands = [Ligand.from_smiles("CCO"), Ligand.from_smiles("CCN")]
    with pytest.raises(BeartypeCallHintParamViolation, match="poses"):
        RBFE(protein=protein, poses=ligands)


def test_rbfe_rejects_prepared_system_missing_pose2() -> None:
    """A prepared system with pose1_id but no pose2_id fails before submission."""
    ps = PreparedSystem(
        binding_xml_path="b.xml",
        solvation_xml_path="s.xml",
        system_pdb_path="p.pdb",
        pose1_id="pose-1",
    )
    with pytest.raises(
        ValueError, match=r"prepared_systems\[0\] has no pose1_id/pose2_id"
    ):
        RBFE(prepared_systems=[ps])


def test_rbfe_rejects_unsupported_steps() -> None:
    """Explicit steps must be one of the tool's plans."""
    protein = Protein(name="p", id="prot-1", remote_path="testing/brd.pdb")
    with pytest.raises(ValueError, match="Unsupported steps"):
        RBFE(
            protein=protein,
            pairs=[(_konnektor_pose(1), _konnektor_pose(2))],
            steps=["konnektor", "system-prep"],
        )


def test_cycle_closure_results_dataframe_nested_list() -> None:
    """Nested cycleclosureresults lists flatten into summary rows."""
    rbfe_tool_key = TOOL_KEYS_AND_VERSIONS["rbfe"]["tool_key"]
    response = {
        "data": [
            {
                "tool_key": rbfe_tool_key,
                "data": {
                    "cycleclosureresults": [
                        {
                            "ligand_id": "lig-1",
                            "dG": -10.0,
                            "unit": "kcal/mol",
                            "cluster": "A",
                        },
                        {"ligand_id": "lig-2", "dG": -8.5, "unit": "kcal/mol"},
                    ]
                },
            }
        ]
    }
    df = _cycle_closure_results_dataframe(response, tool_key=rbfe_tool_key)
    assert df is not None
    assert len(df) == 2
    assert df.iloc[0]["ligand_id"] == "lig-1"
    assert df.iloc[0]["dG"] == -10.0
    assert df.iloc[0]["cluster"] == "A"


def test_cycle_closure_results_dataframe_flat_payload() -> None:
    """Flat ligand_id/dG payloads are accepted as single rows."""
    rbfe_tool_key = TOOL_KEYS_AND_VERSIONS["rbfe"]["tool_key"]
    response = {
        "data": [
            {
                "tool_key": rbfe_tool_key,
                "data": {"ligand_id": "lig-3", "dG": -5.0, "unit": "kcal/mol"},
            }
        ]
    }
    df = _cycle_closure_results_dataframe(response, tool_key=rbfe_tool_key)
    assert df is not None
    assert len(df) == 1
    assert df.iloc[0]["ligand_id"] == "lig-3"


def test_cycle_closure_results_dataframe_none_when_empty() -> None:
    """Non-cycle-closure payloads return None."""
    rbfe_tool_key = TOOL_KEYS_AND_VERSIONS["rbfe"]["tool_key"]
    assert (
        _cycle_closure_results_dataframe({"data": []}, tool_key=rbfe_tool_key) is None
    )
    assert (
        _cycle_closure_results_dataframe(
            {"data": ["not-a-dict"]}, tool_key=rbfe_tool_key
        )
        is None
    )
    assert (
        _cycle_closure_results_dataframe(
            {"data": [{"data": {"other": "stuff"}}]},
            tool_key=rbfe_tool_key,
        )
        is None
    )


def test_cycle_closure_results_dataframe_filters_non_rbfe_tool_key() -> None:
    """System-prep and other tool results are excluded from cycle-closure table."""
    rbfe_tool_key = TOOL_KEYS_AND_VERSIONS["rbfe"]["tool_key"]
    sysprep_tool_key = TOOL_KEYS_AND_VERSIONS["sysprep"]["tool_key"]
    response = {
        "data": [
            {
                "tool_key": sysprep_tool_key,
                "data": {
                    "cycleclosureresults": [
                        {"ligand_id": "lig-1", "dG": -1.0, "unit": "kcal/mol"},
                    ]
                },
            },
            {
                "tool_key": rbfe_tool_key,
                "data": {
                    "cycleclosureresults": [
                        {"ligand_id": "lig-2", "dG": -2.0, "unit": "kcal/mol"},
                    ]
                },
            },
        ]
    }
    df = _cycle_closure_results_dataframe(response, tool_key=rbfe_tool_key)
    assert df is not None
    assert len(df) == 1
    assert df.iloc[0]["ligand_id"] == "lig-2"


def test_rbfe_cycle_closure_rejects_malformed_anchor() -> None:
    """Malformed anchor payloads are rejected before submission."""
    protein = Protein(name="p", id="prot-1", remote_path="testing/brd.pdb")
    poses = [_konnektor_pose(1), _konnektor_pose(2)]
    with pytest.raises(ValueError, match="non-empty string 'pose_id'"):
        RBFE(
            protein=protein,
            poses=poses,
            fep_abfe=[{"ligand_id": "lig-1", "dG": -10.0}],
        )
    with pytest.raises(ValueError, match="numeric 'dG' value"):
        RBFE(
            protein=protein,
            poses=poses,
            fep_abfe=[{"pose_id": "pose-1", "dG": "bad"}],
        )


def test_rbfe_rbfe_steps_require_prepared_systems() -> None:
    """RBFE-only steps reject when no input mode is provided."""
    with pytest.raises(
        ValueError, match="Exactly one of poses, pairs, or prepared_systems"
    ):
        RBFE(prepared_systems=[])


def test_rbfe_rbfe_steps_build_params() -> None:
    """RBFE-only steps serialize prepared_systems and FEP blocks."""
    ps = PreparedSystem(
        binding_xml_path="testing/a.xml",
        solvation_xml_path="testing/b.xml",
        system_pdb_path="testing/c.pdb",
        pose1_id="pose-1",
        pose2_id="pose-2",
        protein_id="prot-1",
        ligand1_id="lig-1",
        ligand2_id="lig-2",
    )
    rbfe = RBFE(
        prepared_systems=[ps],
        params=RBFEParams(test_run=1),
    )
    params = rbfe._build_params()
    assert params["steps"] == ["rbfe"]
    assert len(params["prepared_systems"]) == 1
    assert params["prepared_systems"][0]["ligand2_id"] == "lig-2"
    assert params["binding"]["test_run"] == 1
    assert params["solvation"]["test_run"] == 1


def test_rbfe_infers_combined_steps_from_protein_and_pairs() -> None:
    """protein + pairs without prep_only selects system-prep + RBFE steps."""
    protein = Protein(name="p", id="prot-1", remote_path="testing/brd.pdb")
    rbfe = RBFE(
        protein=protein,
        pairs=[
            (
                Pose(
                    ligand_id="lig-1",
                    id="pose-1",
                    smiles="CCO",
                    remote_path="testing/lig1.sdf",
                ),
                Pose(
                    ligand_id="lig-2",
                    id="pose-2",
                    smiles="CCN",
                    remote_path="testing/lig2.sdf",
                ),
            )
        ],
    )
    assert rbfe.steps == ["system-prep", "rbfe"]
    assert "binding" in rbfe._build_params()


def test_rbfe_ensure_synced_inputs_ensures_remote_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """start() ensures remote_path after lazy sync (metadata-only rehydration)."""
    protein = Protein(name="p", id="prot-1", remote_path=None)
    pose1 = Pose(ligand_id="lig-1", id="pose-1", smiles="CCO", remote_path=None)
    pose2 = Pose(ligand_id="lig-2", id="pose-2", smiles="CCN", remote_path=None)
    client = MagicMock(spec=DeepOriginClient)
    executions = MagicMock()
    client.executions = executions
    rbfe = RBFE(
        protein=protein,
        pairs=[(pose1, pose2)],
        client=client,
    )
    executions.create.return_value = {
        "executionId": "exec-123",
        "status": "Created",
        "tool": {"key": "deeporigin.rbfe", "version": "0.1.0"},
    }
    protein.ensure_remote_path = MagicMock(
        side_effect=lambda **_: setattr(protein, "remote_path", "testing/brd.pdb")
    )
    pose1.ensure_remote_path = MagicMock(
        side_effect=lambda **_: setattr(pose1, "remote_path", "testing/lig1.sdf")
    )
    pose2.ensure_remote_path = MagicMock(
        side_effect=lambda **_: setattr(pose2, "remote_path", "testing/lig2.sdf")
    )
    monkeypatch.setattr(protein, "sync", lambda **_: None)
    monkeypatch.setattr(pose1, "sync", lambda **_: None)
    monkeypatch.setattr(pose2, "sync", lambda **_: None)

    rbfe.start()

    protein.ensure_remote_path.assert_called_once()
    pose1.ensure_remote_path.assert_called_once()
    pose2.ensure_remote_path.assert_called_once()
    call_kwargs = executions.create.call_args.kwargs
    assert call_kwargs["data"]["inputs"]["protein"]["file_path"] == "testing/brd.pdb"
    assert call_kwargs["data"]["inputs"]["pairs"][0]["pose1"]["id"] == "pose-1"


def test_rbfe_start_calls_executions_create(monkeypatch: pytest.MonkeyPatch) -> None:
    """start() submits deeporigin.rbfe with built params."""
    protein = Protein(name="p", id="prot-1", remote_path="testing/brd.pdb")
    ligand1 = Ligand.from_smiles("CCO", id="lig-1", remote_path="testing/lig1.sdf")
    ligand2 = Ligand.from_smiles("CCN", id="lig-2", remote_path="testing/lig2.sdf")
    client = MagicMock(spec=DeepOriginClient)
    executions = MagicMock()
    client.executions = executions
    rbfe = RBFE(
        protein=protein,
        pairs=[
            (
                Pose(
                    ligand_id="lig-1",
                    id="pose-1",
                    smiles="CCO",
                    remote_path="testing/lig1.sdf",
                ),
                Pose(
                    ligand_id="lig-2",
                    id="pose-2",
                    smiles="CCN",
                    remote_path="testing/lig2.sdf",
                ),
            )
        ],
        client=client,
    )
    executions.create.return_value = {
        "executionId": "exec-123",
        "status": "Created",
        "tool": {"key": "deeporigin.rbfe", "version": "0.1.0"},
    }
    monkeypatch.setattr(protein, "sync", lambda **_: None)
    monkeypatch.setattr(ligand1, "sync", lambda **_: None)
    monkeypatch.setattr(ligand2, "sync", lambda **_: None)

    rbfe.start()

    executions.create.assert_called_once()
    call_kwargs = executions.create.call_args.kwargs
    assert call_kwargs["tool_key"] == "deeporigin.rbfe"
    assert call_kwargs["data"]["inputs"]["steps"] == ["system-prep", "rbfe"]


def test_rbfe_start_quote_sums_workflow_quotations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """start(quote=True) sums all successful quotation rows for prep+FEP workflows."""
    protein = Protein(name="p", id="prot-1", remote_path="testing/brd.pdb")
    ligand1 = Ligand.from_smiles("CCO", id="lig-1", remote_path="testing/lig1.sdf")
    ligand2 = Ligand.from_smiles("CCN", id="lig-2", remote_path="testing/lig2.sdf")
    client = MagicMock(spec=DeepOriginClient)
    executions = MagicMock()
    client.executions = executions
    rbfe = RBFE(
        protein=protein,
        pairs=[
            (
                Pose(
                    ligand_id="lig-1",
                    id="pose-1",
                    smiles="CCO",
                    remote_path="testing/lig1.sdf",
                ),
                Pose(
                    ligand_id="lig-2",
                    id="pose-2",
                    smiles="CCN",
                    remote_path="testing/lig2.sdf",
                ),
            )
        ],
        client=client,
    )
    executions.create.return_value = {
        "executionId": "exec-quoted",
        "status": "Quoted",
        "approveAmount": 0,
        "tool": {
            "key": TOOL_KEYS_AND_VERSIONS["rbfe"]["tool_key"],
            "version": TOOL_KEYS_AND_VERSIONS["rbfe"]["tool_version"],
        },
        "quotationResult": {
            "successfulQuotations": [
                {"itemCode": "DO_SYSTEM_PREP", "priceTotal": 0},
                {"itemCode": "DO_RBFE", "priceTotal": 1.02792},
            ],
        },
    }
    monkeypatch.setattr(protein, "sync", lambda **_: None)
    monkeypatch.setattr(ligand1, "sync", lambda **_: None)
    monkeypatch.setattr(ligand2, "sync", lambda **_: None)

    rbfe.start(quote=True)

    assert rbfe.status == "Quoted"
    assert rbfe.estimate == pytest.approx(1.02792)


def test_rbfe_from_dto_rehydrates_rbfe_only_steps(client: DeepOriginClient) -> None:
    """from_dto restores steps, prepared_systems, and FEP params."""
    fake_dto = {
        "executionId": "exec-rbfe-1",
        "status": "Running",
        "tool": {
            "key": TOOL_KEYS_AND_VERSIONS["rbfe"]["tool_key"],
            "version": "0.1.0",
        },
        "userInputs": {
            "steps": ["rbfe"],
            "prepared_systems": [
                {
                    "binding_xml_file_path": "remote/b.xml",
                    "solvation_xml_ligand_file_path": "remote/s.xml",
                    "protein_id": "prot-1",
                    "ligand1_id": "lig-1",
                    "ligand2_id": "lig-2",
                }
            ],
            "binding": {
                "emeq_md_options": {"T": 310.0, "cutoff": 1.0, "dt": 0.002},
                "n_windows": 12,
                "npt_reduce_restraints_ns": 1.0,
                "nvt_heating_ns": 0.5,
                "prod_md_options": {"T": 310.0, "cutoff": 1.0, "dt": 0.002},
                "repeats": 1,
                "replex_period_ps": 2.0,
                "steps": 1000,
                "test_run": 0,
            },
            "solvation": {
                "emeq_md_options": {"T": 310.0, "cutoff": 1.0, "dt": 0.002},
                "n_windows": 8,
                "npt_reduce_restraints_ns": 0.1,
                "nvt_heating_ns": 0.05,
                "prod_md_options": {"T": 310.0, "cutoff": 1.0, "dt": 0.002},
                "repeats": 1,
                "replex_period_ps": 2.0,
                "steps": 500,
                "test_run": 0,
            },
        },
    }
    rbfe = RBFE.from_dto(fake_dto, client=client)
    assert rbfe.id == "exec-rbfe-1"
    assert rbfe.steps == ["rbfe"]
    assert len(rbfe.prepared_systems) == 1
    assert rbfe.prepared_systems[0].ligand2_id == "lig-2"
    assert rbfe.prepared_systems[0].system_pdb_path == ""
    assert rbfe.params.binding_prod_ns == pytest.approx(0.002)
    assert rbfe.params.temperature == pytest.approx(310.0)
    assert "steps=" in repr(rbfe)


def test_rbfe_from_dto_populates_prepared_system_paths(
    client: DeepOriginClient,
) -> None:
    """from_dto restores system and solute PDB paths from prepared_systems[]."""
    fake_dto = {
        "executionId": "exec-rbfe-2",
        "status": "Running",
        "tool": {
            "key": TOOL_KEYS_AND_VERSIONS["rbfe"]["tool_key"],
            "version": "0.1.0",
        },
        "userInputs": {
            "steps": ["rbfe"],
            "prepared_systems": [
                {
                    "binding_xml_file_path": "remote/b.xml",
                    "solvation_xml_ligand_file_path": "remote/s.xml",
                    "system_pdb_file_path": "remote/system.pdb",
                    "solute_pdb_file_path": "remote/solute.pdb",
                    "protein_id": "prot-1",
                    "ligand1_id": "lig-1",
                    "ligand2_id": "lig-2",
                },
                "ignored-non-dict",
            ],
            "binding": {"steps": 100, "test_run": 0},
            "solvation": {"steps": 50, "test_run": 0},
        },
    }
    rbfe = RBFE.from_dto(fake_dto, client=client)
    assert len(rbfe.prepared_systems) == 1
    ps = rbfe.prepared_systems[0]
    assert ps.system_pdb_path == "remote/system.pdb"
    assert ps.solute_pdb_path == "remote/solute.pdb"


def test_rbfe_ensure_synced_inputs_skips_sync_when_complete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """start() skips sync when id and remote_path are already set."""
    protein = Protein(name="p", id="prot-1", remote_path="testing/brd.pdb")
    pose1 = Pose(
        ligand_id="lig-1", id="pose-1", smiles="CCO", remote_path="testing/lig1.sdf"
    )
    pose2 = Pose(
        ligand_id="lig-2", id="pose-2", smiles="CCN", remote_path="testing/lig2.sdf"
    )
    client = MagicMock(spec=DeepOriginClient)
    executions = MagicMock()
    client.executions = executions
    rbfe = RBFE(
        protein=protein,
        pairs=[(pose1, pose2)],
        client=client,
    )
    executions.create.return_value = {
        "executionId": "exec-123",
        "status": "Created",
        "tool": {"key": "deeporigin.rbfe", "version": "0.1.0"},
    }
    protein_sync = MagicMock()
    pose1_sync = MagicMock()
    pose2_sync = MagicMock()
    monkeypatch.setattr(protein, "sync", protein_sync)
    monkeypatch.setattr(pose1, "sync", pose1_sync)
    monkeypatch.setattr(pose2, "sync", pose2_sync)
    monkeypatch.setattr(
        protein,
        "ensure_remote_path",
        MagicMock(side_effect=lambda **_: None),
    )
    monkeypatch.setattr(
        pose1,
        "ensure_remote_path",
        MagicMock(side_effect=lambda **_: None),
    )
    monkeypatch.setattr(
        pose2,
        "ensure_remote_path",
        MagicMock(side_effect=lambda **_: None),
    )

    rbfe.start()

    protein_sync.assert_not_called()
    pose1_sync.assert_not_called()
    pose2_sync.assert_not_called()


def test_rbfe_from_dto_rehydrates_system_prep_only_steps(
    client: DeepOriginClient,
) -> None:
    """from_dto keeps steps=['system-prep'] runs and their pose pairs."""
    fake_dto = {
        "executionId": "exec-prep-1",
        "status": "Succeeded",
        "tool": {
            "key": TOOL_KEYS_AND_VERSIONS["rbfe"]["tool_key"],
            "version": "3.0.0",
        },
        "userInputs": {
            "steps": ["system-prep"],
            "protein": {"id": "prot-1", "file_path": "testing/brd.pdb"},
            "pairs": [
                {
                    "pose1": {"id": "pose-1", "file_path": "testing/p1.sdf"},
                    "pose2": {"id": "pose-2", "file_path": "testing/p2.sdf"},
                }
            ],
            "add_H_atoms": True,
            "retain_waters": False,
            "padding": 1.25,
        },
    }
    rbfe = RBFE.from_dto(fake_dto, client=client)
    assert rbfe.steps == ["system-prep"]
    assert [(a.id, b.id) for a, b in rbfe.pairs] == [("pose-1", "pose-2")]


def test_rbfe_from_dto_rehydrates_legacy_konnektor_ligands(
    client: DeepOriginClient,
) -> None:
    """Pre-3.0 Konnektor runs (ligands[]) rehydrate as pose stubs."""
    fake_dto = {
        "executionId": "exec-konn-1",
        "status": "Succeeded",
        "tool": {
            "key": TOOL_KEYS_AND_VERSIONS["rbfe"]["tool_key"],
            "version": "2.0.38",
        },
        "userInputs": {
            "steps": ["konnektor", "system-prep", "rbfe"],
            "protein": {"id": "prot-1", "file_path": "testing/brd.pdb"},
            "ligands": [
                {"id": "lig-1", "file_path": "testing/l1.sdf"},
                {"id": "lig-2", "file_path": "testing/l2.sdf"},
            ],
        },
    }
    rbfe = RBFE.from_dto(fake_dto, client=client)
    assert [p.ligand_id for p in rbfe.poses] == ["lig-1", "lig-2"]
    assert all(p.id is None for p in rbfe.poses)


def test_rbfe_results_dataframe_columns() -> None:
    """Summary table exposes protein_id, ligand ids, and formatted ddG."""
    rbfe_tool_key = TOOL_KEYS_AND_VERSIONS["rbfe"]["tool_key"]
    response = {
        "data": [
            {
                "id": "0AE2XHX028S2Y",
                "tool_key": rbfe_tool_key,
                "compute_job_id": "a5484958-059f-4b1b-ba2c-664adf23e8e8",
                "data": {
                    "total": -3875.483,
                    "unit": "kcal/mol",
                    "protein_id": "08BSPN9SNYVEA",
                    "pose1_id": "08POSE1",
                    "pose2_id": "08POSE2",
                    "ligand1_id": "08DK80B7DYTXH",
                    "ligand2_id": "08DKACBCXYTXX",
                    "binding_analysis": [{"repeat": 1}],
                },
            },
            {
                "id": "OTHER",
                "tool_key": rbfe_tool_key,
                "compute_job_id": "job-2",
                "data": {
                    "total": 1.5,
                    "unit": "kJ/mol",
                    "protein_id": "prot-b",
                    "ligand1_id": "lig-a",
                    "ligand2_id": "lig-b",
                },
            },
        ]
    }
    df = _rbfe_results_dataframe(response, tool_key=rbfe_tool_key)
    assert df is not None
    assert list(df.columns) == [
        "protein_id",
        "pose1_id",
        "pose2_id",
        "ligand1_id",
        "ligand2_id",
        "ddG",
    ]
    assert len(df) == 2
    assert df.iloc[0]["protein_id"] == "08BSPN9SNYVEA"
    assert df.iloc[0]["pose1_id"] == "08POSE1"
    assert pd.isna(df.iloc[1]["pose1_id"])
    assert df.iloc[0]["ddG"] == "-3875.483 kcal/mol"
    assert df.iloc[1]["ddG"] == "1.5 kJ/mol"


def test_rbfe_results_dataframe_filters_non_rbfe_tool_key() -> None:
    """System-prep and other tool results are excluded from the summary table."""
    rbfe_tool_key = TOOL_KEYS_AND_VERSIONS["rbfe"]["tool_key"]
    sysprep_tool_key = TOOL_KEYS_AND_VERSIONS["sysprep"]["tool_key"]
    response = {
        "data": [
            {
                "id": "0AF2ZRB828ZWF",
                "tool_key": sysprep_tool_key,
                "compute_job_id": "871dd154-3f25-432f-a618-9ecc96f82e58",
                "data": {
                    "protein_id": "08BSPN9SNYVEA",
                    "ligand1_id": "08DKACBCXYTXX",
                    "ligand2_id": "08CEYMV4DYV39",
                },
            },
            {
                "id": "0AE2XHX028S2Y",
                "tool_key": rbfe_tool_key,
                "compute_job_id": "a5484958-059f-4b1b-ba2c-664adf23e8e8",
                "data": {
                    "total": -3875.483,
                    "unit": "kcal/mol",
                    "protein_id": "08BSPN9SNYVEA",
                    "ligand1_id": "08DK80B7DYTXH",
                    "ligand2_id": "08DKACBCXYTXX",
                },
            },
        ]
    }
    df = _rbfe_results_dataframe(response, tool_key=rbfe_tool_key)
    assert df is not None
    assert len(df) == 1
    assert df.iloc[0]["protein_id"] == "08BSPN9SNYVEA"
    assert df.iloc[0]["ddG"] == "-3875.483 kcal/mol"


def test_rbfe_results_dataframe_skips_cycle_closure_and_system_rows() -> None:
    """Only edge rows (with ``total``) become ddG rows; other RBFE rows are skipped."""
    rbfe_tool_key = TOOL_KEYS_AND_VERSIONS["rbfe"]["tool_key"]
    response = {
        "data": [
            {
                "tool_key": rbfe_tool_key,
                "data": {
                    "total": 1.2,
                    "unit": "kcal/mol",
                    "pose1_id": "pose-1",
                    "pose2_id": "pose-2",
                },
            },
            {
                "tool_key": rbfe_tool_key,
                "data": {
                    "pose_id": "pose-1",
                    "ligand_id": "lig-1",
                    "dG": -9.0,
                    "unit": "kcal/mol",
                },
            },
            {
                "tool_key": rbfe_tool_key,
                "data": {"binding_xml_file_path": "b.xml", "pose1_id": "pose-1"},
            },
        ]
    }
    df = _rbfe_results_dataframe(response, tool_key=rbfe_tool_key)
    assert df is not None
    assert len(df) == 1
    assert df.iloc[0]["pose2_id"] == "pose-2"


def test_rbfe_get_results_returns_dataframe(
    client: DeepOriginClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """get_results syncs and returns the summary DataFrame."""
    rbfe = RBFE(
        prepared_systems=[
            PreparedSystem(
                binding_xml_path="b.xml",
                solvation_xml_path="s.xml",
                system_pdb_path="p.pdb",
                pose1_id="pose-1",
                pose2_id="pose-2",
            )
        ],
        client=client,
    )
    rbfe._id = "exec-top"
    platform_response = {
        "data": [
            {
                "tool_key": TOOL_KEYS_AND_VERSIONS["rbfe"]["tool_key"],
                "compute_job_id": "sub-job",
                "data": {
                    "total": -1.0,
                    "unit": "kcal/mol",
                    "protein_id": "prot-1",
                    "ligand1_id": "l1",
                    "ligand2_id": "l2",
                },
            }
        ]
    }
    sync_calls: list[None] = []
    monkeypatch.setattr(rbfe, "sync", lambda: sync_calls.append(None))
    monkeypatch.setattr(
        Execution,
        "get_results",
        lambda self, **kwargs: platform_response,
    )
    out = rbfe.get_results()
    assert isinstance(out, pd.DataFrame)
    assert out.iloc[0]["ddG"] == "-1.0 kcal/mol"
    assert len(sync_calls) == 1


def _sample_prepared_system(
    *, ligand1_id: str = "l1", ligand2_id: str = "l2"
) -> PreparedSystem:
    """Return a minimal PreparedSystem for RBFE get_prepared_system tests."""
    return PreparedSystem(
        binding_xml_path="b.xml",
        solvation_xml_path="s.xml",
        system_pdb_path="p.pdb",
        pose1_id="pose-1",
        pose2_id="pose-2",
        ligand1_id=ligand1_id,
        ligand2_id=ligand2_id,
    )


def test_rbfe_get_prepared_system_returns_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """get_prepared_system syncs and returns the first matching PreparedSystem."""
    rbfe = RBFE(
        prepared_systems=[_sample_prepared_system()],
        client=MagicMock(spec=DeepOriginClient),
    )
    rbfe._id = "exec-top"
    first = _sample_prepared_system(ligand1_id="first-l1", ligand2_id="first-l2")
    second = _sample_prepared_system(ligand1_id="second-l1", ligand2_id="second-l2")
    from_result = MagicMock(return_value=[first, second])
    monkeypatch.setattr(PreparedSystem, "from_result", from_result)
    sync_calls: list[None] = []
    monkeypatch.setattr(rbfe, "sync", lambda: sync_calls.append(None))

    out = rbfe.get_prepared_system()

    assert out is first
    assert len(sync_calls) == 1
    from_result.assert_called_once_with(
        compute_job_id="exec-top",
        ligand1_id=None,
        ligand2_id=None,
        pose1_id=None,
        pose2_id=None,
        client=rbfe.client,
    )
    assert rbfe.get_prepared_systems() == [first, second]


def test_rbfe_get_prepared_system_passes_ligand_filters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """get_prepared_system forwards ligand1_id and ligand2_id to from_result."""
    rbfe = RBFE(
        prepared_systems=[_sample_prepared_system()],
        client=MagicMock(spec=DeepOriginClient),
    )
    rbfe._id = "exec-top"
    system = _sample_prepared_system()
    from_result = MagicMock(return_value=[system])
    monkeypatch.setattr(PreparedSystem, "from_result", from_result)
    monkeypatch.setattr(rbfe, "sync", lambda: None)

    out = rbfe.get_prepared_system(
        ligand1_id="lig-a", ligand2_id="lig-b", pose1_id="pose-a"
    )

    assert out is system
    from_result.assert_called_once_with(
        compute_job_id="exec-top",
        ligand1_id="lig-a",
        ligand2_id="lig-b",
        pose1_id="pose-a",
        pose2_id=None,
        client=rbfe.client,
    )


def test_rbfe_get_prepared_system_raises_without_id() -> None:
    """get_prepared_system requires a platform execution id."""
    rbfe = RBFE(prepared_systems=[_sample_prepared_system()])
    with pytest.raises(ValueError, match="no execution has been started"):
        rbfe.get_prepared_system()


def test_rbfe_get_prepared_system_raises_when_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """get_prepared_system raises DeepOriginException when no rows match."""
    rbfe = RBFE(
        prepared_systems=[_sample_prepared_system()],
        client=MagicMock(spec=DeepOriginClient),
    )
    rbfe._id = "exec-top"
    monkeypatch.setattr(rbfe, "sync", lambda: None)

    monkeypatch.setattr(PreparedSystem, "from_result", MagicMock(return_value=[]))
    with pytest.raises(DeepOriginException, match="No system-prep results found"):
        rbfe.get_prepared_system()

    monkeypatch.setattr(
        PreparedSystem,
        "from_result",
        MagicMock(side_effect=ValueError("no rows")),
    )
    with pytest.raises(DeepOriginException, match="No system-prep results found"):
        rbfe.get_prepared_system()


def test_rbfe_repr_shows_id_and_status_when_set() -> None:
    """__repr__ includes platform execution id and status when available."""
    protein = Protein(name="p", id="prot-1", remote_path="testing/brd.pdb")
    rbfe = RBFE(
        protein=protein,
        pairs=[
            (
                Pose(
                    ligand_id="lig-1",
                    id="pose-1",
                    smiles="CCO",
                    remote_path="testing/lig1.sdf",
                ),
                Pose(
                    ligand_id="lig-2",
                    id="pose-2",
                    smiles="CCN",
                    remote_path="testing/lig2.sdf",
                ),
            )
        ],
    )
    assert "id=" not in repr(rbfe)
    assert "status=" not in repr(rbfe)

    rbfe._id = "exec-abc"
    text = repr(rbfe)
    assert "  id='exec-abc'," in text
    assert "status=" not in text

    rbfe.status = "Running"
    text = repr(rbfe)
    assert "  status='Running'," in text
