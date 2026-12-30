"""tests for abfe"""

from __future__ import annotations

from pathlib import Path
import shutil
import struct
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from deeporigin.drug_discovery.abfe import (
    ABFE,
    _abfe_anchor_from_results,
    _abfe_default_name_from_entities,
    _abfe_merged_result_data,
    _abfe_merged_result_data_for_execution,
    _abfe_prepare_trajectory_topology,
    _abfe_remote_system_pdb_path,
    _abfe_remote_system_pdb_path_from_prepared_system,
    _abfe_remote_trajectory_topology_path,
    _abfe_results_dataframe,
    _abfe_systemprep_xml_to_pdb,
    _ligand_display_label_from_entity,
    _pose_from_tool_input,
    _protein_display_name_from_entity,
)
from deeporigin.drug_discovery.execution import Execution
from deeporigin.drug_discovery.fep_common import ABFEParams
from deeporigin.drug_discovery.structures.ligand import Ligand
from deeporigin.drug_discovery.structures.pose import Pose
from deeporigin.drug_discovery.structures.prepared_system import PreparedSystem
from deeporigin.drug_discovery.structures.protein import Protein
from deeporigin.exceptions import DeepOriginException
from deeporigin.platform.client import DeepOriginClient
from deeporigin.platform.constants import TOOL_KEYS_AND_VERSIONS


def test_abfe_start_quote_populates_estimate_lv0(client: DeepOriginClient) -> None:
    """start(quote=True) should set estimate from quotationResult.priceTotal."""
    prepared_system = PreparedSystem(
        binding_xml_path="path/binding.xml",
        solvation_xml_path="path/solvation.xml",
        system_pdb_path="path/system.pdb",
        pose1_id="pose-1",
    )
    abfe = ABFE(prepared_system=prepared_system, name="Test ABFE", client=client)

    abfe.start(quote=True)

    assert abfe.id is not None
    assert abfe.status == "Quoted"
    assert abfe.estimate == pytest.approx(119.2128)
    assert abfe.cost is None


def test_abfe_start_rejects_non_none_status_lv0(client: DeepOriginClient):
    """start() raises ValueError when the execution is already in a non-None state."""
    prepared_system = PreparedSystem(
        binding_xml_path="path/binding.xml",
        solvation_xml_path="path/solvation.xml",
        system_pdb_path="path/system.pdb",
        pose1_id="pose-1",
    )
    abfe = ABFE(prepared_system=prepared_system)

    abfe._id = "exec-quoted-123"
    abfe.status = "Quoted"

    with pytest.raises(ValueError, match="'Quoted'"):
        abfe.start()


def test_abfe_combined_build_params() -> None:
    """protein + pose selects system-prep + ABFE steps and prep flags."""
    protein = Protein(name="p", id="prot-1", remote_path="testing/brd.pdb")
    pose = Pose(
        ligand_id="lig-1", id="pose-1", smiles="CCO", remote_path="testing/lig1.sdf"
    )
    abfe = ABFE(
        protein=protein,
        pose=pose,
        retain_waters=False,
        padding=1.5,
        params=ABFEParams(test_run=1),
    )
    params = abfe._build_params()
    assert params["steps"] == ["system-prep", "abfe"]
    assert params["protein"]["file_path"] == "testing/brd.pdb"
    assert params["pose1"]["id"] == "pose-1"
    assert params["pose1"]["file_path"] == "testing/lig1.sdf"
    assert params["padding"] == pytest.approx(1.5)
    assert params["binding"]["test_run"] == 1


def test_abfe_abfe_only_build_params() -> None:
    """ABFE-only steps serialize prepared_system and FEP blocks."""
    ps = PreparedSystem(
        binding_xml_path="testing/a.xml",
        solvation_xml_path="testing/b.xml",
        system_pdb_path="testing/c.pdb",
        pose1_id="pose-1",
        protein_id="prot-1",
        ligand1_id="lig-1",
    )
    abfe = ABFE(prepared_system=ps, params=ABFEParams(test_run=1))
    params = abfe._build_params()
    assert params["steps"] == ["abfe"]
    assert params["prepared_system"]["ligand1_id"] == "lig-1"
    assert params["binding"]["test_run"] == 1
    assert "protein" not in params


def test_abfe_mutually_exclusive_inputs() -> None:
    """Reject when neither or both input modes are provided."""
    ps = PreparedSystem(
        binding_xml_path="a.xml",
        solvation_xml_path="b.xml",
        system_pdb_path="c.pdb",
        pose1_id="pose-1",
    )
    protein = Protein(name="p", id="prot-1", remote_path="testing/brd.pdb")
    pose = Pose(
        ligand_id="lig-1", id="pose-1", smiles="CCO", remote_path="testing/lig1.sdf"
    )

    with pytest.raises(ValueError, match="Exactly one of"):
        ABFE()

    with pytest.raises(ValueError, match="Exactly one of"):
        ABFE(prepared_system=ps, protein=protein, pose=pose)


def test_abfe_pose_pose1_mutual_exclusion() -> None:
    """pose and pose1 cannot both be provided."""
    protein = Protein(name="p", id="prot-1", remote_path="testing/brd.pdb")
    pose = Pose(
        ligand_id="lig-1", id="pose-1", smiles="CCO", remote_path="testing/lig1.sdf"
    )
    with pytest.raises(ValueError, match="only one of pose or pose1"):
        ABFE(protein=protein, pose=pose, pose1=pose)


def test_abfe_ensure_synced_inputs_ensures_remote_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """start() ensures remote_path after lazy sync."""
    protein = Protein(name="p", id="prot-1", remote_path=None)
    pose = Pose(ligand_id="lig-1", id="pose-1", smiles="CCO", remote_path=None)
    client = MagicMock(spec=DeepOriginClient)
    executions = MagicMock()
    client.executions = executions
    abfe = ABFE(protein=protein, pose=pose, client=client)
    executions.create.return_value = {
        "executionId": "exec-123",
        "status": "Created",
        "tool": {"key": "deeporigin.abfe-end-to-end", "version": "0.1.0"},
    }
    protein.ensure_remote_path = MagicMock(
        side_effect=lambda **_: setattr(protein, "remote_path", "testing/brd.pdb")
    )
    pose.ensure_remote_path = MagicMock(
        side_effect=lambda **_: setattr(pose, "remote_path", "testing/lig1.sdf")
    )
    monkeypatch.setattr(protein, "sync", MagicMock())
    monkeypatch.setattr(pose, "sync", MagicMock())

    abfe.start()

    protein.ensure_remote_path.assert_called_once()
    pose.ensure_remote_path.assert_called_once()
    call_kwargs = executions.create.call_args.kwargs
    assert call_kwargs["data"]["inputs"]["protein"]["file_path"] == "testing/brd.pdb"


def test_abfe_from_dto_requires_steps(client: DeepOriginClient) -> None:
    """from_dto rejects legacy payloads without steps."""
    fake_dto = {
        "executionId": "exec-legacy",
        "status": "Succeeded",
        "tool": {"key": "deeporigin.abfe-end-to-end", "version": "0.1.0"},
        "userInputs": {
            "prepared_system": {
                "binding_xml_file_path": "remote/b.xml",
                "solvation_xml_ligand_file_path": "remote/s.xml",
            },
        },
    }
    with pytest.raises(ValueError, match="Missing 'steps'"):
        ABFE.from_dto(fake_dto, client=client)


def test_abfe_from_dto_rehydrates_system_prep_only_steps(
    client: DeepOriginClient,
) -> None:
    """from_dto keeps steps=['system-prep'] runs and their pose."""
    fake_dto = {
        "executionId": "exec-prep",
        "status": "Succeeded",
        "tool": {"key": "deeporigin.abfe-end-to-end", "version": "3.0.0"},
        "userInputs": {
            "steps": ["system-prep"],
            "protein": {"id": "prot-1", "file_path": "testing/brd.pdb"},
            "pose1": {"id": "pose-1", "file_path": "testing/p1.sdf"},
        },
    }
    abfe = ABFE.from_dto(fake_dto, client=client)
    assert abfe.steps == ["system-prep"]
    assert abfe.pose1 is not None
    assert abfe.pose1.id == "pose-1"


def _abfe_combined(**kwargs) -> ABFE:
    """ABFE in protein + pose mode with a fixed name (no entity lookups)."""
    return ABFE(
        protein=Protein(name="p", id="prot-1", remote_path="testing/brd.pdb"),
        pose=Pose(ligand_id="lig-1", id="pose-1", remote_path="testing/p1.sdf"),
        name="test",
        **kwargs,
    )


def test_abfe_explicit_system_prep_only_steps() -> None:
    """steps=["system-prep"] sends pose1 and no FEP blocks."""
    params = _abfe_combined(steps=["system-prep"])._build_params()
    assert params["steps"] == ["system-prep"]
    assert params["pose1"] == {"id": "pose-1", "file_path": "testing/p1.sdf"}
    assert params["add_H_atoms"] is True
    assert "binding" not in params


def test_abfe_rejects_unsupported_steps() -> None:
    """Explicit steps must be one of the tool's plans."""
    with pytest.raises(ValueError, match="Unsupported steps"):
        _abfe_combined(steps=["abfe", "system-prep"])


def test_abfe_results_dataframe_has_pose_std_and_result_id() -> None:
    """The summary row carries pose1_id, std, and the ABFE result record id."""
    abfe_tool_key = TOOL_KEYS_AND_VERSIONS["abfe"]["tool_key"]
    response = {
        "data": [
            {
                "id": "PREP-ROW",
                "tool_key": abfe_tool_key,
                "data": {"binding_xml_file_path": "x.xml"},
            },
            {
                "id": "ABFE-ROW",
                "tool_key": abfe_tool_key,
                "data": {
                    "protein_id": "prot-1",
                    "pose1_id": "pose-1",
                    "ligand1_id": "lig-1",
                    "total": -8.5,
                    "std": 0.4,
                    "unit": "kcal/mol",
                },
            },
        ]
    }
    df = _abfe_results_dataframe(response, tool_key=abfe_tool_key)
    assert df is not None
    assert list(df.columns[:6]) == [
        "protein_id",
        "pose1_id",
        "ligand1_id",
        "total",
        "std",
        "unit",
    ]
    assert df.iloc[0]["result_id"] == "ABFE-ROW"


def _abfe_result_frame(**data) -> pd.DataFrame | None:
    """Results frame built from one ABFE result row, as get_results() builds it."""
    abfe_tool_key = TOOL_KEYS_AND_VERSIONS["abfe"]["tool_key"]
    response = {"data": [{"id": "ABFE-ROW", "tool_key": abfe_tool_key, "data": data}]}
    return _abfe_results_dataframe(response, tool_key=abfe_tool_key)


def test_abfe_anchor_from_results() -> None:
    """The anchor copies total, std and the result id onto the pose."""
    df = _abfe_result_frame(pose1_id="pose-1", total=-8.5, std=0.4, unit="kcal/mol")
    assert _abfe_anchor_from_results(df) == {
        "pose_id": "pose-1",
        "dG": -8.5,
        "std": 0.4,
        "abfe_result_id": "ABFE-ROW",
    }


def test_abfe_anchor_falls_back_to_prepared_system_pose() -> None:
    """Without pose1_id on the result, the prepared system's pose is used."""
    df = _abfe_result_frame(total=-7.0)
    anchor = _abfe_anchor_from_results(df, fallback_pose_id="pose-ps")
    assert anchor["pose_id"] == "pose-ps"
    assert anchor["dG"] == pytest.approx(-7.0)


def test_abfe_to_anchor_rejects_prep_only_run() -> None:
    """A prepare-only run has no ABFE result to anchor from."""
    with pytest.raises(DeepOriginException, match="only prepares the system"):
        _abfe_combined(steps=["system-prep"]).to_anchor()


def _combined_run_dto(pose_input_key: str) -> dict:
    """A finished combined ABFE run whose stored pose input uses *pose_input_key*."""
    return {
        "executionId": "exec-combined",
        "status": "Succeeded",
        "tool": {"key": "deeporigin.abfe-end-to-end", "version": "2.0.42"},
        "userInputs": {
            "steps": ["system-prep", "abfe"],
            "protein": {"id": "prot-1", "file_path": "testing/brd.pdb"},
            pose_input_key: {"id": "x-1", "file_path": "testing/p1.sdf"},
        },
    }


def test_abfe_anchor_fallback_uses_run_pose(client: DeepOriginClient) -> None:
    """A combined run that sent pose1 anchors on that pose when results lack it."""
    abfe = ABFE.from_dto(_combined_run_dto("pose1"), client=client)
    assert abfe._anchor_fallback_pose_id() == "x-1"


def test_abfe_anchor_fallback_skips_ligand_runs(client: DeepOriginClient) -> None:
    """A pre-3.0 run that sent ligand1 has no pose id to anchor on."""
    abfe = ABFE.from_dto(_combined_run_dto("ligand1"), client=client)
    assert abfe._anchor_fallback_pose_id() is None


def test_abfe_rejects_prepared_system_without_pose() -> None:
    """A prepared system built from a Ligand fails before submission."""
    ps = PreparedSystem(
        binding_xml_path="b.xml", solvation_xml_path="s.xml", system_pdb_path=""
    )
    with pytest.raises(ValueError, match="prepare it again from a Pose"):
        ABFE(prepared_system=ps)


def test_pose_from_tool_input_rehydrates_pose_ref() -> None:
    """_pose_from_tool_input rebuilds Pose kwargs from stored execution inputs."""
    pose = _pose_from_tool_input(
        {
            "id": "pose-1",
            "file_path": "testing/l1.sdf",
            "ligand_id": "lig-1",
            "name": "pose a",
            "smiles": "CCO",
            "protein_id": "prot-1",
        }
    )
    assert pose.id == "pose-1"
    assert pose.remote_path == "testing/l1.sdf"
    assert pose.ligand_id == "lig-1"
    assert pose.name == "pose a"
    assert pose.protein_id == "prot-1"


def test_pose_from_tool_input_requires_id_or_file_path() -> None:
    """_pose_from_tool_input rejects empty pose references."""
    with pytest.raises(ValueError, match="id.*file_path"):
        _pose_from_tool_input({})


def test_abfe_from_dto_rehydrates_combined_pose(client: DeepOriginClient) -> None:
    """from_dto restores protein + pose1 for combined system-prep + abfe runs."""
    fake_dto = {
        "executionId": "exec-combined",
        "status": "Succeeded",
        "tool": {
            "key": TOOL_KEYS_AND_VERSIONS["abfe"]["tool_key"],
            "version": "0.1.0",
        },
        "userInputs": {
            "steps": ["system-prep", "abfe"],
            "protein": {"id": "prot-1", "file_path": "testing/brd.pdb"},
            "pose1": {
                "id": "pose-1",
                "file_path": "testing/lig1.sdf",
                "ligand_id": "lig-1",
            },
            "add_H_atoms": True,
            "retain_waters": False,
            "padding": 1.25,
        },
    }
    with patch.object(client.entities, "get_protein") as get_protein:
        abfe = ABFE.from_dto(fake_dto, client=client)
    get_protein.assert_not_called()
    assert abfe.steps == ["system-prep", "abfe"]
    assert abfe.protein is not None
    assert abfe.protein.id == "prot-1"
    assert abfe.pose1 is not None
    assert abfe.pose1.id == "pose-1"
    assert abfe.pose1.remote_path == "testing/lig1.sdf"
    assert abfe.add_h_atoms is True
    assert abfe.padding == pytest.approx(1.25)


def test_abfe_from_dto_rehydrates_prepared_system_lv0(client: DeepOriginClient):
    """from_dto should rehydrate prepared_system and params from the DTO."""
    fake_dto = {
        "executionId": "exec-123",
        "status": "Succeeded",
        "tool": {
            "key": TOOL_KEYS_AND_VERSIONS["abfe"]["tool_key"],
            "version": "0.1.0",
        },
        "quotationResult": {
            "successfulQuotations": [{"priceTotal": 42.0}],
        },
        "userInputs": {
            "steps": ["abfe"],
            "prepared_system": {
                "binding_xml_file_path": "remote/binding.xml",
                "solvation_xml_ligand_file_path": "remote/solvation.xml",
                "protein_id": "prot-abc",
                "ligand1_id": "lig-xyz",
            },
            "binding": {
                "emeq_md_options": {"T": 300.0, "cutoff": 1.0, "dt": 0.002},
                "n_windows": 24,
                "npt_reduce_restraints_ns": 1.0,
                "nvt_heating_ns": 0.5,
                "prod_md_options": {"T": 300.0, "cutoff": 1.0, "dt": 0.002},
                "repeats": 2,
                "replex_period_ps": 5.0,
                "steps": 100000,
                "test_run": 1,
            },
            "solvation": {
                "emeq_md_options": {"T": 300.0, "cutoff": 1.0, "dt": 0.002},
                "n_windows": 16,
                "npt_reduce_restraints_ns": 0.1,
                "nvt_heating_ns": 0.05,
                "prod_md_options": {"T": 300.0, "cutoff": 1.0, "dt": 0.002},
                "repeats": 2,
                "replex_period_ps": 5.0,
                "steps": 50000,
                "test_run": 1,
            },
        },
    }

    mock_client = MagicMock()

    abfe = ABFE.from_dto(fake_dto, client=mock_client)

    assert abfe.id == "exec-123"
    assert abfe.status == "Completed"
    assert abfe.estimate == pytest.approx(42.0)
    assert abfe.steps == ["abfe"]

    ps = abfe.prepared_system
    assert isinstance(ps, PreparedSystem)
    assert ps.binding_xml_path == "remote/binding.xml"
    assert ps.solvation_xml_path == "remote/solvation.xml"
    assert ps.protein_id == "prot-abc"
    assert ps.ligand1_id == "lig-xyz"

    params = abfe.params
    assert isinstance(params, ABFEParams)
    assert params.dt == pytest.approx(0.002)
    assert params.temperature == pytest.approx(300.0)
    assert params.cutoff == pytest.approx(1.0)
    assert params.repeats == 2
    assert params.binding_n_windows == 24
    assert params.solvation_n_windows == 16
    assert params.binding_prod_ns == pytest.approx(0.2)
    assert params.solvation_prod_ns == pytest.approx(0.1)

    assert "abfe" in repr(abfe)


def test_abfe_from_id_repr_without_prepared_system_lv0(client: DeepOriginClient):
    """repr should not crash when prepared_system is missing."""
    ps = PreparedSystem(
        binding_xml_path="b.xml",
        solvation_xml_path="s.xml",
        system_pdb_path="p.pdb",
        pose1_id="pose-1",
    )
    abfe = ABFE(prepared_system=ps)
    del abfe.prepared_system
    result = repr(abfe)
    assert "ABFE" in result


def test_abfe_duplicate_lv0(client: DeepOriginClient):
    """duplicate() produces a fresh instance with same config but no execution state."""
    ps = PreparedSystem(
        binding_xml_path="path/binding.xml",
        solvation_xml_path="path/solvation.xml",
        system_pdb_path="path/system.pdb",
        pose1_id="pose-1",
        protein_id="prot-1",
        ligand1_id="lig-1",
    )
    params = ABFEParams(dt=0.002, binding_n_windows=24)
    original = ABFE(prepared_system=ps, params=params, tool_version="0.2.0")
    original._id = "exec-old"
    original.status = "Completed"
    original._estimate = 10.0
    original._cost = 9.5

    dup = original.duplicate()

    assert dup.id is None
    assert not hasattr(dup, "status") or getattr(dup, "status", None) is None
    assert dup.estimate is None
    assert dup.cost is None

    assert dup.prepared_system is ps
    assert dup.params is params
    assert dup.tool_version == "0.2.0"


def test_abfe_default_name_helper_resolves_entities_lv0(client: DeepOriginClient):
    """_abfe_default_name_from_entities loads entities and formats the label."""
    protein = Protein(name="fallback", id="prot-123", remote_path="testing/p.pdb")
    pose = Pose(
        ligand_id="lig-456", id="pose-1", smiles="CCO", remote_path="testing/l.sdf"
    )
    with (
        patch.object(
            client.entities,
            "get_protein",
            return_value={"protein_name": "Protein X", "pdb_id": "1abc"},
        ),
        patch.object(
            client.entities,
            "get_ligand",
            return_value={"name": "Ligand Y", "smiles": "CCO"},
        ),
    ):
        assert (
            _abfe_default_name_from_entities(
                protein=protein,
                pose=pose,
                client=client,
            )
            == "ABFE: Protein X with Ligand Y"
        )


def test_abfe_default_name_ligand_smiles_when_no_name_lv0(client: DeepOriginClient):
    """Ligand label uses canonical_smiles or smiles when name is absent."""
    protein = Protein(name="p", id="p1", remote_path="testing/p.pdb")
    pose = Pose(ligand_id="l1", id="pose-1", smiles="CCO", remote_path="testing/l.sdf")
    with (
        patch.object(
            client.entities,
            "get_protein",
            return_value={"pdb_id": "1ABC"},
        ),
        patch.object(
            client.entities,
            "get_ligand",
            return_value={"canonical_smiles": "CCO"},
        ),
    ):
        assert (
            _abfe_default_name_from_entities(
                protein=protein,
                pose=pose,
                client=client,
            )
            == "ABFE: 1ABC with CCO"
        )


def test_abfe_default_name_unknown_ids_lv0(client: DeepOriginClient):
    """Missing IDs use fallback labels and do not call the entities API."""
    protein = Protein(name="MyProt", id=None, remote_path="testing/p.pdb")
    pose = Pose(ligand_id="", id=None, remote_path="testing/l.sdf")
    get_protein = MagicMock()
    get_ligand = MagicMock()
    with (
        patch.object(client.entities, "get_protein", get_protein),
        patch.object(client.entities, "get_ligand", get_ligand),
    ):
        assert (
            _abfe_default_name_from_entities(
                protein=protein,
                pose=pose,
                client=client,
            )
            == "ABFE: MyProt with unknown pose"
        )
    get_protein.assert_not_called()
    get_ligand.assert_not_called()


def test_abfe_default_name_api_error_falls_back_to_id_lv0(client: DeepOriginClient):
    """When get_protein fails, fall back to the protein entity ID string."""
    protein = Protein(name="p", id="prot-123", remote_path="testing/p.pdb")
    pose = Pose(
        ligand_id="lig-456", id="pose-1", smiles="CCO", remote_path="testing/l.sdf"
    )
    with (
        patch.object(
            client.entities, "get_protein", side_effect=OSError("unavailable")
        ),
        patch.object(client.entities, "get_ligand", return_value={"name": "Named"}),
    ):
        assert (
            _abfe_default_name_from_entities(
                protein=protein,
                pose=pose,
                client=client,
            )
            == "ABFE: prot-123 with Named"
        )


def test_entity_label_helpers_lv0():
    """Entity helpers match platform field precedence."""
    assert (
        _protein_display_name_from_entity(
            entity={"gene_symbol": "GENE", "pdb_id": "1x"},
            fallback_id="fid",
        )
        == "1x"
    )
    assert (
        _ligand_display_label_from_entity(
            entity={"name": "", "smiles": "N"},
            fallback_id="lid",
        )
        == "N"
    )


def test_abfe_prepared_system_does_not_auto_name(client: DeepOriginClient):
    """prepared_system-only mode leaves name unset unless provided."""
    prepared_system = PreparedSystem(
        binding_xml_path="path/binding.xml",
        solvation_xml_path="path/solvation.xml",
        system_pdb_path="path/system.pdb",
        pose1_id="pose-1",
        protein_id="prot-1",
        ligand1_id="lig-1",
    )
    abfe = ABFE(prepared_system=prepared_system, client=client)
    assert abfe.name is None


def test_abfe_combined_auto_names(
    client: DeepOriginClient,
    registered_protein: Protein,
    registered_ligand: Ligand,
) -> None:
    """Combined mode auto-generates a name from protein and ligand entities."""
    from deeporigin.drug_discovery import BRD_DATA_DIR

    pose = Pose.from_sdf(
        BRD_DATA_DIR / "brd-2.sdf",
        ligand=registered_ligand,
        protein_id=registered_protein.id,
        client=client,
    )
    abfe = ABFE(protein=registered_protein, pose=pose, client=client)
    assert abfe.name is not None
    assert abfe.name.startswith("ABFE:")
    assert "brd" in abfe.name.lower()


def test_abfe_accepts_explicit_name_override_lv0():
    """ABFE should respect an explicit name override."""
    prepared_system = PreparedSystem(
        binding_xml_path="path/binding.xml",
        solvation_xml_path="path/solvation.xml",
        system_pdb_path="path/system.pdb",
        pose1_id="pose-1",
        protein_id="prot-1",
        ligand1_id="lig-1",
    )
    abfe = ABFE(prepared_system=prepared_system, name="Custom ABFE label")
    assert abfe.name == "Custom ABFE label"


def test_abfe_merged_result_data_for_execution_includes_sysprep_rows() -> None:
    """Trajectory paths may live on system-prep rows under a different tool_key."""
    abfe_tool_key = TOOL_KEYS_AND_VERSIONS["abfe"]["tool_key"]
    sysprep_tool_key = TOOL_KEYS_AND_VERSIONS["sysprep"]["tool_key"]
    response = {
        "data": [
            {
                "tool_key": sysprep_tool_key,
                "data": {
                    "system_pdb_file_path": "tool-runs/job/workflow/system.pdb",
                },
            },
            {
                "tool_key": abfe_tool_key,
                "data": {
                    "binding_analysis": [
                        {
                            "repeat": 1,
                            "trajectories": {"window_1": "tool-runs/job/window_1.xtc"},
                        }
                    ],
                },
            },
        ]
    }
    merged = _abfe_merged_result_data_for_execution(
        response,
        execution_tool_key=abfe_tool_key,
    )
    assert merged is not None
    assert merged["system_pdb_file_path"] == "tool-runs/job/workflow/system.pdb"
    assert merged["binding_analysis"][0]["trajectories"]["window_1"].endswith(
        "window_1.xtc"
    )


def test_abfe_remote_system_pdb_path_from_prepared_system_binding_xml() -> None:
    ps = PreparedSystem(
        binding_xml_path="tool-runs/uuid/bsm_system.xml",
        solvation_xml_path="tool-runs/uuid/solv.xml",
        system_pdb_path="",
        pose1_id="pose-1",
    )
    assert _abfe_remote_system_pdb_path_from_prepared_system(ps) == (
        "tool-runs/uuid/system.pdb"
    )
    assert (
        _abfe_remote_system_pdb_path(
            {"binding_xml_file_path": "tool-runs/uuid/bsm_system.xml"}
        )
        == "tool-runs/uuid/system.pdb"
    )


def test_abfe_trajectory_topology_uses_solute_pdb_for_fep_windows() -> None:
    data = {
        "system_pdb_file_path": "tool-runs/uuid/system.pdb",
        "solute_pdb_file_path": "tool-runs/uuid/solute.pdb",
        "solvation_xml_ligand_file_path": "tool-runs/uuid/solvation_ligand.xml",
    }
    assert (
        _abfe_remote_trajectory_topology_path(data, step="binding")
        == "tool-runs/uuid/solute.pdb"
    )
    assert (
        _abfe_remote_trajectory_topology_path(data, step="solvation")
        == "tool-runs/uuid/solvation_ligand.xml"
    )
    assert (
        _abfe_remote_trajectory_topology_path(data, step="md")
        == "tool-runs/uuid/system.pdb"
    )


def test_abfe_systemprep_xml_to_pdb_ligand_chain_only_for_solvation(
    tmp_path: Path,
) -> None:
    """Solvation solute trajectories contain ligand atoms only (no ions or water)."""
    xml_src = (
        Path(__file__).resolve().parent
        / "fixtures/files/tool-runs/d037ce61-c52e-49bc-9507-1f300993d9fe/solvation_ligand.xml"
    )
    xml_path = tmp_path / "solvation_ligand.xml"
    shutil.copy(xml_src, xml_path)
    pdb_path = _abfe_systemprep_xml_to_pdb(
        str(xml_path),
        exclude_solvent=True,
        chain_types=frozenset({"Ligand"}),
    )
    pdb_text = Path(pdb_path).read_text(encoding="utf-8")
    atom_lines = [line for line in pdb_text.splitlines() if line.startswith("HETATM")]
    assert len(atom_lines) == 82
    assert "HOH" not in pdb_text
    assert "Cl-" not in pdb_text
    assert atom_lines[0][30:54].strip().startswith("14.547")
    assert " B   1" in pdb_text


def test_abfe_prepare_trajectory_topology_removes_retained_water(
    tmp_path: Path,
) -> None:
    pdb = tmp_path / "solute.pdb"
    pdb.write_text(
        "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N\n"
        "ATOM      2  CA  ALA A   1       1.000   0.000   0.000  1.00  0.00           C\n"
        "HETATM    3  O   WAT A   2       2.000   0.000   0.000  1.00  0.00           O\n"
        "CONECT    1    2\n"
        "CONECT    3    1\n"
        "END\n",
        encoding="utf-8",
    )
    xtc = tmp_path / "trajectory.xtc"
    xtc.write_bytes(struct.pack(">ii", 1995, 2))

    prepared = Path(
        _abfe_prepare_trajectory_topology(
            pdb_path=str(pdb),
            trajectory_path=str(xtc),
            step="binding",
        )
    )

    assert prepared != pdb
    text = prepared.read_text(encoding="utf-8")
    assert " WAT " not in text
    assert "CONECT    1    2" in text
    assert "CONECT    3    1" not in text


def test_abfe_from_dto_refuses_to_switch_project(client: DeepOriginClient) -> None:
    """A run from another project needs a client bound to that project."""
    abfe_tool_key = TOOL_KEYS_AND_VERSIONS["abfe"]["tool_key"]
    fake_dto = {
        "executionId": "exec-adopt-proj",
        "status": "Completed",
        "projectId": "proj-from-exec",
        "tool": {"key": abfe_tool_key, "version": "0.1.0"},
        "userInputs": {
            "steps": ["abfe"],
            "prepared_system": {
                "binding_xml_file_path": "remote/binding.xml",
                "solvation_xml_ligand_file_path": "remote/solvation.xml",
                "protein_id": "prot-1",
                "ligand1_id": "lig-1",
            },
            "binding": {"steps": 1, "repeats": 1, "n_windows": 2},
            "solvation": {"steps": 1, "repeats": 1, "n_windows": 2},
        },
    }
    selected = client.project_id
    with pytest.raises(DeepOriginException, match="will not change"):
        ABFE.from_dto(fake_dto, client=client)

    abfe = ABFE.from_dto(fake_dto, client=client.for_project("proj-from-exec"))

    assert abfe.client.project_id == "proj-from-exec"
    assert client.project_id == selected


def test_abfe_from_id_hydrates_from_fetched_dto(
    client: DeepOriginClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``ABFE.from_id`` fetches the DTO and hydrates through ``from_dto``."""
    fake_dto = {
        "executionId": "exec-from-id",
        "status": "Completed",
        "tool": {"key": TOOL_KEYS_AND_VERSIONS["abfe"]["tool_key"], "version": "0.1.0"},
        "userInputs": {
            "steps": ["abfe"],
            "prepared_system": {
                "binding_xml_file_path": "remote/binding.xml",
                "solvation_xml_ligand_file_path": "remote/solvation.xml",
                "protein_id": "prot-1",
                "ligand1_id": "lig-1",
            },
            "binding": {"steps": 1, "repeats": 1, "n_windows": 2},
            "solvation": {"steps": 1, "repeats": 1, "n_windows": 2},
        },
    }
    monkeypatch.setattr(client.executions, "get", lambda _id: fake_dto)

    assert ABFE.from_id("exec-from-id", client=client).id == "exec-from-id"


def test_abfe_show_trajectory_from_dto_uses_merged_results(
    client: DeepOriginClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """from_id-style ABFE (no system_pdb in inputs) resolves paths from results only."""
    abfe_tool_key = TOOL_KEYS_AND_VERSIONS["abfe"]["tool_key"]
    fake_dto = {
        "executionId": "exec-traj",
        "status": "Completed",
        "tool": {"key": abfe_tool_key, "version": "0.1.0"},
        "userInputs": {
            "steps": ["abfe"],
            "prepared_system": {
                "binding_xml_file_path": "tool-runs/prep/bsm_system.xml",
                "solvation_xml_ligand_file_path": "tool-runs/prep/solvation.xml",
                "protein_id": "prot-1",
                "ligand1_id": "lig-1",
            },
            "binding": {"steps": 1, "repeats": 1, "n_windows": 2},
            "solvation": {"steps": 1, "repeats": 1, "n_windows": 2},
        },
    }
    abfe = ABFE.from_dto(fake_dto, client=client)
    result_response = {
        "data": [
            {
                "tool_key": abfe_tool_key,
                "data": {
                    "system_pdb_file_path": "tool-runs/prep/system.pdb",
                    "solute_pdb_file_path": "tool-runs/prep/solute.pdb",
                    "binding_analysis": [
                        {
                            "repeat": 1,
                            "trajectories": {
                                "window_1": "tool-runs/prep/window_1.xtc",
                            },
                        }
                    ],
                },
            }
        ]
    }

    def fake_results_get(**_kwargs: object) -> dict:
        return result_response

    downloads: list[str] = []

    def fake_download(remote_path: str, **kwargs: object) -> str:
        downloads.append(remote_path)
        return f"/tmp/{Path(remote_path).name}"

    monkeypatch.setattr(client.results, "get", fake_results_get)
    monkeypatch.setattr(client.files, "download", fake_download)
    monkeypatch.setattr(
        "deeporigin.drug_discovery.abfe._abfe_prepare_trajectory_topology",
        lambda *, pdb_path, **_kwargs: pdb_path,
    )
    monkeypatch.setattr(
        "deeporigin.viz.molstar_html.render_trajectory_html",
        lambda **kw: "<html/>",
    )
    monkeypatch.setattr(
        "deeporigin.utils.notebook.render_html",
        lambda html: html,
    )

    out = abfe.show_trajectory(step="binding", window=1, show_progress=False)
    assert out == "<html/>"
    assert "tool-runs/prep/solute.pdb" in downloads
    assert "tool-runs/prep/system.pdb" not in downloads
    assert "tool-runs/prep/window_1.xtc" in downloads


def test_abfe_merged_result_data_combines_multiple_abfe_rows() -> None:
    """Prep and FEP payloads may both use the ABFE tool_key in one execution."""
    abfe_tool_key = TOOL_KEYS_AND_VERSIONS["abfe"]["tool_key"]
    response = {
        "data": [
            {
                "tool_key": abfe_tool_key,
                "data": {
                    "protein_id": "0CP278VTT8WJQ",
                    "ligand1_id": "0CPN2KTJT8S0D",
                    "system_pdb_file_path": "tool-runs/job/workflow/system.pdb",
                },
            },
            {
                "tool_key": abfe_tool_key,
                "data": {
                    "total": -12.37,
                    "unit": "kcal/mol",
                    "binding_analysis": [
                        {
                            "repeat": 1,
                            "trajectories": {"window_1": "tool-runs/job/window_1.xtc"},
                        }
                    ],
                },
            },
        ]
    }
    merged = _abfe_merged_result_data(response, tool_key=abfe_tool_key)
    assert merged is not None
    assert merged["system_pdb_file_path"] == "tool-runs/job/workflow/system.pdb"
    assert merged["total"] == pytest.approx(-12.37)
    assert isinstance(merged["binding_analysis"], list)
    assert merged["binding_analysis"][0]["trajectories"]["window_1"].endswith(
        "window_1.xtc"
    )


def test_abfe_results_dataframe_filters_non_abfe_tool_key() -> None:
    """System-prep rows are excluded from the ABFE summary table."""
    abfe_tool_key = TOOL_KEYS_AND_VERSIONS["abfe"]["tool_key"]
    sysprep_tool_key = TOOL_KEYS_AND_VERSIONS["sysprep"]["tool_key"]
    response = {
        "data": [
            {
                "id": "0AHB8MB528R9W",
                "tool_key": sysprep_tool_key,
                "compute_job_id": "632897da-a88b-4868-8b34-0cfc01138c56",
                "data": {
                    "protein_id": "08BSPN9SNYVEA",
                    "ligand1_id": "08CEYMV4DYV39",
                    "system_pdb_file_path": "tool-runs/.../system.pdb",
                },
            },
            {
                "id": "0AHBHNP1A8RBN",
                "tool_key": abfe_tool_key,
                "compute_job_id": "632897da-a88b-4868-8b34-0cfc01138c56",
                "data": {
                    "total": -2379.462,
                    "unit": "kcal/mol",
                    "protein_id": "08BSPN9SNYVEA",
                    "ligand1_id": "08CEYMV4DYV39",
                    "binding": -667.732,
                    "solvation": -3058.659,
                    "binding_analysis": [{"repeat": 1}],
                },
            },
        ]
    }
    df = _abfe_results_dataframe(response, tool_key=abfe_tool_key)
    assert df is not None
    assert len(df) == 1
    assert df.iloc[0]["protein_id"] == "08BSPN9SNYVEA"
    assert df.iloc[0]["total"] == pytest.approx(-2379.462)
    assert df.iloc[0]["unit"] == "kcal/mol"
    assert "binding_analysis" not in df.columns


def test_abfe_get_results_returns_abfe_row(monkeypatch: pytest.MonkeyPatch) -> None:
    """get_results syncs and returns only deeporigin.abfe-end-to-end rows."""
    abfe_tool_key = TOOL_KEYS_AND_VERSIONS["abfe"]["tool_key"]
    sysprep_tool_key = TOOL_KEYS_AND_VERSIONS["sysprep"]["tool_key"]
    prepared_system = PreparedSystem(
        binding_xml_path="path/binding.xml",
        solvation_xml_path="path/solvation.xml",
        system_pdb_path="path/system.pdb",
        pose1_id="pose-1",
    )
    abfe = ABFE(prepared_system=prepared_system)
    abfe._id = "exec-123"
    abfe.status = "Completed"
    platform_response = {
        "data": [
            {
                "tool_key": sysprep_tool_key,
                "data": {"protein_id": "prep-only"},
            },
            {
                "tool_key": abfe_tool_key,
                "data": {
                    "total": -1.0,
                    "unit": "kcal/mol",
                    "protein_id": "prot-1",
                    "ligand1_id": "lig-1",
                },
            },
        ]
    }
    monkeypatch.setattr(abfe, "sync", MagicMock())
    monkeypatch.setattr(
        Execution,
        "get_results",
        lambda self, **kwargs: platform_response,
    )
    df = abfe.get_results()
    assert isinstance(df, pd.DataFrame)
    assert df.iloc[0]["protein_id"] == "prot-1"
    assert df.iloc[0]["total"] == pytest.approx(-1.0)
    abfe.sync.assert_called_once()
