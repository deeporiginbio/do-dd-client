"""Local mock-server tests for :class:`~deeporigin.drug_discovery.enumerator.Enumerator`."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd
import pytest
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors

from deeporigin.drug_discovery import Enumerator, Ligand
from deeporigin.platform.constants import TOOL_KEYS_AND_VERSIONS
from deeporigin.utils.constants import (
    ENUMERATOR_AVAILABLE_REACTIONS_COLUMNS,
    ENUMERATOR_RDKIT_DESCRIPTOR_COLUMNS,
    ENUMERATOR_RESULTS_CSV_COLUMNS,
)
from tests.conftest import check_tool_exists
from tests.mock_server.routers.tools import MOCK_ENUMERATOR_AVAILABLE_PRODUCTS

if TYPE_CHECKING:
    from deeporigin.platform.client import DeepOriginClient

_PARENT_SMILES = "Brc1ccccc1"
_SUZUKI_SITE = {
    "reaction_id": "suzuki",
    "reactant_role": "core_halide",
    "atom_indices": [0, 1],
}


def _assert_tool_available(client: DeepOriginClient) -> None:
    """Skip-safe check that the enumerator tool is registered."""
    cfg = TOOL_KEYS_AND_VERSIONS["enumerator"]
    assert check_tool_exists(client, cfg["tool_key"], cfg["tool_version"])


# -- run() end-to-end (mock server) -------------------------------------------


def test_enumerator_scaffold_run_returns_dataframe(client: DeepOriginClient) -> None:
    """SCAFFOLD run returns a descriptor-enriched DataFrame in MMP mode."""
    _assert_tool_available(client)
    parent = Ligand.from_smiles(_PARENT_SMILES)
    enum = Enumerator(ligand=parent, job_type="SCAFFOLD", replace_ix=3, client=client)

    df = enum.run()

    assert isinstance(df, pd.DataFrame)
    assert not df.empty
    for column in ENUMERATOR_RESULTS_CSV_COLUMNS:
        assert column in df.columns
    for column in ENUMERATOR_RDKIT_DESCRIPTOR_COLUMNS:
        assert column in df.columns
    assert set(df["enumeration_mode"]) == {"MMP"}
    assert set(df["job_type"]) == {"SCAFFOLD"}
    assert enum.status == "Completed"
    assert enum.id is not None
    assert enum.cap_hit is False


def test_enumerator_analogue_run_returns_dataframe(client: DeepOriginClient) -> None:
    """ANALOGUE accepts multiple replace_ix and returns a DataFrame."""
    _assert_tool_available(client)
    parent = Ligand.from_smiles(_PARENT_SMILES)
    enum = Enumerator(
        ligand=parent,
        job_type="ANALOGUE",
        replace_ix=[3, 4],
        client=client,
    )

    df = enum.run()

    assert isinstance(df, pd.DataFrame)
    assert not df.empty
    assert set(df["job_type"]) == {"ANALOGUE"}


def test_enumerator_available_reactions_returns_dataframe(
    client: DeepOriginClient,
) -> None:
    """AVAILABLE_REACTIONS returns the reaction-site DataFrame (no CSV)."""
    _assert_tool_available(client)
    parent = Ligand.from_smiles(_PARENT_SMILES)
    enum = Enumerator(ligand=parent, job_type="AVAILABLE_REACTIONS", client=client)

    df = enum.run()

    assert isinstance(df, pd.DataFrame)
    assert not df.empty
    assert list(df.columns[: len(ENUMERATOR_AVAILABLE_REACTIONS_COLUMNS)]) == list(
        ENUMERATOR_AVAILABLE_REACTIONS_COLUMNS
    )
    assert "suzuki" in set(df["reaction_id"])
    assert enum.cap_hit is None


def test_enumerator_reaction_run_returns_dataframe(client: DeepOriginClient) -> None:
    """REACTION enumerates against explicit reaction sites and returns a DataFrame."""
    _assert_tool_available(client)
    parent = Ligand.from_smiles(_PARENT_SMILES)
    enum = Enumerator(
        ligand=parent,
        job_type="REACTION",
        reaction_sites=[_SUZUKI_SITE],
        client=client,
    )

    df = enum.run()

    assert isinstance(df, pd.DataFrame)
    assert not df.empty
    assert set(df["enumeration_mode"]) == {"REACTION"}
    assert set(df["reaction_id"]) == {"suzuki"}
    assert df["building_block_id"].astype(str).str.len().gt(0).all()


# -- payload construction (no network beyond client init) ---------------------


def test_enumerator_scaffold_payload(client: DeepOriginClient) -> None:
    """SCAFFOLD payload carries replace_ix, MMP params, and top-level sync."""
    parent = Ligand.from_smiles(_PARENT_SMILES)
    enum = Enumerator(
        ligand=parent,
        job_type="SCAFFOLD",
        replace_ix=3,
        radius=2,
        max_fragment_size=5,
        client=client,
    )
    payload = enum._make_payload(sync=True)

    inputs = payload["inputs"]
    assert payload["sync"] is True
    assert "sync" not in inputs
    assert inputs["ligand"] == {"smiles": _PARENT_SMILES}
    assert inputs["job_type"] == "SCAFFOLD"
    assert inputs["replace_ix"] == [3]
    assert inputs["radius"] == 2
    assert inputs["max_fragment_size"] == 5
    assert "reaction_sites" not in inputs


def test_enumerator_reaction_payload(client: DeepOriginClient) -> None:
    """REACTION payload carries cleaned reaction_sites and no MMP params."""
    parent = Ligand.from_smiles(_PARENT_SMILES)
    enum = Enumerator(
        ligand=parent,
        job_type="REACTION",
        reaction_sites=[{**_SUZUKI_SITE, "extra": "ignored"}],
        client=client,
    )
    inputs = enum._make_payload(sync=True)["inputs"]

    assert inputs["reaction_sites"] == [_SUZUKI_SITE]
    assert "replace_ix" not in inputs
    assert "radius" not in inputs


def test_enumerator_available_reactions_payload(client: DeepOriginClient) -> None:
    """AVAILABLE_REACTIONS payload carries only the ligand and job_type."""
    parent = Ligand.from_smiles(_PARENT_SMILES)
    enum = Enumerator(ligand=parent, job_type="AVAILABLE_REACTIONS", client=client)
    inputs = enum._make_payload(sync=True)["inputs"]

    assert set(inputs) == {"ligand", "job_type"}


def test_enumerator_payload_includes_ligand_id(client: DeepOriginClient) -> None:
    """A ligand id is echoed into the payload ligand block."""
    parent = Ligand.from_smiles(_PARENT_SMILES)
    parent.id = "lig-123"
    enum = Enumerator(ligand=parent, job_type="SCAFFOLD", replace_ix=0, client=client)
    inputs = enum._make_payload(sync=True)["inputs"]

    assert inputs["ligand"] == {"smiles": _PARENT_SMILES, "id": "lig-123"}


# -- validation ----------------------------------------------------------------


def test_enumerator_rejects_unknown_job_type(client: DeepOriginClient) -> None:
    """An unknown job_type raises ValueError."""
    parent = Ligand.from_smiles(_PARENT_SMILES)
    with pytest.raises(ValueError, match="Unknown job_type"):
        Enumerator(ligand=parent, job_type="MUTATE", replace_ix=0, client=client)


def test_enumerator_scaffold_requires_single_replace_ix(
    client: DeepOriginClient,
) -> None:
    """SCAFFOLD requires exactly one replace_ix."""
    parent = Ligand.from_smiles(_PARENT_SMILES)
    with pytest.raises(ValueError, match="exactly one replace_ix"):
        Enumerator(ligand=parent, job_type="SCAFFOLD", replace_ix=[0, 1], client=client)


def test_enumerator_scaffold_requires_replace_ix(client: DeepOriginClient) -> None:
    """SCAFFOLD without replace_ix raises."""
    parent = Ligand.from_smiles(_PARENT_SMILES)
    with pytest.raises(ValueError, match="requires replace_ix"):
        Enumerator(ligand=parent, job_type="SCAFFOLD", client=client)


def test_enumerator_analogue_requires_replace_ix(client: DeepOriginClient) -> None:
    """ANALOGUE without replace_ix raises."""
    parent = Ligand.from_smiles(_PARENT_SMILES)
    with pytest.raises(ValueError, match="requires replace_ix"):
        Enumerator(ligand=parent, job_type="ANALOGUE", client=client)


def test_enumerator_reaction_requires_sites(client: DeepOriginClient) -> None:
    """REACTION without reaction_sites raises."""
    parent = Ligand.from_smiles(_PARENT_SMILES)
    with pytest.raises(ValueError, match="non-empty reaction_sites"):
        Enumerator(ligand=parent, job_type="REACTION", client=client)


def test_enumerator_reaction_rejects_replace_ix(client: DeepOriginClient) -> None:
    """REACTION with replace_ix raises."""
    parent = Ligand.from_smiles(_PARENT_SMILES)
    with pytest.raises(ValueError, match="replace_ix is not allowed"):
        Enumerator(
            ligand=parent,
            job_type="REACTION",
            reaction_sites=[_SUZUKI_SITE],
            replace_ix=0,
            client=client,
        )


def test_enumerator_available_reactions_rejects_extra_inputs(
    client: DeepOriginClient,
) -> None:
    """AVAILABLE_REACTIONS with replace_ix raises."""
    parent = Ligand.from_smiles(_PARENT_SMILES)
    with pytest.raises(ValueError, match="AVAILABLE_REACTIONS takes only a ligand"):
        Enumerator(
            ligand=parent,
            job_type="AVAILABLE_REACTIONS",
            replace_ix=0,
            client=client,
        )


def test_enumerator_rejects_radius_out_of_range(client: DeepOriginClient) -> None:
    """radius above the allowed maximum raises."""
    parent = Ligand.from_smiles(_PARENT_SMILES)
    with pytest.raises(ValueError, match="radius must be between"):
        Enumerator(
            ligand=parent,
            job_type="SCAFFOLD",
            replace_ix=0,
            radius=6,
            client=client,
        )


def test_enumerator_rejects_max_fragment_size_out_of_range(
    client: DeepOriginClient,
) -> None:
    """max_fragment_size above the allowed maximum raises."""
    parent = Ligand.from_smiles(_PARENT_SMILES)
    with pytest.raises(ValueError, match="max_fragment_size must be between"):
        Enumerator(
            ligand=parent,
            job_type="SCAFFOLD",
            replace_ix=0,
            max_fragment_size=16,
            client=client,
        )


def test_enumerator_ignores_mmp_bounds_for_non_mmp_modes(
    client: DeepOriginClient,
) -> None:
    """radius / max_fragment_size bounds are not enforced outside MMP modes."""
    parent = Ligand.from_smiles(_PARENT_SMILES)
    enum = Enumerator(
        ligand=parent,
        job_type="AVAILABLE_REACTIONS",
        radius=99,
        max_fragment_size=99,
        client=client,
    )

    assert enum.job_type == "AVAILABLE_REACTIONS"


# -- rehydration ---------------------------------------------------------------


def test_enumerator_from_dto_rehydrates_inputs(client: DeepOriginClient) -> None:
    """from_dto restores ligand SMILES and mode-specific inputs."""
    _assert_tool_available(client)
    parent = Ligand.from_smiles(_PARENT_SMILES)
    enum = Enumerator(ligand=parent, job_type="SCAFFOLD", replace_ix=3, client=client)
    enum.run()

    restored = Enumerator.from_dto(enum.dto, client=client)

    assert restored.job_type == "SCAFFOLD"
    assert restored.ligand.smiles == _PARENT_SMILES
    assert restored.replace_ix == [3]


def test_enumerator_from_dto_rejects_missing_job_type(
    client: DeepOriginClient,
) -> None:
    """from_dto fails fast when the stored inputs carry no usable job_type."""
    _assert_tool_available(client)
    parent = Ligand.from_smiles(_PARENT_SMILES)
    enum = Enumerator(ligand=parent, job_type="SCAFFOLD", replace_ix=3, client=client)
    enum.run()

    dto = dict(enum.dto)
    inputs = dict(dto.get("userInputs") or dto.get("inputs") or {})
    inputs.pop("job_type", None)
    dto["userInputs"] = inputs
    dto["inputs"] = inputs

    with pytest.raises(ValueError, match="unknown job_type"):
        Enumerator.from_dto(dto, client=client)


# -- product cap, seed and execution name (mock server) -------------------------

_DEFAULT_PRODUCTS = ["Cc1ccccc1", "CCc1ccccc1"]
_DEFAULT_REACTION_PRODUCTS = ["c1ccc(-c2ccccc2)cc1", "c1ccc(-c2ccncc2)cc1"]
_CAP = 10
_RUN_NAME = "site-1"


def _scaffold(client: DeepOriginClient, **kwargs: object) -> Enumerator:
    """Build a SCAFFOLD enumerator on the mock client, plus ``kwargs``."""
    return Enumerator(
        ligand=Ligand.from_smiles(_PARENT_SMILES),
        job_type="SCAFFOLD",
        replace_ix=3,
        client=client,
        **kwargs,
    )


def test_run_respects_target_count_on_mock(client: DeepOriginClient) -> None:
    """The mock returns exactly the requested number of distinct, valid products."""
    _assert_tool_available(client)
    enum = _scaffold(client, target_count=_CAP)

    df = enum.run()

    assert len(df) == _CAP
    assert df["smiles"].is_unique
    assert all(Chem.MolFromSmiles(smiles) is not None for smiles in df["smiles"])
    assert _PARENT_SMILES not in set(df["smiles"])
    assert list(df["row_id"]) == list(range(1, _CAP + 1))
    for column in ENUMERATOR_RESULTS_CSV_COLUMNS + ENUMERATOR_RDKIT_DESCRIPTOR_COLUMNS:
        assert column in df.columns


def test_target_count_and_seed_reach_the_stored_execution(
    client: DeepOriginClient,
) -> None:
    """The inputs the SDK sent are the ones the platform recorded."""
    _assert_tool_available(client)
    enum = _scaffold(client, target_count=_CAP, seed=5)
    enum.run()

    recorded = client.executions.get(enum.id)["userInputs"]

    assert recorded["target_count"] == _CAP
    assert recorded["seed"] == 5


def test_default_run_sends_no_new_inputs(client: DeepOriginClient) -> None:
    """A default run records neither input and no name."""
    _assert_tool_available(client)
    enum = _scaffold(client)
    enum.run()

    stored = client.executions.get(enum.id)

    assert "target_count" not in stored["userInputs"]
    assert "seed" not in stored["userInputs"]
    assert stored["name"] is None


def test_cap_hit_is_exposed_after_run(client: DeepOriginClient) -> None:
    """``cap_hit`` is true when the run reached ``target_count`` and false otherwise."""
    _assert_tool_available(client)
    available = MOCK_ENUMERATOR_AVAILABLE_PRODUCTS

    binding = _scaffold(client, target_count=available - 1)
    assert len(binding.run()) == available - 1
    assert binding.cap_hit is True

    exact = _scaffold(client, target_count=available)
    assert len(exact.run()) == available
    assert exact.cap_hit is True

    larger = _scaffold(client, target_count=available + 40)
    assert len(larger.run()) == available
    assert larger.cap_hit is False


def test_same_seed_returns_same_rows_and_other_seed_differs(
    client: DeepOriginClient,
) -> None:
    """One seed gives one selection; another seed picks different products."""
    _assert_tool_available(client)

    first = _scaffold(client, target_count=_CAP, seed=1).run()
    again = _scaffold(client, target_count=_CAP, seed=1).run()
    other = _scaffold(client, target_count=_CAP, seed=2).run()

    assert list(first["smiles"]) == list(again["smiles"])
    assert set(first["smiles"]) != set(other["smiles"])


def test_seed_zero_is_sent_and_recorded(client: DeepOriginClient) -> None:
    """A seed of 0 is sent as a real value and the run is repeatable."""
    _assert_tool_available(client)
    enum = _scaffold(client, target_count=_CAP, seed=0)
    zero = enum.run()
    again = _scaffold(client, target_count=_CAP, seed=0).run()

    assert client.executions.get(enum.id)["userInputs"]["seed"] == 0
    assert list(zero["smiles"]) == list(again["smiles"])


def test_target_count_applies_to_reaction_mode(client: DeepOriginClient) -> None:
    """REACTION honours the cap too and keeps its reaction columns."""
    _assert_tool_available(client)
    enum = Enumerator(
        ligand=Ligand.from_smiles(_PARENT_SMILES),
        job_type="REACTION",
        reaction_sites=[_SUZUKI_SITE],
        target_count=_CAP,
        seed=4,
        client=client,
    )

    df = enum.run()

    assert len(df) == _CAP
    assert set(df["enumeration_mode"]) == {"REACTION"}
    assert set(df["reaction_id"]) == {"suzuki"}
    assert enum.cap_hit is True


def test_default_run_is_unchanged_on_mock(client: DeepOriginClient) -> None:
    """With no cap the mock returns the same two products it always did."""
    _assert_tool_available(client)
    enum = _scaffold(client)

    df = enum.run()

    assert list(df["smiles"]) == _DEFAULT_PRODUCTS
    assert list(df["row_id"]) == [1, 2]
    assert enum.cap_hit is False


def test_default_reaction_run_is_unchanged_on_mock(client: DeepOriginClient) -> None:
    """With no cap a REACTION run returns the same two biaryls it always did."""
    _assert_tool_available(client)
    enum = Enumerator(
        ligand=Ligand.from_smiles(_PARENT_SMILES),
        job_type="REACTION",
        reaction_sites=[_SUZUKI_SITE],
        client=client,
    )

    df = enum.run()

    assert list(df["smiles"]) == _DEFAULT_REACTION_PRODUCTS
    assert enum.cap_hit is False


def test_name_reaches_the_execution_record(client: DeepOriginClient) -> None:
    """A name set before the run is stored on the execution and read back."""
    _assert_tool_available(client)
    enum = _scaffold(client)
    enum.name = _RUN_NAME

    enum.run()

    assert client.executions.get(enum.id)["name"] == _RUN_NAME
    assert enum.name == _RUN_NAME


def test_name_is_stored_for_site_discovery_too(client: DeepOriginClient) -> None:
    """Every job type carries the name, including AVAILABLE_REACTIONS."""
    _assert_tool_available(client)
    enum = Enumerator(
        ligand=Ligand.from_smiles(_PARENT_SMILES),
        job_type="AVAILABLE_REACTIONS",
        client=client,
    )
    enum.name = _RUN_NAME

    enum.run()

    assert client.executions.get(enum.id)["name"] == _RUN_NAME


def test_from_dto_round_trip_restores_results_and_cap_hit(
    client: DeepOriginClient,
) -> None:
    """A rehydrated run reads the same rows and reports the same ``cap_hit``."""
    _assert_tool_available(client)
    for target_count, expected_cap_hit in (
        (_CAP, True),
        (MOCK_ENUMERATOR_AVAILABLE_PRODUCTS + 1, False),
    ):
        enum = _scaffold(client, target_count=target_count, seed=3)
        enum.name = _RUN_NAME
        original = enum.run()

        restored = Enumerator.from_dto(client.executions.get(enum.id), client=client)

        assert restored.target_count == target_count
        assert restored.seed == 3
        assert restored.name == _RUN_NAME
        assert restored.cap_hit is None
        pd.testing.assert_frame_equal(restored.get_results(), original)
        assert restored.cap_hit is expected_cap_hit
        assert enum.cap_hit is expected_cap_hit


def test_from_dto_round_trip_of_a_default_run(client: DeepOriginClient) -> None:
    """A run made without the new inputs rehydrates with them unset."""
    _assert_tool_available(client)
    enum = _scaffold(client)
    original = enum.run()

    restored = Enumerator.from_dto(client.executions.get(enum.id), client=client)

    assert restored.target_count is None
    assert restored.seed is None
    assert restored.name is None
    pd.testing.assert_frame_equal(restored.get_results(), original)
    assert restored.cap_hit is False


# -- the mock's contract with the served tool ----------------------------------
#
# The served tool bounds a run by target_count but does not promise to reach it:
# ANALOGUE counts replacements before it de-duplicates its products, and a
# REACTION site contributes its partners once. cap_hit therefore reports only
# "the run reached the count it was asked for". The mock reproduces that shape so
# a test or a doc sentence that assumes exact delivery cannot stay green here.


def _analogue(client: DeepOriginClient, **kwargs: object) -> Enumerator:
    """Build an ANALOGUE enumerator on the mock client, plus ``kwargs``."""
    return Enumerator(
        ligand=Ligand.from_smiles(_PARENT_SMILES),
        job_type="ANALOGUE",
        replace_ix=[3, 4],
        client=client,
        **kwargs,
    )


def _reaction(
    client: DeepOriginClient, sites: list[dict], **kwargs: object
) -> Enumerator:
    """Build a REACTION enumerator on ``sites`` on the mock client, plus ``kwargs``."""
    return Enumerator(
        ligand=Ligand.from_smiles(_PARENT_SMILES),
        job_type="REACTION",
        reaction_sites=sites,
        client=client,
        **kwargs,
    )


def test_analogue_returns_fewer_products_than_requested_with_cap_hit_false(
    client: DeepOriginClient,
) -> None:
    """A short ANALOGUE run does not mean the parent was exhausted."""
    _assert_tool_available(client)
    short = _analogue(client, target_count=_CAP, seed=1)

    df = short.run()

    assert len(df) < _CAP
    assert short.cap_hit is False
    reachable = _analogue(client, target_count=MOCK_ENUMERATOR_AVAILABLE_PRODUCTS).run()
    assert len(reachable) > len(df)


def test_analogue_target_count_of_one_can_return_no_rows(
    client: DeepOriginClient,
) -> None:
    """The smallest accepted target_count is the boundary where a run can come back empty."""
    _assert_tool_available(client)
    enum = _analogue(client, target_count=1)

    df = enum.run()

    assert len(df) == 0
    assert enum.cap_hit is False


def test_cap_hit_is_true_only_when_the_run_reached_target_count(
    client: DeepOriginClient,
) -> None:
    """Both sides of the boundary: reaching the count sets the flag, falling short does not."""
    _assert_tool_available(client)
    available = MOCK_ENUMERATOR_AVAILABLE_PRODUCTS

    reached = _scaffold(client, target_count=available)
    assert len(reached.run()) == available
    assert reached.cap_hit is True

    short = _scaffold(client, target_count=available + 1)
    assert len(short.run()) == available
    assert short.cap_hit is False


def test_unseeded_runs_draw_their_own_sample(client: DeepOriginClient) -> None:
    """An unset seed is not seed 0: the tool picks one per execution."""
    _assert_tool_available(client)

    first = _scaffold(client, target_count=_CAP).run()
    second = _scaffold(client, target_count=_CAP).run()
    zero = _scaffold(client, target_count=_CAP, seed=0).run()
    zero_again = _scaffold(client, target_count=_CAP, seed=0).run()

    assert list(first["smiles"]) != list(second["smiles"])
    assert list(zero["smiles"]) == list(zero_again["smiles"])
    assert list(zero["smiles"]) != list(first["smiles"])


def test_single_site_reaction_keeps_its_partners_whatever_the_seed(
    client: DeepOriginClient,
) -> None:
    """One site contributes its partners in a fixed order, so the seed cannot move them."""
    _assert_tool_available(client)

    one = _reaction(client, [_SUZUKI_SITE], target_count=_CAP, seed=1).run()
    two = _reaction(client, [_SUZUKI_SITE], target_count=_CAP, seed=2).run()

    assert list(one["smiles"]) == list(two["smiles"])


def test_multi_site_reaction_samples_with_the_seed(client: DeepOriginClient) -> None:
    """With more than one site there is a choice to make, and the seed makes it."""
    _assert_tool_available(client)
    sites = [
        _SUZUKI_SITE,
        {
            "reaction_id": "suzuki",
            "reactant_role": "core_halide",
            "atom_indices": [2, 3],
        },
    ]

    one = _reaction(client, sites, target_count=_CAP, seed=1).run()
    two = _reaction(client, sites, target_count=_CAP, seed=2).run()

    assert list(one["smiles"]) != list(two["smiles"])


def test_capped_reaction_products_are_not_the_mmp_products(
    client: DeepOriginClient,
) -> None:
    """A capped REACTION run enumerates its own chemistry, not the MMP pool."""
    _assert_tool_available(client)

    mmp = _scaffold(client, target_count=MOCK_ENUMERATOR_AVAILABLE_PRODUCTS).run()
    reaction = _reaction(
        client, [_SUZUKI_SITE], target_count=MOCK_ENUMERATOR_AVAILABLE_PRODUCTS
    ).run()

    assert not set(mmp["smiles"]) & set(reaction["smiles"])


def test_descriptor_columns_describe_the_product(client: DeepOriginClient) -> None:
    """Every descriptor is computed from the product SMILES of its own row."""
    _assert_tool_available(client)

    df = _scaffold(client, target_count=_CAP, seed=1).run()

    for _, row in df.iterrows():
        mol = Chem.MolFromSmiles(row["smiles"])
        assert mol is not None
        assert row["molecular_weight"] == pytest.approx(
            Descriptors.MolWt(mol), abs=0.01
        )
        assert row["logp"] == pytest.approx(Crippen.MolLogP(mol), abs=0.01)
        assert row["hbond_donor_count"] == rdMolDescriptors.CalcNumHBD(mol)
        assert row["hbond_acceptor_count"] == rdMolDescriptors.CalcNumHBA(mol)
        assert row["tpsa"] == pytest.approx(rdMolDescriptors.CalcTPSA(mol), abs=0.01)
        assert row["rotatable_bond_count"] == rdMolDescriptors.CalcNumRotatableBonds(
            mol
        )
