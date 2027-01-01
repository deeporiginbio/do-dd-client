"""Unit tests for candidate_pool (pure pandas and RDKit, no platform client)."""

from __future__ import annotations

import ast
import copy
import dataclasses
import itertools
import json
import logging
import operator
from pathlib import Path
import pickle
import re
import threading
import warnings

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem, DataStructs
from rdkit.Chem import (
    Crippen,
    Descriptors,
    Lipinski,
    rdFingerprintGenerator,
    rdMolDescriptors,
)

from deeporigin.drug_discovery import candidate_pool, candidate_selection
from deeporigin.drug_discovery.candidate_pool import (
    DEFAULT_PROPERTY_FILTERS,
    AssemblyResult,
    StageCount,
    _AmbiguousCore,
    _choose_match,
    assemble_candidates,
    attachment_sites,
    enumeration_to_candidates,
    search_hits_to_candidates,
)
from deeporigin.drug_discovery.candidate_selection import (
    PropertyFilter,
    allocate_budget,
    normalize_structure,
)
from deeporigin.exceptions import StageError
from deeporigin.utils import constants
from deeporigin.utils.constants import (
    CANDIDATE_MAX_SEED,
    CANDIDATE_MORGAN_BITS,
    CANDIDATE_MORGAN_RADIUS,
    CANDIDATE_NOTATION_MARKER,
    CANDIDATE_PROPERTY_REASON_PREFIX,
    CANDIDATE_REASON_BELOW_BUDGET,
    CANDIDATE_REASON_COST_CAP,
    CANDIDATE_REASON_DUPLICATE,
    CANDIDATE_REASON_EXCLUDED_KNOWN,
    CANDIDATE_REASON_FIXED_CORE_LOST,
    CANDIDATE_REASON_MISSING_PROPERTY,
    CANDIDATE_REASON_NO_POSE,
    CANDIDATE_REASON_UNPARSABLE_STRUCTURE,
    CANDIDATE_REASON_UNSUPPORTED_NOTATION,
    CANDIDATE_REASONS,
    CANDIDATE_SITE_SEARCH_LABEL,
    CANDIDATE_STAGES,
    CANDIDATE_TABLE_DTYPES,
)

HIT = "CC(=O)Nc1ccc(O)cc1"
RUN_ID = "abcdefgh-1234"
RUN_PREFIX = "abcdefgh"
BENZENE = "c1ccccc1"
ACETAMIDE_CORE = "c1ccc(cc1)NC(C)=O"
ENHANCED_STEREO = "C[C@H](O)c1ccccc1 |&1:1|"
BORONIC_ACID = "OB(O)c1ccccc1"
TWO_COMPONENT_SALT = "C[NH3+].F[B-](F)(F)F"
MOLECULAR_WEIGHT_WINDOW = "property:molecular_weight <= 500"
LOGP_WINDOW = "property:logp <= 5"
ENUM_S1 = "enum:s1"
ENUM_S2 = "enum:s2"
SEARCH_ECFP4 = "search:ecfp4"
SEARCH_MCS = "search:mcs"
SHARES = {"score": 0.2, "diversity": 0.2, "coverage": 0.6}

# Para-, meta- and ortho-substituted acetanilides: distinct, drug-like structures.
_SUBSTITUENTS = ("Cl", "Br", "F", "C", "CC", "OC", "N", "C#N", "C(F)(F)F", "S", "I")


def _para(substituent: str) -> str:
    return f"CC(=O)Nc1ccc({substituent})cc1"


def _meta(substituent: str) -> str:
    return f"CC(=O)Nc1cccc({substituent})c1"


def _ortho(substituent: str) -> str:
    return f"CC(=O)Nc1ccccc1{substituent}"


def _enum(smiles: list, site: str = "s1", **columns) -> pd.DataFrame:
    """Build the enumeration rows of one site through the adapter."""
    frame = pd.DataFrame(
        {"smiles": smiles, "row_id": range(1, len(smiles) + 1), **columns}
    )
    return enumeration_to_candidates(frame, site=site, parent_smiles=HIT)


def _search(
    smiles: list, mode: str = "ECFP4", scores: list | None = None, **columns
) -> pd.DataFrame:
    """Build the search rows of one mode through the adapter."""
    size = len(smiles)
    frame = pd.DataFrame(
        {
            "smiles": smiles,
            "row_id": range(1, size + 1),
            "score": scores if scores is not None else [0.5] * size,
            "library": ["onepot"] * size,
            **columns,
        }
    )
    return search_hits_to_candidates(frame, mode=mode, parent_smiles=HIT)


def _run(sources: dict, **overrides) -> AssemblyResult:
    """Assemble with defaults that keep every ordinary row."""
    arguments = {"hit_smiles": HIT, "budget": 100, "run_id": RUN_ID, **overrides}
    return assemble_candidates(sources, **arguments)


def _stage(result: AssemblyResult) -> StageCount:
    assert len(result.stages) == 1
    return result.stages[0]


def _fingerprint(smiles: str):
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=CANDIDATE_MORGAN_RADIUS, fpSize=CANDIDATE_MORGAN_BITS
    )
    return generator.GetFingerprint(Chem.MolFromSmiles(smiles))


def _symbols(smiles: str, indices: tuple[int, ...]) -> list[str]:
    mol = Chem.MolFromSmiles(smiles)
    return [mol.GetAtomWithIdx(i).GetSymbol() for i in indices]


def _pool_of_many() -> dict:
    """Three enumeration sites and one search of distinct structures (37 rows)."""
    return {
        ENUM_S1: _enum([_para(x) for x in _SUBSTITUENTS], site="s1"),
        ENUM_S2: _enum([_meta(x) for x in _SUBSTITUENTS], site="s2"),
        "enum:s3": _enum([_ortho(x) for x in _SUBSTITUENTS], site="s3"),
        SEARCH_ECFP4: _search(
            [_para("OCC"), _para("CCC"), _para("NC"), _para("SC")],
            scores=[0.9, 0.8, 0.7, 0.6],
        ),
    }


# -- attachment_sites -----------------------------------------------------------


def test_sites_for_simple_substituted_core() -> None:
    """The substituent of a core becomes one site with its atom indices."""
    sites = attachment_sites("Cc1ccccc1", BENZENE)

    assert sites == {"s1": (0,)}


def test_sites_use_the_index_space_of_the_given_string() -> None:
    """Indices refer to the string as written, not to its canonical form."""
    written = "Clc1ccc(NC(C)=O)cc1"
    canonical = Chem.MolToSmiles(Chem.MolFromSmiles(written))
    assert canonical != written

    sites = attachment_sites(written, BENZENE)

    assert _symbols(written, sites["s1"]) == ["Cl"]
    assert _symbols(written, sites["s2"]) == ["N", "C", "C", "O"]
    # the canonical string numbers the atoms differently, and its sites follow that numbering
    canonical_sites = attachment_sites(canonical, BENZENE)
    assert canonical_sites != sites
    assert sorted(
        sorted(_symbols(canonical, atoms)) for atoms in canonical_sites.values()
    ) == [["C", "C", "N", "O"], ["Cl"]]


def test_no_core_match_raises() -> None:
    """A core that is not in the hit is an error that says so."""
    with pytest.raises(ValueError, match="does not match the hit"):
        attachment_sites("CCCCO", BENZENE)


def test_ambiguous_core_raises_unless_allowed() -> None:
    """A core found in two places needs an explicit decision."""
    hit = "c1ccccc1Cc1ccccc1"

    with pytest.raises(ValueError, match="ambiguous") as excinfo:
        attachment_sites(hit, BENZENE)
    assert "allow_multiple_matches" in str(excinfo.value)

    sites = attachment_sites(hit, BENZENE, allow_multiple_matches=True)

    assert list(sites) == ["s1"]
    assert len(sites["s1"]) == 7  # the other ring and the linking carbon


def test_both_ways_to_find_an_ambiguous_core_raise_the_error_a_caller_can_catch() -> (
    None
):
    """The decomposition's verdict and the chooser's count are one kind of error, a ValueError a caller with no such argument can word its own way."""
    hit = "c1ccccc1Cc1ccccc1"
    mol = Chem.MolFromSmiles(hit)
    query = Chem.MolFromSmarts("c1ccccc1")

    with pytest.raises(_AmbiguousCore, match="ambiguous"):
        attachment_sites(hit, BENZENE)
    with pytest.raises(_AmbiguousCore, match="2 different places"):
        _choose_match(mol, query, False)

    assert issubclass(_AmbiguousCore, ValueError)
    assert len(_choose_match(mol, query, True)) == 6


def test_core_without_attachment_labels_works() -> None:
    """A core written as a plain structure, and one with labels, find the same sites."""
    hit = "Cc1ccc(Cl)cc1"

    plain = attachment_sites(hit, BENZENE)
    labelled = attachment_sites(hit, "[*:1]c1ccc([*:2])cc1")
    as_smiles = attachment_sites(hit, "[*:1]c1ccc([*:2])cc1", core_format="smiles")

    assert plain == labelled == as_smiles
    assert _symbols(hit, plain["s2"]) == ["Cl"]


def test_core_with_an_open_position_matches_where_the_hit_has_hydrogen() -> None:
    """An attachment point on an unsubstituted atom is open, not a site."""
    sites = attachment_sites("Cc1ccccc1", "[*:1]c1ccccc1[*:2]")

    assert sites == {"s1": (0,)}


def test_core_with_element_alternatives_is_part_of_the_core() -> None:
    """A query atom without an element of its own inside the core is not an attachment point."""
    sites = attachment_sites("Cc1ccccc1", "[c,n]1ccccc1")

    assert sites == {"s1": (0,)}


def test_a_group_bonded_to_the_core_twice_is_one_site() -> None:
    """A fused or bridging group is one site, with every atom of it, as documented.

    The group is bonded to the core at two atoms, so replacing it opens the
    ring it closes; the decomposition reports such a group the same way.
    """
    bridged = attachment_sites("c1ccc2c(c1)OCO2", BENZENE)
    fused = attachment_sites("C1CCc2ccccc2C1", BENZENE)

    assert bridged == {"s1": (6, 7, 8)}
    assert _symbols("c1ccc2c(c1)OCO2", bridged["s1"]) == ["O", "C", "O"]
    assert fused == {"s1": (0, 1, 2, 9)}


def test_a_fused_group_and_a_plain_substituent_are_separate_sites() -> None:
    """A single-bond substituent next to a fused group is still its own site."""
    sites = attachment_sites("Cc1ccc2c(c1)OCO2", BENZENE, allow_multiple_matches=True)

    assert sites == {"s1": (0,), "s2": (7, 8, 9)}


def test_no_substituent_raises() -> None:
    """A hit that is the core, or has only hydrogen outside it, has no site."""
    with pytest.raises(ValueError, match="no substituents outside the core"):
        attachment_sites(BENZENE, BENZENE)
    with pytest.raises(ValueError, match="no substituents outside the core"):
        attachment_sites("[2H]c1ccccc1", BENZENE)


def test_two_substituents_give_two_sites_ordered() -> None:
    """Sites are numbered by the lowest atom index they contain."""
    hit = "COc1ccc(Cl)cc1"

    sites = attachment_sites(hit, BENZENE)

    assert sites == {"s1": (0, 1), "s2": (6,)}
    assert _symbols(hit, sites["s1"]) == ["C", "O"]
    assert _symbols(hit, sites["s2"]) == ["Cl"]
    assert min(sites["s1"]) < min(sites["s2"])


def test_multi_component_hit_is_rejected() -> None:
    """A salt or mixture is not a hit."""
    with pytest.raises(ValueError, match="single component"):
        attachment_sites("Cc1ccccc1.Cl", BENZENE)


def test_unparsable_hit_raises() -> None:
    """A string that is not a structure is an error naming the string."""
    with pytest.raises(ValueError, match="could not be parsed"):
        attachment_sites("not a structure", BENZENE)
    with pytest.raises(ValueError, match="hit_smiles"):
        attachment_sites("", BENZENE)
    with pytest.raises(ValueError, match="hit_smiles"):
        attachment_sites(None, BENZENE)  # type: ignore[arg-type]


def test_hit_with_an_extension_block_is_accepted() -> None:
    """Enhanced stereo does not stop the core check; indices follow the written string."""
    sites = attachment_sites(ENHANCED_STEREO, BENZENE)

    assert sites == {"s1": (0, 1, 2)}


def test_hit_that_cannot_be_normalized_raises() -> None:
    """A structure with no carbon is parsed but cannot be checked against a core."""
    with pytest.raises(ValueError, match="cannot be normalized"):
        attachment_sites("[Na+]", "[Na+]")


def test_core_found_only_in_the_normalized_form_raises() -> None:
    """The core must match the string as written, not only its normalized form."""
    with pytest.raises(ValueError, match="does not match the hit"):
        attachment_sites("[NH3+]CC([O-])=O", "[N;H2]CC(=O)O")


def test_core_matching_only_the_written_form_raises() -> None:
    """A core that matches the string as written but not its normalized form is refused."""
    written = "[NH3+]C(C)C(=O)[O-]"
    core = "[NH3+]CC(=O)[O-]"
    assert Chem.MolFromSmiles(written).HasSubstructMatch(Chem.MolFromSmarts(core))
    assert not Chem.MolFromSmiles(normalize_structure(written)).HasSubstructMatch(
        Chem.MolFromSmarts(core)
    )

    with pytest.raises(ValueError, match="does not match the hit"):
        attachment_sites(written, core)


MODAFINIL = "NC(=O)CS(=O)C(c1ccccc1)c1ccccc1"
MODAFINIL_CHARGE_SEPARATED = "NC(=O)C[S+]([O-])C(c1ccccc1)c1ccccc1"
SULFOXIDE_CORE = "[*:1]S(=O)C(c1ccccc1)c1ccccc1"
SULFOXIDE_CORE_CHARGE_SEPARATED = "[*:1][S+]([O-])C(c1ccccc1)c1ccccc1"


def test_a_sulfoxide_written_the_usual_way_is_found_in_the_hit_and_the_core() -> None:
    """The candidates keep S=O as [S+][O-], and a core written the usual way still matches the hit."""
    assert normalize_structure(MODAFINIL) == "NC(=O)C[S+]([O-])C(c1ccccc1)c1ccccc1"

    sites = attachment_sites(MODAFINIL, SULFOXIDE_CORE, core_format="smiles")

    assert sites == {"s1": (0, 1, 2, 3)}
    assert attachment_sites(
        MODAFINIL_CHARGE_SEPARATED,
        SULFOXIDE_CORE_CHARGE_SEPARATED,
        core_format="smiles",
    ) == {"s1": (0, 1, 2, 3)}


@pytest.mark.parametrize(
    ("hit", "core"),
    [
        (MODAFINIL, SULFOXIDE_CORE_CHARGE_SEPARATED),
        (MODAFINIL_CHARGE_SEPARATED, SULFOXIDE_CORE),
    ],
)
def test_a_hit_and_a_core_written_two_ways_are_refused_and_the_message_says_why(
    hit: str, core: str
) -> None:
    """The atoms are found in the hit as written, so the core has to be written the way the hit is."""
    with pytest.raises(ValueError, match="as written or in the standardised form"):
        attachment_sites(hit, core, core_format="smiles")


def test_a_charged_group_in_a_smiles_core_is_matched_in_its_neutral_form() -> None:
    """The candidates are neutral, so a protonated amine of the core is tried neutral as well."""
    hit = "CC[NH+](C)c1ccc(C(N)=O)cc1"
    neutral_hit = "CCN(C)c1ccc(C(N)=O)cc1"
    core = "[*:1]C(=O)c1ccc([NH+](C)CC)cc1"
    assert normalize_structure(hit) == neutral_hit

    assert attachment_sites(hit, core, core_format="smiles") == {"s1": (9,)}
    with pytest.raises(ValueError, match="as written or in the standardised form"):
        attachment_sites(neutral_hit, core, core_format="smiles")


def test_a_core_is_tried_as_written_before_its_standardised_spelling() -> None:
    """A sulfone has the S=O of a core written the usual way twice: that is found as written and reported as it is."""
    hit = "NC(=O)CS(=O)(=O)C(c1ccccc1)c1ccccc1"
    core = "[*:1]S(=O)C(c1ccccc1)c1ccccc1"
    assert normalize_structure(hit) == hit

    with pytest.raises(ValueError, match="more than one place"):
        attachment_sites(hit, core, core_format="smiles")
    assert attachment_sites(
        hit, core, core_format="smiles", allow_multiple_matches=True
    ) == {"s1": (0, 1, 2, 3), "s2": (6,)}


def test_a_smarts_core_is_not_standardised() -> None:
    """A query cannot be standardised: a sulfoxide in a SMARTS core is written with ~ for its bond."""
    assert attachment_sites(
        MODAFINIL, "[*:1][#16](~[#8])C(c1ccccc1)c1ccccc1", core_format="smarts"
    ) == {"s1": (0, 1, 2, 3)}
    with pytest.raises(ValueError, match="as written or in the standardised form"):
        attachment_sites(MODAFINIL, SULFOXIDE_CORE)


def test_match_is_checked_for_ambiguity_in_the_written_form() -> None:
    """Two different places in the written string are refused unless allowed."""
    mol = Chem.MolFromSmiles("c1ccccc1Cc1ccccc1")
    query = Chem.MolFromSmarts(BENZENE)

    with pytest.raises(ValueError, match="2 different places"):
        candidate_pool._choose_match(mol, query, False)
    assert len(candidate_pool._choose_match(mol, query, True)) == 6


def test_unexpected_decomposition_status_is_explained() -> None:
    """A status the checks do not know is reported with its reason."""
    text = candidate_pool._core_problem("error", "RDKit failed")

    assert "error" in text
    assert "RDKit failed" in text


@pytest.mark.parametrize(
    ("core", "core_format", "message"),
    [
        ("", "smarts", "core"),
        ("c1ccc", "smarts", "Could not parse"),
        ("c1ccc cc1", "smarts", "whitespace"),
        ("[*:1]", "smarts", "attachment"),
        (BENZENE, "inchi", "core_format"),
    ],
)
def test_unusable_core_raises_with_the_cause(
    core: str, core_format: str, message: str
) -> None:
    """Every way a core can be wrong is a ValueError that names the cause."""
    with pytest.raises(ValueError, match=message):
        attachment_sites("Cc1ccccc1", core, core_format=core_format)


# -- adapters -------------------------------------------------------------------


def _search_results() -> pd.DataFrame:
    """Three search hits whose property columns all hold different values.

    No two property columns share a value, so a mapping that sends a column to
    the wrong place changes what the table says instead of staying invisible.
    """
    return pd.DataFrame(
        {
            "row_id": [1, 2, 3],
            "smiles": [_para("Cl"), _para("Br"), _para("F")],
            "inchikey": ["", "", ""],
            "library": ["onepot", "onepot", "enamine_real_synthons"],
            "price_usd": [10.0, 20.0, np.nan],
            "vendor_name": ["a", "b", "c"],
            "score": [0.9, 0.0, 0.7],
            "score_is_lower_bound": ["True", "False", ""],
            "vendor_molecular_weight": [170.6, 215.1, 154.2],
            "vendor_logp": [1.9, 2.1, 1.4],
            "vendor_tpsa": [29.1, 31.2, 33.3],
            "hbd": [1, 2, 3],
            "hba": [4, 5, 6],
            "rotatable_bonds": [7, 8, 9],
            "heavy_atoms": [11, 12, 13],
        }
    )


def test_adapter_source_columns_are_columns_the_tools_write() -> None:
    """Every column the adapters read is one of the documented result columns.

    The adapters fall back to an all-missing column for a source column that is
    absent, so a column renamed on the tool side would otherwise be noticed
    only as values that RDKit quietly recomputes, or as a score that disappears.
    """
    search_columns = set(constants.LIGAND_SEARCH_RESULTS_CSV_COLUMNS)
    enumeration_columns = set(constants.ENUMERATOR_RESULTS_CSV_COLUMNS) | set(
        constants.ENUMERATOR_RDKIT_DESCRIPTOR_COLUMNS
    )

    assert set(candidate_pool._SEARCH_COLUMNS) <= search_columns
    assert set(candidate_pool._ENUMERATION_COLUMNS) <= enumeration_columns
    assert "smiles" in search_columns & enumeration_columns


def test_adapter_target_columns_are_columns_of_the_candidate_table() -> None:
    """Every column the adapters write is one the table declares."""
    targets = set(candidate_pool._SEARCH_COLUMNS.values()) | set(
        candidate_pool._ENUMERATION_COLUMNS.values()
    )

    assert targets <= set(CANDIDATE_TABLE_DTYPES)


def test_the_table_spells_the_structure_and_descriptor_names_the_tools_write() -> None:
    """The table's structure and descriptor columns are the names the tools write.

    The table spells its own names instead of unpacking the tool's column
    tuples, so a name or an order that changes on the tool side fails here,
    naming both spellings, rather than breaking the import of the constants.
    """
    descriptors = set(constants.ENUMERATOR_RDKIT_DESCRIPTOR_COLUMNS)
    properties = {
        column for column, dtype in CANDIDATE_TABLE_DTYPES.items() if dtype == "float64"
    } - {"similarity", "source_score"}

    assert properties == descriptors
    assert "smiles" in constants.ENUMERATOR_RESULTS_CSV_COLUMNS
    assert "smiles" in constants.LIGAND_SEARCH_RESULTS_CSV_COLUMNS
    assert "smiles" in CANDIDATE_TABLE_DTYPES


def test_search_adapter_renames_vendor_columns_and_dtypes() -> None:
    """Vendor columns take the common names and the table dtypes; extras are not carried."""
    results = _search_results()

    out = search_hits_to_candidates(results, mode="ECFP4", parent_smiles=HIT)

    assert list(out.columns) == list(candidate_pool._ADAPTER_COLUMNS)
    for column in out.columns:
        assert str(out[column].dtype) == CANDIDATE_TABLE_DTYPES[column], column
    assert out["molecular_weight"].tolist() == [170.6, 215.1, 154.2]
    assert out["logp"].tolist() == [1.9, 2.1, 1.4]
    assert out["tpsa"].tolist() == [29.1, 31.2, 33.3]
    assert out["hbond_donor_count"].tolist() == [1.0, 2.0, 3.0]
    assert out["hbond_acceptor_count"].tolist() == [4.0, 5.0, 6.0]
    assert out["rotatable_bond_count"].tolist() == [7.0, 8.0, 9.0]
    assert out["heavy_atoms"].tolist() == [11, 12, 13]
    assert out["source_score"].tolist() == [0.9, 0.0, 0.7]
    assert out["source_row_id"].tolist() == [1, 2, 3]
    assert out["score_is_lower_bound"].tolist()[:2] == [True, False]
    assert pd.isna(out["score_is_lower_bound"].iloc[2])
    assert out["smiles"].tolist() == results["smiles"].tolist()
    assert out["library"].tolist() == results["library"].tolist()
    assert set(out["source"]) == {SEARCH_ECFP4}
    assert set(out["origin"]) == {"search"}
    assert set(out["search_mode"]) == {"ECFP4"}
    assert set(out["site"]) == {"search"}
    assert set(out["parent_smiles"]) == {HIT}
    assert out["parent_ligand_id"].isna().all()
    assert out["replace_ix"].isna().all()
    for dropped in ("inchikey", "price_usd", "vendor_name", "vendor_molecular_weight"):
        assert dropped not in out.columns


def test_search_adapter_mode_is_lowercased_in_the_label_only() -> None:
    """The label uses the lower-case mode, the column keeps the mode as given."""
    out = search_hits_to_candidates(_search_results(), mode="MCS", parent_smiles=HIT)

    assert set(out["source"]) == {SEARCH_MCS}
    assert set(out["search_mode"]) == {"MCS"}


@pytest.mark.parametrize(
    "empty",
    [
        pd.DataFrame(),
        pd.DataFrame({"smiles": [], "score": []}),
        _search_results().iloc[0:0],
    ],
    ids=["no columns", "header only", "no rows"],
)
def test_search_adapter_header_only_frame_gives_empty_contract_frame(
    empty: pd.DataFrame,
) -> None:
    """An empty result has every adapter column and its dtype."""
    out = search_hits_to_candidates(empty, mode="ECFP4", parent_smiles=HIT)

    assert out.empty
    assert list(out.columns) == list(candidate_pool._ADAPTER_COLUMNS)
    for column in out.columns:
        assert str(out[column].dtype) == CANDIDATE_TABLE_DTYPES[column], column


def test_search_adapter_requires_smiles() -> None:
    """A result without a structure column is refused and the message lists what is there."""
    results = _search_results().rename(columns={"smiles": "SMILES"})

    with pytest.raises(KeyError, match="SMILES") as excinfo:
        search_hits_to_candidates(results, mode="ECFP4", parent_smiles=HIT)
    assert "'smiles'" in str(excinfo.value)
    assert "row_id" in str(excinfo.value)


def test_search_adapter_rejects_bad_arguments_and_values() -> None:
    """Arguments and cells that cannot be read raise before a wrong table is built."""
    results = _search_results()
    with pytest.raises(TypeError, match="DataFrame"):
        search_hits_to_candidates([1], mode="ECFP4", parent_smiles=HIT)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="mode"):
        search_hits_to_candidates(results, mode="", parent_smiles=HIT)
    with pytest.raises(ValueError, match="parent_smiles"):
        search_hits_to_candidates(results, mode="ECFP4", parent_smiles=" ")
    bad_flag = results.assign(score_is_lower_bound=["True", "perhaps", ""])
    with pytest.raises(ValueError, match="perhaps"):
        search_hits_to_candidates(bad_flag, mode="ECFP4", parent_smiles=HIT)
    bad_number = results.assign(vendor_logp=["1.9", "high", "1.4"])
    with pytest.raises(ValueError, match="vendor_logp|logp"):
        search_hits_to_candidates(bad_number, mode="ECFP4", parent_smiles=HIT)
    twice = pd.concat([results, results[["smiles"]]], axis=1)
    with pytest.raises(ValueError, match="more than once"):
        search_hits_to_candidates(twice, mode="ECFP4", parent_smiles=HIT)


@pytest.mark.parametrize(
    "value",
    [float("inf"), float("-inf"), 1e30, 1.5, "abc"],
    ids=["infinity", "minus infinity", "too large", "not whole", "not a number"],
)
def test_a_whole_number_column_that_cannot_hold_a_value_names_the_column(
    value: object,
) -> None:
    """Every value a whole-number column cannot hold raises and names that column."""
    results = _search_results().assign(row_id=[1, 2, value])

    with pytest.raises(ValueError, match="source_row_id"):
        search_hits_to_candidates(results, mode="ECFP4", parent_smiles=HIT)


def test_a_text_column_holds_text_whatever_the_source_wrote() -> None:
    """A source that writes numbers in a text column gives text, not numbers.

    The table says its ``object`` columns hold text, and callers read them as
    text: a library column of numbers would answer every string test with a
    missing value instead.
    """
    results = _search_results().assign(library=[7, 8, 9])

    out = search_hits_to_candidates(results, mode="ECFP4", parent_smiles=HIT)

    assert out["library"].tolist() == ["7", "8", "9"]
    assert out["library"].str.startswith("7").tolist() == [True, False, False]


def test_search_adapter_reads_true_false_and_blank_flags_of_any_type() -> None:
    """The flag may be text, real booleans with gaps, or numbers."""
    base = _search_results()
    as_text = search_hits_to_candidates(
        base.assign(score_is_lower_bound=["true", " FALSE ", None]),
        mode="ECFP4",
        parent_smiles=HIT,
    )
    as_objects = search_hits_to_candidates(
        base.assign(
            score_is_lower_bound=pd.Series([True, False, np.nan], dtype=object)
        ),
        mode="ECFP4",
        parent_smiles=HIT,
    )
    as_numbers = search_hits_to_candidates(
        base.assign(score_is_lower_bound=[1.0, 0, np.nan]),
        mode="ECFP4",
        parent_smiles=HIT,
    )
    missing_column = search_hits_to_candidates(
        base.drop(columns=["score_is_lower_bound"]), mode="ECFP4", parent_smiles=HIT
    )

    for out in (as_text, as_objects, as_numbers):
        assert out["score_is_lower_bound"].tolist()[:2] == [True, False]
        assert pd.isna(out["score_is_lower_bound"].iloc[2])
    assert missing_column["score_is_lower_bound"].isna().all()


def _enumeration_results() -> pd.DataFrame:
    """Three enumerated products whose property columns all hold different values.

    As for the search results, no two property columns share a value, and the
    parent ligand is filled in on two of the rows, so a column that is carried
    to the wrong place, or not carried at all, shows up in the table.
    """
    return pd.DataFrame(
        {
            "row_id": [1, 2, 3],
            "smiles": [_para("Cl"), _para("Br"), _para("F")],
            "parent_smiles": [HIT, HIT, np.nan],
            "enumeration_mode": ["MMP"] * 3,
            "parent_ligand_id": ["lig-1", "lig-2", ""],
            "job_type": ["ANALOGUE"] * 3,
            "replace_ix": ["[11]", "[11]", "[11]"],
            "radius": [3, 3, 3],
            "formal_charge": [0, 0, 0],
            "molecular_weight": [170.6, 215.1, np.nan],
            "hbond_donor_count": [1, 2, 3],
            "hbond_acceptor_count": [4, 5, 6],
            "logp": [1.9, 2.1, 1.4],
            "tpsa": [29.1, 31.2, 33.3],
            "rotatable_bond_count": [7, 8, 9],
        }
    )


def test_enumeration_adapter_keeps_names_and_marks_origin() -> None:
    """Enumeration rows keep their descriptor names and carry their site."""
    out = enumeration_to_candidates(
        _enumeration_results(), site="s2", parent_smiles="CC(=O)Nc1ccc(O)cc1"
    )

    assert list(out.columns) == list(candidate_pool._ADAPTER_COLUMNS)
    for column in out.columns:
        assert str(out[column].dtype) == CANDIDATE_TABLE_DTYPES[column], column
    assert set(out["source"]) == {ENUM_S2}
    assert set(out["origin"]) == {"enumeration"}
    assert set(out["library"]) == {"enumerator"}
    assert set(out["site"]) == {"s2"}
    assert out["search_mode"].isna().all()
    assert out["source_score"].isna().all()
    assert out["score_is_lower_bound"].isna().all()
    assert out["heavy_atoms"].isna().all()
    assert out["source_row_id"].tolist() == [1, 2, 3]
    assert out["replace_ix"].tolist() == ["[11]"] * 3
    assert (
        out["parent_smiles"].tolist() == [HIT] * 3
    )  # the missing cell takes the argument
    assert out["molecular_weight"].iloc[:2].tolist() == [170.6, 215.1]
    assert pd.isna(out["molecular_weight"].iloc[2])
    assert out["parent_ligand_id"].tolist() == ["lig-1", "lig-2", ""]
    assert "formal_charge" not in out.columns
    assert "radius" not in out.columns


@pytest.mark.parametrize(
    ("source_column", "table_column"),
    [
        ("hbd", "hbond_donor_count"),
        ("hba", "hbond_acceptor_count"),
        ("rotatable_bonds", "rotatable_bond_count"),
        ("vendor_molecular_weight", "molecular_weight"),
        ("vendor_logp", "logp"),
        ("vendor_tpsa", "tpsa"),
        ("heavy_atoms", "heavy_atoms"),
    ],
)
def test_search_adapter_puts_each_property_in_its_own_column(
    source_column: str, table_column: str
) -> None:
    """Each vendor property reaches its own table column and no other.

    The three count columns hold different values, so a map that swaps two of
    them (donors for acceptors, say) is caught here instead of passing because
    every count happened to be the same number.
    """
    results = _search_results()

    out = search_hits_to_candidates(results, mode="ECFP4", parent_smiles=HIT)

    assert out[table_column].tolist() == results[source_column].astype(float).tolist()


@pytest.mark.parametrize(
    "column",
    [
        "hbond_donor_count",
        "hbond_acceptor_count",
        "rotatable_bond_count",
        "molecular_weight",
        "logp",
        "tpsa",
    ],
)
def test_enumeration_adapter_puts_each_property_in_its_own_column(
    column: str,
) -> None:
    """Each descriptor the enumerator writes reaches the column of that name."""
    results = _enumeration_results()

    out = enumeration_to_candidates(results, site="s1", parent_smiles=HIT)

    expected = results[column].astype(float).tolist()
    assert out[column].iloc[:2].tolist() == expected[:2]
    assert (out[column].iloc[2] == expected[2]) or (
        pd.isna(out[column].iloc[2]) and pd.isna(expected[2])
    )


def test_enumeration_adapter_empty_and_invalid_inputs() -> None:
    """Empty results give the empty contract frame; bad inputs are refused."""
    empty = enumeration_to_candidates(pd.DataFrame(), site="s1", parent_smiles=HIT)

    assert empty.empty
    assert list(empty.columns) == list(candidate_pool._ADAPTER_COLUMNS)
    for column in empty.columns:
        assert str(empty[column].dtype) == CANDIDATE_TABLE_DTYPES[column], column
    with pytest.raises(KeyError, match="smiles"):
        enumeration_to_candidates(
            pd.DataFrame({"row_id": [1]}), site="s1", parent_smiles=HIT
        )
    with pytest.raises(ValueError, match="site"):
        enumeration_to_candidates(_enumeration_results(), site="", parent_smiles=HIT)
    with pytest.raises(TypeError, match="DataFrame"):
        enumeration_to_candidates("rows", site="s1", parent_smiles=HIT)  # type: ignore[arg-type]


def test_enumeration_adapter_takes_the_parent_when_the_column_is_absent() -> None:
    """Without a parent column every row carries the argument, and replace_ix stays text."""
    rows = pd.DataFrame({"smiles": [_para("Cl")], "replace_ix": [[11]]})

    out = enumeration_to_candidates(rows, site="s1", parent_smiles=HIT)

    assert out["parent_smiles"].tolist() == [HIT]
    assert out["replace_ix"].tolist() == ["[11]"]
    assert out["parent_ligand_id"].isna().all()


def test_source_row_id_is_not_used_as_key() -> None:
    """Two sites that both number their rows from 1 lose no candidate."""
    first = [_para(x) for x in ("Cl", "Br", "F")]
    second = [_meta(x) for x in ("Cl", "Br", "F")]
    sources = {ENUM_S1: _enum(first, site="s1"), ENUM_S2: _enum(second, site="s2")}
    assert sources[ENUM_S1]["source_row_id"].tolist() == [1, 2, 3]
    assert sources[ENUM_S2]["source_row_id"].tolist() == [1, 2, 3]

    result = _run(sources)

    assert len(result.candidates) == 6
    assert _stage(result).reasons == {}
    assert sorted(result.candidates["source_row_id"].tolist()) == [1, 1, 2, 2, 3, 3]


# -- table shape -----------------------------------------------------------------


def test_candidates_have_the_table_columns_and_dtypes() -> None:
    """The candidate table and the dropped frame have the documented columns and dtypes."""
    result = _run(
        {
            ENUM_S1: _enum([_para("Cl"), _para("Br")]),
            SEARCH_ECFP4: _search([_para("F")]),
        }
    )

    assert list(result.candidates.columns) == list(CANDIDATE_TABLE_DTYPES)
    for column, dtype in CANDIDATE_TABLE_DTYPES.items():
        assert str(result.candidates[column].dtype) == dtype, column
    assert list(result.dropped.columns) == [
        "smiles",
        "source",
        "stage",
        "reason",
        "detail",
    ]
    assert result.dropped.empty
    assert set(map(str, result.dropped.dtypes)) == {"object"}
    assert isinstance(result.candidates["sources"].iloc[0], list)
    assert result.candidates.index.tolist() == list(range(len(result.candidates)))


def test_reason_and_stage_vocabulary_is_complete() -> None:
    """The constants the later steps import cover the whole vocabulary."""
    assert CANDIDATE_REASONS == (
        "duplicate",
        "unparsable_structure",
        "unsupported_notation",
        "excluded_known",
        "missing_property",
        "fixed_core_lost",
        "below_budget",
        "dock_preflight_rejected",
        "registration_unresolved",
        "no_pose",
        "cost_cap",
        "execution_failed",
        "ingestion_pending",
        "update_failed",
        "annotate_skipped_existing",
    )
    assert CANDIDATE_PROPERTY_REASON_PREFIX == "property:"
    assert CANDIDATE_SITE_SEARCH_LABEL == "search"
    assert CANDIDATE_NOTATION_MARKER == " |"
    assert CANDIDATE_STAGES == (
        "decompose",
        "search",
        "enumerate",
        "assemble",
        "prescreen",
        "register",
        "dock",
        "rank",
        "annotate",
    )
    assert candidate_pool._STAGE_ASSEMBLE in CANDIDATE_STAGES


def test_table_columns_and_dtypes_are_the_documented_ones_in_order() -> None:
    """The mapping the table is built from names every column once, in table order."""
    assert list(CANDIDATE_TABLE_DTYPES.items()) == [
        ("candidate_id", "object"),
        ("smiles", "object"),
        ("structure_key", "object"),
        ("source", "object"),
        ("sources", "object"),
        ("duplicate_count", "int64"),
        ("origin", "object"),
        ("library", "object"),
        ("search_mode", "object"),
        ("site", "object"),
        ("parent_smiles", "object"),
        ("parent_ligand_id", "object"),
        ("source_row_id", "Int64"),
        ("replace_ix", "object"),
        ("similarity", "float64"),
        ("source_score", "float64"),
        ("score_is_lower_bound", "boolean"),
        ("molecular_weight", "float64"),
        ("logp", "float64"),
        ("tpsa", "float64"),
        ("hbond_donor_count", "float64"),
        ("hbond_acceptor_count", "float64"),
        ("rotatable_bond_count", "float64"),
        ("heavy_atoms", "Int64"),
        ("selected_by", "object"),
        ("dock_order", "int64"),
    ]


def _literal_counts(statements: list) -> dict[str, int]:
    """Count the string literals of some statements, leaving out docstrings."""
    docstrings = {
        id(node.value)
        for statement in statements
        for node in ast.walk(statement)
        if isinstance(node, ast.Expr)
    }
    counts: dict[str, int] = {}
    for statement in statements:
        for node in ast.walk(statement):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if id(node) not in docstrings:
                    counts[node.value] = counts.get(node.value, 0) + 1
    return counts


def test_candidate_constants_repeat_no_string_literal() -> None:
    """The candidate constants name a repeated dtype or column once and reuse it."""
    tree = ast.parse(Path(constants.__file__).read_text())
    start = next(
        index
        for index, statement in enumerate(tree.body)
        if isinstance(statement, ast.Assign)
        and getattr(statement.targets[0], "id", "") == "CANDIDATE_SITE_SEARCH_LABEL"
    )

    counts = _literal_counts(tree.body[start:])

    assert {text: n for text, n in counts.items() if n >= 3} == {}


# -- assemble: collapsing and counting ---------------------------------------------


def test_duplicates_collapse_and_are_counted() -> None:
    """Rows of one structure become one, counted but not listed row by row."""
    spelled_twice = [
        "CC(=O)Nc1ccc(Cl)cc1",
        "Clc1ccc(NC(C)=O)cc1",
        "CC(=O)Nc1ccc(Cl)cc1",
    ]
    sources = {
        ENUM_S1: _enum(spelled_twice + [_para("Br")]),
        ENUM_S2: _enum([_para("Cl"), _para("F")], site="s2"),
    }

    result = _run(sources)
    stage = _stage(result)

    assert len(result.candidates) == 3
    assert result.candidates["structure_key"].is_unique
    assert stage.n_in == 6
    assert stage.n_out == 3
    assert stage.reasons == {CANDIDATE_REASON_DUPLICATE: 3}
    assert stage.n_dropped == 3
    assert result.dropped.empty  # duplicates are counted, not listed
    chlorine = result.candidates[
        result.candidates["structure_key"] == normalize_structure(_para("Cl"))
    ]
    assert chlorine["duplicate_count"].iloc[0] == 4
    assert sorted(chlorine["sources"].iloc[0]) == [ENUM_S1, ENUM_S2]


def test_similarity_identical_for_duplicates() -> None:
    """Two spellings of one structure give one row with the one similarity."""
    spelled = ["CC(=O)Nc1ccc(Cl)cc1", "Clc1ccc(NC(C)=O)cc1"]
    result = _run({ENUM_S1: _enum(spelled)})

    assert len(result.candidates) == 1
    expected = DataStructs.TanimotoSimilarity(
        _fingerprint(HIT), _fingerprint(spelled[0])
    )
    other = DataStructs.TanimotoSimilarity(_fingerprint(HIT), _fingerprint(spelled[1]))
    assert expected == other
    assert result.candidates["similarity"].iloc[0] == pytest.approx(expected)
    assert result.candidates["duplicate_count"].iloc[0] == 2


def test_similarity_of_hit_to_itself_is_one() -> None:
    """The hit scores one against itself, and so does a mirror image of a stereo hit."""
    hit_key = normalize_structure(HIT)
    scores = candidate_pool._hit_similarity(hit_key, [Chem.MolFromSmiles(hit_key)])
    assert scores.tolist() == [1.0]
    assert scores.dtype == np.float64

    stereo_hit = "C[C@H](O)c1ccccc1"
    mirror = "C[C@@H](O)c1ccccc1"
    result = _run({ENUM_S1: _enum([mirror, _para("Cl")])}, hit_smiles=stereo_hit)

    by_key = result.candidates.set_index("structure_key")["similarity"].to_dict()
    assert by_key[normalize_structure(mirror)] == pytest.approx(1.0)
    assert result.candidates["similarity"].dtype == np.float64


def test_similarity_is_computed_on_the_normalized_structure() -> None:
    """A salt form scores like its free base, because the counter-ion is not counted."""
    base = _para("Cl")
    expected = DataStructs.TanimotoSimilarity(_fingerprint(HIT), _fingerprint(base))

    result = _run({ENUM_S1: _enum([f"{base}.Cl"])})

    assert result.candidates["structure_key"].tolist() == [normalize_structure(base)]
    assert result.candidates["similarity"].iloc[0] == pytest.approx(expected)
    salt_fingerprint = _fingerprint(f"{base}.Cl")
    assert DataStructs.TanimotoSimilarity(
        _fingerprint(HIT), salt_fingerprint
    ) != pytest.approx(expected)


def test_zero_native_score_still_wins_a_tie_against_a_missing_score() -> None:
    """A search row with score 0.0 is kept over an enumerated copy that has no score."""
    sources = {
        ENUM_S1: _enum([_para("Cl")]),
        SEARCH_MCS: _search([_para("Cl")], mode="MCS", scores=[0.0]),
    }

    result = _run(sources)

    assert len(result.candidates) == 1
    row = result.candidates.iloc[0]
    assert row["source"] == SEARCH_MCS
    assert row["source_score"] == 0.0


def test_unparsable_structures_are_dropped_with_reason() -> None:
    """Missing, malformed, carbon-free and oversized structures are listed and counted."""
    oversized = "C" * 6000
    rows = ["not a structure", "", None, np.nan, "[Na+]", oversized, _para("Cl")]
    frame = _enum(rows)

    result = _run({ENUM_S1: frame})
    stage = _stage(result)

    assert result.candidates["smiles"].tolist() == [_para("Cl")]
    assert stage.n_in == 7
    assert stage.reasons == {CANDIDATE_REASON_UNPARSABLE_STRUCTURE: 6}
    listed = result.dropped
    assert len(listed) == 6
    assert set(listed["reason"]) == {CANDIDATE_REASON_UNPARSABLE_STRUCTURE}
    assert set(listed["stage"]) == {"assemble"}
    assert set(listed["source"]) == {ENUM_S1}
    assert "not a structure" in listed["smiles"].tolist()
    assert "[Na+]" in listed["smiles"].tolist()


def test_hit_and_exclude_set_are_removed_with_reason() -> None:
    """The hit, its salt form and every excluded structure never become candidates."""
    known = _para("Cl")
    sources = {
        ENUM_S1: _enum(
            [
                HIT,
                f"{HIT}.Cl",
                "Clc1ccc(NC(C)=O)cc1",  # the excluded structure, written another way
                _para("Br"),
                _para("F"),
            ]
        )
    }

    result = _run(sources, exclude=[known, _para("I")])
    stage = _stage(result)

    assert sorted(result.candidates["smiles"]) == sorted([_para("Br"), _para("F")])
    assert stage.reasons == {
        CANDIDATE_REASON_DUPLICATE: 1,  # the salt form collapses into the hit
        CANDIDATE_REASON_EXCLUDED_KNOWN: 2,
    }
    listed = result.dropped
    assert set(listed["reason"]) == {CANDIDATE_REASON_EXCLUDED_KNOWN}
    assert sorted(listed["detail"]) == ["", "the hit"]


class _Structure:
    """A structure object, as a caller might hold one, that is not a SMILES string."""

    def __init__(self, smiles: str) -> None:
        self.smiles = smiles


@pytest.mark.parametrize(
    ("entry", "shown"),
    [
        ("not a structure", "'not a structure'"),
        ("c1ccccc", "'c1ccccc'"),
        ("", "''"),
        ("   ", "'   '"),
        (5, "5"),
        (None, "None"),
    ],
)
def test_exclude_entry_that_cannot_be_read_is_refused_with_its_position(
    entry: object, shown: str
) -> None:
    """An entry that is not a readable structure stops the run instead of being ignored.

    An ignored entry would leave the structure in the pool, so it would be
    registered and docked although the caller asked never to propose it.
    """
    sources = {ENUM_S1: _enum([_para("Cl"), _para("Br")])}

    with pytest.raises(ValueError, match="exclude") as excinfo:
        _run(sources, exclude=[_para("Cl"), entry])

    assert "1" in str(excinfo.value)
    assert shown in str(excinfo.value)


@pytest.mark.parametrize(
    "entry",
    [
        "x" * 10_000,
        list(range(10_000)),
        {n: "x" * 100 for n in range(1_000)},
        [[["x" * 500] * 10] * 10] * 10,
    ],
    ids=["long string", "long list", "large mapping", "nested lists"],
)
def test_an_unreadable_exclude_entry_is_named_in_a_short_message(entry: object) -> None:
    """The error gives the position and the start of the entry, not all of it."""
    with pytest.raises(ValueError, match=r"exclude\[1\] is not a structure") as excinfo:
        candidate_pool.checked_exclude(["CCO", entry])  # type: ignore[list-item]

    assert len(str(excinfo.value)) < 400


def test_an_unreadable_exclude_entry_is_quoted_up_to_a_limit_and_cut_beyond_it() -> (
    None
):
    """An entry is shown as written up to the limit; past it the text is cut to the limit and marked with an ellipsis."""
    limit = candidate_pool._ENTRY_SHOWN

    def message(entry: object) -> str:
        """Return the error that checking ``entry`` gives."""
        with pytest.raises(ValueError) as excinfo:
            candidate_pool.checked_exclude([entry])  # type: ignore[list-item]
        return str(excinfo.value)

    at_the_limit = "x" * (limit - 2)  # its repr is exactly ``limit`` characters
    assert repr(at_the_limit) in message(at_the_limit)

    just_over = message("x" * (limit - 1))
    nested = message([[["x" * 500] * 10] * 10] * 10)
    assert "..." in just_over
    assert len(just_over) == len(nested) == len(message(at_the_limit))


def test_exclude_entry_that_is_a_structure_object_is_refused() -> None:
    """An object carrying a structure is not a SMILES string, so it is refused."""
    sources = {ENUM_S1: _enum([_para("Cl"), _para("Br")])}
    victim = _para("Cl")

    with pytest.raises(ValueError, match="exclude"):
        _run(sources, exclude=[_Structure(victim)])
    with pytest.raises(ValueError, match="exclude"):
        candidate_pool.checked_exclude([_Structure(victim)])


def test_exclude_is_checked_before_any_structure_is_read() -> None:
    """The entries are checked with the other arguments, before the pool is touched."""
    frame = _enum([_para("Cl")])
    before = frame.copy()

    with pytest.raises(ValueError, match="exclude"):
        _run({ENUM_S1: frame}, exclude=["not a structure"])

    pd.testing.assert_frame_equal(frame, before)


@pytest.mark.parametrize(
    "spelling",
    ["Clc1ccc(NC(C)=O)cc1", "CC(=O)Nc1ccc(Cl)cc1.Cl", "CC(=O)Nc1ccc(Cl)cc1"],
)
def test_exclude_still_accepts_a_structure_written_another_way(spelling: str) -> None:
    """Only unreadable entries are refused; another spelling of the same structure works."""
    sources = {ENUM_S1: _enum([_para("Cl"), _para("Br")])}

    result = _run(sources, exclude=[spelling])

    assert result.candidates["smiles"].tolist() == [_para("Br")]
    assert _stage(result).reasons == {CANDIDATE_REASON_EXCLUDED_KNOWN: 1}


@pytest.mark.parametrize(
    "hit_as_written",
    ["Oc1ccc(NC(C)=O)cc1", f"{HIT}.Cl", "Oc1ccc(NC(C)=O)cc1.[Na+].[Cl-]"],
    ids=["other spelling", "salt", "other spelling with salt"],
)
def test_hit_is_normalized_before_it_is_excluded(hit_as_written: str) -> None:
    """A hit written another way, or as a salt, is still the structure that is never proposed."""
    assert normalize_structure(hit_as_written) == normalize_structure(HIT)
    assert hit_as_written != normalize_structure(HIT)
    sources = {ENUM_S1: _enum([HIT, _para("Cl")])}

    result = _run(sources, hit_smiles=hit_as_written)

    assert result.candidates["smiles"].tolist() == [_para("Cl")]
    assert _stage(result).reasons == {CANDIDATE_REASON_EXCLUDED_KNOWN: 1}
    assert result.dropped["smiles"].tolist() == [HIT]
    assert result.dropped["detail"].tolist() == ["the hit"]


def test_similarity_is_measured_against_the_normalized_hit() -> None:
    """A hit written as a salt scores a mirror image of itself as 1.0, because the ion is dropped."""
    mirror = "C[C@@H](O)c1ccccc1"
    salt = "C[C@H](O)c1ccccc1.Cl"

    result = _run({ENUM_S1: _enum([mirror, _para("Cl")])}, hit_smiles=salt)

    by_key = result.candidates.set_index("structure_key")["similarity"].to_dict()
    assert by_key[normalize_structure(mirror)] == pytest.approx(1.0)
    assert by_key[normalize_structure(_para("Cl"))] < 1.0


def test_property_completion_fills_only_missing_values() -> None:
    """RDKit supplies what a source lacks and never replaces a value that is there."""
    smiles = _para("Cl")
    mol = Chem.MolFromSmiles(normalize_structure(smiles))
    frame = _enum(
        [smiles],
        molecular_weight=[123.0],
        logp=[np.nan],
    )
    frame["heavy_atoms"] = pd.array([99], dtype="Int64")

    row = _run({ENUM_S1: frame}).candidates.iloc[0]

    assert row["molecular_weight"] == 123.0  # supplied value kept
    assert row["heavy_atoms"] == 99  # supplied value kept
    assert row["logp"] == pytest.approx(Crippen.MolLogP(mol))
    assert row["tpsa"] == pytest.approx(rdMolDescriptors.CalcTPSA(mol))
    assert row["hbond_donor_count"] == Lipinski.NumHDonors(mol)
    assert row["hbond_acceptor_count"] == Lipinski.NumHAcceptors(mol)
    assert row["rotatable_bond_count"] == Lipinski.NumRotatableBonds(mol)
    other = _run({ENUM_S1: _enum([smiles])}).candidates.iloc[0]
    assert other["molecular_weight"] == pytest.approx(Descriptors.MolWt(mol))
    assert other["heavy_atoms"] == mol.GetNumHeavyAtoms()


def test_properties_of_a_salt_are_recomputed_for_the_structure_that_is_kept() -> None:
    """A value a source states for the salt does not judge the desalted structure.

    The counter-ion is dropped when the row is keyed, so the structure that is
    proposed and docked is the free base; a window on the weight of the salt
    would otherwise remove a free base that is well inside it.
    """
    salt = "CC(=O)Nc1ccc(Cl)cc1.Cl"
    free_base = Chem.MolFromSmiles(normalize_structure(salt))
    assert Descriptors.MolWt(free_base) < 200 < 206.07  # the salt is over the window
    hits = pd.DataFrame(
        {
            "smiles": [salt],
            "row_id": [1],
            "score": [0.9],
            "library": ["onepot"],
            "vendor_molecular_weight": [206.07],
            "hbd": [9.0],
        }
    )
    source = search_hits_to_candidates(hits, mode="ECFP4", parent_smiles=HIT)
    assert source["molecular_weight"].tolist() == [206.07]

    result = _run(
        {SEARCH_ECFP4: source},
        property_filters=[PropertyFilter("molecular_weight", maximum=200)],
    )

    row = result.candidates.iloc[0]
    assert row["structure_key"] == normalize_structure(salt)
    assert row["molecular_weight"] == pytest.approx(Descriptors.MolWt(free_base))
    assert row["hbond_donor_count"] == Lipinski.NumHDonors(free_base)


def test_properties_of_a_charged_form_are_recomputed_for_the_neutral_key() -> None:
    """Neutralizing a structure also makes the values the source stated stale."""
    charged = "CC(=O)Nc1ccc(CC(=O)[O-])cc1"
    neutral = Chem.MolFromSmiles(normalize_structure(charged))
    frame = _enum([charged], molecular_weight=[500.0], hbond_donor_count=[0.0])

    row = _run({ENUM_S1: frame}).candidates.iloc[0]

    assert row["molecular_weight"] == pytest.approx(Descriptors.MolWt(neutral))
    assert row["hbond_donor_count"] == Lipinski.NumHDonors(neutral)


def test_properties_of_a_structure_written_another_way_are_kept() -> None:
    """A structure written in another valid way is the same compound, so its values stand."""
    written = "Clc1ccc(NC(C)=O)cc1"  # the same compound as _para("Cl")
    assert normalize_structure(written) == normalize_structure(_para("Cl"))
    assert written != normalize_structure(written)
    frame = _enum([written], molecular_weight=[123.0], logp=[9.5])

    row = _run({ENUM_S1: frame}, property_filters=()).candidates.iloc[0]

    assert row["molecular_weight"] == 123.0
    assert row["logp"] == 9.5


def test_properties_of_a_structure_keyed_without_its_atom_maps_are_recomputed() -> None:
    """The key is compared as text, so dropping atom maps replaces the stated values.

    The compound is the same, so the values that are computed are the ones the
    source would have given; what is pinned is that a value stated for a text
    that is not the key is not trusted, which is what the documentation says.
    """
    mapped = "[CH3:1]C(=O)Nc1ccc(Cl)cc1"
    plain = Chem.MolFromSmiles(_para("Cl"))
    assert normalize_structure(mapped) == normalize_structure(_para("Cl"))
    assert Chem.MolToSmiles(Chem.MolFromSmiles(mapped)) != normalize_structure(mapped)
    frame = _enum([mapped], molecular_weight=[999.0], logp=[9.5])

    row = _run({ENUM_S1: frame}, property_filters=()).candidates.iloc[0]

    assert row["structure_key"] == normalize_structure(_para("Cl"))
    assert row["molecular_weight"] == pytest.approx(Descriptors.MolWt(plain))
    assert row["logp"] == pytest.approx(Crippen.MolLogP(plain))


def _with_properties(smiles: str, **values) -> pd.DataFrame:
    """One enumeration row with every descriptor given, so none is computed."""
    properties = {
        "molecular_weight": 300.0,
        "logp": 2.0,
        "tpsa": 60.0,
        "hbond_donor_count": 1,
        "hbond_acceptor_count": 3,
        "rotatable_bond_count": 2,
        **values,
    }
    return _enum([smiles], **{name: [value] for name, value in properties.items()})


def test_filters_count_reasons_per_window() -> None:
    """Rows outside a window are removed under that window; a row that fails two counts once."""
    frames = [
        _with_properties(_para("Cl"), molecular_weight=600.0),
        _with_properties(_para("Br"), logp=6.0),
        _with_properties(_para("F"), molecular_weight=700.0, logp=7.0),
        _with_properties(_para("I")),
    ]
    sources = {f"enum:s{n}": frame for n, frame in enumerate(frames, 1)}

    result = _run(sources)
    stage = _stage(result)

    assert result.candidates["smiles"].tolist() == [_para("I")]
    assert stage.reasons == {MOLECULAR_WEIGHT_WINDOW: 2, LOGP_WINDOW: 1}
    assert stage.n_dropped == 3
    listed = result.dropped.set_index("smiles")
    assert listed.loc[_para("Cl"), "reason"] == MOLECULAR_WEIGHT_WINDOW
    assert listed.loc[_para("Cl"), "detail"] == ""
    assert listed.loc[_para("F"), "reason"] == MOLECULAR_WEIGHT_WINDOW
    assert "failed logp <= 5" in listed.loc[_para("F"), "detail"]
    assert "failed molecular_weight <= 500" in listed.loc[_para("F"), "detail"]
    assert any("failures per window" in note for note in stage.notes)


def test_filters_use_two_sided_windows_and_can_be_disabled() -> None:
    """A window may have both bounds; an empty tuple applies none."""
    frame = pd.concat(
        [
            _with_properties(_para("Cl"), tpsa=10.0),
            _with_properties(_para("Br"), tpsa=50.0),
        ],
        ignore_index=True,
    )
    window = PropertyFilter("tpsa", minimum=20, maximum=100)

    narrowed = _run({ENUM_S1: frame}, property_filters=[window])
    unfiltered = _run({ENUM_S1: frame}, property_filters=())

    assert narrowed.candidates["smiles"].tolist() == [_para("Br")]
    assert _stage(narrowed).reasons == {"property:20 <= tpsa <= 100": 1}
    assert len(unfiltered.candidates) == 2
    assert _stage(unfiltered).reasons == {}
    assert DEFAULT_PROPERTY_FILTERS[0].describe() == "molecular_weight <= 500"
    assert [f.column for f in DEFAULT_PROPERTY_FILTERS] == [
        "molecular_weight",
        "logp",
        "hbond_donor_count",
        "hbond_acceptor_count",
        "rotatable_bond_count",
        "tpsa",
    ]
    assert [f.maximum for f in DEFAULT_PROPERTY_FILTERS] == [500, 5, 5, 10, 10, 140]


@pytest.mark.parametrize("region", ["deduplicate", "select_batch"])
def test_the_helpers_are_asked_to_be_quiet_without_changing_the_process_filters(
    region: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Inside the helper the filters are the very list the process had, with nothing added."""
    real = getattr(candidate_pool, region)
    held = warnings.filters
    before = list(held)
    seen: list[bool] = []

    def watched(*args, **kwargs):
        seen.append(warnings.filters is held and list(warnings.filters) == before)
        return real(*args, **kwargs)

    monkeypatch.setattr(candidate_pool, region, watched)
    _run({ENUM_S1: _enum([_para(s) for s in _SUBSTITUENTS])})

    assert seen == [True]
    assert warnings.filters is held
    assert list(warnings.filters) == before


@pytest.mark.parametrize("region", ["deduplicate", "select_batch"])
def test_another_thread_changing_the_filters_meanwhile_cannot_leave_a_rule_behind(
    region: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The other thread enters its own change while an assembly is inside the helper and leaves it after.

    A change of the filters that the assembly made itself would be put back by
    the other thread in the wrong order and stay for good.
    """
    real = getattr(candidate_pool, region)
    inside = threading.Event()
    entered = threading.Event()
    assembled = threading.Event()

    def watched(*args, **kwargs):
        inside.set()
        assert entered.wait(30)
        return real(*args, **kwargs)

    def neighbour() -> None:
        inside.wait(30)
        with warnings.catch_warnings():
            entered.set()
            assembled.wait(30)

    monkeypatch.setattr(candidate_pool, region, watched)
    before = list(warnings.filters)
    other = threading.Thread(target=neighbour)
    other.start()
    try:
        _run({ENUM_S1: _enum([_para(s) for s in _SUBSTITUENTS])})
    finally:
        assembled.set()
        other.join(30)

    assert list(warnings.filters) == before


@pytest.mark.parametrize("region", ["deduplicate", "select_batch"])
def test_a_warning_that_a_helper_raises_inside_the_pool_is_not_shown_to_its_user(
    region: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pool reports the rows it leaves out itself, so the helper's own warning is not repeated."""
    real = getattr(candidate_pool, region)

    def noisy(*args, **kwargs):
        candidate_selection._warn("the helper says what the pool reports itself")
        return real(*args, **kwargs)

    monkeypatch.setattr(candidate_pool, region, noisy)
    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("always")
        _run({ENUM_S1: _enum([_para(s) for s in _SUBSTITUENTS])})

    assert [w for w in shown if "the helper says" in str(w.message)] == []


def test_missing_property_is_counted_not_silent() -> None:
    """A window on a column that has no value for a row removes it as missing, not as failed."""
    sources = {
        ENUM_S1: _enum([_para("Cl")]),  # no native score
        SEARCH_ECFP4: _search([_para("Br"), _para("F")], scores=[0.9, 0.1]),
    }
    window = PropertyFilter("source_score", minimum=0.5)

    result = _run(sources, property_filters=[window])
    stage = _stage(result)

    assert result.candidates["smiles"].tolist() == [_para("Br")]
    assert stage.reasons == {
        CANDIDATE_REASON_MISSING_PROPERTY: 1,
        "property:source_score >= 0.5": 1,
    }
    listed = result.dropped.set_index("smiles")
    assert listed.loc[_para("Cl"), "reason"] == CANDIDATE_REASON_MISSING_PROPERTY
    assert listed.loc[_para("Cl"), "detail"] == "missing source_score"


def test_one_missing_value_counts_once_whatever_the_number_of_windows() -> None:
    """Two windows on one column see one missing value, not one each.

    Both windows report the same missing value for the row, so counting the
    entries as written would say more rows failed than the stage removed, and
    repeat the same words in the listed detail.
    """
    sources = {SEARCH_ECFP4: _search([_para("Cl"), _para("Br"), _para("F")])}
    sources[SEARCH_ECFP4]["source_score"] = [np.nan, np.nan, 0.5]
    windows = [
        PropertyFilter("source_score", minimum=0.1),
        PropertyFilter("source_score", maximum=0.9),
    ]

    result = _run(sources, property_filters=windows)
    stage = _stage(result)

    assert result.candidates["smiles"].tolist() == [_para("F")]
    assert stage.reasons == {CANDIDATE_REASON_MISSING_PROPERTY: 2}
    assert set(result.dropped["detail"]) == {"missing source_score"}
    assert stage.notes == ()


def test_a_row_outside_two_windows_is_still_counted_under_each() -> None:
    """A row that really fails two different windows is listed and tallied under both."""
    frames = [
        _with_properties(_para("Cl"), molecular_weight=600.0, logp=6.0),
        _with_properties(_para("Br"), molecular_weight=700.0),
        _with_properties(_para("F")),
    ]
    sources = {f"enum:s{n}": frame for n, frame in enumerate(frames, 1)}

    stage = _stage(_run(sources))

    assert stage.reasons == {MOLECULAR_WEIGHT_WINDOW: 2}
    note = stage.notes[0]
    assert "failed molecular_weight <= 500: 2" in note
    assert "failed logp <= 5: 1" in note


def test_reason_codes_written_by_assembly_are_the_documented_words() -> None:
    """Every reason assembling writes is one of the first seven words, or a property window."""
    scored = _enum(
        [
            _para("Cl"),  # the first of two spellings of one structure
            "Clc1ccc(NC(C)=O)cc1",
            "not a structure",
            ENHANCED_STEREO,
            HIT,
            "CC(=O)Oc1ccc(Cl)cc1",  # without the core
        ]
    )
    scored["source_score"] = 0.9
    unscored = _enum([_para("Br")])  # no native score
    searched = _search(
        [_para("F"), _para("I"), _para("C"), _para("N")], scores=[0.9, 0.1, 0.9, 0.9]
    )
    window = PropertyFilter("source_score", minimum=0.5)

    result = _run(
        {ENUM_S1: scored, ENUM_S2: unscored, SEARCH_ECFP4: searched},
        budget=2,
        property_filters=[window],
        fixed_core=ACETAMIDE_CORE,
    )
    stage = _stage(result)

    assert stage.reasons == {
        "duplicate": 1,
        "unparsable_structure": 1,
        "unsupported_notation": 1,
        "excluded_known": 1,
        "missing_property": 1,
        "property:source_score >= 0.5": 1,
        "fixed_core_lost": 1,
        "below_budget": 2,
    }
    assert stage.n_in == 11
    assert stage.n_out == 2
    written = {key for key in stage.reasons if not key.startswith("property:")}
    assert written == set(CANDIDATE_REASONS[:7])
    assert set(result.dropped["reason"]) == set(stage.reasons) - {"duplicate"}


def test_fixed_core_filters_enumerated_rows_only_by_default() -> None:
    """Enumerated rows must keep the core; search hits are similar, not built on it."""
    sources = {
        ENUM_S1: _enum([_para("Cl"), "CC(=O)Oc1ccc(Cl)cc1"]),
        SEARCH_ECFP4: _search(["CC(=O)Oc1ccc(Br)cc1", _para("F")]),
    }

    result = _run(sources, fixed_core=ACETAMIDE_CORE)
    stage = _stage(result)

    assert sorted(result.candidates["smiles"]) == sorted(
        [_para("Cl"), "CC(=O)Oc1ccc(Br)cc1", _para("F")]
    )
    assert stage.reasons == {CANDIDATE_REASON_FIXED_CORE_LOST: 1}
    assert result.dropped["smiles"].tolist() == ["CC(=O)Oc1ccc(Cl)cc1"]
    assert result.dropped["reason"].tolist() == [CANDIDATE_REASON_FIXED_CORE_LOST]


def test_fixed_core_scope_all() -> None:
    """With scope all the core is required of search hits too; a labelled core works."""
    sources = {
        ENUM_S1: _enum([_para("Cl"), "CC(=O)Oc1ccc(Cl)cc1"]),
        SEARCH_ECFP4: _search(["CC(=O)Oc1ccc(Br)cc1", _para("F")]),
    }

    plain = _run(sources, fixed_core=ACETAMIDE_CORE, fixed_core_scope="all")
    labelled = _run(
        sources, fixed_core="[*:1]c1ccc([*:2])cc1NC(C)=O", fixed_core_scope="all"
    )
    as_smiles = _run(
        sources,
        fixed_core=ACETAMIDE_CORE,
        fixed_core_format="smiles",
        fixed_core_scope="all",
    )

    assert sorted(plain.candidates["smiles"]) == sorted([_para("Cl"), _para("F")])
    assert _stage(plain).reasons == {CANDIDATE_REASON_FIXED_CORE_LOST: 2}
    assert sorted(labelled.candidates["smiles"]) == sorted(plain.candidates["smiles"])
    assert sorted(as_smiles.candidates["smiles"]) == sorted(plain.candidates["smiles"])


SULFOXIDE_PRODUCTS = [
    "CNC(=O)CS(=O)C(c1ccccc1)c1ccccc1",
    "CC(N)C(=O)CS(=O)C(c1ccccc1)c1ccccc1",
    "OC(=O)CS(=O)C(c1ccccc1)c1ccccc1",
]
SULFIDE_PRODUCT = "NC(=O)CSC(c1ccccc1)c1ccccc1"
SULFONE_PRODUCT = "NC(=O)CS(=O)(=O)C(c1ccccc1)c1ccccc1"


@pytest.mark.parametrize(
    "core",
    [
        "O=S(C)C(c1ccccc1)c1ccccc1",
        "[O-][S+](C)C(c1ccccc1)c1ccccc1",
        "[*:1]S(=O)[*:2]",
    ],
)
def test_a_fixed_core_with_a_sulfoxide_keeps_the_products_that_contain_it(
    core: str,
) -> None:
    """The rows hold [S+][O-]: a core written S=O or written [S+][O-] finds the sulfoxides either way."""
    sources = {ENUM_S1: _enum([*SULFOXIDE_PRODUCTS, SULFIDE_PRODUCT])}

    result = _run(
        sources, hit_smiles=MODAFINIL, fixed_core=core, fixed_core_format="smiles"
    )

    assert sorted(result.candidates["smiles"]) == sorted(SULFOXIDE_PRODUCTS)
    assert _stage(result).reasons == {CANDIDATE_REASON_FIXED_CORE_LOST: 1}
    assert result.dropped["smiles"].tolist() == [SULFIDE_PRODUCT]


def test_a_fixed_core_written_as_the_rows_are_kept_still_matches_what_it_matched() -> (
    None
):
    """A row is kept when it contains the core in either spelling; a sulfone has the S=O pattern as written."""
    sources = {ENUM_S1: _enum([*SULFOXIDE_PRODUCTS, SULFONE_PRODUCT, SULFIDE_PRODUCT])}

    written = _run(
        sources,
        hit_smiles=MODAFINIL,
        fixed_core="O=S(C)C(c1ccccc1)c1ccccc1",
        fixed_core_format="smiles",
    )
    separated = _run(
        sources,
        hit_smiles=MODAFINIL,
        fixed_core="[O-][S+](C)C(c1ccccc1)c1ccccc1",
        fixed_core_format="smiles",
    )

    assert sorted(written.candidates["smiles"]) == sorted(
        [*SULFOXIDE_PRODUCTS, SULFONE_PRODUCT]
    ), "the pattern as written is also in the sulfone"
    assert sorted(separated.candidates["smiles"]) == sorted(SULFOXIDE_PRODUCTS)
    assert _stage(written).reasons == {CANDIDATE_REASON_FIXED_CORE_LOST: 1}
    assert _stage(separated).reasons == {CANDIDATE_REASON_FIXED_CORE_LOST: 2}


def test_a_fixed_core_with_a_protonated_group_keeps_the_neutral_products() -> None:
    """The rows are neutral: a charged group of a SMILES core is matched in its neutral form too."""
    keeps = ["CN(C)c1ccc(C(N)=O)cc1", "CN(C)c1ccc(Cl)cc1"]
    loses = "CNc1ccc(Cl)cc1"
    sources = {ENUM_S1: _enum([*keeps, loses])}

    result = _run(
        sources,
        hit_smiles="CN(C)c1ccccc1",
        fixed_core="c1ccc(cc1)[NH+](C)C",
        fixed_core_format="smiles",
    )

    assert sorted(result.candidates["smiles"]) == sorted(keeps)
    assert result.dropped["smiles"].tolist() == [loses]


def test_a_smarts_fixed_core_is_matched_as_written_and_uses_a_tilde_for_a_sulfoxide() -> (
    None
):
    """A query cannot be standardised: S=O in a SMARTS core finds no sulfoxide, ~ finds them."""
    sources = {
        ENUM_S1: _enum(SULFOXIDE_PRODUCTS),
        SEARCH_ECFP4: _search([SULFIDE_PRODUCT]),
    }

    as_written = _run(
        sources,
        hit_smiles=MODAFINIL,
        fixed_core="O=S(C)C(c1ccccc1)c1ccccc1",
    )
    with_tilde = _run(
        sources,
        hit_smiles=MODAFINIL,
        fixed_core="[#16](~[#8])C(c1ccccc1)c1ccccc1",
    )

    assert as_written.candidates["smiles"].tolist() == [SULFIDE_PRODUCT]
    assert _stage(as_written).reasons == {CANDIDATE_REASON_FIXED_CORE_LOST: 3}
    assert sorted(with_tilde.candidates["smiles"]) == sorted(
        [*SULFOXIDE_PRODUCTS, SULFIDE_PRODUCT]
    )


def test_the_standardised_spelling_of_a_core_is_left_out_when_there_is_none_to_use(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A SMARTS core, a core that is already standard, and a core that cannot be standardised keep their one query."""
    core = "O=S(C)C(c1ccccc1)c1ccccc1"
    query = candidate_pool._core_query(core, "smiles")

    assert candidate_pool._standard_core(core, "smarts", query) is None
    assert (
        candidate_pool._standard_core(
            "c1ccccc1", "smiles", candidate_pool._core_query("c1ccccc1", "smiles")
        )
        is None
    )
    standard = candidate_pool._standard_core(core, "smiles", query)
    assert standard is not None
    assert standard[0] == "C[S+]([O-])C(c1ccccc1)c1ccccc1"
    for answer in (None, "((", "[O-][S+](C)C(c1ccccc1)c1ccccc1 |a:1|"):
        monkeypatch.setattr(
            candidate_pool,
            "normalize_structure",
            lambda text, answer=answer, **_: answer,
        )
        again = candidate_pool._standard_core(core, "smiles", query)
        assert (again is None) == (answer in (None, "(("))
    assert candidate_pool._core_spellings(None, "smiles", None) == ()
    assert candidate_pool._core_spellings(core, "smarts", query) == (query,)


@pytest.mark.parametrize(
    ("core", "message"),
    [
        ("[N,O]c1ccc(cc1)NC(C)=O", "element constraint"),
        ("[Cl,Br]c1ccc(cc1)NC(C)=O", "element constraint"),
        ("[!#1]c1ccc(cc1)NC(C)=O", "element constraint"),
        ("[*:5]c1ccc([*:5])cc1", "more than one atom of the core"),
        ("[*:1]c1ccc([1*])cc1", "one style"),
        ("[*:1]c1ccc(*)cc1", "Label every attachment point"),
        ("c1ccc(cc1)NC(C)=O.OC", "disconnected fragments"),
    ],
)
def test_fixed_core_is_refused_for_the_reasons_a_decomposition_refuses_it(
    core: str, message: str
) -> None:
    """A core the decomposition refuses is refused on the fixed-core path too.

    A terminal query atom with element alternatives is an attachment point to
    RDKit, so leaving it in would drop the constraint and keep rows that do not
    carry the element written.
    """
    sources = {ENUM_S1: _enum([_para("Cl"), "Cc1ccc(C)cc1"])}

    with pytest.raises(ValueError, match=message):
        _run(sources, fixed_core=core, fixed_core_scope="all")
    with pytest.raises(ValueError, match=message):
        candidate_pool.checked_core(core, "smarts", "all")


def test_fixed_core_with_a_terminal_element_alternative_does_not_keep_other_elements() -> (
    None
):
    """The refusal of a terminal alternative keeps rows without that element out of the pool."""
    sources = {ENUM_S1: _enum([_para("Cl"), "Cc1ccc(C)cc1", "Oc1ccc(C)cc1"])}

    with pytest.raises(ValueError, match="element constraint"):
        _run(sources, fixed_core="[N,O]c1ccccc1", fixed_core_scope="all")


@pytest.mark.parametrize(
    "core",
    [
        "Nc1ccccc1",
        "[OH]c1ccccc1",
        "[#6]c1ccccc1",
        "[c,n]1ccccc1",
        "[*:1]c1ccc([*:2])cc1",
        "[H]c1ccc(cc1)NC(C)=O",
    ],
)
def test_fixed_core_still_accepts_the_cores_a_decomposition_accepts(core: str) -> None:
    """The added checks refuse only what the decomposition refuses.

    A terminal atom with one element, an inner query atom with alternatives,
    labelled attachment points and an explicit hydrogen are all usable.
    """
    assert candidate_pool.checked_core(core, "smarts", "all") is not None


def test_fixed_core_with_an_explicit_hydrogen_matches_a_substituted_position() -> None:
    """An explicit hydrogen in the core is no constraint, as in a decomposition."""
    sources = {ENUM_S1: _enum([_para("Cl"), _para("Br")])}

    result = _run(sources, fixed_core="[H]c1ccc(cc1)NC(C)=O", fixed_core_scope="all")

    assert sorted(result.candidates["smiles"]) == sorted([_para("Cl"), _para("Br")])


def test_fixed_core_is_not_applied_to_a_structure_that_a_search_also_found() -> None:
    """A structure seen by a search counts as a search hit for the core, whichever row survived."""
    sources = {
        ENUM_S1: _enum(["CC(=O)Oc1ccc(Cl)cc1"]),
        SEARCH_ECFP4: _search(["CC(=O)Oc1ccc(Cl)cc1"], scores=[0.8]),
    }

    result = _run(sources, fixed_core=ACETAMIDE_CORE)

    assert len(result.candidates) == 1
    assert result.candidates["origin"].iloc[0] == "search"
    assert _stage(result).reasons == {CANDIDATE_REASON_DUPLICATE: 1}


def test_search_origin_is_kept_when_the_enumerated_copy_survives() -> None:
    """A structure a search found counts as a search hit even if its enumerated row is the survivor."""
    lacking_core = "CC(=O)Oc1ccc(Cl)cc1"
    sources = {
        ENUM_S1: _enum([lacking_core, _para("Cl")]),
        SEARCH_ECFP4: _search([lacking_core], scores=[np.nan]),  # no native score
    }

    result = _run(sources, fixed_core=ACETAMIDE_CORE)

    row = result.candidates[result.candidates["smiles"] == lacking_core]
    assert len(row) == 1
    assert row["source"].iloc[0] == ENUM_S1  # equal scores: the first label wins
    assert row["origin"].iloc[0] == "search"
    assert row["site"].iloc[0] == "s1"
    assert CANDIDATE_REASON_FIXED_CORE_LOST not in _stage(result).reasons
    assert _stage(result).reasons == {CANDIDATE_REASON_DUPLICATE: 1}
    assert result.dropped.empty


def test_a_label_with_neither_prefix_counts_as_an_enumeration_with_the_search_site() -> (
    None
):
    """Only the two documented prefixes mark a search or a site; any other label is an enumeration."""
    sources = {
        "custom": _enum([_para("Cl"), "CC(=O)Oc1ccc(Cl)cc1"]),
    }

    result = _run(sources, fixed_core=ACETAMIDE_CORE)

    assert result.candidates["smiles"].tolist() == [_para("Cl")]
    assert result.candidates["source"].tolist() == ["custom"]
    assert result.candidates["origin"].tolist() == ["enumeration"]
    assert result.candidates["site"].tolist() == ["search"]
    assert result.dropped["reason"].tolist() == [CANDIDATE_REASON_FIXED_CORE_LOST]


# -- assemble: the cut ---------------------------------------------------------------


def _tanimoto_to_hit(smiles: str) -> float:
    """Similarity of a structure to the hit, computed here and not by the module."""
    return DataStructs.TanimotoSimilarity(
        _fingerprint(normalize_structure(HIT)),
        _fingerprint(normalize_structure(smiles)),
    )


def test_cut_respects_budget_and_shares() -> None:
    """The batch has the budget's size and the strategies take their shares."""
    sources = _pool_of_many()
    shares = {"score": 0.2, "diversity": 0.3, "coverage": 0.5}

    result = _run(sources, budget=10, shares=shares)
    stage = _stage(result)

    assert len(result.candidates) == 10
    assert stage.n_in == 37
    assert stage.reasons == {CANDIDATE_REASON_BELOW_BUDGET: stage.n_in - 10}
    counts = result.candidates["selected_by"].value_counts().to_dict()
    assert (
        counts
        == allocate_budget(10, shares)
        == {"score": 2, "diversity": 3, "coverage": 5}
    )
    default_counts = _run(sources, budget=10).candidates["selected_by"].value_counts()
    assert default_counts.to_dict() == {"score": 5, "diversity": 3, "coverage": 2}
    assert len(result.dropped) == stage.n_in - 10
    assert set(result.dropped["reason"]) == {CANDIDATE_REASON_BELOW_BUDGET}
    chosen = set(result.candidates["smiles"])
    assert chosen.isdisjoint(result.dropped["smiles"])


def test_score_share_picks_the_most_similar_structures() -> None:
    """With the whole budget on score, the candidates are the most similar ones to the hit."""
    pool = [
        _para("C"),
        _para("OC"),
        _para("C(F)(F)F"),
        _meta("C"),
        _meta("OC"),
        _meta("C(F)(F)F"),
        _ortho("C"),
        _ortho("CC"),
        _ortho("OC"),
        _ortho("C(F)(F)F"),
    ]
    expected = sorted(pool, key=_tanimoto_to_hit, reverse=True)
    similarities = [_tanimoto_to_hit(smiles) for smiles in expected]
    budget = 3
    assert len(set(similarities)) == len(pool)  # no tie at the edge of the cut

    result = _run({ENUM_S1: _enum(pool)}, budget=budget, shares={"score": 1.0})

    assert result.candidates["smiles"].tolist() == expected[:budget]
    assert set(result.candidates["selected_by"]) == {"score"}
    assert min(result.candidates["similarity"]) > max(similarities[budget:])
    assert set(result.dropped["smiles"]) == set(expected[budget:])
    assert result.candidates["similarity"].tolist() == pytest.approx(
        similarities[:budget]
    )


def test_coverage_share_takes_one_candidate_from_each_site() -> None:
    """Coverage spreads the picks over the sites, however the sites differ in size and similarity."""
    near = [_para(x) for x in ("Cl", "Br", "F", "C", "CC", "OC", "N", "S")]
    middle = ["CC(=O)Nc1cccc(CCCCCC)c1", "CC(=O)Nc1cccc(CCCCCCC)c1"]
    far = ["CCCCCCCCCCCC(=O)Nc1ccccc1Cl", "CCCCCCCCCCCCCC(=O)Nc1ccccc1Br"]
    sources = {
        ENUM_S1: _enum(near, site="s1"),
        ENUM_S2: _enum(middle, site="s2"),
        "enum:s3": _enum(far, site="s3"),
    }
    assert min(map(_tanimoto_to_hit, near)) > max(map(_tanimoto_to_hit, middle))
    assert min(map(_tanimoto_to_hit, middle)) > max(map(_tanimoto_to_hit, far))

    result = _run(sources, budget=3, shares={"coverage": 1.0}, property_filters=())

    assert sorted(result.candidates["site"]) == ["s1", "s2", "s3"]
    assert set(result.candidates["selected_by"]) == {"coverage"}


def test_cut_without_enumerated_rows_still_fills_the_budget() -> None:
    """With search hits only, the coverage share is filled from the one group they share.

    Coverage groups on the site label, and every row that no enumeration
    produced carries the label ``search``, so the share is spent on the next
    most similar rows and those rows are still labelled ``coverage``.
    """
    smiles = [_para(x) for x in _SUBSTITUENTS] + [_meta(x) for x in _SUBSTITUENTS]
    sources = {
        SEARCH_ECFP4: _search(smiles, scores=list(np.linspace(0.9, 0.1, len(smiles))))
    }

    result = _run(sources, budget=7)

    assert len(result.candidates) == 7
    assert set(result.candidates["site"]) == {"search"}
    assert set(result.candidates["origin"]) == {"search"}
    assert _stage(result).reasons == {CANDIDATE_REASON_BELOW_BUDGET: len(smiles) - 7}
    assert CANDIDATE_SITE_SEARCH_LABEL in set(result.candidates["site"])
    assert "coverage" in set(result.candidates["selected_by"])


def test_coverage_of_a_search_only_pool_is_the_next_most_similar_rows() -> None:
    """With one coverage group the share adds nothing the similarity order would not.

    Coverage is keyed on the enumeration site, not on a decomposition of the
    pool, so a pool of library hits has one group and the share comes down to
    taking the next rows by similarity.
    """
    smiles = [_para(x) for x in _SUBSTITUENTS] + [_meta(x) for x in _SUBSTITUENTS]
    sources = {
        SEARCH_ECFP4: _search(smiles, scores=list(np.linspace(0.9, 0.1, len(smiles))))
    }

    default = _run(sources, budget=6)
    no_coverage = _run(
        sources, budget=6, shares={"score": 0.7, "diversity": 0.3, "coverage": 0.0}
    )

    assert sorted(default.candidates["structure_key"]) == sorted(
        no_coverage.candidates["structure_key"]
    )


def test_budget_larger_than_pool_takes_all() -> None:
    """A pool no larger than the budget is returned whole and labelled as such."""
    result = _run(_pool_of_many(), budget=500)

    assert len(result.candidates) == 37
    assert set(result.candidates["selected_by"]) == {"all"}
    assert CANDIDATE_REASON_BELOW_BUDGET not in _stage(result).reasons
    assert _stage(result).n_out == 37


def test_candidate_ids_are_deterministic_and_unique() -> None:
    """Ids come from the run id and the sorted structure keys of the chosen rows."""
    sources = _pool_of_many()

    first = _run(sources, budget=12)
    second = _run(
        dict(reversed(sources.items())),
        budget=12,
        run_id=f"{RUN_PREFIX}-different-tail",
    )

    ids = first.candidates["candidate_id"]
    assert ids.is_unique
    assert ids.str.fullmatch(rf"{RUN_PREFIX}-\d{{6}}").all()
    by_key = first.candidates.sort_values("structure_key")["candidate_id"].tolist()
    assert by_key == [f"{RUN_PREFIX}-{n:06d}" for n in range(1, 13)]
    assert (
        first.candidates["candidate_id"].tolist()
        == second.candidates["candidate_id"].tolist()
    )
    other_run = _run(sources, budget=12, run_id="zzzzzzzz-1")
    assert other_run.candidates["candidate_id"].str.startswith("zzzzzzzz-").all()


def test_candidate_ids_follow_structure_key_order_not_source_order() -> None:
    """The ordinal is the rank of the structure key, whichever source a row came from."""
    sources = {
        ENUM_S1: _enum([_ortho("Cl")], site="s1"),  # sorts after the para structure
        ENUM_S2: _enum([_para("Cl")], site="s2"),
    }

    table = _run(sources).candidates.set_index("smiles")

    assert table.loc[_para("Cl"), "candidate_id"] == f"{RUN_PREFIX}-000001"
    assert table.loc[_ortho("Cl"), "candidate_id"] == f"{RUN_PREFIX}-000002"


def test_candidate_ids_are_renumbered_when_the_pool_changes() -> None:
    """An id names a row of one table: a pool with one row more renumbers the rest.

    The ordinal is a position among the structures that were chosen, so it
    moves when the set does. The structure key is what stays the same, and is
    the identity to carry between two assemblies of one pool.
    """
    first = [_para(x) for x in _SUBSTITUENTS[:4]]
    second = [*first, "CC(=O)Nc1ccc(B(O)O)cc1"]  # sorts before all four
    assert sorted(normalize_structure(s) for s in second)[0] == normalize_structure(
        second[-1]
    )

    before = _run({ENUM_S1: _enum(first)}).candidates.set_index("structure_key")
    after = _run({ENUM_S1: _enum(second)}).candidates.set_index("structure_key")

    shared = before.index
    assert set(shared) < set(after.index)
    assert (
        before.loc[shared, "candidate_id"].tolist()
        != after.loc[shared, "candidate_id"].tolist()
    )
    again = _run({ENUM_S1: _enum(first)}).candidates.set_index("structure_key")
    assert again["candidate_id"].to_dict() == before["candidate_id"].to_dict()


def test_two_run_ids_that_begin_alike_give_the_same_candidate_ids() -> None:
    """Only the first characters of the run id are in an id, as the run id documents."""
    sources = {ENUM_S1: _enum([_para("Cl"), _para("Br")])}

    one = _run(sources, run_id="project1-run1")
    two = _run(sources, run_id="project1-run2")

    assert one.candidates["candidate_id"].tolist() == [
        "project1-000001",
        "project1-000002",
    ]
    assert (
        two.candidates["candidate_id"].tolist()
        == one.candidates["candidate_id"].tolist()
    )


def test_dock_order_puts_score_picks_first() -> None:
    """The docking order follows the strategy, then similarity, then the id."""
    result = _run(_pool_of_many(), budget=14)
    table = result.candidates
    rank = {"score": 0, "all": 0, "diversity": 1, "coverage": 2, "fill": 3}

    assert table["dock_order"].tolist() == list(range(len(table)))
    assert table["dock_order"].dtype == np.int64
    ranks = table["selected_by"].map(rank).tolist()
    assert ranks == sorted(ranks)
    assert table["selected_by"].iloc[0] == "score"
    for _, group in table.groupby(table["selected_by"].map(rank)):
        similarity = group["similarity"].tolist()
        assert similarity == sorted(similarity, reverse=True)


def test_a_row_no_strategy_chose_is_docked_after_every_strategy() -> None:
    """A row labelled ``fill`` comes after score, diversity and coverage.

    The selection labels a row ``fill`` when every strategy ran dry while the
    budget was not spent. Such a row is the least wanted of the batch, so it is
    docked last, after the rows a strategy asked for.
    """
    selected = _run(_pool_of_many(), budget=8).candidates
    labels = [
        "fill",
        "coverage",
        "diversity",
        "score",
        "fill",
        "coverage",
        "all",
        "fill",
    ]
    relabelled = selected.assign(
        selected_by=labels, similarity=np.linspace(0.9, 0.2, len(selected))
    )

    table = candidate_pool._finalise(relabelled, RUN_PREFIX)

    assert table["selected_by"].tolist() == [
        "score",
        "all",
        "diversity",
        "coverage",
        "coverage",
        "fill",
        "fill",
        "fill",
    ]
    assert table["dock_order"].tolist() == list(range(len(table)))


def test_a_structure_key_that_cannot_be_read_back_is_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A key RDKit cannot parse is removed and listed, not carried without a molecule.

    The key comes back from the normalization, so this cannot be provoked with
    an input structure; the parse of that one key is made to fail instead.
    """
    lost = normalize_structure(_para("Br"))
    real = Chem.MolFromSmiles

    class _OneKeyFails:
        """Stand-in for the RDKit namespace where one structure does not parse."""

        def __getattr__(self, name: str):
            """Return the attribute of the real namespace."""
            return getattr(Chem, name)

        @staticmethod
        def MolFromSmiles(text, *args, **kwargs):  # noqa: N802
            """Parse as RDKit does, except for the one structure that must fail."""
            return None if text == lost else real(text, *args, **kwargs)

    monkeypatch.setattr(candidate_pool, "Chem", _OneKeyFails())

    result = _run({ENUM_S1: _enum([_para("Cl"), _para("Br")])})

    assert result.candidates["smiles"].tolist() == [_para("Cl")]
    assert _stage(result).reasons == {CANDIDATE_REASON_UNPARSABLE_STRUCTURE: 1}
    dropped = result.dropped
    assert dropped["smiles"].tolist() == [_para("Br")]
    assert dropped["detail"].tolist() == ["normalized structure could not be read back"]


def _shuffled(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
    return frame.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def test_assembly_is_repeatable_and_row_order_independent() -> None:
    """The same inputs give the same table, whatever the order of the rows."""
    sources = _pool_of_many()
    sources[ENUM_S2] = pd.concat(
        [sources[ENUM_S2], _enum([_para("Cl")], site="s2")], ignore_index=True
    )  # a structure that two sites produce
    reference = _run(sources, budget=15, seed=3)

    again = _run(sources, budget=15, seed=3)
    pd.testing.assert_frame_equal(reference.candidates, again.candidates)

    for seed in range(4):
        shuffled = {label: _shuffled(frame, seed) for label, frame in sources.items()}
        result = _run(shuffled, budget=15, seed=3)
        pd.testing.assert_frame_equal(reference.candidates, result.candidates)
        assert _stage(result).reasons == _stage(reference).reasons


def test_the_seed_of_the_assembly_reaches_the_batch_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cut to the budget is told the caller's seed, so a resume can repeat it."""
    real = candidate_pool.select_batch
    seen: list[int] = []

    def spy(*args, **kwargs):
        seen.append(kwargs["seed"])
        return real(*args, **kwargs)

    monkeypatch.setattr(candidate_pool, "select_batch", spy)

    _run(_pool_of_many(), budget=15, seed=11)

    assert seen == [11]


@pytest.mark.parametrize(
    "shares",
    [None, {"score": 0.1, "diversity": 0.8, "coverage": 0.1}],
    ids=["default shares", "mostly diversity"],
)
def test_the_seed_does_not_change_which_candidates_come_back(shares) -> None:
    """The seed cannot move a pick, whatever share the diversity strategy has.

    The diversity pick starts from the most similar row and is determined from
    there, and the other shares are ordered by similarity, so the documented
    promise is that a seed repeats a call rather than samples another set.
    """
    sources = _pool_of_many()

    selections = {
        tuple(
            sorted(
                _run(sources, budget=12, seed=seed, shares=shares).candidates[
                    "structure_key"
                ]
            )
        )
        for seed in (0, 1, 2, 7, CANDIDATE_MAX_SEED)
    }

    assert len(selections) == 1


def test_a_different_budget_or_share_does_change_the_candidates() -> None:
    """What the seed cannot do, the budget and the shares can."""
    sources = _pool_of_many()

    reference = sorted(_run(sources, budget=12).candidates["structure_key"])
    smaller = sorted(_run(sources, budget=6).candidates["structure_key"])
    other_shares = sorted(
        _run(sources, budget=12, shares=SHARES).candidates["structure_key"]
    )

    assert smaller != reference
    assert other_shares != reference


def test_the_same_inputs_give_the_same_table_across_calls_with_other_seeds_set_between() -> (
    None
):
    """A second call with the same seed repeats the table, whatever ran in between."""
    first = _run(_pool_of_many(), budget=15, seed=7)
    _run(_pool_of_many(), budget=15, seed=8)

    second = _run(_pool_of_many(), budget=15, seed=7)

    pd.testing.assert_frame_equal(first.candidates, second.candidates)


def test_the_diversity_share_is_measured_on_the_normalised_structure() -> None:
    """Rows written with counter-ions are picked as the plain spellings of the same structures."""
    substituents = ["Cl", "Br", "F", "C", "CC", "OC"]
    plain = [_para(x) for x in substituents]
    written = [p + ".[Na+].[Cl-]" if i % 2 else p for i, p in enumerate(plain)]

    def picked(smiles: list[str]) -> list[str]:
        result = _run(
            {ENUM_S1: _enum(smiles)},
            budget=3,
            shares={"diversity": 1.0},
            property_filters=(),
        )
        return sorted(result.candidates["structure_key"])

    assert picked(written) == picked(plain)


def test_a_row_written_as_a_salt_is_judged_on_its_normalised_structure_by_the_fixed_core() -> (
    None
):
    """A carboxylate sodium salt has the acid core once it is normalised, so it is kept."""
    salt = "O=C([O-])c1ccc(NC(C)=O)cc1.[Na+]"

    result = _run(
        {ENUM_S1: _enum([salt])},
        budget=5,
        property_filters=(),
        fixed_core="C(=O)[OH]",
    )

    assert result.candidates["smiles"].tolist() == [salt]
    assert result.candidates["structure_key"].tolist() == ["CC(=O)Nc1ccc(C(=O)O)cc1"]


def test_survivor_among_equal_rows_does_not_depend_on_row_order() -> None:
    """With no scores and no row ids, the first spelling in text order is kept in any row order."""
    spellings = ["Clc1ccc(NC(C)=O)cc1", "CC(=O)Nc1ccc(Cl)cc1", "c1cc(Cl)ccc1NC(C)=O"]
    frame = pd.DataFrame({"smiles": spellings})

    survivors = {
        _run({ENUM_S1: frame.iloc[list(order)].reset_index(drop=True)})
        .candidates["smiles"]
        .iloc[0]
        for order in itertools.permutations(range(3))
    }

    assert survivors == {sorted(spellings)[0]}


def test_rows_tied_on_source_structure_and_row_id_still_order_the_same_way() -> None:
    """Two rows of one source with the same structure and no row id are ordered by their values.

    They differ only in a column the source supplied, so falling back to the
    input order would let the row order decide which one survives and whether
    it passes the property windows.
    """
    smiles = _para("Cl")
    rows = pd.DataFrame(
        {"smiles": [smiles, smiles], "molecular_weight": [100.0, 700.0]}
    )

    kept = []
    for order in ([0, 1], [1, 0]):
        frame = enumeration_to_candidates(
            rows.iloc[order].reset_index(drop=True), site="s1", parent_smiles=HIT
        )
        result = _run({ENUM_S1: frame})
        kept.append(result.candidates["molecular_weight"].tolist())

    assert kept[0] == kept[1]


def test_rows_tied_on_every_carried_column_give_the_same_table_in_any_order() -> None:
    """Rows that are equal in every column the table carries are interchangeable."""
    smiles = _para("Cl")
    rows = pd.DataFrame({"smiles": [smiles, smiles, smiles]})

    tables = [
        _run(
            {
                ENUM_S1: enumeration_to_candidates(
                    rows.iloc[list(order)].reset_index(drop=True),
                    site="s1",
                    parent_smiles=HIT,
                )
            }
        ).candidates
        for order in itertools.permutations(range(3))
    ]

    for table in tables[1:]:
        pd.testing.assert_frame_equal(table, tables[0])


def test_a_tie_broken_by_a_text_column_does_not_depend_on_row_order() -> None:
    """A text column the source supplied breaks a tie the same way in any row order."""
    smiles = _para("Cl")
    rows = pd.DataFrame({"smiles": [smiles, smiles], "replace_ix": ["0,1", "2,3"]})

    kept = []
    for order in ([0, 1], [1, 0]):
        frame = enumeration_to_candidates(
            rows.iloc[order].reset_index(drop=True), site="s1", parent_smiles=HIT
        )
        kept.append(_run({ENUM_S1: frame}).candidates["replace_ix"].tolist())

    assert kept[0] == kept[1] == ["0,1"]


def test_order_independence_survives_a_property_window_on_the_tied_column() -> None:
    """The row order cannot decide whether the surviving row passes a window."""
    smiles = _para("Cl")
    rows = pd.DataFrame(
        {"smiles": [smiles, smiles], "molecular_weight": [100.0, 700.0]}
    )
    window = [PropertyFilter(column="molecular_weight", maximum=500.0)]

    outcomes = []
    for order in ([0, 1], [1, 0]):
        frame = enumeration_to_candidates(
            rows.iloc[order].reset_index(drop=True), site="s1", parent_smiles=HIT
        )
        try:
            outcomes.append(
                _run({ENUM_S1: frame}, property_filters=window)
                .candidates["molecular_weight"]
                .tolist()
            )
        except StageError as error:
            outcomes.append(str(error))

    assert outcomes[0] == outcomes[1]


def test_missing_row_ids_sort_last() -> None:
    """Of two identical rows the one with a row id is kept, whichever comes first."""
    smiles = _para("Cl")
    for ids in ([pd.NA, 5], [5, pd.NA]):
        frame = _enum([smiles, smiles])
        frame["source_row_id"] = pd.array(ids, dtype="Int64")

        result = _run({ENUM_S1: frame})

        assert result.candidates["source_row_id"].tolist() == [5]


def _overlapping_frames() -> dict:
    """Three frames that overlap, with a structure both searched and enumerated."""
    common = [_para("Cl"), _para("Br"), _para("F")]
    common_other_spelling = [
        "Clc1ccc(NC(C)=O)cc1",
        "Brc1ccc(NC(C)=O)cc1",
        "Fc1ccc(NC(C)=O)cc1",
    ]
    return {
        ENUM_S1: _enum(common + [_para("C"), _para("CC"), _para("OC")], site="s1"),
        ENUM_S2: _enum(
            common_other_spelling + [_para("N"), _para("C#N"), _para("C(F)(F)F")],
            site="s2",
        ),
        SEARCH_ECFP4: _search([_para("Cl"), _para("S")], scores=[0.55, 0.55]),
    }


def test_assembly_is_independent_of_frame_order() -> None:
    """Every order of the frames gives the same candidates, with shares that bind."""
    frames = _overlapping_frames()
    results = []
    for order in itertools.permutations(frames):
        results.append(
            _run({label: frames[label] for label in order}, budget=6, shares=SHARES)
        )

    for result in results[1:]:
        pd.testing.assert_frame_equal(results[0].candidates, result.candidates)
        assert _stage(result).reasons == _stage(results[0]).reasons
    assert len(results[0].candidates) == 6
    assert len({tuple(r.candidates["structure_key"]) for r in results}) == 1


def test_structure_in_search_and_enumeration_keeps_enumeration_site_and_search_origin() -> (
    None
):
    """A structure found both ways keeps its enumeration site and counts as a search hit."""
    shared = _para("Cl")
    sources = {
        ENUM_S2: _enum([shared], site="s2"),
        SEARCH_ECFP4: _search([shared], scores=[0.7]),
        ENUM_S1: _enum([shared, _para("Br")], site="s1"),
    }

    forward = _run(sources)
    backward = _run(dict(reversed(sources.items())))

    for result in (forward, backward):
        row = result.candidates[result.candidates["smiles"] == shared].iloc[0]
        assert (
            row["source"] == SEARCH_ECFP4
        )  # the survivor is the row with the native score
        assert row["origin"] == "search"
        assert row["site"] == "s1"
        assert row["sources"] == [ENUM_S1, ENUM_S2, SEARCH_ECFP4]
        assert row["duplicate_count"] == 3
        only_enumerated = result.candidates[
            result.candidates["smiles"] == _para("Br")
        ].iloc[0]
        assert only_enumerated["origin"] == "enumeration"
        assert only_enumerated["site"] == "s1"
    pd.testing.assert_frame_equal(forward.candidates, backward.candidates)


def test_site_choice_among_enumerations_is_the_first_in_text_order() -> None:
    """The first label in text order is used: s10 comes before s2."""
    shared = _para("Cl")
    sources = {
        "enum:s2": _enum([shared], site="s2"),
        "enum:s10": _enum([shared], site="s10"),
    }

    result = _run(sources)

    assert result.candidates["site"].tolist() == ["s10"]
    assert result.candidates["origin"].tolist() == ["enumeration"]


def test_extension_notation_is_dropped_and_counted() -> None:
    """Enhanced stereo is not passed on; a boronic acid and a two-component salt are."""
    sources = {
        ENUM_S1: _enum([ENHANCED_STEREO, BORONIC_ACID, TWO_COMPONENT_SALT, _para("Cl")])
    }
    assert " |" in normalize_structure(ENHANCED_STEREO)

    result = _run(sources)
    stage = _stage(result)

    assert stage.reasons == {CANDIDATE_REASON_UNSUPPORTED_NOTATION: 1}
    assert result.dropped["smiles"].tolist() == [ENHANCED_STEREO]
    assert result.dropped["reason"].tolist() == [CANDIDATE_REASON_UNSUPPORTED_NOTATION]
    assert result.dropped["detail"].tolist() == ["SMILES extension block"]
    kept = result.candidates["smiles"].tolist()
    assert BORONIC_ACID in kept
    assert TWO_COMPONENT_SALT in kept
    assert not result.candidates["structure_key"].str.contains(" |", regex=False).any()


@pytest.mark.parametrize(
    "written",
    [
        "CC(=O)Nc1ccc(Cl)cc1 |a:3|",
        "CC(=O)Nc1ccc(Cl)cc1 |c:5,7,t:1|",
        "CCO |(0,0,;1,0,;2,0,)|",
        "CCO |$a;b;c$|",
    ],
    ids=["absolute stereo", "bond configuration", "coordinates", "atom values"],
)
def test_a_block_that_keying_strips_does_not_remove_a_structure(written: str) -> None:
    """Only a block that survives keying removes a row, not every written block.

    Coordinates, atom labels and values, an absolute stereo marker and
    double-bond configurations say nothing that the key keeps, so the row is
    kept under its plain structure.
    """
    key = normalize_structure(written)
    assert " |" not in key

    result = _run({ENUM_S1: _enum([written, _para("Br")])})

    assert _stage(result).reasons == {}
    assert key in result.candidates["structure_key"].tolist()


# -- assemble: empty pools and invariants -------------------------------------------


def _counts_in_message(message: str) -> dict[str, int]:
    inside = re.search(r"\((.*)\)", message)
    assert inside is not None, message
    return {
        name.strip(): int(number)
        for name, number in re.findall(r"([\w:<=>. -]+?): (\d+)", inside.group(1))
    }


def test_empty_pool_raises_stage_error() -> None:
    """When nothing is left the error says how many rows went for which reason."""
    frame = _enum(["not a structure", "[Na+]", _para("Cl")])

    with pytest.raises(StageError) as excinfo:
        _run({ENUM_S1: frame}, exclude=[_para("Cl")])

    error = excinfo.value
    assert error.stage == "assemble"
    assert "all 3 rows were removed" in str(error)
    assert _counts_in_message(str(error)) == {
        CANDIDATE_REASON_UNPARSABLE_STRUCTURE: 2,
        CANDIDATE_REASON_EXCLUDED_KNOWN: 1,
    }
    with pytest.raises(StageError, match="contain no rows"):
        _run({ENUM_S1: _enum([]), SEARCH_ECFP4: _search([])})


def _all_removed_cases() -> dict:
    return {
        "all unparsable": ({ENUM_S1: _enum(["x", "y", "[Cu]"])}, {}),
        "all excluded": (
            {ENUM_S1: _enum([_para("Cl"), "Clc1ccc(NC(C)=O)cc1"])},
            {"exclude": [_para("Cl")]},
        ),
        "all notation": ({ENUM_S1: _enum([ENHANCED_STEREO])}, {}),
        "all outside a window": (
            {
                ENUM_S1: _enum(
                    [_para("Cl"), _para("Br")], molecular_weight=[900.0, 800.0]
                )
            },
            {},
        ),
        "all lost the core": (
            {ENUM_S1: _enum(["CC(=O)Oc1ccc(Cl)cc1", "CCCCO"])},
            {"fixed_core": ACETAMIDE_CORE},
        ),
    }


@pytest.mark.parametrize("case", list(_all_removed_cases()))
def test_stage_invariant_holds_for_every_case(case: str) -> None:
    """Every row that goes in comes out or is counted, also when nothing comes out."""
    sources, options = _all_removed_cases()[case]
    total = sum(len(frame) for frame in sources.values())

    with pytest.raises(StageError) as excinfo:
        _run(sources, **options)

    assert f"all {total} rows were removed" in str(excinfo.value)
    assert sum(_counts_in_message(str(excinfo.value)).values()) == total


def _kept_cases() -> dict:
    return {
        "all duplicates": (
            {ENUM_S1: _enum([_para("Cl")] * 3 + ["Clc1ccc(NC(C)=O)cc1"])},
            {},
        ),
        "mixed removals": (
            {
                ENUM_S1: _enum(["x", HIT, _para("Cl"), _para("Cl"), ENHANCED_STEREO]),
                SEARCH_ECFP4: _search([_para("Br"), _para("F")]),
            },
            {"exclude": [_para("F")], "budget": 1},
        ),
        "duplicates and cut": (
            _pool_of_many(),
            {"budget": 9, "fixed_core": ACETAMIDE_CORE},
        ),
        "no removals": ({ENUM_S1: _enum([_para("Cl"), _para("Br")])}, {}),
    }


@pytest.mark.parametrize("case", list(_kept_cases()))
def test_stage_counts_add_up_when_candidates_remain(case: str) -> None:
    """The counts of a stage that keeps rows add up, are plain integers and name every reason."""
    sources, options = _kept_cases()[case]
    total = sum(len(frame) for frame in sources.values())

    result = _run(sources, **options)
    stage = _stage(result)

    assert stage.stage == "assemble"
    assert stage.n_in == total
    assert stage.n_out == len(result.candidates)
    assert (
        stage.n_in == stage.n_out + stage.n_dropped + stage.n_failed + stage.n_skipped
    )
    assert (
        sum(stage.reasons.values())
        == stage.n_dropped + stage.n_failed + stage.n_skipped
    )
    assert stage.n_failed == stage.n_skipped == 0
    for count in (stage.n_in, stage.n_out, stage.n_dropped, *stage.reasons.values()):
        assert type(count) is int
    listed = stage.n_dropped - stage.reasons.get(CANDIDATE_REASON_DUPLICATE, 0)
    assert len(result.dropped) == listed


def test_stage_count_rejects_inconsistent_counts() -> None:
    """The invariants are checked when a stage count is made."""
    first, second = CANDIDATE_REASON_NO_POSE, CANDIDATE_REASON_COST_CAP
    ok = StageCount("dock", 10, 6, 2, 1, 1, {first: 2, second: 2}, ("note",))
    assert ok.notes == ("note",)
    with pytest.raises(ValueError, match="10 rows in"):
        StageCount("dock", 10, 6, 2, 1, 0, {first: 3})
    with pytest.raises(ValueError, match="add up"):
        StageCount("dock", 10, 6, 2, 1, 1, {first: 1})
    with pytest.raises(ValueError, match="negative"):
        StageCount("dock", 1, 2, 0, 0, -1, {first: -1})
    with pytest.raises(ValueError, match="whole number"):
        StageCount("dock", 1.5, 1, 0, 0, 0, {})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="whole number"):
        StageCount("dock", True, 1, 0, 0, 0, {})  # type: ignore[arg-type]
    coerced = StageCount(
        "dock",
        np.int64(3),
        np.int64(2),
        np.int64(1),
        0,
        0,
        {first: np.int64(1)},
        ["x"],  # type: ignore[arg-type]
    )
    assert type(coerced.n_in) is int
    assert type(coerced.reasons[first]) is int
    assert coerced.notes == ("x",)


_TIME_SPANS = [
    np.timedelta64(5, "s"),
    np.timedelta64(5, "ns"),
    np.timedelta64(5, "D"),
]


@pytest.mark.parametrize("span", _TIME_SPANS, ids=lambda value: str(value.dtype))
@pytest.mark.parametrize("argument", ["budget", "seed"])
def test_a_numpy_time_span_is_not_a_budget_or_a_seed(argument: str, span) -> None:
    """A numpy time span is a numpy integer: in nanoseconds it used to be read as a bare count, and in the other units it reached int() and failed with an error that named nothing."""
    sources = {"enumeration": _enum(["CCO", "CCC"])}

    with pytest.raises(
        ValueError, match=rf"^{argument} must be a whole number, got (np|numpy)\."
    ):
        _run(sources, **{argument: span})


@pytest.mark.parametrize("span", _TIME_SPANS, ids=lambda value: str(value.dtype))
def test_a_numpy_time_span_is_not_a_count_of_a_stage(span) -> None:
    with pytest.raises(ValueError, match="whole number"):
        StageCount("dock", span, 1, 0, 0, 0, {})  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "odd",
    [*_TIME_SPANS, np.complex128(1 + 2j), np.complex64(1 + 2j)],
    ids=lambda value: str(value.dtype),
)
def test_a_time_span_or_a_complex_number_is_not_a_share(odd) -> None:
    """Both are numpy numbers, so the check for a number let them through."""
    sources = {"enumeration": _enum(["CCO", "CCC"])}

    with pytest.raises(ValueError, match="^shares must be numbers"):
        _run(sources, shares={"score": odd})


def test_a_stage_count_can_be_hashed_and_equal_counts_hash_alike() -> None:
    """The counts hold their reasons in a mapping that refuses a write, and a mapping cannot be hashed unless it says how."""
    first = CANDIDATE_REASON_NO_POSE
    one = StageCount("dock", 3, 1, 1, 1, 0, {first: 2})
    two = StageCount("dock", 3, 1, 1, 1, 0, {first: 2})
    other = StageCount("dock", 3, 2, 1, 0, 0, {first: 1})

    assert one == two
    assert hash(one) == hash(two)
    assert len({one, two}) == 1
    assert len({one, other}) == 2
    assert len({one: "a", two: "b"}) == 1


def test_stage_count_refuses_a_stage_or_a_reason_outside_the_vocabulary() -> None:
    """A stage or a reason code that is not one of the documented words is refused.

    The two tuples are what every step of a run reports against, and a reader
    of the counts can only add up words it knows; a misspelling would otherwise
    travel into the counts and the report as a reason of its own.
    """
    with pytest.raises(ValueError, match="stage"):
        StageCount("docking", 1, 0, 1, 0, 0, {CANDIDATE_REASON_NO_POSE: 1})
    with pytest.raises(ValueError, match="reason"):
        StageCount("dock", 1, 0, 1, 0, 0, {"cost_capped": 1})
    with pytest.raises(ValueError, match="reason"):
        StageCount("dock", 1, 0, 1, 0, 0, {"logp <= 5": 1})

    allowed = StageCount(
        "dock",
        2,
        0,
        2,
        0,
        0,
        {
            CANDIDATE_REASON_COST_CAP: 1,
            f"{CANDIDATE_PROPERTY_REASON_PREFIX}logp <= 5": 1,
        },
    )

    assert sum(allowed.reasons.values()) == 2
    assert all(stage in CANDIDATE_STAGES for stage in (allowed.stage, "assemble"))


def test_stage_count_reasons_cannot_be_changed_once_they_have_been_checked() -> None:
    """The reasons are read-only, so the counts cannot stop adding up later."""
    stage = StageCount("dock", 10, 8, 2, 0, 0, {CANDIDATE_REASON_NO_POSE: 2})

    with pytest.raises(TypeError):
        stage.reasons[CANDIDATE_REASON_COST_CAP] = 7  # type: ignore[index]

    assert stage.reasons == {CANDIDATE_REASON_NO_POSE: 2}
    assert dict(stage.reasons) == {CANDIDATE_REASON_NO_POSE: 2}
    assert sum(stage.reasons.values()) == stage.n_dropped

    for write in (
        lambda: stage.reasons.update({CANDIDATE_REASON_COST_CAP: 7}),  # type: ignore[attr-defined]
        lambda: stage.reasons.pop(CANDIDATE_REASON_NO_POSE),  # type: ignore[attr-defined]
        lambda: stage.reasons.popitem(),  # type: ignore[attr-defined]
        lambda: stage.reasons.setdefault(CANDIDATE_REASON_COST_CAP, 1),  # type: ignore[attr-defined]
        lambda: stage.reasons.clear(),  # type: ignore[attr-defined]
        lambda: operator.delitem(stage.reasons, CANDIDATE_REASON_NO_POSE),
        lambda: operator.ior(stage.reasons, {CANDIDATE_REASON_COST_CAP: 7}),
    ):
        with pytest.raises(TypeError, match="read-only"):
            write()

    assert stage.reasons == {CANDIDATE_REASON_NO_POSE: 2}


def test_a_stage_count_survives_copying_pickling_and_being_written_out() -> None:
    """A stage count can be deep-copied, pickled, flattened and written as JSON.

    The counts are public: a caller hands the result to a worker process,
    caches it or writes a report from it, so the read-only reasons must still
    be an ordinary mapping to copy, pickle, :func:`dataclasses.asdict` and
    JSON, and must still refuse a write after the round trip.
    """
    stage = StageCount("dock", 10, 8, 2, 0, 0, {CANDIDATE_REASON_NO_POSE: 2}, ("n",))
    expected = {CANDIDATE_REASON_NO_POSE: 2}

    copied = copy.deepcopy(stage)
    restored = pickle.loads(pickle.dumps(stage))
    flattened = dataclasses.asdict(stage)

    assert copied == stage
    assert restored == stage
    assert copied.reasons == restored.reasons == expected
    assert flattened["reasons"] == expected
    assert flattened["notes"] == ("n",)
    assert json.loads(json.dumps(stage.reasons)) == expected
    for round_tripped in (copied, restored):
        with pytest.raises(TypeError, match="read-only"):
            round_tripped.reasons[CANDIDATE_REASON_COST_CAP] = 7  # type: ignore[index]


def test_an_assembly_result_survives_copying_and_pickling() -> None:
    """The whole result of an assembly can be deep-copied and pickled.

    It is what a caller sends back from a worker process or caches, and it
    carries the stage counts, so a count that could not be pickled would make
    the result unusable there.
    """
    sources = {ENUM_S1: _enum([_para("Cl"), _para("Br")])}

    result = _run(sources)
    copied = copy.deepcopy(result)
    restored = pickle.loads(pickle.dumps(result))

    for other in (copied, restored):
        assert [stage.stage for stage in other.stages] == [
            stage.stage for stage in result.stages
        ]
        assert [dict(stage.reasons) for stage in other.stages] == [
            dict(stage.reasons) for stage in result.stages
        ]
        assert (
            other.candidates["smiles"].tolist() == result.candidates["smiles"].tolist()
        )


def test_reason_text_the_filter_writes_maps_to_reason_codes() -> None:
    """Failed windows, missing values and unexpected text all get a reason code."""
    assert candidate_pool._reason_code("failed tpsa <= 140") == "property:tpsa <= 140"
    assert (
        candidate_pool._reason_code("missing logp") == CANDIDATE_REASON_MISSING_PROPERTY
    )
    assert candidate_pool._reason_code("something else") == "property:something else"
    assert candidate_pool._property_failures("failed a <= 1; missing b") == [
        "failed a <= 1",
        "missing b",
    ]
    assert candidate_pool._failure_detail(["failed a <= 1"]) == ""
    assert candidate_pool._failure_detail(["missing b"]) == "missing b"


def test_ledger_needs_one_reason_per_removed_row() -> None:
    """Listing a removal with the wrong number of reasons is refused."""
    ledger = candidate_pool._Ledger()
    frame = pd.DataFrame({"smiles": ["C", "CC"], "source": ["a", "b"]})

    with pytest.raises(ValueError, match="expected 2 values"):
        ledger.drop(frame, [True, True], ["only one"])
    kept = ledger.drop(frame, [False, False], "unused")
    assert kept is frame
    assert ledger.counts == {}
    assert ledger.dropped().empty


# -- assemble: arguments, logging and isolation -------------------------------------


def _valid_sources() -> dict:
    return {ENUM_S1: _enum([_para("Cl"), _para("Br")])}


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"budget": 0}, "budget"),
        ({"budget": 2.5}, "budget"),
        ({"budget": True}, "budget"),
        ({"seed": -1}, "seed"),
        ({"seed": CANDIDATE_MAX_SEED + 1}, "seed"),
        ({"seed": "7"}, "seed"),
        ({"shares": {"score": 1.0, "luck": 1.0}}, "unknown strategies"),
        ({"shares": {"score": -1.0}}, "negative"),
        ({"shares": {"score": 0.0}}, "positive"),
        ({"shares": {}}, "at least one"),
        ({"shares": {"score": "half"}}, "numbers"),
        ({"shares": [0.5, 0.5]}, "mapping"),
        ({"hit_smiles": "not a structure"}, "cannot be parsed"),
        ({"hit_smiles": 7}, "hit_smiles"),
        ({"fixed_core": "c1ccc"}, "Could not parse"),
        ({"fixed_core": "[*:1]"}, "attachment"),
        ({"fixed_core": ACETAMIDE_CORE, "fixed_core_format": "inchi"}, "core_format"),
        ({"fixed_core_format": "inchi"}, "core_format"),  # without a core as well
        ({"fixed_core_scope": "some"}, "fixed_core_scope"),
        ({"run_id": "short"}, "run_id"),
        ({"run_id": "under_score1"}, "run_id"),
        ({"run_id": "abc-defgh1"}, "run_id"),
        ({"run_id": "abcdefgh\n"}, "run_id"),
        ({"run_id": "a" * 65}, "run_id"),
        ({"run_id": None}, "run_id"),
        ({"exclude": _para("Cl")}, "not one string"),
        ({"property_filters": ["logp"]}, "PropertyFilter"),
        (
            {"property_filters": [PropertyFilter("price", maximum=1)]},
            "cannot be applied",
        ),
        (
            {"property_filters": [PropertyFilter("dock_order", maximum=3)]},
            "cannot be applied",
        ),
    ],
)
def test_invalid_arguments_raise_before_work(
    overrides: dict, message: str, caplog: pytest.LogCaptureFixture
) -> None:
    """A bad argument is reported before any row is read, even if a source is unusable."""
    unusable = {"search:ecfp4": pd.DataFrame({"not_smiles": ["C"]})}
    arguments = {"hit_smiles": HIT, "budget": 5, "run_id": RUN_ID, **overrides}

    with caplog.at_level(logging.INFO, logger=candidate_pool.logger.name):
        with pytest.raises(ValueError, match=message):
            assemble_candidates(unusable, **arguments)

    assert not caplog.records


@pytest.mark.parametrize(
    "sources",
    [{}, [], {"": pd.DataFrame()}, {1: pd.DataFrame()}, {ENUM_S1: [1, 2]}],
    ids=["empty", "not a mapping", "empty label", "label type", "not a frame"],
)
def test_invalid_sources_raise(sources) -> None:
    """The sources must be a non-empty mapping of text labels to frames."""
    with pytest.raises(ValueError, match="sources|source"):
        assemble_candidates(sources, hit_smiles=HIT, budget=5, run_id=RUN_ID)


def test_source_without_smiles_column_names_the_columns() -> None:
    """A table with rows and no structure column is refused with the columns it has."""
    with pytest.raises(KeyError, match="smiles") as excinfo:
        _run({"search:ecfp4": pd.DataFrame({"structure": ["C"]})})

    assert "structure" in str(excinfo.value)


def test_assembly_logs_each_step_with_counts_and_time(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Every sub-step logs at INFO level its row counts and elapsed seconds."""
    with caplog.at_level(logging.INFO, logger=candidate_pool.logger.name):
        _run({ENUM_S1: _enum([_para("Cl"), "Clc1ccc(NC(C)=O)cc1", _para("Br")])})

    messages = [record.getMessage() for record in caplog.records]
    assert {record.levelno for record in caplog.records} == {logging.INFO}
    assert any(m.startswith("assemble: merge: 3 rows from 1 sources") for m in messages)
    assert any("collapse duplicates: 3 -> 2 rows" in m for m in messages)
    for step in ("similarity", "property filters", "fixed core", "cut to budget"):
        assert any(f"assemble: {step}:" in m for m in messages), step
    assert all(m.endswith(" s") for m in messages)
    assert caplog.records[0].name == "deeporigin.drug_discovery.candidate_pool"


def test_caller_frames_are_not_modified_and_labels_win() -> None:
    """The input frames are left as they were and the label is the source of its rows."""
    frame = _enum([_para("Cl"), _para("Br")])
    frame["source"] = "something else"
    frame["extra"] = 1
    snapshot = frame.copy()

    result = _run({ENUM_S2: frame})

    pd.testing.assert_frame_equal(frame, snapshot)
    assert set(result.candidates["source"]) == {ENUM_S2}
    assert set(result.candidates["site"]) == {"s2"}  # recomputed from the label
    assert "extra" not in result.candidates.columns


def test_sources_may_be_plain_frames_with_only_smiles() -> None:
    """A table with just the structures works: descriptors come from RDKit."""
    result = _run({ENUM_S1: pd.DataFrame({"smiles": [_para("Cl"), _para("Br")]})})

    assert len(result.candidates) == 2
    assert result.candidates["molecular_weight"].notna().all()
    assert result.candidates["heavy_atoms"].notna().all()
    assert result.candidates["source_row_id"].isna().all()
    assert list(result.candidates.columns) == list(CANDIDATE_TABLE_DTYPES)


def test_an_empty_source_contributes_nothing() -> None:
    """An empty search next to a populated source changes neither rows nor dtypes."""
    plain = _run({ENUM_S1: _enum([_para("Cl"), _para("Br")])})
    with_empty = _run(
        {ENUM_S1: _enum([_para("Cl"), _para("Br")]), SEARCH_ECFP4: _search([])}
    )

    pd.testing.assert_frame_equal(plain.candidates, with_empty.candidates)
    assert _stage(with_empty).n_in == 2


def test_best_native_score_survives_a_duplicate() -> None:
    """Of two search rows for one structure, the higher native score is kept."""
    sources = {
        SEARCH_ECFP4: _search([_para("Cl")], scores=[0.4]),
        SEARCH_MCS: _search([_para("Cl")], mode="MCS", scores=[0.9]),
    }

    result = _run(sources)

    assert len(result.candidates) == 1
    assert result.candidates["source"].tolist() == [SEARCH_MCS]
    assert result.candidates["source_score"].tolist() == [0.9]
    assert result.candidates["search_mode"].tolist() == ["MCS"]
    assert result.candidates["sources"].iloc[0] == [SEARCH_ECFP4, SEARCH_MCS]


def test_a_descriptor_that_cannot_be_computed_leaves_the_value_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When RDKit cannot compute a value the row is removed as missing, not guessed."""

    def fail(_mol):
        raise ValueError("no value")

    monkeypatch.setitem(candidate_pool._DESCRIPTORS, "logp", fail)
    sources = {ENUM_S1: _enum([_para("Cl")]), ENUM_S2: _enum([_para("Br")], site="s2")}

    with pytest.raises(StageError) as excinfo:
        _run(sources)
    assert _counts_in_message(str(excinfo.value)) == {
        CANDIDATE_REASON_MISSING_PROPERTY: 2
    }
    unfiltered = _run(sources, property_filters=())
    assert unfiltered.candidates["logp"].isna().all()
    assert np.isnan(candidate_pool._describe(fail, Chem.MolFromSmiles("C")))


def test_module_imports_no_platform_or_client_code() -> None:
    """The module is pure pandas and RDKit apart from the repository's own helpers."""
    tree = ast.parse(Path(candidate_pool.__file__).read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
        elif isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)

    repository = {name for name in imported if name.startswith("deeporigin")}
    assert repository == {
        "deeporigin.drug_discovery.candidate_selection",
        "deeporigin.drug_discovery.rgroup_decomposition",
        "deeporigin.exceptions",
        "deeporigin.utils.constants",
    }
    assert not {"requests", "httpx"} & imported


def test_the_checks_that_the_workflow_reuses_are_public_and_refuse_what_they_should() -> (
    None
):
    """The input checks of the assembly are part of the module's public names, so other modules need no private ones."""
    for name in (
        "checked_core",
        "checked_exclude",
        "checked_filters",
        "checked_shares",
    ):
        assert name in candidate_pool.__all__
        assert callable(getattr(candidate_pool, name))

    with pytest.raises(ValueError, match="unknown strategies"):
        candidate_pool.checked_shares(10, {"no_such_strategy": 1.0})
    with pytest.raises(ValueError, match="not one string"):
        candidate_pool.checked_exclude("CCO")
    with pytest.raises(ValueError, match="PropertyFilter"):
        candidate_pool.checked_filters(["not a window"])
    for text in ("", "abc", b"", b"abc"):
        with pytest.raises(ValueError, match="not one string"):
            candidate_pool.checked_filters(text)  # type: ignore[arg-type]
    assert candidate_pool.checked_filters(()) == ()
    assert candidate_pool.checked_filters([]) == ()
    with pytest.raises(ValueError, match="fixed_core_scope"):
        candidate_pool.checked_core("C", "smarts", "nowhere")
    with pytest.raises(ValueError, match="core_format"):
        candidate_pool.checked_core(None, "inchi", "enumeration")
    assert candidate_pool.checked_core(None, "smarts", "all") is None
    assert candidate_pool.checked_filters(None) is DEFAULT_PROPERTY_FILTERS
    assert candidate_pool.checked_exclude(None) == ()


def test_row_by_row_columns_follow_their_rows_whatever_the_index() -> None:
    """Origin, site and similarity belong to their own row when the index is not 0, 1, 2, ..."""
    keys = [
        normalize_structure(_para(substituent)) for substituent in ("Cl", "Br", "F")
    ]
    frame = pd.DataFrame(
        {
            constants.CANDIDATE_STRUCTURE_KEY_COLUMN: keys,
            constants.CANDIDATE_SOURCES_COLUMN: [
                (ENUM_S2,),
                (SEARCH_ECFP4,),
                (ENUM_S1, SEARCH_MCS),
            ],
        },
        index=[7, 3, 9],
    )
    hit_key = normalize_structure(HIT)

    provenance = candidate_pool._recompute_provenance(frame)
    assert provenance["origin"].tolist() == ["enumeration", "search", "search"]
    assert provenance["site"].tolist() == ["s2", "search", "s1"]

    scored = candidate_pool._add_similarity(
        frame, hit_key=hit_key, ledger=candidate_pool._Ledger()
    )
    expected = candidate_pool._hit_similarity(
        hit_key, [Chem.MolFromSmiles(key) for key in keys]
    )
    assert scored["similarity"].tolist() == pytest.approx(expected.tolist())
    assert scored.index.tolist() == [7, 3, 9]


# -- the results are values: they are not edited, and are compared by identity ---


def test_a_stage_count_cannot_be_changed_once_it_is_checked() -> None:
    """The counts are checked when the object is made, so they are not edited afterwards."""
    stage = _stage(_run({ENUM_S1: _enum([_para("Cl")])}))

    with pytest.raises(dataclasses.FrozenInstanceError):
        stage.n_out = 0  # type: ignore[misc]


def test_an_assembly_result_cannot_be_replaced_piece_by_piece() -> None:
    """A result is the whole outcome of one call: its tables are not swapped out."""
    result = _run({ENUM_S1: _enum([_para("Cl")])})

    with pytest.raises(dataclasses.FrozenInstanceError):
        result.dropped = result.candidates  # type: ignore[misc]


def test_two_results_are_equal_only_when_they_are_the_same_object() -> None:
    """A result holds tables, which have no single answer to "are they equal"."""
    first = _run({ENUM_S1: _enum([_para("Cl")])})
    second = _run({ENUM_S1: _enum([_para("Cl")])})

    assert first == first
    assert first != second


def test_the_listed_rows_of_all_the_removals_are_numbered_from_zero() -> None:
    """Rows are listed in several places along the way; the table counts them as one list."""
    frame = _enum(["not a structure", HIT, _para("Cl"), _para("Br")])

    result = _run({ENUM_S1: frame}, exclude=[_para("Br")])

    listed = result.dropped
    assert len(listed) == 3
    assert set(listed["reason"]) == {
        CANDIDATE_REASON_UNPARSABLE_STRUCTURE,
        CANDIDATE_REASON_EXCLUDED_KNOWN,
    }
    assert listed.index.tolist() == [0, 1, 2]


@pytest.mark.parametrize("structure", [None, float("nan"), 7, b"CCO", ["CCO"]])
def test_a_structure_that_is_not_text_has_no_canonical_form(structure: object) -> None:
    """Only text is read as a structure: a missing value or any other type has no form."""
    assert candidate_pool._canonical_form(structure) is None


def test_a_canonical_form_is_the_structure_as_rdkit_writes_it() -> None:
    """Two spellings of one molecule meet, and text that is no structure has no form."""
    assert candidate_pool._canonical_form("OCC") == candidate_pool._canonical_form(
        "CCO"
    )
    assert candidate_pool._canonical_form("not a structure") is None
    assert candidate_pool._canonical_form("") == ""


def test_stated_values_are_about_another_structure_when_the_given_one_is_missing() -> (
    None
):
    """A row with no structure of its own cannot vouch for the values it states."""
    key = candidate_pool._canonical_form("CCO")
    frame = pd.DataFrame(
        {
            constants.CANDIDATE_STRUCTURE_KEY_COLUMN: [key, key, key],
            "smiles": ["OCC", None, "CCN"],
        }
    )

    got = candidate_pool._values_are_about_another_structure(frame)

    assert got.tolist() == [False, True, True]


def test_an_empty_reason_text_has_no_failures() -> None:
    """A row that was not removed for a property has no entries to split."""
    assert candidate_pool._property_failures("") == []
    assert candidate_pool._property_failures("a; ; b; a") == ["a", "b"]
