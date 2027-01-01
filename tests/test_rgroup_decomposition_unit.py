"""Unit tests for R-group decomposition (pure RDKit, no network)."""

import json
import os
import re
import subprocess
import sys
import threading
import time
import warnings

import pandas as pd
import pytest
from rdkit import Chem, rdBase
from rdkit.Chem import rdRGroupDecomposition

from deeporigin.drug_discovery import rgroup_decomposition as rgd_module
from deeporigin.drug_discovery.rgroup_decomposition import (
    decompose_rgroups,
    derive_core_from_mcs,
    failed_rgroups,
    successful_rgroups,
)

BENZENE_CORE = "c1ccccc1[*:1]"
_RGROUP = re.compile(r"^R\d+$")


def _frame(smiles: list, index=None) -> pd.DataFrame:
    """Build an input frame from SMILES."""
    return pd.DataFrame(
        {"id": [f"m{i}" for i in range(len(smiles))], "smiles": smiles},
        index=index,
    )


def _canon(smiles: str) -> str:
    """Canonical SMILES, so stereo-equivalent spellings compare equal."""
    return Chem.MolToSmiles(Chem.MolFromSmiles(smiles))


def test_basic_decomposition():
    out = decompose_rgroups(_frame(["Cc1ccccc1", "CCc1ccc(F)cc1"]), core=BENZENE_CORE)
    assert list(out["rgroup_status"]) == ["ok", "ok"]
    assert list(out["R1"]) == ["C[*:1]", "CC[*:1]"]
    assert list(out["R2"]) == ["[H][*:2]", "F[*:2]"]
    assert list(out["rgroup_count"]) == [1, 2]
    assert out["rgroup_reason"].isna().all()
    # input columns and order preserved
    assert list(out["smiles"]) == ["Cc1ccccc1", "CCc1ccc(F)cc1"]
    assert list(out["id"]) == ["m0", "m1"]


def test_input_not_modified():
    df = _frame(["Cc1ccccc1"])
    before = df.copy()
    decompose_rgroups(df, core=BENZENE_CORE)
    pd.testing.assert_frame_equal(df, before)


def test_one_row_per_input_with_index_preserved():
    df = _frame(["Cc1ccccc1", "C1CCCCC1", "bad!", "CCc1ccccc1"], index=[7, 3, 9, 1])
    out = decompose_rgroups(df, core=BENZENE_CORE)
    assert list(out.index) == [7, 3, 9, 1]
    assert len(out) == len(df)


def test_no_core_match_is_reported_not_dropped():
    out = decompose_rgroups(_frame(["C1CCCCC1", "Cc1ccccc1"]), core=BENZENE_CORE)
    row = out.iloc[0]
    assert row["rgroup_status"] == "no_core_match"
    assert "core" in row["rgroup_reason"]
    assert row["rgroup_n_core_matches"] == 0
    assert pd.isna(row["R1"])
    assert pd.isna(row["rgroup_count"])
    assert out.iloc[1]["rgroup_status"] == "ok"


@pytest.mark.parametrize("bad", ["not a smiles!", "", "   ", None, float("nan"), 3])
def test_unparseable_structure_is_reported(bad):
    df = pd.DataFrame({"smiles": ["Cc1ccccc1", bad]}, dtype=object)
    out = decompose_rgroups(df, core=BENZENE_CORE)
    assert len(out) == 2
    assert out.iloc[1]["rgroup_status"] == "parse_error"
    assert out.iloc[1]["rgroup_reason"]
    assert out.iloc[0]["rgroup_status"] == "ok"


def test_all_failures_still_returns_all_rows():
    out = decompose_rgroups(_frame(["bad!", "C1CCCCC1"]), core=BENZENE_CORE)
    assert list(out["rgroup_status"]) == ["parse_error", "no_core_match"]
    assert not [c for c in out.columns if c.startswith("R") and c[1:].isdigit()]


def test_successes_only_and_helpers():
    df = _frame(["Cc1ccccc1", "C1CCCCC1", "bad!", "CCc1ccccc1"], index=[5, 6, 7, 8])
    full = decompose_rgroups(df, core=BENZENE_CORE)
    only = decompose_rgroups(df, core=BENZENE_CORE, successes_only=True)
    assert list(only.index) == [5, 8]
    pd.testing.assert_frame_equal(only, successful_rgroups(full))
    assert list(failed_rgroups(full).index) == [6, 7]
    assert len(only) + len(failed_rgroups(full)) == len(df)


def test_helpers_require_status_column():
    with pytest.raises(ValueError, match="rgroup_status"):
        successful_rgroups(pd.DataFrame({"a": [1]}))
    with pytest.raises(ValueError, match="rgroup_status"):
        failed_rgroups(pd.DataFrame({"a": [1]}))


def test_hydrogen_r_groups_are_kept():
    out = decompose_rgroups(_frame(["c1ccccc1", "Cc1ccccc1"]), core=BENZENE_CORE)
    row = out.iloc[0]
    assert row["rgroup_status"] == "ok"
    assert row["R1"] == "[H][*:1]"
    assert row["rgroup_count"] == 0


def test_set_with_only_hydrogens_keeps_the_core_labels():
    out = decompose_rgroups(_frame(["c1ccccc1"]), core=BENZENE_CORE)
    assert out.iloc[0]["rgroup_status"] == "ok"
    assert out.iloc[0]["rgroup_count"] == 0
    assert out.iloc[0]["R1"] == "[H][*:1]"


def test_all_hydrogen_label_keeps_its_column():
    core = "[*:1]c1ccc([*:2])cc1"
    # R2 is hydrogen for every structure in the first batch only
    first = decompose_rgroups(_frame(["Cc1ccccc1", "CCc1ccccc1"]), core=core)
    second = decompose_rgroups(_frame(["Cc1ccc(F)cc1", "CCc1ccc(Cl)cc1"]), core=core)
    r_columns = [c for c in first.columns if c.startswith("R") and c[1:].isdigit()]
    assert r_columns == ["R1", "R2"]
    assert set(first["R2"]) == {"[H][*:2]"}
    assert list(first.columns) == list(second.columns)
    combined = pd.concat([first, second])
    assert combined["R2"].notna().all()


def test_stereochemistry_preserved_on_r_groups():
    out = decompose_rgroups(
        _frame(["N[C@H](C)c1ccccc1", "N[C@@H](C)c1ccccc1"]), core=BENZENE_CORE
    )
    r_s, r_r = out["R1"]
    assert r_s != r_r
    assert "@" in r_s and "@" in r_r
    # the R-group, re-attached to the core, is the input structure again
    for r_group, original in zip(
        (r_s, r_r), ("N[C@H](C)c1ccccc1", "N[C@@H](C)c1ccccc1"), strict=True
    ):
        rebuilt = Chem.MolFromSmiles(r_group.replace("[*:1]", "c1ccccc1"))
        assert Chem.MolToSmiles(rebuilt) == _canon(original)


def test_enantiomers_in_one_call_are_distinct():
    out = decompose_rgroups(
        _frame(["N[C@H](C)c1ccccc1", "N[C@@H](C)c1ccccc1", "N[C@H](C)c1ccccc1"]),
        core=BENZENE_CORE,
    )
    assert out["R1"].iloc[0] == out["R1"].iloc[2]
    assert out["R1"].iloc[0] != out["R1"].iloc[1]


def test_symmetric_core_is_deterministic_and_unambiguous():
    # the benzene ring matches in 12 symmetric ways but over one atom set
    df = _frame(["Cc1ccccc1Cl", "Clc1ccccc1C"])
    out = decompose_rgroups(df, core=BENZENE_CORE)
    assert list(out["rgroup_status"]) == ["ok", "ok"]
    assert list(out["rgroup_n_core_matches"]) == [1, 1]
    # the same molecule written two ways gets the same assignment
    assert out.loc[0, ["R1", "R2"]].tolist() == out.loc[1, ["R1", "R2"]].tolist()


def test_multiple_distinct_core_matches_are_flagged_ambiguous():
    out = decompose_rgroups(_frame(["c1ccccc1-c1ccccc1"]), core=BENZENE_CORE)
    row = out.iloc[0]
    assert row["rgroup_status"] == "ambiguous"
    assert row["rgroup_n_core_matches"] == 2
    assert "2 distinct places" in row["rgroup_reason"]
    # not dropped: RDKit's choice is still shown
    assert row["R1"] == "c1ccc([*:1])cc1"
    assert decompose_rgroups(
        _frame(["c1ccccc1-c1ccccc1"]), core=BENZENE_CORE, successes_only=True
    ).empty


def test_allow_multiple_matches_accepts_ambiguous_as_ok():
    out = decompose_rgroups(
        _frame(["c1ccccc1-c1ccccc1"]),
        core=BENZENE_CORE,
        allow_multiple_matches=True,
    )
    assert out.iloc[0]["rgroup_status"] == "ok"
    assert out.iloc[0]["rgroup_n_core_matches"] == 2


def test_multiple_match_choice_is_stable_across_runs_and_row_order():
    smiles = ["c1ccccc1-c1ccccc1", "Cc1ccccc1", "c1ccccc1-c1ccccc1Cl", "CCc1ccc(F)cc1"]
    df = _frame(smiles)
    first = decompose_rgroups(df, core=BENZENE_CORE)
    second = decompose_rgroups(df, core=BENZENE_CORE)
    pd.testing.assert_frame_equal(first, second)

    # reversing the rows must not change any structure's result
    reversed_out = decompose_rgroups(df.iloc[::-1], core=BENZENE_CORE)
    cols = [c for c in first.columns if c != "id"]
    pd.testing.assert_frame_equal(
        first[cols].set_index("smiles").sort_index(),
        reversed_out[cols].set_index("smiles").sort_index(),
    )


def test_deterministic_same_input_twice():
    df = _frame(
        ["Cc1ccccc1", "C1CCCCC1", "bad!", "N[C@H](C)c1ccccc1", "Clc1ccccc1C", None]
    )
    pd.testing.assert_frame_equal(
        decompose_rgroups(df, core=BENZENE_CORE),
        decompose_rgroups(df, core=BENZENE_CORE),
    )


def test_empty_input_frame():
    out = decompose_rgroups(
        pd.DataFrame({"smiles": []}, dtype=object), core=BENZENE_CORE
    )
    assert len(out) == 0
    for column in ("smiles", "rgroup_status", "rgroup_reason", "rgroup_core"):
        assert column in out.columns
    assert decompose_rgroups(
        pd.DataFrame({"smiles": []}, dtype=object),
        core=BENZENE_CORE,
        successes_only=True,
    ).empty


def test_empty_input_still_validates_core():
    with pytest.raises(ValueError):
        decompose_rgroups(pd.DataFrame({"smiles": []}, dtype=object), core="c1ccc(")


def test_duplicate_rows_each_get_a_result_and_agree():
    df = _frame(["Cc1ccccc1", "Cc1ccccc1", "C1CCCCC1", "C1CCCCC1", "c1ccccc1C"])
    out = decompose_rgroups(df, core=BENZENE_CORE)
    assert len(out) == 5
    assert list(out["rgroup_status"]) == [
        "ok",
        "ok",
        "no_core_match",
        "no_core_match",
        "ok",
    ]
    # equivalent spellings of one structure share a result
    assert out.loc[0, "R1"] == out.loc[1, "R1"] == out.loc[4, "R1"]
    # duplicates are not collapsed: ids stay distinct
    assert list(out["id"]) == ["m0", "m1", "m2", "m3", "m4"]


def test_duplicate_index_labels_are_kept():
    df = _frame(["Cc1ccccc1", "CCc1ccccc1"], index=[1, 1])
    out = decompose_rgroups(df, core=BENZENE_CORE)
    assert list(out.index) == [1, 1]
    assert list(out["R1"]) == ["C[*:1]", "CC[*:1]"]


def test_differing_r_group_counts_give_union_of_columns():
    # an unlabelled core: each molecule fills as many positions as it has
    out = decompose_rgroups(
        _frame(["Cc1ccccc1", "Cc1ccc(F)cc1Cl", "Cc1ccccc1F"]),
        core="c1ccccc1",
    )
    assert (out["rgroup_status"] == "ok").all()
    r_columns = [c for c in out.columns if c[0] == "R" and c[1:].isdigit()]
    assert len(r_columns) >= 3
    counts = list(out["rgroup_count"])
    assert counts[0] == 1
    assert counts[1] == 3
    assert counts[2] == 2
    # a position a molecule does not use is a hydrogen, not an empty value
    assert out[r_columns].notna().all().all()


def test_failed_rows_have_none_in_every_r_column_when_others_have_more():
    out = decompose_rgroups(_frame(["Cc1ccc(F)cc1Cl", "C1CCCCC1"]), core="c1ccccc1")
    r_columns = [c for c in out.columns if c[0] == "R" and c[1:].isdigit()]
    assert r_columns
    assert out.loc[1, r_columns].isna().all()


def test_r_columns_are_in_numeric_order():
    out = decompose_rgroups(_frame(["Cc1c(F)c(Cl)c(Br)c(O)c1N"]), core="c1ccccc1")
    r_columns = [c for c in out.columns if c[0] == "R" and c[1:].isdigit()]
    assert r_columns == sorted(r_columns, key=lambda c: int(c[1:]))
    assert r_columns[:2] == ["R1", "R2"]


def test_r_columns_sort_numerically_not_lexicographically():
    # labels 2 and 10: a string sort would put R10 before R2
    out = decompose_rgroups(_frame(["c1ccc(F)cc1"]), core="[*:10]c1ccc([*:2])cc1")
    r_columns = [c for c in out.columns if c[0] == "R" and c[1:].isdigit()]
    assert r_columns == ["R2", "R10"]


def test_hydrogen_at_a_two_digit_label_is_not_counted():
    out = decompose_rgroups(
        _frame(["c1ccc(F)cc1", "Cc1ccc(F)cc1"]), core="[*:10]c1ccc([*:2])cc1"
    )
    assert list(out["rgroup_status"]) == ["ok", "ok"]
    assert out.loc[0, "R10"] == "[H][*:10]"
    assert out.loc[0, "R2"] == "F[*:2]"
    assert list(out["rgroup_count"]) == [1, 2]


def test_only_match_at_rgroups():
    df = _frame(["Cc1ccccc1", "Cc1ccc(F)cc1"])
    strict = decompose_rgroups(df, core=BENZENE_CORE, only_match_at_rgroups=True)
    assert list(strict["rgroup_status"]) == ["ok", "no_core_match"]
    assert "attachment" in strict.loc[1, "rgroup_reason"]
    loose = decompose_rgroups(df, core=BENZENE_CORE)
    assert list(loose["rgroup_status"]) == ["ok", "ok"]


def test_core_as_smiles_and_smarts_agree_on_a_simple_core():
    df = _frame(["Cc1ccccc1", "CCc1ccccc1"])
    a = decompose_rgroups(df, core=BENZENE_CORE, core_format="smarts")
    b = decompose_rgroups(df, core=BENZENE_CORE, core_format="smiles")
    assert list(a["R1"]) == list(b["R1"]) == ["C[*:1]", "CC[*:1]"]


def test_smarts_core_with_alternatives():
    df = _frame(["Cc1ccccc1", "Cc1ncccc1", "C1CCCCC1"])
    out = decompose_rgroups(df, core="[c,n]1ccccc1[*:1]")
    assert list(out["rgroup_status"]) == ["ok", "ok", "no_core_match"]
    assert list(out["R1"].iloc[:2]) == ["C[*:1]", "C[*:1]"]


def test_core_with_two_labelled_attachment_points():
    out = decompose_rgroups(
        _frame(["Cc1ccccc1Cl", "Fc1ccccc1Br"]), core="c1ccc([*:2])c([*:1])c1"
    )
    assert list(out["rgroup_status"]) == ["ok", "ok"]
    assert out["R1"].notna().all() and out["R2"].notna().all()


@pytest.mark.parametrize("core", ["", "c1ccc(", "not a core"])
def test_unparseable_core_raises(core):
    with pytest.raises(ValueError, match="core"):
        decompose_rgroups(_frame(["Cc1ccccc1"]), core=core)


def test_core_required():
    with pytest.raises(ValueError, match="core"):
        decompose_rgroups(_frame(["Cc1ccccc1"]))


def test_non_terminal_core_is_rejected_loudly():
    with pytest.raises(ValueError):
        decompose_rgroups(_frame(["CCC"]), core="C1CC1[*:1][*:2]")


def test_missing_smiles_column():
    with pytest.raises(ValueError, match="not found"):
        decompose_rgroups(pd.DataFrame({"x": ["C"]}), core=BENZENE_CORE)


def test_custom_smiles_column():
    df = pd.DataFrame({"structure": ["Cc1ccccc1"]})
    out = decompose_rgroups(df, core=BENZENE_CORE, smiles_column="structure")
    assert out.iloc[0]["R1"] == "C[*:1]"


_OUTPUT_COLUMNS = [
    "rgroup_status",
    "rgroup_reason",
    "rgroup_core",
    "rgroup_n_core_matches",
    "rgroup_count",
    "rgroup_fused",
]


def test_every_reserved_column_is_in_the_clash_list_below():
    assert set(_OUTPUT_COLUMNS) == set(rgd_module._RESERVED_COLUMNS)


@pytest.mark.parametrize("column", [*_OUTPUT_COLUMNS, "R1", "R2", "R12"])
def test_clashing_input_columns_raise(column):
    df = _frame(["Cc1ccccc1"])
    df[column] = "x"
    with pytest.raises(ValueError, match="already has columns"):
        decompose_rgroups(df, core=BENZENE_CORE)
    assert list(df[column]) == ["x"]


def test_mcs_core_is_not_implemented():
    df = _frame(["Cc1ccccc1", "CCc1ccccc1"])
    with pytest.raises(NotImplementedError, match="not implemented"):
        decompose_rgroups(df, core_source="mcs")
    with pytest.raises(NotImplementedError):
        decompose_rgroups(df, core=BENZENE_CORE, core_source="mcs")
    with pytest.raises(NotImplementedError):
        derive_core_from_mcs(df)


def test_the_refusal_of_an_mcs_core_names_what_to_change_as_well_as_what_to_add():
    """A core passed next to core_source='mcs' is refused the same way, so the message says to leave core_source alone and the advice, followed, works."""
    df = _frame(["Cc1ccccc1", "CCc1ccccc1"])
    calls = [
        lambda: decompose_rgroups(df, core_source="mcs"),
        lambda: decompose_rgroups(df, core=BENZENE_CORE, core_source="mcs"),
        lambda: derive_core_from_mcs(df),
    ]
    for call in calls:
        with pytest.raises(
            NotImplementedError,
            match=r"pass it as the `core` argument of decompose_rgroups\(\) "
            r"and leave its `core_source` at \"given\"",
        ):
            call()

    followed = decompose_rgroups(df, core=BENZENE_CORE)
    assert list(followed["rgroup_status"]) == ["ok", "ok"]


def test_the_reference_of_the_mcs_stub_does_not_report_the_state_of_the_work():
    """What the reader can rely on is said, not that a policy is undecided."""
    for text in (derive_core_from_mcs.__doc__, decompose_rgroups.__doc__):
        assert "has not been decided" not in text
        assert "boundary is in place" not in text


def test_multiple_fragments_are_reported_not_dropped():
    df = _frame(["CC.c1ccccc1", "[Na+].Cc1ccccc1", "Cc1ccccc1"])
    out = decompose_rgroups(df, core=BENZENE_CORE)
    assert len(out) == 3
    assert list(out["rgroup_status"]) == [
        "multiple_fragments",
        "multiple_fragments",
        "ok",
    ]
    assert "2 disconnected fragments" in out.loc[0, "rgroup_reason"]
    assert out.loc[[0, 1], "R1"].isna().all()
    # a fragment that contains the core is not examined, so no match is counted
    assert list(out.loc[[0, 1], "rgroup_n_core_matches"]) == [0, 0]
    assert pd.isna(out.loc[0, "rgroup_count"])
    assert out.loc[2, "R1"] == "C[*:1]"
    assert len(decompose_rgroups(df, core=BENZENE_CORE, successes_only=True)) == 1


@pytest.mark.parametrize("core_format", ["smarts", "smiles"])
@pytest.mark.parametrize("core", ["c1ccccc1", "C1CCCCC1", "CC"])
def test_strict_mode_with_unlabelled_core_raises_value_error(core, core_format):
    df = _frame(["Cc1ccccc1", "c1ccccc1", "CCO"])
    with pytest.raises(ValueError, match="attachment point"):
        decompose_rgroups(
            df, core=core, core_format=core_format, only_match_at_rgroups=True
        )


@pytest.mark.parametrize("smiles", [[], ["bad!"]])
def test_core_is_validated_whatever_the_data(smiles):
    # a core RDKit cannot use is rejected on empty and all-unparsable input too
    with pytest.raises(ValueError, match="cannot use this core"):
        decompose_rgroups(_frame(smiles), core="C1CC1[*:1][*:2]")
    with pytest.raises(ValueError, match="attachment point"):
        decompose_rgroups(_frame(smiles), core="c1ccccc1", only_match_at_rgroups=True)


@pytest.mark.parametrize("core", ["*", "[*:1]", "[1*]", "[1*:1]", "[#0]", "[#0:1]"])
def test_core_of_only_attachment_points_is_rejected(core):
    with pytest.raises(ValueError, match="no atoms other than attachment"):
        decompose_rgroups(_frame(["CCO"]), core=core)


def test_strict_mode_counts_only_matches_that_respect_the_attachment_points():
    # only the ring without the fluorine can be the core, so the match is unique
    out = decompose_rgroups(
        _frame(["c1ccccc1-c1ccc(F)cc1"]),
        core=BENZENE_CORE,
        only_match_at_rgroups=True,
    )
    row = out.iloc[0]
    assert row["rgroup_status"] == "ok"
    assert row["rgroup_n_core_matches"] == 1
    assert row["R1"] == "Fc1ccc([*:1])cc1"
    # without the constraint either ring can be the core
    loose = decompose_rgroups(_frame(["c1ccccc1-c1ccc(F)cc1"]), core=BENZENE_CORE)
    assert loose.iloc[0]["rgroup_status"] == "ambiguous"
    assert loose.iloc[0]["rgroup_n_core_matches"] == 2


def test_strict_mode_counts_an_attachment_point_as_room_for_one_substituent():
    # the first ring carries two substituents on the atom the core labels, so
    # it cannot be the core in strict mode (RDKit refuses it too); only the
    # second ring can, and the row is not ambiguous
    molecule = "CC1(CC2CCCCC2)CCCCC1"
    out = decompose_rgroups(
        _frame([molecule]), core="C1CCCCC1[*:1]", only_match_at_rgroups=True
    )
    assert out.loc[0, "rgroup_status"] == "ok"
    assert out.loc[0, "rgroup_n_core_matches"] == 1
    # the loose mode still sees both rings
    loose = decompose_rgroups(_frame([molecule]), core="C1CCCCC1[*:1]")
    assert loose.loc[0, "rgroup_status"] == "ambiguous"
    assert loose.loc[0, "rgroup_n_core_matches"] == 2
    # one attachment point too few is no match at all, two are room enough and
    # both rings count again
    none_fit = decompose_rgroups(
        _frame(["CC1(C)CCCCC1"]), core="C1CCCCC1[*:1]", only_match_at_rgroups=True
    )
    assert none_fit.loc[0, "rgroup_status"] == "no_core_match"
    both_fit = decompose_rgroups(
        _frame([molecule]),
        core="[*:1]C1([*:2])CCCCC1",
        only_match_at_rgroups=True,
    )
    assert both_fit.loc[0, "rgroup_status"] == "ambiguous"
    assert both_fit.loc[0, "rgroup_n_core_matches"] == 2


def test_strict_mode_count_agrees_with_what_rdkit_accepts():
    # the count must not call a row ambiguous over a match RDKit itself refuses
    rows = ["CC1(CC2CCCCC2)CCCCC1", "CC1(C)CCC(CC2CCCCC2)CC1", "CC1CCC(C)CC1"]
    out = decompose_rgroups(
        _frame(rows), core="C1CCCCC1[*:1]", only_match_at_rgroups=True
    )
    # in each of the first two rows only the plain ring can be the core, and
    # the ring carrying two substituents on one atom is no match for either
    assert list(out["rgroup_status"]) == ["ok", "ok", "no_core_match"]
    assert list(out["rgroup_n_core_matches"]) == [1, 1, 0]


def test_strict_mode_still_flags_genuinely_ambiguous_structures():
    out = decompose_rgroups(
        _frame(["c1ccccc1-c1ccccc1"]),
        core=BENZENE_CORE,
        only_match_at_rgroups=True,
    )
    assert out.iloc[0]["rgroup_status"] == "ambiguous"
    assert out.iloc[0]["rgroup_n_core_matches"] == 2


@pytest.mark.parametrize(
    "core",
    [
        "c1ccccc1[*:1]",
        "c1ccccc1[1*]",
        "c1ccccc1[1*:1]",
        "c1ccccc1[#0:1]",
        # query atoms RDKit also treats as attachment points
        "c1ccccc1[R1]",
        "c1ccccc1[#0;D1:1]",
        "c1ccccc1[*;R0:1]",
        "c1ccccc1*",
    ],
)
def test_attachment_point_spellings_are_all_counted_alike(core):
    out = decompose_rgroups(_frame(["c1ccccc1-c1ccccc1", "Cc1ccccc1"]), core=core)
    assert list(out["rgroup_status"]) == ["ambiguous", "ok"]
    assert list(out["rgroup_n_core_matches"]) == [2, 1]


def test_explicit_hydrogen_in_core_does_not_disable_match_counting():
    out = decompose_rgroups(
        _frame(["c1ccccc1-c1ccccc1", "Cc1ccccc1"]), core="[H]c1ccccc1"
    )
    assert list(out["rgroup_status"]) == ["ambiguous", "ok"]
    assert list(out["rgroup_n_core_matches"]) == [2, 1]


def test_result_does_not_depend_on_row_order():
    # RDKit labels R-groups differently depending on the order structures are
    # added; the output must not
    a = "N#Cc1cnn(-c2ccc(Br)cc2)c1N"
    b = "COc1cc(Br)c(NC(C)=O)cc1OC"
    forward = decompose_rgroups(_frame([a, b]), core=BENZENE_CORE)
    backward = decompose_rgroups(_frame([b, a]), core=BENZENE_CORE)
    columns = [c for c in forward.columns if c != "id"]
    pd.testing.assert_frame_equal(
        forward[columns].reset_index(drop=True),
        backward[columns].iloc[::-1].reset_index(drop=True),
    )


DEUTERATED_BIARYL = "[2H]c1ccc(-c2ccccc2)cc1"


@pytest.mark.parametrize("strict", [False, True])
def test_explicit_isotopic_hydrogens_do_not_count_as_substituents(strict):
    # RDKit ignores deuterium next to the core, so loose and strict mode agree
    out = decompose_rgroups(
        _frame(["[2H]c1ccccc1[2H]", DEUTERATED_BIARYL]),
        core=BENZENE_CORE,
        only_match_at_rgroups=strict,
    )
    assert list(out["rgroup_status"]) == ["ok", "ambiguous"]
    assert list(out["rgroup_n_core_matches"]) == [1, 2]


def test_deuterium_r_group_is_not_counted_as_a_substituent():
    out = decompose_rgroups(_frame(["[2H]c1ccccc1", "Cc1ccccc1"]), core=BENZENE_CORE)
    assert out.loc[0, "R1"] == "[2H][*:1]"
    assert list(out["rgroup_count"]) == [0, 1]


@pytest.mark.parametrize("core", ["c1ccccc1[*:99]", "c1ccccc1[99*]"])
def test_highest_attachment_label_works(core):
    out = decompose_rgroups(_frame(["Cc1ccccc1"]), core=core)
    assert out.loc[0, "rgroup_status"] == "ok"
    assert out.loc[0, "R99"] == "C[*:99]"


@pytest.mark.parametrize("smiles", [[], ["C1CCCCC1"], ["Cc1ccccc1"]])
@pytest.mark.parametrize("core", ["c1ccccc1[*:100]", "c1ccccc1[100*]"])
def test_attachment_label_above_99_is_rejected_whatever_the_data(core, smiles):
    # RDKit accepts the core but then fails on every structure that matches, so
    # the outcome must not depend on whether the data has a match
    with pytest.raises(ValueError, match="out of range"):
        decompose_rgroups(_frame(smiles), core=core)


@pytest.mark.parametrize(
    "core",
    [
        "[*:1]c1ccc([*:100])cc1",
        "[*:100]c1ccc([*:1])cc1",
        "[1*]c1ccc([100*])cc1",
        "[100*]c1ccc([1*])cc1",
    ],
)
def test_one_label_above_99_among_valid_ones_is_rejected_wherever_it_sits(core):
    # the largest label decides, not the first, the last or the smallest
    with pytest.raises(ValueError, match="Attachment point label 100 is out of range"):
        decompose_rgroups(_frame(["Cc1ccc(C)cc1"]), core=core)


@pytest.mark.parametrize(
    "bad", ["CCO CCN", "c1ccccc1 C", "C C", "CC(=O)O\tO", "Cc1ccccc1 name"]
)
def test_smiles_with_internal_whitespace_is_not_truncated(bad):
    out = decompose_rgroups(_frame(["Cc1ccccc1", bad]), core=BENZENE_CORE)
    assert out.loc[1, "rgroup_status"] == "parse_error"
    assert "whitespace" in out.loc[1, "rgroup_reason"]
    assert out.loc[0, "rgroup_status"] == "ok"


@pytest.mark.parametrize("padded", [" Cc1ccccc1 ", "Cc1ccccc1\n", "\tCc1ccccc1"])
def test_padding_around_a_smiles_is_tolerated(padded):
    out = decompose_rgroups(_frame([padded]), core=BENZENE_CORE)
    assert out.loc[0, "rgroup_status"] == "ok"
    assert out.loc[0, "R1"] == "C[*:1]"


def test_empty_and_unparsable_smiles_have_distinct_reasons():
    out = decompose_rgroups(_frame(["", "bad!"]), core=BENZENE_CORE)
    assert "empty" in out.loc[0, "rgroup_reason"]
    assert "could not be parsed" in out.loc[1, "rgroup_reason"]


class _FakeDecomposer:
    """Stand-in for the RDKit decomposer, to reach RDKit failure paths."""

    def __init__(self, *, add=0, processed=True, rows=None, raises=None):
        self.add = add
        self.processed = processed
        self.rows = rows if rows is not None else []
        self.raises = raises

    def Add(self, mol):  # noqa: N802 - RDKit's method name
        if self.raises == "Add":
            raise RuntimeError("boom in Add")
        return self.add

    def Process(self):  # noqa: N802
        if self.raises == "Process":
            raise RuntimeError("boom in Process")
        return self.processed

    def GetRGroupsAsRows(self, asSmiles=True):  # noqa: N802
        if self.raises == "GetRGroupsAsRows":
            raise RuntimeError("boom in GetRGroupsAsRows")
        return self.rows


def _run_unique(fake, smiles):
    core = rgd_module._parse_core(BENZENE_CORE, "smarts")
    query = rgd_module._core_without_attachments(core)
    return rgd_module._decompose_unique(
        smiles,
        decomposer=fake,
        core_query=query,
        only_match_at_rgroups=False,
        allow_multiple_matches=False,
    )


@pytest.mark.parametrize("where", ["Process", "GetRGroupsAsRows"])
def test_rdkit_exception_on_the_set_marks_every_structure_not_the_call(where):
    fake = _FakeDecomposer(raises=where, rows=[{}, {}])
    result = _run_unique(fake, ["Cc1ccccc1", "CCc1ccccc1"])
    assert {r["status"] for r in result.values()} == {"error"}
    assert set(result) == {"Cc1ccccc1", "CCc1ccccc1"}
    assert f"boom in {where}" in result["Cc1ccccc1"]["reason"]


def test_rdkit_exception_on_one_structure_leaves_the_others():
    result = _run_unique(_FakeDecomposer(raises="Add"), ["Cc1ccccc1"])
    assert result["Cc1ccccc1"]["status"] == "error"
    assert "boom in Add" in result["Cc1ccccc1"]["reason"]


def test_failed_processing_is_reported_per_structure():
    # one row per structure is available, but RDKit says processing failed
    fake = _FakeDecomposer(processed=False, rows=[{"Core": "c", "R1": "C[*:1]"}])
    result = _run_unique(fake, ["Cc1ccccc1"])
    assert result["Cc1ccccc1"]["status"] == "error"
    assert "consistent decomposition" in result["Cc1ccccc1"]["reason"]


def test_wrong_number_of_rows_from_rdkit_is_an_error():
    result = _run_unique(_FakeDecomposer(rows=[]), ["Cc1ccccc1"])
    assert result["Cc1ccccc1"]["status"] == "error"


def test_accepted_structure_with_no_countable_match_is_an_error_not_ok():
    # RDKit accepted it, but the counting query finds the core nowhere
    fake = _FakeDecomposer(rows=[{"Core": "c1ccc([*:1])cc1", "R1": "C[*:1]"}])
    result = _run_unique(fake, ["C1CCCCC1"])
    assert result["C1CCCCC1"]["status"] == "error"
    assert "attachment" in result["C1CCCCC1"]["reason"]


def test_multiple_fragment_rows_do_not_change_the_other_rows():
    base = ["c1c(Br)ccc(C)c1", "c1cc(C(F)(F)F)ccc(N)1", "c1ccccc(Br)1"]
    salts = ["c1ccc(N)c(C#N)c(CC)1.O", "CC.c1ccccc1", "[Na+].Cc1ccccc1"]
    alone = decompose_rgroups(_frame(base), core=BENZENE_CORE)
    mixed = decompose_rgroups(_frame(base + salts), core=BENZENE_CORE)
    # salts are reported, and the rest, including the R columns, is unchanged
    assert list(mixed["rgroup_status"].iloc[3:]) == ["multiple_fragments"] * 3
    cols = [c for c in alone.columns if c not in ("id", "rgroup_reason")]
    assert [c for c in mixed.columns if c not in ("id", "rgroup_reason")] == cols
    pd.testing.assert_frame_equal(
        alone[cols].reset_index(drop=True),
        mixed[cols].iloc[:3].reset_index(drop=True),
    )


def test_repeated_structures_do_not_change_the_labelling():
    base = ["c1c(CCO)ccc(C(F)(F)F)c1", "c1cccc(CC)c1", "c1cc(OC)c(CC)cc(OC)1"]
    alone = decompose_rgroups(_frame(base), core=BENZENE_CORE)
    repeated = decompose_rgroups(_frame(base + base[2:] * 2), core=BENZENE_CORE)
    cols = [c for c in alone.columns if c != "id"]
    assert [c for c in repeated.columns if c != "id"] == cols
    pd.testing.assert_frame_equal(
        alone[cols].reset_index(drop=True),
        repeated[cols].iloc[:3].reset_index(drop=True),
    )
    # missing cells compare equal here, unlike with `==`
    pd.testing.assert_frame_equal(
        repeated[cols].iloc[3:].reset_index(drop=True),
        repeated[cols].iloc[[2, 2]].reset_index(drop=True),
    )


ORDER_SENSITIVE_PAIR = ["N#Cc1cnn(-c2ccc(Br)cc2)c1N", "COc1cc(Br)c(NC(C)=O)cc1OC"]


def test_order_sensitive_pair_has_a_fixed_labelling():
    # RDKit's labelling depends on the order structures are added; the sorted
    # order makes R1 the bromine in both rows, whatever the input order
    for rows in (ORDER_SENSITIVE_PAIR, ORDER_SENSITIVE_PAIR[::-1]):
        out = decompose_rgroups(_frame(rows), core=BENZENE_CORE)
        assert list(out["R1"]) == ["Br[*:1]", "Br[*:1]"]


def _determinism_rows() -> list[str]:
    """A set big enough that raw set order differs between hash seeds."""
    subs = ["C", "F", "Cl", "Br", "OC", "N", "C#N", "CC"]
    rows = [f"{a}c1ccc({b})cc1" for a in subs for b in subs]
    return rows + ORDER_SENSITIVE_PAIR


_SERIALISE = (
    "import json, sys, pandas as pd;"
    "from deeporigin.drug_discovery.rgroup_decomposition import decompose_rgroups;"
    "rows = json.loads(sys.argv[1]);"
    "out = decompose_rgroups(pd.DataFrame({'smiles': rows}), core='c1ccccc1[*:1]');"
    "print(out.drop(columns='rgroup_reason').to_json(orient='split'))"
)


def test_output_does_not_depend_on_the_hash_seed():
    rows = json.dumps(_determinism_rows())
    outputs = set()
    for seed in ("1", "2", "3", "4"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        done = subprocess.run(
            [sys.executable, "-c", _SERIALISE, rows],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        outputs.add(done.stdout)
    assert len(outputs) == 1
    assert "Br[*:1]" in outputs.pop()


def test_core_format_smiles_reads_a_kekule_core_as_aromatic():
    kekule = "C1=CC=CC=C1[*:1]"
    as_smiles = decompose_rgroups(
        _frame(["Cc1ccccc1"]), core=kekule, core_format="smiles"
    )
    assert as_smiles.loc[0, "rgroup_status"] == "ok"
    assert as_smiles.loc[0, "R1"] == "C[*:1]"
    # as SMARTS the Kekule bonds are aliphatic double bonds and do not match
    as_smarts = decompose_rgroups(
        _frame(["Cc1ccccc1"]), core=kekule, core_format="smarts"
    )
    assert as_smarts.loc[0, "rgroup_status"] == "no_core_match"


def test_rgroup_core_is_the_matched_core_with_labels():
    out = decompose_rgroups(_frame(["Cc1ccc(F)cc1", "C1CCCCC1"]), core=BENZENE_CORE)
    assert out.loc[0, "rgroup_core"] == "c1cc([*:2])ccc1[*:1]"
    assert pd.isna(out.loc[1, "rgroup_core"])


def test_wildcard_inside_the_core_is_a_core_atom_not_an_attachment_point():
    out = decompose_rgroups(_frame(["c1ccccc1", "Cc1ccccc1"]), core="*1ccccc1")
    assert list(out["rgroup_status"]) == ["ok", "ok"]
    assert list(out["rgroup_n_core_matches"]) == [1, 1]
    assert (
        len(
            decompose_rgroups(
                _frame(["Cc1ccccc1"]), core="*1ccccc1", successes_only=True
            )
        )
        == 1
    )


def test_core_that_is_a_lone_wildcard_is_still_rejected():
    with pytest.raises(ValueError, match="no atoms other than attachment"):
        decompose_rgroups(_frame(["CC"]), core="*")


@pytest.mark.parametrize("core_format", ["smarts", "smiles"])
@pytest.mark.parametrize(
    "core", ["c1ccccc1 [*:1]", "c1ccccc1[*:1] extra", "c1ccccc1\t[*:1]"]
)
def test_core_with_whitespace_is_rejected(core, core_format):
    with pytest.raises(ValueError, match="whitespace"):
        decompose_rgroups(_frame(["Cc1ccccc1"]), core=core, core_format=core_format)


def test_padding_around_the_core_is_tolerated():
    out = decompose_rgroups(_frame(["Cc1ccccc1"]), core=" c1ccccc1[*:1]\n")
    assert out.loc[0, "R1"] == "C[*:1]"


@pytest.mark.parametrize("core_format", ["smarts", "smiles"])
@pytest.mark.parametrize("smiles", [[], ["Cc1ccc(F)cc1"]])
@pytest.mark.parametrize(
    "core",
    [
        "[1*]c1ccc([*:2])cc1",
        # an atom written with both is labelled by its map number, so this is
        # the same mix: RDKit matches no structure against either spelling
        "[1*]c1ccc([1*:2])cc1",
        "[1*]c1ccc([5*:2])cc1",
    ],
)
def test_mixed_isotope_and_map_number_labels_are_rejected(core_format, smiles, core):
    with pytest.raises(ValueError, match="mix"):
        decompose_rgroups(_frame(smiles), core=core, core_format=core_format)


@pytest.mark.parametrize("core", ["[1*]c1ccc([1*:2])cc1", "[1*]c1ccc([5*:2])cc1"])
def test_the_refusal_of_mixed_label_styles_says_an_atom_with_both_is_a_map_number(core):
    """The isotope on the second atom is not what mixes the styles: its map number is."""
    with pytest.raises(ValueError, match=r"counts as a map number") as raised:
        decompose_rgroups(_frame([]), core=core)
    assert "use one style" in str(raised.value)


@pytest.mark.parametrize(
    "core",
    [
        "[1*]c1ccc([2*])cc1",
        "[*:1]c1ccc([*:2])cc1",
        # atoms written with both an isotope and a map number are labelled by
        # the map number, in one style or the other
        "[*:1]c1ccc([5*:2])cc1",
        "[5*:1]c1ccc([6*:2])cc1",
    ],
)
def test_uniform_label_styles_work(core):
    out = decompose_rgroups(_frame(["Cc1ccc(F)cc1"]), core=core)
    assert out.loc[0, "rgroup_status"] == "ok"
    assert out.loc[0, "R1"] == "F[*:1]"
    assert out.loc[0, "R2"] == "C[*:2]"


def test_unlabelled_positions_add_columns_only_when_present():
    # documented limit: unlabelled positions add columns only when present
    first = _frame(["Cc1ccccc1", "CCc1ccccc1"])
    second = _frame(["Cc1ccc(F)cc1", "CCc1ccc(Cl)cc1"])
    a = decompose_rgroups(first, core=BENZENE_CORE)
    b = decompose_rgroups(second, core=BENZENE_CORE)
    assert "R2" not in a.columns and "R2" in b.columns
    merged = pd.concat([a, b])
    assert merged.loc[merged["rgroup_status"] == "ok", "R2"].isna().any()
    # a labelled point always has its column, whatever the data
    two = "[*:1]c1ccc([*:2])cc1"
    only_h = decompose_rgroups(
        _frame(["Cc1ccccc1"]), core=two, only_match_at_rgroups=False
    )
    assert "R2" in only_h.columns


@pytest.mark.parametrize(
    "batch",
    [["Cc1ccccc1"], ["Cc1ccc(F)cc1"], ["Cc1ccccc1", "Cc1ccc(F)cc1"], ["c1ccccc1"]],
)
def test_strict_mode_columns_are_fixed_by_the_core(batch):
    out = decompose_rgroups(
        _frame(batch),
        core="[*:1]c1ccc([*:2])cc1",
        only_match_at_rgroups=True,
    )
    assert list(out["rgroup_status"]) == ["ok"] * len(batch)
    assert [c for c in out.columns if c.startswith("R") and c[1:].isdigit()] == [
        "R1",
        "R2",
    ]
    # a hydrogen at a labelled point keeps its column and its value
    assert out["R2"].notna().all()
    if batch[0] == "Cc1ccccc1":
        assert out.loc[0, "R2"] == "[H][*:2]"


@pytest.mark.parametrize(
    "core",
    [
        "c1ccccc1[N,O]",
        "c1ccccc1[Cl,Br,I]",
        "c1ccccc1[#7,#8]",
        "c1ccccc1[!#1]",
        "c1ccccc1[!N]",
        "c1ccccc1[$([CH3])]",
        "c1ccccc1[a]",
        "c1ccccc1[A]",
        "c1ccccc1[!#0]",
    ],
)
@pytest.mark.parametrize("smiles", [[], ["Nc1ccccc1", "Cc1ccccc1"]])
def test_terminal_core_atom_with_element_alternatives_is_rejected(core, smiles):
    with pytest.raises(ValueError, match="terminal atom"):
        decompose_rgroups(_frame(smiles), core=core)


def test_terminal_core_atom_naming_one_element_is_matched_as_written():
    out = decompose_rgroups(
        _frame(["Nc1ccccc1", "Cc1ccccc1", "c1ccccc1", "Oc1ccccc1"]),
        core="c1ccccc1N",
    )
    assert list(out["rgroup_status"]) == [
        "ok",
        "no_core_match",
        "no_core_match",
        "no_core_match",
    ]


def test_alternatives_on_an_interior_core_atom_are_still_allowed():
    out = decompose_rgroups(
        _frame(["Cc1ncccc1", "Cc1ccccc1"]), core="[c,n]1ccccc1[*:1]"
    )
    assert list(out["rgroup_status"]) == ["ok", "ok"]


def test_smiles_column_is_found_whatever_its_case():
    # the table of a LigandSet has a `SMILES` column
    df = pd.DataFrame({"id": ["a", "b"], "SMILES": ["Cc1ccccc1", "CCc1ccccc1"]})
    out = decompose_rgroups(df, core=BENZENE_CORE)
    assert list(out["R1"]) == ["C[*:1]", "CC[*:1]"]
    assert list(out["SMILES"]) == ["Cc1ccccc1", "CCc1ccccc1"]


def test_exact_column_name_wins_over_a_case_variant():
    df = pd.DataFrame({"SMILES": ["CCc1ccccc1"], "smiles": ["Cc1ccccc1"]})
    out = decompose_rgroups(df, core=BENZENE_CORE)
    assert out.loc[0, "R1"] == "C[*:1]"


def test_case_variants_that_are_ambiguous_raise():
    df = pd.DataFrame({"Smiles": ["Cc1ccccc1"], "SMILES": ["CCc1ccccc1"]})
    with pytest.raises(ValueError, match="ambiguous"):
        decompose_rgroups(df, core=BENZENE_CORE)


def test_frame_with_no_rows_and_no_columns_is_an_empty_input():
    out = decompose_rgroups(pd.DataFrame(), core=BENZENE_CORE)
    assert len(out) == 0
    assert "rgroup_status" in out.columns
    # but it still validates the core
    with pytest.raises(ValueError, match="core"):
        decompose_rgroups(pd.DataFrame(), core="c1ccc(")


@pytest.mark.parametrize("label", ["smiles", "SMILES"])
def test_duplicate_smiles_column_label_raises_value_error(label):
    # as after pd.concat(..., axis=1) of two frames that both have the column
    df = pd.DataFrame([["Cc1ccccc1", "CCc1ccccc1"]], columns=[label, label])
    with pytest.raises(ValueError, match="appears 2 times"):
        decompose_rgroups(df, core=BENZENE_CORE)


def test_frame_with_columns_but_no_smiles_column_still_raises():
    with pytest.raises(ValueError, match="not found"):
        decompose_rgroups(pd.DataFrame({"x": []}), core=BENZENE_CORE)


def test_substituents_on_one_unlabelled_core_atom_are_each_counted():
    # an unlabelled core merges them into one dotted cell
    out = decompose_rgroups(
        _frame(["CC1(F)CCCCC1", "CC1(C)CCCCC1", "CC1CCCCC1", "CC1(C)CCC(C)CC1"]),
        core="C1CCCCC1",
    )
    assert list(out["rgroup_status"]) == ["ok"] * 4
    assert list(out["rgroup_count"]) == [2, 2, 1, 3]
    assert out.loc[1, "R2"] == "C[*:2].C[*:2]"


def test_substituents_on_a_labelled_core_atom_count_the_same():
    out = decompose_rgroups(
        _frame(["CC1(F)CCCCC1", "CC1(C)CCCCC1", "CC1CCCCC1"]), core="C1CCCCC1[*:1]"
    )
    assert list(out["rgroup_count"]) == [2, 2, 1]


class _OverlapTracker:
    """Record the most threads that are inside instrumented RDKit sections.

    Sections nest within one thread (a parse inside a log guard), so a thread
    counts once however deep it is.
    """

    def __init__(self) -> None:
        self.depth: dict[int, int] = {}
        self.most = 0
        self.guard = threading.Lock()

    def enter(self) -> None:
        """Mark this thread as entering a section, and hold it there briefly."""
        me = threading.get_ident()
        with self.guard:
            self.depth[me] = self.depth.get(me, 0) + 1
            self.most = max(self.most, len(self.depth))
        time.sleep(0.02)

    def leave(self) -> None:
        """Mark this thread as leaving a section."""
        me = threading.get_ident()
        with self.guard:
            self.depth[me] -= 1
            if not self.depth[me]:
                del self.depth[me]


def test_concurrent_calls_do_not_overlap_inside_rdkit(monkeypatch):
    # RDKit's log handling is process-wide, so the module serialises its calls.
    # Instrumented: parsing, and the log guard, which the module holds around
    # the core parse, the decomposer construction, Add, and Process plus
    # GetRGroupsAsRows, and the read-back of each canonical SMILES. No two
    # guarded sections may ever overlap.
    tracker = _OverlapTracker()
    real_parse = Chem.MolFromSmiles
    real_block_logs = rdBase.BlockLogs

    def slow_parse(*args, **kwargs):
        tracker.enter()
        try:
            return real_parse(*args, **kwargs)
        finally:
            tracker.leave()

    class TrackedBlockLogs:
        def __enter__(self):
            tracker.enter()
            self._inner = real_block_logs()
            return self

        def __exit__(self, *exc):
            del self._inner
            tracker.leave()
            return False

    monkeypatch.setattr(Chem, "MolFromSmiles", slow_parse)
    monkeypatch.setattr(rdBase, "BlockLogs", TrackedBlockLogs)
    results: list = []

    def work():
        results.append(
            decompose_rgroups(_frame(["Cc1ccccc1", "CCc1ccccc1"]), core=BENZENE_CORE)
        )

    threads = [threading.Thread(target=work) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(results) == 4
    assert all(list(r["rgroup_status"]) == ["ok", "ok"] for r in results)
    assert tracker.most == 1


@pytest.mark.parametrize("core_format", ["smarts", "smiles"])
@pytest.mark.parametrize("only_match_at_rgroups", [False, True])
@pytest.mark.parametrize("smiles", [[], ["Cc1cccc(F)c1"]])
@pytest.mark.parametrize(
    "core",
    [
        "c1ccc(*)cc1[*:1]",
        "c1ccc([*:0])cc1[*:1]",
        "c1ccc(*)cc1[1*]",
        "[*:1]c1cc([*:2])cc(*)c1",
    ],
)
def test_core_mixing_labelled_and_unlabelled_attachments_is_rejected(
    core, smiles, only_match_at_rgroups, core_format
):
    # RDKit does not number the unlabelled point, so its substituent would be
    # dropped from the output while the row says "ok"
    with pytest.raises(ValueError, match="labelled"):
        decompose_rgroups(
            _frame(smiles),
            core=core,
            core_format=core_format,
            only_match_at_rgroups=only_match_at_rgroups,
        )


@pytest.mark.parametrize("core", ["c1ccc([R1])cc1[*:1]", "c1ccc([#0;D1])cc1[*:1]"])
def test_core_mixing_labelled_and_unlabelled_query_attachments_is_rejected(core):
    with pytest.raises(ValueError, match="labelled"):
        decompose_rgroups(_frame(["Cc1cccc(F)c1"]), core=core)


@pytest.mark.parametrize("core_format", ["smarts", "smiles"])
@pytest.mark.parametrize(
    "core",
    [
        "[*:5]c1cc([*:5])ccc1",
        "[5*]c1cc([5*])ccc1",
        "[*:1]c1cc([*:1])cc([*:2])c1",
    ],
)
def test_core_that_repeats_an_attachment_label_is_rejected(core, core_format):
    # RDKit renumbers the repeat, so a column would be named after a label
    # that appears nowhere in the core
    with pytest.raises(ValueError, match="more than one atom of the core"):
        decompose_rgroups(_frame(["Cc1cc(F)ccc1"]), core=core, core_format=core_format)


def test_repeated_attachment_label_is_rejected_whatever_the_data():
    with pytest.raises(ValueError, match="more than one atom of the core"):
        decompose_rgroups(pd.DataFrame({"smiles": []}), core="[*:3]c1cc([*:3])ccc1")


def test_distinct_attachment_labels_on_the_same_shape_are_accepted():
    out = decompose_rgroups(_frame(["Cc1cc(F)ccc1"]), core="[*:5]c1cc([*:6])ccc1")
    assert list(out["rgroup_status"]) == ["ok"]
    assert {c for c in out.columns if _RGROUP.match(c)} == {"R5", "R6"}


@pytest.mark.parametrize("core", ["[5*:1]c1ccc([1*:1])cc1", "[7*:1]c1ccc([3*:1])cc1"])
def test_core_that_repeats_a_map_number_is_rejected(core):
    # both atoms carry an isotope and a map number: RDKit labels them by the
    # map number, so these two attachment points share the label 1
    with pytest.raises(ValueError, match="more than one atom of the core"):
        decompose_rgroups(_frame(["Cc1ccc(F)cc1", "Clc1ccc(Br)cc1"]), core=core)


@pytest.mark.parametrize(
    ("core", "columns"),
    [
        ("[2*:1]c1ccc([1*:2])cc1", {"R1", "R2"}),
        ("[1*:3]c1ccc([2*:4])cc1", {"R3", "R4"}),
        ("[100*:1]c1ccc([*:2])cc1", {"R1", "R2"}),
    ],
)
def test_a_map_number_wins_over_the_isotope_on_the_same_atom(core, columns):
    # the isotopes differ from the map numbers and may even be out of range;
    # the map number is the label RDKit uses, so the columns follow it
    out = decompose_rgroups(_frame(["Cc1ccc(F)cc1", "Clc1ccc(Br)cc1"]), core=core)
    assert list(out["rgroup_status"]) == ["ok", "ok"]
    assert {c for c in out.columns if _RGROUP.match(c)} == columns


@pytest.mark.parametrize("core", ["c1ccc(*)cc1*", "c1ccc([*:2])cc1[*:1]"])
def test_all_unlabelled_and_all_labelled_cores_keep_every_substituent(core):
    out = decompose_rgroups(_frame(["Cc1cccc(F)c1", "CCc1cccc(F)c1"]), core=core)
    assert list(out["rgroup_status"]) == ["ok", "ok"]
    assert list(out["rgroup_count"]) == [2, 2]


def test_constraints_on_an_attachment_atom_do_not_restrict_matches():
    # documented: RDKit ignores constraints on attachment atoms and explicit
    # hydrogens in the core, so these cores match the same structures as the
    # plain one
    rows = ["Cc1ccccc1", "C1CCCCC1c1ccccc1", "[NH3+]c1ccccc1", "Nc1ccccc1"]
    plain = decompose_rgroups(
        _frame(rows), core="c1ccccc1[*:1]", only_match_at_rgroups=True
    )
    assert list(plain["rgroup_status"]) == ["ok"] * 4
    for core in ("c1ccccc1[*;R0:1]", "c1ccccc1[*;+:1]", "c1ccc([H])cc1[*:1]"):
        out = decompose_rgroups(_frame(rows), core=core, only_match_at_rgroups=True)
        assert list(out["rgroup_status"]) == ["ok"] * 4
        assert list(out["R1"]) == list(plain["R1"])


@pytest.mark.parametrize("rows", [[], ["Cc1ccccc1", "C1CCCCC1", "Cc1ccccc1.O"]])
def test_output_dtypes_do_not_depend_on_the_row_count(rows):
    reference = decompose_rgroups(_frame(["Cc1ccccc1"]), core=BENZENE_CORE)
    out = decompose_rgroups(
        _frame(rows) if rows else pd.DataFrame({"smiles": []}, dtype=object),
        core=BENZENE_CORE,
    )
    for column in (
        "rgroup_status",
        "rgroup_reason",
        "rgroup_core",
        "rgroup_n_core_matches",
        "rgroup_count",
    ):
        assert out[column].dtype == reference[column].dtype, column
    # the string methods work on an empty result as on a full one
    assert len(out["rgroup_status"].str.upper()) == len(rows)


def test_empty_frame_with_no_columns_has_the_same_dtypes():
    reference = decompose_rgroups(_frame(["Cc1ccccc1"]), core=BENZENE_CORE)
    out = decompose_rgroups(pd.DataFrame(), core=BENZENE_CORE)
    for column in ("rgroup_status", "rgroup_core", "rgroup_n_core_matches"):
        assert out[column].dtype == reference[column].dtype, column


_FORK_SCRIPT = """
import os, signal, sys, threading, time
import pandas as pd
from deeporigin.drug_discovery import rgroup_decomposition as m

held, release = threading.Event(), threading.Event()

def hold():
    with m._RDKIT_LOCK:
        held.set()
        release.wait()

threading.Thread(target=hold, daemon=True).start()
held.wait()
pid = os.fork()
if pid == 0:
    signal.alarm(20)
    out = m.decompose_rgroups(
        pd.DataFrame({'smiles': ['Cc1ccccc1']}), core='c1ccccc1[*:1]'
    )
    os._exit(0 if list(out['rgroup_status']) == ['ok'] else 2)
_, status = os.waitpid(pid, 0)
release.set()
print('child exit', os.waitstatus_to_exitcode(status))
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_forked_child_does_not_inherit_a_held_lock():
    # a thread holds the lock at fork time; the child must still be able to
    # decompose instead of waiting for a release that never comes
    done = subprocess.run(
        [sys.executable, "-c", _FORK_SCRIPT],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert "child exit 0" in done.stdout, done.stdout + done.stderr


def test_deuterium_r_group_keeps_its_isotope_only_next_to_another_structure():
    # documented: [2H][*:n] appears only when another structure in the call is
    # decomposed at that position, and not in strict mode; otherwise the cell is
    # a plain hydrogen and the isotope stays in rgroup_core
    alone = decompose_rgroups(_frame(["[2H]c1ccccc1"]), core=BENZENE_CORE)
    assert alone.loc[0, "R1"] == "[H][*:1]"
    assert "[2H]" in alone.loc[0, "rgroup_core"]

    rows = ["[2H]c1ccccc1", "Cc1ccccc1"]
    together = decompose_rgroups(_frame(rows), core=BENZENE_CORE)
    assert together.loc[0, "R1"] == "[2H][*:1]"
    assert list(together["rgroup_count"]) == [0, 1]

    strict = decompose_rgroups(
        _frame(rows), core=BENZENE_CORE, only_match_at_rgroups=True
    )
    assert strict.loc[0, "R1"] == "[H][*:1]"
    assert "[2H]" in strict.loc[0, "rgroup_core"]

    # at a position the core does not label and nothing else uses: no column
    para = decompose_rgroups(_frame(["[2H]c1ccc(C)cc1"]), core=BENZENE_CORE)
    assert "R2" not in para.columns
    assert para.loc[0, "R1"] == "C[*:1]"
    assert "[2H]" in para.loc[0, "rgroup_core"]


def test_missing_values_are_detected_with_isna_not_is_none():
    # documented: NaN or pd.NA (None only on older pandas), so use pd.isna
    out = decompose_rgroups(
        _frame(["Cc1ccccc1", "C1CCCCC1", "bad!"]), core=BENZENE_CORE
    )
    assert out["rgroup_reason"].isna().tolist() == [True, False, False]
    for column in ("rgroup_core", "R1", "rgroup_count"):
        assert out[column].isna().tolist() == [False, True, True], column
    # a nullable integer column holds pd.NA, never None
    assert out.loc[1, "rgroup_count"] is pd.NA


CIS_TRANS_DIMETHYLCYCLOHEXANE = ["C[C@H]1CC[C@H](C)CC1", "C[C@H]1CC[C@@H](C)CC1"]


@pytest.mark.parametrize("core", ["C1CCCCC1", "C1CCCCC1[*:1]"])
def test_stereo_on_core_atoms_is_not_carried_by_a_core_that_does_not_label_them(
    core,
):
    out = decompose_rgroups(_frame(CIS_TRANS_DIMETHYLCYCLOHEXANE), core=core)
    columns = [c for c in out.columns if c not in ("id", "smiles")]
    assert list(out["rgroup_status"]) == ["ok", "ok"]
    pd.testing.assert_frame_equal(
        out.loc[[0], columns].reset_index(drop=True),
        out.loc[[1], columns].reset_index(drop=True),
    )


def test_stereo_on_core_atoms_is_kept_in_rgroup_core_when_the_core_labels_them():
    out = decompose_rgroups(
        _frame(CIS_TRANS_DIMETHYLCYCLOHEXANE), core="[*:1]C1CCC([*:2])CC1"
    )
    assert list(out["rgroup_status"]) == ["ok", "ok"]
    # same R-group cells, different cores: the stereo sits in rgroup_core
    assert out.loc[0, ["R1", "R2"]].tolist() == out.loc[1, ["R1", "R2"]].tolist()
    assert out.loc[0, "rgroup_core"] != out.loc[1, "rgroup_core"]
    assert all("@" in core for core in out["rgroup_core"])


def test_stereocentre_carrying_an_attachment_point_can_swap_r1_and_r2():
    out = decompose_rgroups(
        _frame(["C[C@H](F)c1ccccc1", "C[C@@H](F)c1ccccc1"]),
        core="[*:1][C@H](F)c1ccccc1",
    )
    assert list(out["rgroup_status"]) == ["ok", "ok"]
    assert out.loc[0, ["R1", "R2"]].tolist() == ["C[*:1]", "[H][*:2]"]
    assert out.loc[1, ["R1", "R2"]].tolist() == ["[H][*:1]", "C[*:2]"]
    assert out.loc[0, "rgroup_core"] != out.loc[1, "rgroup_core"]


def test_decomposer_uses_rdkits_default_greedy_chunks_strategy(monkeypatch):
    # the docstring says RDKit labels greedily, a few structures at a time; if
    # RDKit's default or this module's parameters change, that claim is stale
    defaults = rdRGroupDecomposition.RGroupDecompositionParameters()
    assert defaults.matchingStrategy == rdRGroupDecomposition.GreedyChunks
    assert defaults.chunkSize == 5

    seen = []
    real = rgd_module.rgd.RGroupDecomposition

    def spy(cores, params):
        seen.append((params.matchingStrategy, params.chunkSize))
        return real(cores, params)

    monkeypatch.setattr(rgd_module.rgd, "RGroupDecomposition", spy)
    decompose_rgroups(_frame(["Cc1ccccc1"]), core=BENZENE_CORE)
    assert seen == [(rdRGroupDecomposition.GreedyChunks, 5)]


@pytest.mark.parametrize("core", ["c1ccccc1*", "c1ccccc1[R1]", "c1ccccc1[1*]"])
def test_strict_mode_accepts_attachment_points_that_are_not_written_as_map_numbers(
    core,
):
    out = decompose_rgroups(
        _frame(["Cc1ccccc1", "Clc1ccccc1"]), core=core, only_match_at_rgroups=True
    )
    assert list(out["rgroup_status"]) == ["ok", "ok"]
    assert list(out["R1"]) == ["C[*:1]", "Cl[*:1]"]


def test_strict_mode_core_without_an_attachment_point_is_told_to_add_one():
    with pytest.raises(ValueError, match="at least one attachment point such as") as e:
        decompose_rgroups(
            _frame(["Cc1ccccc1"]), core="c1ccccc1", only_match_at_rgroups=True
        )
    assert "labelled" not in str(e.value)


def test_output_dtypes_are_fixed():
    # the count of matches is a plain integer, the count of R-groups a nullable
    # one (it is missing on failure); both whatever the data
    frames = [
        _frame(["Cc1ccccc1", "C1CCCCC1", "bad!"]),
        pd.DataFrame({"smiles": []}, dtype=object),
        pd.DataFrame(),
    ]
    for frame in frames:
        out = decompose_rgroups(frame, core=BENZENE_CORE)
        assert str(out["rgroup_n_core_matches"].dtype) == "int64"
        assert str(out["rgroup_count"].dtype) == "Int64"


def test_ambiguous_row_has_a_count_and_failed_rows_do_not():
    out = decompose_rgroups(
        _frame(["c1ccccc1-c1ccccc1", "C1CCCCC1", "bad!"]), core=BENZENE_CORE
    )
    assert list(out["rgroup_status"]) == ["ambiguous", "no_core_match", "parse_error"]
    # RDKit's chosen decomposition is shown, so its R-groups are counted
    assert out.loc[0, "rgroup_count"] == 1
    assert out.loc[[1, 2], "rgroup_count"].isna().all()


def test_ok_row_with_a_position_that_does_not_exist_is_missing_and_not_counted():
    # the nitrogen of pyridine has no substituent position, so R2 is missing in
    # a row that is still ok
    out = decompose_rgroups(
        _frame(["Cc1ccccn1", "Cc1ccccc1"]), core="[*:2][c,n]1ccccc1[*:1]"
    )
    assert list(out["rgroup_status"]) == ["ok", "ok"]
    assert pd.isna(out.loc[0, "R2"])
    assert out.loc[1, "R2"] == "[H][*:2]"
    assert list(out["rgroup_count"]) == [1, 1]


@pytest.mark.parametrize("name", ["R1x", "RX", "R", "r1", "R_1", "R1.5"])
def test_input_columns_that_only_look_like_r_columns_pass_through(name):
    df = _frame(["Cc1ccccc1"])
    df[name] = "keep"
    out = decompose_rgroups(df, core=BENZENE_CORE)
    assert list(out[name]) == ["keep"]
    assert out.loc[0, "R1"] == "C[*:1]"


@pytest.mark.parametrize(
    "respelled",
    [
        ("N#Cc1cnn(-c2ccc(Br)cc2)c1N", "O(C)c1cc(Br)c(NC(C)=O)cc1OC"),
        ("C(#N)c1cnn(-c2ccc(Br)cc2)c1N", "c1c(OC)c(OC)cc(NC(C)=O)c1Br"),
        ("n1cc(C#N)c(N)n1-c1ccc(Br)cc1", "CC(Nc1c(Br)cc(OC)c(OC)c1)=O"),
    ],
)
def test_result_does_not_depend_on_how_a_structure_is_written(respelled):
    # RDKit's labelling depends on the order structures are added, and the
    # order is by canonical SMILES; sorting the spelling in the input instead
    # would change the labelling of this pair
    assert list(respelled) != ORDER_SENSITIVE_PAIR
    for spelling, canonical in zip(respelled, ORDER_SENSITIVE_PAIR, strict=True):
        assert _canon(spelling) == _canon(canonical)
    reference = decompose_rgroups(_frame(ORDER_SENSITIVE_PAIR), core=BENZENE_CORE)
    out = decompose_rgroups(_frame(list(respelled)), core=BENZENE_CORE)
    columns = [c for c in reference.columns if c not in ("id", "smiles")]
    pd.testing.assert_frame_equal(out[columns], reference[columns])


# --- structure cells that are not plain printable ASCII --------------------------


def _lone_surrogate_cell() -> str:
    """A cell as `pandas.read_csv(encoding_errors="surrogateescape")` yields it."""
    return "Cc1ccccc1" + b"CC\xffO".decode("utf-8", "surrogateescape")


@pytest.mark.parametrize(
    "cell",
    [
        pytest.param(_lone_surrogate_cell(), id="surrogateescape"),
        pytest.param("C\ud800c1ccccc1", id="lone-surrogate"),
    ],
)
def test_lone_surrogate_in_a_cell_is_one_parse_error_not_a_failed_call(cell):
    out = decompose_rgroups(
        _frame(["Cc1ccccc1", cell, "CCc1ccccc1"]), core=BENZENE_CORE
    )
    assert list(out["rgroup_status"]) == ["ok", "parse_error", "ok"]
    assert "printable ASCII" in out.loc[1, "rgroup_reason"]
    assert list(out.loc[[0, 2], "R1"]) == ["C[*:1]", "CC[*:1]"]


@pytest.mark.parametrize(
    "cell",
    [
        pytest.param("Cc1ccccc1\u00e9", id="trailing-e-acute"),
        pytest.param("Cc1ccccc1\U0001f600", id="trailing-emoji"),
        pytest.param("Cc1ccccc1\u200b", id="trailing-zero-width-space"),
        pytest.param("Cc1ccccc1\x00", id="trailing-nul"),
        pytest.param("\ufeffCc1ccccc1", id="leading-byte-order-mark"),
        # look like benzene (and toluene) but are other characters
        pytest.param("\uff23c1ccccc1", id="leading-full-width-C"),
        pytest.param("\u0421c1ccccc1", id="leading-cyrillic-Es"),
    ],
)
def test_ignorable_non_ascii_characters_do_not_pass_as_another_structure(cell):
    # RDKit ignores some of these at the start or end of a SMILES and would
    # decompose the rest, so the row would be reported ok for a string it is not
    out = decompose_rgroups(_frame([cell]), core=BENZENE_CORE)
    assert out.loc[0, "rgroup_status"] == "parse_error"
    assert "printable ASCII" in out.loc[0, "rgroup_reason"]
    assert "R1" not in out.columns


# --- very large structure cells --------------------------------------------------


def test_size_limits_are_the_documented_ones():
    assert rgd_module._MAX_SMILES_CHARS == 5000
    assert rgd_module._MAX_ATOMS == 500
    doc = decompose_rgroups.__doc__
    assert "longer than 5000 characters" in doc
    assert "more than 500 atoms" in doc


@pytest.mark.parametrize(
    "cell",
    [
        pytest.param("C" * 5001, id="long-chain"),
        # nested deeply enough that RDKit's recursion is a risk, but short enough
        # that RDKit still copes if it is handed the cell
        pytest.param("C" + "(C" * 2600 + ")" * 2600, id="deep-branches"),
    ],
)
def test_cell_longer_than_the_limit_is_a_parse_error(cell):
    out = decompose_rgroups(_frame(["Cc1ccccc1", cell]), core=BENZENE_CORE)
    assert list(out["rgroup_status"]) == ["ok", "parse_error"]
    assert "longer than 5000 characters" in out.loc[1, "rgroup_reason"]


def test_structure_with_more_atoms_than_the_limit_is_a_parse_error():
    atoms = rgd_module._MAX_ATOMS
    at_limit = "c1ccccc1" + "C" * (atoms - 6)
    over_limit = "c1ccccc1" + "C" * (atoms - 5)
    assert Chem.MolFromSmiles(at_limit).GetNumAtoms() == atoms
    out = decompose_rgroups(_frame([at_limit, over_limit]), core=BENZENE_CORE)
    assert list(out["rgroup_status"]) == ["ok", "parse_error"]
    assert f"more than {atoms} atoms" in out.loc[1, "rgroup_reason"]


def test_limits_apply_to_exactly_more_than_the_limit(monkeypatch):
    # the cell at the limit is accepted, one more is not
    monkeypatch.setattr(rgd_module, "_MAX_SMILES_CHARS", 12)
    monkeypatch.setattr(rgd_module, "_MAX_ATOMS", 10)
    out = decompose_rgroups(
        _frame(["Cc1ccccc1CCC", "Cc1ccccc1CCCC", "CCCCCCCCCC", "CCCCCCCCCCC"]),
        core="C[*:1]",
        allow_multiple_matches=True,
    )
    assert list(out["rgroup_status"]) == ["ok", "parse_error", "ok", "parse_error"]
    assert "longer than 12 characters" in out.loc[1, "rgroup_reason"]
    assert "more than 10 atoms" in out.loc[3, "rgroup_reason"]


# --- explicit hydrogens written in the core --------------------------------------

_HEXAMETHYLBENZENE = "Cc1c(C)c(C)c(C)c(C)c1C"  # no ring position carries a hydrogen
_XYLENE = "Cc1ccc(C)cc1"


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("core_format", ["smarts", "smiles"])
@pytest.mark.parametrize(
    "core",
    [
        "[H]c1ccccc1[*:1]",
        "[#1]c1ccccc1[*:1]",
        "[H]c1c([H])c([H])c([H])c([H])c1[*:1]",
    ],
)
def test_explicit_hydrogen_in_core_does_not_restrict_the_match(
    core, core_format, strict
):
    # a hydrogen written in the core must not be required of the structure, in
    # either format: the result is that of the core written without it
    rows = _frame([_HEXAMETHYLBENZENE, "Cc1ccccc1", _XYLENE])
    plain = decompose_rgroups(
        rows,
        core=BENZENE_CORE,
        core_format=core_format,
        only_match_at_rgroups=strict,
    )
    out = decompose_rgroups(
        rows, core=core, core_format=core_format, only_match_at_rgroups=strict
    )
    pd.testing.assert_frame_equal(out, plain)
    # and it is not simply that nothing matched
    assert out.loc[1, "rgroup_status"] == "ok"


@pytest.mark.parametrize("core_format", ["smarts", "smiles"])
def test_explicit_hydrogen_in_core_lets_a_fully_substituted_ring_match(core_format):
    out = decompose_rgroups(
        _frame([_HEXAMETHYLBENZENE, "Cc1ccccc1", _XYLENE]),
        core="[H]c1ccccc1[*:1]",
        core_format=core_format,
    )
    assert list(out["rgroup_status"]) == ["ok", "ok", "ok"]


def test_explicit_hydrogen_bonded_to_two_atoms_is_rejected():
    with pytest.raises(ValueError, match="bonded to more than one atom"):
        decompose_rgroups(_frame(["Cc1ccc(C)cc1"]), core="[*:1]c1ccc([H][*:2])cc1")


@pytest.mark.parametrize("core", ["[H]", "[H][*:1]"])
def test_core_that_is_only_hydrogen_and_attachment_points_is_rejected(core):
    with pytest.raises(ValueError, match="no atoms other than attachment"):
        decompose_rgroups(_frame(["CCO"]), core=core)


@pytest.mark.parametrize("core_format", ["smarts", "smiles"])
@pytest.mark.parametrize("core", ["c1ccccc1.CC", "c1ccccc1[*:1].CC", "C.C"])
def test_core_of_several_disconnected_fragments_is_rejected(core, core_format):
    # a dotted core was matched as the conjunction of its fragments, so a
    # structure missing one of them was reported as not containing the core
    with pytest.raises(ValueError, match="disconnected fragments"):
        decompose_rgroups(
            _frame(["CCc1ccc(Cl)cc1"]), core=core, core_format=core_format
        )


def test_disconnected_core_is_rejected_whatever_the_data():
    with pytest.raises(ValueError, match="disconnected fragments"):
        decompose_rgroups(pd.DataFrame({"smiles": []}), core="c1ccccc1.CC")


def test_a_core_that_is_connected_once_its_hydrogens_go_is_accepted():
    # the hydrogen is dropped, so what is matched is a single fragment
    out = decompose_rgroups(_frame(["Cc1ccccc1"]), core="c1ccccc1[*:1].[H]")
    assert list(out["rgroup_status"]) == ["ok"]
    assert out.loc[0, "R1"] == "C[*:1]"


@pytest.mark.parametrize("core_format", ["smarts", "smiles"])
def test_the_core_parser_itself_removes_explicit_hydrogens(core_format):
    # every consumer of the parsed core, not only the decomposition, must see
    # the core without its explicit hydrogens
    core = rgd_module._parse_core("[H]c1ccccc1[*:1]", core_format)
    assert all(atom.GetAtomicNum() != 1 for atom in core.GetAtoms())
    query, _ = rgd_module._core_without_attachments(core)
    assert Chem.MolFromSmiles("Cc1ccccc1").HasSubstructMatch(query)


def test_the_core_parser_rejects_a_hydrogen_bonded_to_two_atoms():
    with pytest.raises(ValueError, match="bonded to more than one atom"):
        rgd_module._parse_core("c1ccccc1[H]c1ccccc1", "smarts")


def test_explicit_hydrogens_are_removed_from_a_core_and_nothing_else():
    smarts = Chem.MolFromSmarts("[H]c1ccccc1[*:1]")
    stripped = rgd_module._drop_explicit_hydrogens(smarts)
    assert stripped.GetNumAtoms() == smarts.GetNumAtoms() - 1
    assert [a.GetSmarts() for a in stripped.GetAtoms()][-1] == "[*:1]"
    # a core without hydrogens comes back as it is
    plain = Chem.MolFromSmarts("c1ccccc1[*:1]")
    assert rgd_module._drop_explicit_hydrogens(plain) is plain


# --- RDKit-facing failure paths through the public function ----------------------


def test_error_row_of_the_public_function_has_missing_cells_and_no_count():
    # RDKit accepts benzene against this core, but the counting query cannot find
    # the core in it, so the row is an error (and the other row is not affected)
    out = decompose_rgroups(_frame(["Cc1ccccc1", "c1ccccc1"]), core="[cD3]1ccccc1[*:1]")
    assert list(out["rgroup_status"]) == ["ok", "error"]
    assert "could not be located" in out.loc[1, "rgroup_reason"]
    assert pd.isna(out.loc[1, "rgroup_core"])
    assert pd.isna(out.loc[1, "R1"])
    assert out.loc[1, "rgroup_n_core_matches"] == 0
    assert pd.isna(out.loc[1, "rgroup_count"])
    assert out.loc[0, "R1"] == "C[*:1]"


def test_failure_of_the_whole_set_is_an_error_row_that_keeps_the_match_count(
    monkeypatch,
):
    monkeypatch.setattr(
        rgd_module,
        "_make_decomposer",
        lambda core_mol, only_match_at_rgroups: _FakeDecomposer(raises="Process"),
    )
    out = decompose_rgroups(_frame(["Cc1ccccc1", "CCc1ccccc1"]), core=BENZENE_CORE)
    assert list(out["rgroup_status"]) == ["error", "error"]
    assert all("boom in Process" in reason for reason in out["rgroup_reason"])
    assert list(out["rgroup_n_core_matches"]) == [1, 1]
    assert out["rgroup_count"].isna().all()
    assert out["rgroup_core"].isna().all()


def test_failure_on_one_structure_is_an_error_row_with_no_match_count(monkeypatch):
    monkeypatch.setattr(
        rgd_module,
        "_make_decomposer",
        lambda core_mol, only_match_at_rgroups: _FakeDecomposer(raises="Add"),
    )
    out = decompose_rgroups(_frame(["Cc1ccccc1"]), core=BENZENE_CORE)
    assert out.loc[0, "rgroup_status"] == "error"
    assert "boom in Add" in out.loc[0, "rgroup_reason"]
    assert out.loc[0, "rgroup_n_core_matches"] == 0
    assert pd.isna(out.loc[0, "rgroup_count"])


def test_count_of_core_matches_in_both_modes():
    core = rgd_module._core_without_attachments(
        rgd_module._parse_core("c1ccccc1", "smarts")
    )
    toluene = Chem.MolFromSmiles("Cc1ccccc1")
    # the core has no attachment point, so strict mode finds no valid match
    assert (
        rgd_module._count_core_matches(toluene, core, only_match_at_rgroups=False) == 1
    )
    assert (
        rgd_module._count_core_matches(toluene, core, only_match_at_rgroups=True) == 0
    )


@pytest.mark.parametrize("strict", [False, True])
def test_core_match_count_is_not_capped_at_one_thousand(strict):
    # RDKit stops at 1000 matches unless told otherwise. The core carries two
    # attachment points so that in strict mode an atom in the middle of the
    # chain, which has two neighbours, is a match as well.
    core = rgd_module._core_without_attachments(
        rgd_module._parse_core("[*:1]C[*:2]", "smarts")
    )
    for n_atoms in (1000, 1001, 3000):
        chain = Chem.MolFromSmiles("C" * n_atoms)
        assert (
            rgd_module._count_core_matches(chain, core, only_match_at_rgroups=strict)
            == n_atoms
        )


def test_strict_mode_count_of_a_chain_is_limited_by_the_attachment_points():
    # one attachment point is room for one substituent, so only the two ends
    # of the chain are matches; without the rule every atom would count
    core = rgd_module._core_without_attachments(
        rgd_module._parse_core("C[*:1]", "smarts")
    )
    chain = Chem.MolFromSmiles("C" * 1001)
    assert rgd_module._count_core_matches(chain, core, only_match_at_rgroups=True) == 2
    assert (
        rgd_module._count_core_matches(chain, core, only_match_at_rgroups=False) == 1001
    )


def _ladder_smiles(rungs: int) -> str:
    """SMILES of two carbon chains joined rung by rung: every atom has 3 bonds."""
    ladder = Chem.RWMol()
    for _ in range(2 * rungs):
        ladder.AddAtom(Chem.Atom(6))
    for i in range(rungs):
        ladder.AddBond(i, rungs + i, Chem.BondType.SINGLE)
        if i + 1 < rungs:
            ladder.AddBond(i, i + 1, Chem.BondType.SINGLE)
            ladder.AddBond(rungs + i, rungs + i + 1, Chem.BondType.SINGLE)
    Chem.SanitizeMol(ladder)
    return Chem.MolToSmiles(ladder)


def test_core_match_count_of_a_structure_within_the_limits_is_not_capped():
    # 500 atoms (the limit), each the centre of three three-atom matches
    smiles = _ladder_smiles(250)
    assert Chem.MolFromSmiles(smiles).GetNumAtoms() == rgd_module._MAX_ATOMS
    out = decompose_rgroups(
        _frame([smiles]), core="C(C)C[*:1]", allow_multiple_matches=True
    )
    assert out.loc[0, "rgroup_status"] == "ok"
    assert out.loc[0, "rgroup_n_core_matches"] > 1000


# --- RDKit output that is not clean ----------------------------------------------

_COPPER_COMPLEX = "CCC1=CC=[N+](C=C1)[Cu](Cl)(Cl)[N+]2=CC=C(CC)C=2"


@pytest.fixture
def rdkit_logs_on():
    """Turn RDKit's warning and error logs on for one test.

    Importing the ligand module switches them off for the whole process, which
    would hide the stray output these tests look for.
    """
    levels = ("rdApp.warning", "rdApp.error")
    was_off = [level for level in levels if f"{level}:disabled" in rdBase.LogStatus()]
    for level in levels:
        rdBase.EnableLog(level)
    yield
    for level in was_off:
        rdBase.DisableLog(level)


def test_structure_whose_canonical_smiles_cannot_be_read_back_is_an_error_row(
    rdkit_logs_on, capfd
):
    # the input parses, but the canonical SMILES RDKit writes for it does not
    canonical = Chem.MolToSmiles(Chem.MolFromSmiles(_COPPER_COMPLEX))
    with rdBase.BlockLogs():
        assert Chem.MolFromSmiles(canonical) is None
    capfd.readouterr()
    out = decompose_rgroups(_frame([_COPPER_COMPLEX, "Cc1ccccc1"]), core=BENZENE_CORE)
    assert list(out["rgroup_status"]) == ["error", "ok"]
    assert out.loc[0, "rgroup_reason"] == (
        "the structure could not be read back from its canonical SMILES"
    )
    assert out.loc[0, "rgroup_n_core_matches"] == 0
    assert pd.isna(out.loc[0, "rgroup_count"])
    assert out.loc[1, "R1"] == "C[*:1]"
    assert capfd.readouterr().err == ""


@pytest.mark.parametrize(
    ("core", "core_format"),
    [
        ("c1ccccc1[*:1", "smarts"),
        ("c1ccccc1[*:1", "smiles"),
        ("nonsense!", "smarts"),
        ("C1CC", "smiles"),
    ],
)
def test_a_malformed_core_writes_nothing_to_stderr(
    core, core_format, rdkit_logs_on, capfd
):
    # the ValueError says what is wrong; RDKit's own parse message must not be
    # printed next to it
    capfd.readouterr()
    with pytest.raises(ValueError, match="Could not parse core"):
        decompose_rgroups(_frame(["Cc1ccccc1"]), core=core, core_format=core_format)
    assert capfd.readouterr().err == ""


@pytest.mark.parametrize("cell", ["[H+]", "[H-]", "[HH]"])
def test_hydrogen_only_structures_write_nothing_to_stderr(cell, rdkit_logs_on, capfd):
    capfd.readouterr()
    out = decompose_rgroups(_frame([cell, "Cc1ccccc1"]), core=BENZENE_CORE)
    assert list(out["rgroup_status"]) == ["no_core_match", "ok"]
    assert capfd.readouterr().err == ""


# --- wording of reasons and messages ---------------------------------------------


@pytest.mark.parametrize("cell", [b"Cc1ccccc1", 3, 1.5, ["C"], ("C",)])
def test_cells_that_are_not_text_say_so_instead_of_empty(cell):
    frame = pd.DataFrame({"smiles": [cell, "Cc1ccccc1"]}, dtype=object)
    out = decompose_rgroups(frame, core=BENZENE_CORE)
    assert list(out["rgroup_status"]) == ["parse_error", "ok"]
    assert out.loc[0, "rgroup_reason"] == (
        f"SMILES cell is not text ({type(cell).__name__})"
    )


@pytest.mark.parametrize("cell", [None, float("nan"), pd.NA, "", "   "])
def test_cells_with_no_value_are_still_missing_or_empty(cell):
    frame = pd.DataFrame({"smiles": [cell, "Cc1ccccc1"]}, dtype=object)
    out = decompose_rgroups(frame, core=BENZENE_CORE)
    assert list(out["rgroup_status"]) == ["parse_error", "ok"]
    assert out.loc[0, "rgroup_reason"] == "SMILES is missing or empty"


def test_large_set_against_an_unlabelled_core_warns_with_the_remedies(monkeypatch):
    monkeypatch.setattr(rgd_module, "_SLOW_UNLABELLED_SET", 2)
    rows = ["Cc1ccccc1", "CCc1ccccc1", "CCCc1ccccc1"]
    with pytest.warns(UserWarning, match="3 distinct structures") as warned:
        decompose_rgroups(_frame(rows), core="c1ccccc1")
    message = str(warned[0].message)
    assert "[*:1]" in message and "chunks" in message
    # the warning points at the caller, not at a frame inside the package
    assert warned[0].filename == __file__


def test_the_costly_set_warning_starts_above_two_hundred_structures():
    """The real threshold, not the lowered one: 200 distinct structures run quietly."""
    rows = ["C" * length for length in range(1, 202)]
    assert len(set(rows)) == 201
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        decompose_rgroups(_frame(rows[:200]), core="c1ccccc1")
    with pytest.warns(UserWarning, match="201 distinct structures"):
        decompose_rgroups(_frame(rows), core="c1ccccc1")


def test_a_labelled_core_and_a_small_set_do_not_warn(monkeypatch):
    monkeypatch.setattr(rgd_module, "_SLOW_UNLABELLED_SET", 2)
    rows = ["Cc1ccccc1", "CCc1ccccc1", "CCCc1ccccc1"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        decompose_rgroups(_frame(rows), core=BENZENE_CORE)
        # the same core unlabelled, but one structure fewer than the threshold
        decompose_rgroups(_frame(rows[:2]), core="c1ccccc1")
        # repeated structures are decomposed once, so they do not add up
        decompose_rgroups(_frame(rows[:1] * 10), core="c1ccccc1")


def test_the_costly_set_warning_counts_distinct_structures(monkeypatch):
    monkeypatch.setattr(rgd_module, "_SLOW_UNLABELLED_SET", 2)
    rows = ["Cc1ccccc1", "Cc1ccccc1", "CCc1ccccc1", "bad!", "CCCc1ccccc1"]
    with pytest.warns(UserWarning, match="3 distinct structures"):
        decompose_rgroups(_frame(rows), core="c1ccccc1")


def test_degree_constraint_in_the_core_is_named_in_the_error_reason():
    # the match count runs on the heavy atoms, RDKit decomposes with the
    # hydrogens, so a D constraint can disagree; the row is an error, and the
    # reason has to point at the constraint and not only at the attachment points
    out = decompose_rgroups(_frame(["c1ccccc1", "Cc1ccccc1"]), core="[cD3]1ccccc1[*:1]")
    assert list(out["rgroup_status"]) == ["error", "ok"]
    assert "degree constraint" in out.loc[0, "rgroup_reason"]
    assert "[cD3]" in out.loc[0, "rgroup_reason"]


def test_reasons_say_what_is_wrong_with_the_cell():
    cells = pd.DataFrame(
        {"smiles": [None, float("nan"), "C.C.C", "bad!"]}, dtype=object
    )
    out = decompose_rgroups(cells, core=BENZENE_CORE)
    assert list(out["rgroup_status"]) == [
        "parse_error",
        "parse_error",
        "multiple_fragments",
        "parse_error",
    ]
    assert "missing or empty" in out.loc[0, "rgroup_reason"]
    assert "missing or empty" in out.loc[1, "rgroup_reason"]
    assert "3 disconnected fragments" in out.loc[2, "rgroup_reason"]
    assert "could not be parsed" in out.loc[3, "rgroup_reason"]


def test_no_match_reason_mentions_attachment_points_only_in_strict_mode():
    rows = _frame(["C1CCCCC1"])
    default = decompose_rgroups(rows, core=BENZENE_CORE)
    strict = decompose_rgroups(rows, core=BENZENE_CORE, only_match_at_rgroups=True)
    assert default.loc[0, "rgroup_reason"] == "structure does not contain the core"
    assert "attachment point" in strict.loc[0, "rgroup_reason"]


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("core", ["C1CC[*:1]CC1", "C1CC1[*:1][*:2]", "C[*:1]C"])
def test_non_terminal_core_message_is_clean_and_has_no_attachment_hint(core, strict):
    with pytest.raises(ValueError) as error:
        decompose_rgroups(_frame(["CCC"]), core=core, only_match_at_rgroups=strict)
    assert (
        str(error.value) == "RDKit cannot use this core: Non terminal R group defined."
    )


def test_core_without_an_attachment_point_message_is_clean_in_strict_mode():
    with pytest.raises(ValueError) as error:
        decompose_rgroups(_frame(["CCC"]), core="c1ccccc1", only_match_at_rgroups=True)
    message = str(error.value)
    assert message.startswith(
        "RDKit cannot use this core: Could not prepare at least one core. "
        "With only_match_at_rgroups=True the core needs at least one attachment "
        "point such as [*:1]."
    )
    # nothing of RDKit's own formatting or source location
    for leak in ("Invariant Violation", "\t", "\n", "..", "line", ".cpp"):
        assert leak not in message


# --- pieces that no other test reaches -------------------------------------------


def test_non_string_column_labels_do_not_break_the_column_lookup():
    for label in ("SMILES", "smiles"):
        frame = pd.DataFrame([["Cc1ccccc1", 5]], columns=[label, 0])
        out = decompose_rgroups(frame, core=BENZENE_CORE)
        assert list(out["rgroup_status"]) == ["ok"]
        assert list(out[0]) == [5]


def test_fused_substituent_appears_in_every_column_it_is_attached_to():
    # the second ring of naphthalene is bonded to the benzene core at two atoms
    out = decompose_rgroups(_frame(["c1ccc2ccccc2c1"]), core="c1ccccc1")
    assert out.loc[0, "R1"] == out.loc[0, "R2"]
    assert "[*:1]" in out.loc[0, "R1"]
    assert "[*:2]" in out.loc[0, "R1"]
    # one substituent bonded twice, counted once, and flagged
    assert out.loc[0, "rgroup_count"] == 1
    assert bool(out.loc[0, "rgroup_fused"]) is True


def test_fused_substituent_is_flagged_and_counted_once_in_an_ok_row():
    # indole against a benzene core: the five-membered ring is one substituent
    # bonded to the core at two atoms, and the cell is not valid SMILES
    out = decompose_rgroups(
        _frame(["c1ccc2[nH]ccc2c1", "Cc1ccccc1"]), core="c1ccccc1[*:1]"
    )
    assert list(out["rgroup_status"]) == ["ok", "ok"]
    fused = out.loc[0, "R1"]
    assert fused == out.loc[0, "R2"]
    assert Chem.MolFromSmiles(fused) is None
    assert list(out["rgroup_count"]) == [1, 1]
    assert [bool(v) for v in out["rgroup_fused"]] == [True, False]
    # the flag is what tells the two apart, so it survives successes_only
    kept = decompose_rgroups(
        _frame(["c1ccc2[nH]ccc2c1", "Cc1ccccc1"]),
        core="c1ccccc1[*:1]",
        successes_only=True,
    )
    assert [bool(v) for v in kept["rgroup_fused"]] == [True, False]


def test_the_fused_examples_of_the_module_docstring_hold():
    # indole keeps the status ok; naphthalene matches the core twice
    doc = " ".join((rgd_module.__doc__ or "").split())
    indole = decompose_rgroups(_frame(["c1ccc2[nH]ccc2c1"]), core=BENZENE_CORE)
    naphthalene = decompose_rgroups(_frame(["c1ccc2ccccc2c1"]), core="c1ccccc1")
    allowed = decompose_rgroups(
        _frame(["c1ccc2ccccc2c1"]), core="c1ccccc1", allow_multiple_matches=True
    )

    assert "five-membered ring of indole against a benzene core" in doc
    assert list(indole["rgroup_status"]) == ["ok"]
    assert [bool(v) for v in indole["rgroup_fused"]] == [True]
    assert "naphthalene against a benzene core is fused in the same way" in doc
    assert list(naphthalene["rgroup_status"]) == ["ambiguous"]
    assert [bool(v) for v in naphthalene["rgroup_fused"]] == [True]
    assert list(allowed["rgroup_status"]) == ["ok"]


def test_two_substituents_in_one_cell_are_counted_separately_and_not_fused():
    # a dotted cell is two substituents, each with one attachment point
    out = decompose_rgroups(_frame(["CC1(C)CCCCC1"]), core="C1CCCCC1")
    assert out.loc[0, "rgroup_count"] == 2
    assert bool(out.loc[0, "rgroup_fused"]) is False


def test_fused_flag_is_missing_where_there_is_no_decomposition():
    out = decompose_rgroups(
        _frame(["c1ccc2ccccc2c1", "C1CCCCC1", "bad!"]), core="c1ccccc1[*:1]"
    )
    assert list(out["rgroup_status"]) == ["ambiguous", "no_core_match", "parse_error"]
    # an ambiguous row carries RDKit's chosen decomposition, so it is flagged
    assert bool(out.loc[0, "rgroup_fused"]) is True
    assert out.loc[[1, 2], "rgroup_fused"].isna().all()
    assert str(out["rgroup_fused"].dtype) == "boolean"


def test_counting_helpers_treat_a_bridging_fragment_as_one_substituent():
    bridging = {"R1": "c(ccc:[*:2]):[*:1]", "R2": "c(ccc:[*:2]):[*:1]"}
    assert rgd_module._count_non_hydrogen(bridging) == 1
    assert rgd_module._has_fused_rgroup(bridging) is True
    plain = {"R1": "C[*:1]", "R2": "C[*:2]"}
    assert rgd_module._count_non_hydrogen(plain) == 2
    assert rgd_module._has_fused_rgroup(plain) is False
    # two different bridging substituents are two, and a hydrogen is none
    two = {"R1": "c(c:[*:2]):[*:1]", "R2": "c(c:[*:2]):[*:1]", "R3": "C[*:3].C[*:3]"}
    assert rgd_module._count_non_hydrogen(two) == 3
    assert rgd_module._has_fused_rgroup({"R1": "[H][*:1]"}) is False


def test_output_column_order_is_the_documented_one():
    out = decompose_rgroups(_frame(["Cc1ccc(F)cc1"]), core="c1ccccc1")
    tail = [c for c in out.columns if c not in ("id", "smiles")]
    assert tail == [
        "rgroup_status",
        "rgroup_reason",
        "rgroup_core",
        "rgroup_n_core_matches",
        "R1",
        "R2",
        "rgroup_count",
        "rgroup_fused",
    ]


def test_tritium_r_group_is_reported_and_not_counted():
    out = decompose_rgroups(_frame(["[3H]c1ccccc1", "Cc1ccccc1"]), core=BENZENE_CORE)
    assert out.loc[0, "R1"] == "[3H][*:1]"
    assert list(out["rgroup_count"]) == [0, 1]


@pytest.mark.parametrize("isotope", ["[2H]", "[3H]"])
def test_isotopic_r_group_is_hydrogen_unless_another_structure_has_a_substituent(
    isotope,
):
    # the isotope shows only when another structure has a non-hydrogen
    # substituent at that position, as the module documents
    labelled = f"{isotope}c1ccccc1"
    with_hydrogen = decompose_rgroups(_frame([labelled, "c1ccccc1"]), core=BENZENE_CORE)
    assert with_hydrogen.loc[0, "R1"] == "[H][*:1]"
    with_substituent = decompose_rgroups(
        _frame([labelled, "Cc1ccccc1"]), core=BENZENE_CORE
    )
    assert with_substituent.loc[0, "R1"] == f"{isotope}[*:1]"


def test_count_of_r_groups_skips_missing_cells():
    assert rgd_module._count_non_hydrogen({"R1": None, "R2": "", "R3": "C[*:3]"}) == 1
    assert (
        rgd_module._count_non_hydrogen({"R1": "[H][*:1]", "R2": "C[*:2].C[*:2]"}) == 2
    )


def test_core_of_a_lone_query_atom_is_accepted():
    out = decompose_rgroups(_frame(["Cc1ccccn1", "Cc1ccccc1"]), core="[c,n]")
    assert len(out) == 2
    assert set(out["rgroup_status"]) <= {"ok", "ambiguous"}


def test_attachment_point_with_isotope_and_map_number_uses_the_map_number():
    out = decompose_rgroups(
        _frame(["Fc1ccccc1C", "Clc1ccccc1C"]), core="[1*:1]c1ccccc1[*:2]"
    )
    assert list(out["rgroup_status"]) == ["ok", "ok"]
    assert list(out["R1"]) == ["F[*:1]", "Cl[*:1]"]
    assert list(out["R2"]) == ["C[*:2]", "C[*:2]"]
