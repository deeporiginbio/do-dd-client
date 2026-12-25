"""Unit tests for R-group decomposition (pure RDKit, no network)."""

import pandas as pd
import pytest
from rdkit import Chem

from deeporigin.drug_discovery.rgroup_decomposition import (
    decompose_rgroups,
    derive_core_from_mcs,
    failed_rgroups,
    successful_rgroups,
)

BENZENE_CORE = "c1ccccc1[*:1]"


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


def test_clashing_input_columns_raise():
    df = _frame(["Cc1ccccc1"])
    df["rgroup_status"] = "x"
    with pytest.raises(ValueError, match="already has columns"):
        decompose_rgroups(df, core=BENZENE_CORE)
    df2 = _frame(["Cc1ccccc1"])
    df2["R1"] = "x"
    with pytest.raises(ValueError, match="already has columns"):
        decompose_rgroups(df2, core=BENZENE_CORE)


def test_mcs_core_is_not_implemented():
    df = _frame(["Cc1ccccc1", "CCc1ccccc1"])
    with pytest.raises(NotImplementedError, match="not implemented"):
        decompose_rgroups(df, core_source="mcs")
    with pytest.raises(NotImplementedError):
        decompose_rgroups(df, core=BENZENE_CORE, core_source="mcs")
    with pytest.raises(NotImplementedError):
        derive_core_from_mcs(df)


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


@pytest.mark.parametrize("core", ["*", "[*:1]", "[1*]", "[#0:1]"])
def test_core_of_only_attachment_points_is_rejected(core):
    with pytest.raises(ValueError):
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


def test_strict_mode_still_flags_genuinely_ambiguous_structures():
    out = decompose_rgroups(
        _frame(["c1ccccc1-c1ccccc1"]),
        core=BENZENE_CORE,
        only_match_at_rgroups=True,
    )
    assert out.iloc[0]["rgroup_status"] == "ambiguous"
    assert out.iloc[0]["rgroup_n_core_matches"] == 2


@pytest.mark.parametrize(
    "core", ["c1ccccc1[*:1]", "c1ccccc1[1*]", "c1ccccc1[1*:1]", "c1ccccc1[#0:1]"]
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
