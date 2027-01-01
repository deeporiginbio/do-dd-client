"""Unit tests for candidate_selection (no platform client)."""

from __future__ import annotations

import dataclasses
from decimal import Decimal
from fractions import Fraction
import math
import subprocess
import sys
import textwrap
import threading
import warnings

from beartype.roar import BeartypeCallHintParamViolation
import numpy as np
import pandas as pd
import pytest
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

from deeporigin.drug_discovery import candidate_selection
from deeporigin.drug_discovery.candidate_selection import (
    PropertyFilter,
    allocate_budget,
    deduplicate,
    filter_by_properties,
    merge_candidates,
    normalize_structure,
    pick_diverse,
    select_batch,
)
from deeporigin.drug_discovery.structures.ligand import LigandSet
from deeporigin.utils.constants import (
    CANDIDATE_DEFAULT_BUDGET_SHARES as DEFAULT_BUDGET_SHARES,
)
from deeporigin.utils.constants import (
    CANDIDATE_DUPLICATE_COUNT_COLUMN as DUPLICATE_COUNT_COLUMN,
)
from deeporigin.utils.constants import (
    CANDIDATE_MAX_ATOMS,
    CANDIDATE_MAX_SMILES_CHARS,
    CANDIDATE_SELECTION_STRATEGIES,
)
from deeporigin.utils.constants import (
    CANDIDATE_SELECTED_BY_COLUMN as SELECTED_BY_COLUMN,
)
from deeporigin.utils.constants import CANDIDATE_SOURCES_COLUMN as SOURCES_COLUMN
from deeporigin.utils.constants import (
    CANDIDATE_STRUCTURE_KEY_COLUMN as STRUCTURE_KEY_COLUMN,
)

_ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
_PARACETAMOL = "CC(=O)Nc1ccc(O)cc1"
_CAFFEINE = "Cn1c(=O)c2c(ncn2C)n(C)c1=O"
_BENZENE = "c1ccccc1"
_TOLUENE = "Cc1ccccc1"


def _pool(smiles: list[str], **columns) -> pd.DataFrame:
    """Build a small candidate pool."""
    return pd.DataFrame({"smiles": smiles, **columns})


# -- normalize_structure ------------------------------------------------------


def test_normalize_structure_canonicalizes() -> None:
    """Two spellings of one molecule give the same key."""
    assert normalize_structure("C1=CC=CC=C1") == normalize_structure(_BENZENE)


def test_salt_and_free_base_agree() -> None:
    """A hydrochloride normalizes to its free base."""
    assert normalize_structure("CCN.Cl") == normalize_structure("CCN")


def test_salt_stripping_can_be_disabled() -> None:
    """With strip_salts off, the salt is a different structure."""
    assert normalize_structure("CCN.Cl", strip_salts=False) != normalize_structure(
        "CCN"
    )


def test_charged_and_neutral_agree() -> None:
    """A carboxylate normalizes to its acid."""
    assert normalize_structure("CC(=O)[O-]") == normalize_structure("CC(=O)O")


def test_neutralization_can_be_disabled() -> None:
    """With neutralize off, the charged form stays distinct."""
    assert normalize_structure("CC(=O)[O-]", neutralize=False) != normalize_structure(
        "CC(=O)O"
    )


def test_unparsable_structure_returns_none() -> None:
    """A bad SMILES returns None rather than raising."""
    assert normalize_structure("this is not a molecule") is None


def test_empty_structure_returns_none() -> None:
    """An empty string is not a compound."""
    assert normalize_structure("") is None


def test_tautomer_canonicalization_is_off_by_default() -> None:
    """Tautomer mapping is opt-in because it is slow and situational."""
    enol, keto = "C=C(O)C", "CC(=O)C"
    assert normalize_structure(enol) != normalize_structure(keto)
    assert normalize_structure(enol, canonical_tautomer=True) == normalize_structure(
        keto, canonical_tautomer=True
    )


# -- merge_candidates ---------------------------------------------------------


def test_merge_labels_rows_with_their_source() -> None:
    """A mapping of frames labels each row with its source name."""
    merged = merge_candidates(
        {"search": _pool([_ASPIRIN]), "enumeration": _pool([_CAFFEINE])}
    )
    assert list(merged["source"]) == ["search", "enumeration"]
    assert len(merged) == 2


def test_merge_unions_columns() -> None:
    """A column present in one source survives and is null elsewhere."""
    merged = merge_candidates(
        {
            "search": _pool([_ASPIRIN], vendor_id=["V1"]),
            "enumeration": _pool([_CAFFEINE], parent=["P1"]),
        }
    )
    assert set(merged.columns) >= {"smiles", "source", "vendor_id", "parent"}
    assert pd.isna(merged.loc[1, "vendor_id"])


def test_merge_keeps_an_existing_source_column() -> None:
    """A frame that already names its source is not relabelled."""
    merged = merge_candidates({"search": _pool([_ASPIRIN], source=["vendor-feed"])})
    assert merged.loc[0, "source"] == "vendor-feed"


def test_merge_accepts_a_plain_sequence() -> None:
    """Without names, frames concatenate with no source labelling."""
    merged = merge_candidates([_pool([_ASPIRIN]), _pool([_CAFFEINE])])
    assert len(merged) == 2
    assert "source" not in merged.columns


def test_merge_rejects_nothing_to_merge() -> None:
    """Merging no frames is a mistake, not an empty pool."""
    with pytest.raises(ValueError, match="at least one frame"):
        merge_candidates({})


# -- deduplicate --------------------------------------------------------------


def test_duplicates_collapse_to_one_row() -> None:
    """The same compound written two ways becomes one row."""
    out = deduplicate(_pool([_BENZENE, "C1=CC=CC=C1", _CAFFEINE]))
    assert len(out) == 2
    assert out[DUPLICATE_COUNT_COLUMN].max() == 2


def test_salt_forms_collapse_with_the_parent() -> None:
    """A salt does not take a second slot in the pool."""
    out = deduplicate(_pool(["CCN", "CCN.Cl"]))
    assert len(out) == 1
    assert out.iloc[0][DUPLICATE_COUNT_COLUMN] == 2


def test_best_scoring_row_survives() -> None:
    """With a score column the better row is the one kept."""
    out = deduplicate(
        _pool([_BENZENE, "C1=CC=CC=C1"], score=[0.2, 0.9]), score_column="score"
    )
    assert len(out) == 1
    assert out.iloc[0]["score"] == 0.9


def test_lower_is_better_is_respected() -> None:
    """Scores where smaller wins keep the smaller one."""
    out = deduplicate(
        _pool([_BENZENE, "C1=CC=CC=C1"], energy=[-9.1, -2.0]),
        score_column="energy",
        higher_is_better=False,
    )
    assert out.iloc[0]["energy"] == -9.1


def test_without_a_score_the_first_row_survives() -> None:
    """With no score the earlier row wins, which keeps merge order meaningful."""
    out = deduplicate(_pool([_BENZENE, "C1=CC=CC=C1"], tag=["first", "second"]))
    assert out.iloc[0]["tag"] == "first"


def test_sources_are_unioned_across_duplicates() -> None:
    """A compound found twice records both sources."""
    pool = merge_candidates(
        {"search": _pool([_BENZENE]), "enumeration": _pool(["C1=CC=CC=C1"])}
    )
    out = deduplicate(pool)
    assert out.iloc[0][SOURCES_COLUMN] == ["enumeration", "search"]


def test_unparsable_rows_are_dropped_by_default() -> None:
    """A structure RDKit cannot read does not reach the budget."""
    with pytest.warns(UserWarning, match="1 of 2"):
        out = deduplicate(_pool([_ASPIRIN, "not a molecule"]))
    assert len(out) == 1


def test_unparsable_rows_can_be_kept() -> None:
    """Keeping them leaves the key null rather than inventing one."""
    out = deduplicate(_pool([_ASPIRIN, "not a molecule"]), drop_unparsable=False)
    assert len(out) == 2
    assert out[STRUCTURE_KEY_COLUMN].isna().sum() == 1


def test_two_unparsable_rows_do_not_collapse_into_each_other() -> None:
    """Null keys are not equal to each other."""
    out = deduplicate(_pool(["nonsense one", "nonsense two"]), drop_unparsable=False)
    assert len(out) == 2


def test_deduplicate_preserves_input_order() -> None:
    """Order carries information from the merge; it is not resorted."""
    out = deduplicate(_pool([_CAFFEINE, _ASPIRIN, _PARACETAMOL]))
    assert list(out["smiles"]) == [_CAFFEINE, _ASPIRIN, _PARACETAMOL]


def test_deduplicate_on_an_empty_pool() -> None:
    """An empty pool stays empty and still gains its columns."""
    out = deduplicate(_pool([]))
    assert out.empty
    assert DUPLICATE_COUNT_COLUMN in out.columns


def test_deduplicate_rejects_a_missing_column() -> None:
    """A typo in a column name fails loudly."""
    with pytest.raises(KeyError, match="structure"):
        deduplicate(_pool([_ASPIRIN]), smiles_column="structure")


# -- filter_by_properties -----------------------------------------------------


def test_filter_keeps_compounds_inside_the_window() -> None:
    """Both bounds are inclusive."""
    pool = _pool([_ASPIRIN] * 3, mw=[100.0, 500.0, 900.0])
    out = filter_by_properties(
        pool, [PropertyFilter("mw", minimum=100, maximum=500)], on_missing="error"
    )
    assert list(out["mw"]) == [100.0, 500.0]


def test_missing_value_policy_drop() -> None:
    """A null property drops the compound when asked."""
    pool = _pool([_ASPIRIN] * 2, mw=[200.0, None])
    out = filter_by_properties(
        pool, [PropertyFilter("mw", maximum=500)], on_missing="drop"
    )
    assert len(out) == 1


def test_missing_value_policy_keep() -> None:
    """A null property keeps the compound when asked."""
    pool = _pool([_ASPIRIN] * 2, mw=[200.0, None])
    out = filter_by_properties(
        pool, [PropertyFilter("mw", maximum=500)], on_missing="keep"
    )
    assert len(out) == 2


def test_missing_value_policy_error() -> None:
    """A null property is an error when the pool should be complete."""
    pool = _pool([_ASPIRIN] * 2, mw=[200.0, None])
    with pytest.raises(ValueError, match="missing"):
        filter_by_properties(
            pool, [PropertyFilter("mw", maximum=500)], on_missing="error"
        )


def test_on_missing_has_no_default() -> None:
    """Callers must choose: silently dropping nulls is the bug this prevents."""
    with pytest.raises(TypeError):
        filter_by_properties(  # ty:ignore[missing-argument]
            _pool([_ASPIRIN], mw=[200.0]), [PropertyFilter("mw", maximum=500)]
        )


def test_reason_column_explains_every_row() -> None:
    """With a reason column nothing is removed and the cause is visible."""
    pool = _pool([_ASPIRIN] * 3, mw=[200.0, 900.0, None])
    out = filter_by_properties(
        pool,
        [PropertyFilter("mw", maximum=500)],
        on_missing="drop",
        reason_column="rejected_because",
    )
    assert len(out) == 3
    assert out.loc[0, "rejected_because"] == ""
    assert "failed" in out.loc[1, "rejected_because"]
    assert "missing mw" in out.loc[2, "rejected_because"]


def test_all_filters_must_pass() -> None:
    """Filters are conjunctive."""
    pool = _pool([_ASPIRIN] * 2, mw=[200.0, 200.0], logp=[1.0, 9.0])
    out = filter_by_properties(
        pool,
        [PropertyFilter("mw", maximum=500), PropertyFilter("logp", maximum=5)],
        on_missing="error",
    )
    assert len(out) == 1


def test_no_filters_keeps_everything() -> None:
    """An empty filter list is a no-op, not an empty result."""
    pool = _pool([_ASPIRIN] * 2, mw=[200.0, 900.0])
    assert len(filter_by_properties(pool, [], on_missing="error")) == 2


def test_filter_rejects_an_unknown_column() -> None:
    """A filter naming a column the pool lacks fails before filtering."""
    with pytest.raises(KeyError, match="tpsa"):
        filter_by_properties(
            _pool([_ASPIRIN], mw=[200.0]),
            [PropertyFilter("tpsa", maximum=140)],
            on_missing="error",
        )


def test_property_filter_needs_a_bound() -> None:
    """A filter with no bounds would be meaningless."""
    with pytest.raises(ValueError, match="needs a minimum"):
        PropertyFilter("mw")


def test_property_filter_rejects_an_inverted_window() -> None:
    """A window that cannot contain anything is a mistake."""
    with pytest.raises(ValueError, match="above maximum"):
        PropertyFilter("mw", minimum=500, maximum=100)


# -- allocate_budget ----------------------------------------------------------


def test_allocation_sums_to_the_budget() -> None:
    """Rounding never loses or gains a slot."""
    allocation = allocate_budget(100, DEFAULT_BUDGET_SHARES)
    assert allocation == {"score": 50, "diversity": 30, "coverage": 20}
    assert sum(allocation.values()) == 100


@pytest.mark.parametrize("total", [1, 7, 11, 999, 25_000])
def test_allocation_always_sums_exactly(total: int) -> None:
    """Largest remainder holds for awkward totals too."""
    assert sum(allocate_budget(total, DEFAULT_BUDGET_SHARES).values()) == total


def test_allocation_normalizes_shares() -> None:
    """Shares need not sum to one."""
    assert allocate_budget(10, {"score": 1, "diversity": 1}) == {
        "score": 5,
        "diversity": 5,
    }


def test_allocation_of_zero() -> None:
    """A zero budget allocates nothing to everything."""
    assert allocate_budget(0, DEFAULT_BUDGET_SHARES) == {
        "score": 0,
        "diversity": 0,
        "coverage": 0,
    }


def test_allocation_rejects_a_negative_total() -> None:
    """A negative budget is a caller error."""
    with pytest.raises(ValueError, match="must not be negative"):
        allocate_budget(-1, DEFAULT_BUDGET_SHARES)


def test_allocation_rejects_all_zero_shares() -> None:
    """Shares that are all zero cannot divide anything."""
    with pytest.raises(ValueError, match="at least one share must be positive"):
        allocate_budget(10, {"score": 0.0})


def test_allocation_rejects_a_negative_share() -> None:
    """A negative share is a caller error."""
    with pytest.raises(ValueError, match="must not be negative"):
        allocate_budget(10, {"score": -1.0, "diversity": 2.0})


# -- pick_diverse -------------------------------------------------------------


def test_diversity_pick_returns_the_requested_count() -> None:
    """The picker returns exactly what was asked for when the pool allows."""
    pool = _pool([_ASPIRIN, _PARACETAMOL, _CAFFEINE, _BENZENE, _TOLUENE])
    assert len(pick_diverse(pool, 3, seed=1)) == 3


def test_diversity_pick_is_reproducible() -> None:
    """The same pool and seed give the same subset."""
    pool = _pool([_ASPIRIN, _PARACETAMOL, _CAFFEINE, _BENZENE, _TOLUENE])
    first = pick_diverse(pool, 3, seed=7)
    second = pick_diverse(pool, 3, seed=7)
    assert list(first["smiles"]) == list(second["smiles"])


def test_diversity_pick_prefers_spread_over_near_duplicates() -> None:
    """Given three near-identical and one distinct, the distinct one is picked."""
    pool = _pool([_BENZENE, _TOLUENE, "CCc1ccccc1", _CAFFEINE])
    picked = pick_diverse(pool, 2, seed=3)
    assert _CAFFEINE in list(picked["smiles"])


def test_asking_for_more_than_the_pool_returns_the_pool() -> None:
    """Over-asking is not an error."""
    pool = _pool([_ASPIRIN, _CAFFEINE])
    assert len(pick_diverse(pool, 50)) == 2


def test_diversity_pick_skips_unparsable_rows() -> None:
    """A structure RDKit cannot read is not eligible."""
    pool = _pool([_ASPIRIN, "not a molecule", _CAFFEINE])
    with pytest.warns(UserWarning, match="1 of 3"):
        assert len(pick_diverse(pool, 5)) == 2


def test_diversity_pick_of_zero_is_empty() -> None:
    """Zero picks returns an empty frame with the pool's columns."""
    out = pick_diverse(_pool([_ASPIRIN]), 0)
    assert out.empty
    assert list(out.columns) == ["smiles"]


def test_diversity_pick_rejects_a_negative_count() -> None:
    """A negative count is a caller error."""
    with pytest.raises(ValueError, match="must not be negative"):
        pick_diverse(_pool([_ASPIRIN]), -1)


# -- select_batch -------------------------------------------------------------


def _big_pool(n: int = 40) -> pd.DataFrame:
    """A pool of distinct structures with scores and groups."""
    smiles = [f"{'C' * (i % 7 + 1)}c1ccccc1{'O' if i % 2 else ''}" for i in range(n)]
    return pd.DataFrame(
        {
            "smiles": smiles,
            "score": [float(n - i) for i in range(n)],
            "group": [f"g{i % 4}" for i in range(n)],
        }
    )


def test_batch_respects_the_budget() -> None:
    """The batch is exactly the requested size."""
    out = select_batch(_big_pool(), 12, score_column="score", group_column="group")
    assert len(out) == 12


def test_batch_uses_all_three_strategies() -> None:
    """With a score and a group column, every strategy contributes."""
    out = select_batch(_big_pool(), 20, score_column="score", group_column="group")
    assert set(out[SELECTED_BY_COLUMN]) == {"score", "diversity", "coverage"}


def test_batch_split_follows_the_shares() -> None:
    """The default 50/30/20 split is what actually lands."""
    out = select_batch(_big_pool(), 20, score_column="score", group_column="group")
    counts = out[SELECTED_BY_COLUMN].value_counts().to_dict()
    assert counts["score"] == 10
    assert counts["diversity"] == 6
    assert counts["coverage"] == 4


def test_score_strategy_takes_the_best() -> None:
    """The score share really is the top of the ranking."""
    pool = _big_pool()
    out = select_batch(pool, 10, score_column="score", group_column="group")
    by_score = out[out[SELECTED_BY_COLUMN] == "score"]
    assert by_score["score"].min() >= pool["score"].nlargest(5).min()


def test_coverage_share_is_handed_on_without_a_group_column() -> None:
    """No groups means coverage cannot run; its budget is not lost."""
    out = select_batch(_big_pool(), 20, score_column="score")
    assert len(out) == 20
    assert "coverage" not in set(out[SELECTED_BY_COLUMN])


def test_score_share_is_handed_on_without_a_score_column() -> None:
    """No score means the score share goes to diversity and coverage."""
    out = select_batch(_big_pool(), 20, group_column="group")
    assert len(out) == 20
    assert "score" not in set(out[SELECTED_BY_COLUMN])


def test_coverage_touches_every_group_before_repeating() -> None:
    """Round-robin means all four groups appear in a four-slot coverage share."""
    out = select_batch(_big_pool(), 20, score_column="score", group_column="group")
    coverage = out[out[SELECTED_BY_COLUMN] == "coverage"]
    assert len(set(coverage["group"])) == len(coverage)


def test_budget_larger_than_the_pool_returns_the_pool() -> None:
    """Over-budget is not an error and does not duplicate rows."""
    pool = _big_pool(5)
    out = select_batch(pool, 500, score_column="score", group_column="group")
    assert len(out) == 5


def test_batch_preserves_input_order() -> None:
    """The batch is returned in pool order, not selection order."""
    pool = _big_pool()
    out = select_batch(pool, 12, score_column="score", group_column="group")
    assert list(out.index) == sorted(out.index)
    assert list(out["smiles"]) == [pool.loc[i, "smiles"] for i in out.index]


def test_batch_of_zero_is_empty() -> None:
    """A zero budget selects nothing but keeps the shape."""
    out = select_batch(_big_pool(), 0, score_column="score")
    assert out.empty
    assert SELECTED_BY_COLUMN in out.columns


def test_batch_on_an_empty_pool() -> None:
    """An empty pool yields an empty batch rather than raising."""
    out = select_batch(_pool([]), 10)
    assert out.empty


def test_batch_rejects_a_negative_budget() -> None:
    """A negative budget is a caller error."""
    with pytest.raises(ValueError, match="must not be negative"):
        select_batch(_big_pool(), -5, score_column="score")


def test_batch_rejects_an_unknown_strategy() -> None:
    """A typo in shares fails loudly rather than being ignored."""
    with pytest.raises(ValueError, match="Unknown selection strategies"):
        select_batch(_big_pool(), 10, score_column="score", shares={"cheapest": 1.0})


def test_batch_rejects_a_missing_column() -> None:
    """A named column that is absent fails before any selection."""
    with pytest.raises(KeyError, match="affinity"):
        select_batch(_big_pool(), 10, score_column="affinity")


def test_batch_is_reproducible() -> None:
    """Same pool, same seed, same batch — needed for a repeatable run."""
    pool = _big_pool()
    first = select_batch(pool, 15, score_column="score", group_column="group", seed=42)
    second = select_batch(pool, 15, score_column="score", group_column="group", seed=42)
    assert list(first.index) == list(second.index)


def test_rows_are_never_selected_twice() -> None:
    """Each strategy picks from what the previous ones left."""
    out = select_batch(_big_pool(), 25, score_column="score", group_column="group")
    assert out.index.is_unique


def test_custom_shares_are_honoured() -> None:
    """A caller who wants a different split gets it."""
    out = select_batch(
        _big_pool(),
        10,
        score_column="score",
        group_column="group",
        shares={"score": 1.0},
    )
    assert set(out[SELECTED_BY_COLUMN]) == {"score"}
    assert len(out) == 10


# -- shares, diversity input, index handling and group order ------------------


def _varied_pool(n: int = 14) -> pd.DataFrame:
    """Return a small, varied pool of valid structures with scores and groups."""
    smiles = [
        "CCO",
        "CCN",
        "CCC",
        "c1ccccc1",
        "Cc1ccccc1",
        "CCOC",
        "CCCC",
        "CC(C)C",
        "c1ccncc1",
        "CCS",
        "CCCl",
        "CCBr",
        "C1CCCCC1",
        "CC(=O)C",
    ][:n]
    return pd.DataFrame(
        {
            "smiles": smiles,
            "score": [float(i) for i in range(len(smiles))],
            "grp": ["a", "b"] * (len(smiles) // 2),
        }
    )


@pytest.mark.parametrize(
    ("shares", "message"),
    [
        ({"score": -1.0}, "must not be negative"),
        ({"score": 0.0}, "at least one share must be positive"),
        ({}, "at least one strategy"),
        ({"score": float("nan")}, "shares must be finite"),
        ({"score": float("inf")}, "shares must be finite"),
        ({"bogus": 1.0}, "Unknown selection strategies"),
    ],
)
@pytest.mark.parametrize("budget", [0, 5, 14, 500])
def test_bad_shares_are_rejected_whatever_the_budget(shares, message, budget) -> None:
    """A typo in ``shares`` must fail on a small test pool, not only on a large one."""
    with pytest.raises(ValueError, match=message):
        select_batch(_varied_pool(), budget, score_column="score", shares=shares)


def test_bad_shares_are_rejected_on_an_empty_pool() -> None:
    """An empty pool does not excuse an invalid ``shares``."""
    empty = _varied_pool().iloc[:0]
    with pytest.raises(ValueError, match="must not be negative"):
        select_batch(empty, 5, shares={"score": -1.0})


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_allocation_rejects_non_finite_shares(value) -> None:
    """NaN and infinity are named errors, not an integer-conversion error."""
    with pytest.raises(ValueError, match="shares must be finite"):
        allocate_budget(5, {"score": value, "diversity": 1.0})


_AMINES = [
    "CC(C)N",
    "NCCc1ccc(O)cc1",
    "CN(C)CCc1c[nH]c2ccccc12",
    "C1COCCN1",
    "CCN(CC)CC",
    "NCCCO",
    "NCc1ccco1",
    "NC1CC1",
    "CCCCN",
    "CCCN",
    "CCN",
    "CN",
    "NCCN",
    "C1CCNCC1",
    "C1CCNC1",
    "NC1CCCCC1",
]


@pytest.mark.parametrize("function", ["select_batch", "pick_diverse"])
def test_diversity_is_measured_on_the_structure_as_written(function) -> None:
    """A counter-ion changes the spread, so the normalized column must be named.

    This pins what the docstrings say: the default ``smiles`` column is
    fingerprinted as written, and ``structure_key`` (what :func:`deduplicate`
    stores the normalized form in) is what makes a salt form and its free base
    agree.
    """
    free_base = _pool(_AMINES)
    salted = deduplicate(
        _pool([s + ".Cl" if i % 2 == 0 else s for i, s in enumerate(_AMINES)])
    )

    def pick(frame, **kwargs):
        if function == "pick_diverse":
            return sorted(pick_diverse(frame, 6, seed=1, **kwargs).index)
        return sorted(
            select_batch(frame, 6, shares={"diversity": 1.0}, seed=1, **kwargs).index
        )

    on_key = pick(salted, smiles_column=STRUCTURE_KEY_COLUMN)
    assert on_key == pick(free_base)
    assert pick(salted) != on_key


def test_the_usage_example_runs_and_diversifies_the_normalized_structure() -> None:
    """The module's usage example is the first thing a caller copies; it must work."""
    doc = candidate_selection.__doc__
    example = textwrap.dedent(doc.split("Usage::")[1].split("\n\nDiversity")[0])
    assert 'smiles_column="structure_key"' in example
    properties = {"molecular_weight": 150.0, "logp": 1.0}
    hits = _pool([s + ".Cl" for s in _AMINES], score=range(len(_AMINES)), **properties)
    analogues = _pool(_AMINES[:4], score=range(4), **properties)
    scope = {"search_hits": hits, "analogues": analogues}
    exec(  # noqa: S102 - the module's own documentation, run as a test
        example.replace("budget=2000", "budget=5"), scope
    )
    assert len(scope["batch"]) == 5


def test_select_batch_handles_duplicate_index():
    pool = _varied_pool()
    pool.index = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6]
    out = select_batch(pool, 6, score_column="score", group_column="grp")
    assert len(out) == 6
    assert list(out.index) == sorted(out.index)


def test_select_batch_preserves_non_monotonic_index_order():
    pool = _varied_pool()
    pool.index = list(range(len(pool) - 1, -1, -1))
    out = select_batch(pool, 6, score_column="score", group_column="grp")
    positions = [pool.index.get_loc(label) for label in out.index]
    assert positions == sorted(positions)


def test_select_batch_handles_mixed_type_index():
    pool = _varied_pool()
    pool.index = [i if i % 2 else f"row{i}" for i in range(len(pool))]
    out = select_batch(pool, 6, score_column="score", group_column="grp")
    assert len(out) == 6


def test_select_batch_does_not_depend_on_row_order():
    pool = _varied_pool()
    forward = select_batch(pool, 6, score_column="score", group_column="grp", seed=3)
    shuffled = pool.sample(frac=1, random_state=1)
    backward = select_batch(
        shuffled, 6, score_column="score", group_column="grp", seed=3
    )
    assert set(forward["smiles"]) == set(backward["smiles"])


def test_negative_seed_is_rejected():
    with pytest.raises(ValueError, match="seed"):
        select_batch(_varied_pool(), 4, score_column="score", seed=-1)
    with pytest.raises(ValueError, match="seed"):
        pick_diverse(_varied_pool(), 4, seed=-1)


def test_error_policy_fires_even_when_an_earlier_filter_fails_the_row():
    df = pd.DataFrame({"a": [100.0, 1.0], "b": [None, 2.0]})
    with pytest.raises(ValueError, match="missing"):
        filter_by_properties(
            df,
            [PropertyFilter("a", maximum=10), PropertyFilter("b", maximum=5)],
            on_missing="error",
        )


def test_max_failures_allows_one_violation():
    df = pd.DataFrame({"a": [1, 99, 99], "b": [1, 1, 99]})
    out = filter_by_properties(
        df,
        [PropertyFilter("a", maximum=10), PropertyFilter("b", maximum=10)],
        on_missing="drop",
        max_failures=1,
    )
    assert list(out.index) == [0, 1]


def test_reason_column_lists_every_failure():
    df = pd.DataFrame({"a": [99], "b": [99]})
    out = filter_by_properties(
        df,
        [PropertyFilter("a", maximum=10), PropertyFilter("b", maximum=10)],
        on_missing="drop",
        reason_column="why",
    )
    assert out.iloc[0]["why"].count("failed") == 2


def test_nan_bound_is_rejected():
    with pytest.raises(ValueError, match="NaN"):
        PropertyFilter("a", minimum=float("nan"))


def test_tautomer_canonicalization_keeps_enantiomers_apart():
    first = normalize_structure("C[C@H](C(=O)C)F", canonical_tautomer=True)
    second = normalize_structure("C[C@@H](C(=O)C)F", canonical_tautomer=True)
    assert first != second


def test_listed_counter_ion_is_stripped_and_the_drug_is_kept():
    """A tosylate salt reduces to the base, not to the larger acid."""
    assert normalize_structure("Cc1ccc(cc1)S(=O)(=O)O.CCN") == "CCN"


def test_a_mixture_of_compounds_off_the_salt_list_is_not_reduced():
    assert normalize_structure("CCO.CCN") == normalize_structure("CCN.CCO")
    assert "." in normalize_structure("CCO.CCN")


@pytest.mark.parametrize(
    ("mixture", "reduced"),
    [
        ("CCO.CC(=O)O", "CCO"),
        ("CC(=O)O.CCO", "CCO"),
        ("c1ccccc1.CC(=O)O", "c1ccccc1"),
        ("CCO.O", "CCO"),
        ("FC(F)(F)C(=O)O.CCN", "CCN"),
    ],
)
def test_a_listed_component_of_a_real_mixture_is_removed(mixture, reduced) -> None:
    """RDKit's salt list does not know whether a second species is a counter-ion.

    Acetic acid, water and trifluoroacetic acid are on it, so they go even when
    they are the second compound of a mixture; ``strip_salts=False`` keeps both.
    """
    assert normalize_structure(mixture) == reduced
    assert "." in normalize_structure(mixture, strip_salts=False)


def test_hydrochloride_still_matches_free_base():
    assert normalize_structure("CCN.Cl") == normalize_structure("CCN")


def test_coverage_prefers_the_best_group_not_the_alphabetical_one():
    df = pd.DataFrame(
        {
            "smiles": ["CCO", "CCN", "CCC", "CCCC", "CCS", "CCCl"],
            "score": [1.0, 2.0, 3.0, 4.0, 5.0, 100.0],
            "grp": ["a", "a", "a", "a", "a", "z"],
        }
    )
    out = select_batch(
        df,
        2,
        score_column="score",
        group_column="grp",
        shares={"coverage": 1.0},
    )
    assert "z" in set(out["grp"])


def test_fallback_rows_are_labelled_fill():
    """When every strategy runs dry, the remainder is labelled as a fill."""
    df = pd.DataFrame({"smiles": ["CCO", "CCN", "not-a-smiles", "also bad"]})
    out = select_batch(df, 3, shares={"score": 1.0}, drop_unparsable=False)
    assert list(out["selected_by"]).count("fill") == 1
    assert len(out) == 3


def test_unfilled_score_share_is_handed_to_diversity_and_labelled_so():
    out = select_batch(_varied_pool(6), 3, shares={"score": 1.0})
    assert set(out["selected_by"]) == {"diversity"}


def test_default_shares_are_read_only():
    with pytest.raises(TypeError):
        DEFAULT_BUDGET_SHARES["score"] = 1.0


# -- tautomers, enhanced stereo and oversized structures ----------------------

# Enantiomer pairs whose RDKit canonical tautomer is a planar form with no
# stereocentre, so tautomer canonicalization would merge them.
_PLANAR_TAUTOMER_PAIRS = {
    "5-methylhydantoin": ("C[C@H]1NC(=O)NC1=O", "C[C@@H]1NC(=O)NC1=O"),
    "3-methyloxindole": ("C[C@H]1C(=O)Nc2ccccc12", "C[C@@H]1C(=O)Nc2ccccc12"),
    "lorazepam": (
        "O=C1Nc2ccc(Cl)cc2C(c2ccccc2Cl)=N[C@H]1O",
        "O=C1Nc2ccc(Cl)cc2C(c2ccccc2Cl)=N[C@@H]1O",
    ),
}


@pytest.mark.parametrize("pair", sorted(_PLANAR_TAUTOMER_PAIRS))
def test_tautomer_canonicalization_never_merges_enantiomers(pair: str) -> None:
    """A scaffold whose canonical tautomer is planar must not merge its enantiomers."""
    first, second = _PLANAR_TAUTOMER_PAIRS[pair]
    assert normalize_structure(first, canonical_tautomer=True) != normalize_structure(
        second, canonical_tautomer=True
    )
    out = deduplicate(_pool([first, second]), canonical_tautomer=True)
    assert len(out) == 2


def test_tautomer_canonicalization_still_merges_tautomers_without_stereo() -> None:
    """The stereo guard does not switch tautomer merging off in general."""
    assert normalize_structure(
        "Oc1ccccn1", canonical_tautomer=True
    ) == normalize_structure("O=c1cccc[nH]1", canonical_tautomer=True)


def test_enhanced_stereo_is_part_of_the_key() -> None:
    """A racemate or relative configuration is not the pure enantiomer."""
    pure = normalize_structure("C[C@H](N)C(=O)O")
    racemate = normalize_structure("C[C@H](N)C(=O)O |&1:1|")
    relative = normalize_structure("C[C@H](N)C(=O)O |o1:1|")
    assert len({pure, racemate, relative}) == 3
    # A racemate is the same whichever enantiomer it was drawn from.
    assert racemate == normalize_structure("C[C@@H](N)C(=O)O |&1:1|")
    # A plain absolute annotation says nothing a bare structure does not.
    assert normalize_structure("C[C@H](N)C(=O)O |a:1|") == pure
    rows = ["C[C@H](N)C(=O)O", "C[C@H](N)C(=O)O |&1:1|", "C[C@@H](N)C(=O)O"]
    assert len(deduplicate(_pool(rows))) == 3


def test_oversized_structure_is_unusable_rather_than_crashing() -> None:
    """A very long chain overflows RDKit's writer; it is refused up front."""
    too_large = "C" * (CANDIDATE_MAX_ATOMS + 1)
    assert normalize_structure(too_large) is None
    assert normalize_structure("C" * CANDIDATE_MAX_ATOMS) is not None
    assert normalize_structure("C" * 50) is not None
    with pytest.warns(UserWarning, match="too large"):
        assert deduplicate(_pool([too_large, "CCO"]))["smiles"].tolist() == ["CCO"]


#: A stack this small is what a secondary thread gets by default on macOS
#: (512 KiB) and on Windows (1 MiB), and is far under a Linux main thread's 8 MiB.
#: Linux frames are larger than macOS ones, so the Linux floor here is the Windows one.
_SMALL_STACK_BYTES = (512 if sys.platform == "darwin" else 1024) * 1024

_AT_THE_CAP = textwrap.dedent(
    """
    import sys
    import threading
    import warnings

    import pandas as pd

    from deeporigin.drug_discovery.candidate_selection import (
        deduplicate, normalize_structure, pick_diverse, select_batch,
    )
    from deeporigin.utils.constants import CANDIDATE_MAX_ATOMS

    threading.stack_size(int(sys.argv[1]))
    results = []

    def work():
        longest = "C" * CANDIDATE_MAX_ATOMS
        pool = pd.DataFrame({"smiles": [longest, "CCO", "CCN"]})
        results.append(normalize_structure(longest) is not None)
        results.append(len(deduplicate(pool)) == 3)
        results.append(len(pick_diverse(pool, 2)) == 2)
        results.append(len(select_batch(pool, 2)) == 2)

    thread = threading.Thread(target=work)
    thread.start()
    thread.join()
    sys.exit(0 if results == [True] * 4 else 3)
    """
)


def test_the_largest_allowed_structure_fits_a_small_stack() -> None:
    """The atom cap must keep RDKit's recursive writer inside a small stack.

    Running past the end of the stack kills the interpreter, which no
    ``try`` can catch, so the cap is exercised in a child process on a thread
    with a deliberately small stack. A chain is the worst case: the writer
    recurses once per atom.
    """
    result = subprocess.run(
        [sys.executable, "-c", _AT_THE_CAP, str(_SMALL_STACK_BYTES)],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, (
        f"a chain of {CANDIDATE_MAX_ATOMS} atoms crashed or failed on a "
        f"{_SMALL_STACK_BYTES // 1024} KiB stack (exit {result.returncode}): "
        f"{result.stderr[-500:]}"
    )


# -- eligibility: one rule everywhere ------------------------------------------


def test_empty_string_is_not_a_compound_anywhere() -> None:
    """An empty SMILES parses to an empty molecule; it must never take a slot."""
    pool = _pool(["", "CCO", "CCN", "CCC", "CCCC", _BENZENE], score=[0, 5, 4, 3, 2, 1])
    with pytest.warns(UserWarning, match="1 of 6"):
        picked = pick_diverse(pool, 2, seed=1)
    assert "" not in set(picked["smiles"])
    with pytest.warns(UserWarning, match="1 of 6"):
        batch = select_batch(pool, 3, score_column="score", seed=1)
    assert "" not in set(batch["smiles"])
    assert normalize_structure("") is None
    with pytest.warns(UserWarning, match="1 of 6"):
        assert len(deduplicate(pool)) == 5


def test_empty_string_can_be_kept_when_unparsable_rows_are_kept() -> None:
    """With drop_unparsable off an empty row is eligible only as a fill."""
    pool = _pool(["", "CCO"])
    out = select_batch(pool, 2, drop_unparsable=False)
    assert len(out) == 2


def test_excluded_rows_are_reported_not_silent() -> None:
    """Sources whose structure columns differ must not vanish without a signal."""
    search = pd.DataFrame({"smiles": ["CCO", "CCN"], "similarity": [0.9, 0.8]})
    enum = pd.DataFrame({"SMILES": ["CCC", _BENZENE], "similarity": [0.5, 0.4]})
    pool = merge_candidates({"search": search, "enumeration": enum})
    with pytest.warns(UserWarning, match="2 of 4 rows have no usable structure"):
        out = deduplicate(pool, score_column="similarity")
    assert len(out) == 2
    with pytest.warns(UserWarning, match="2 of 4 rows have no usable structure"):
        select_batch(pool, 3)


def test_clean_pool_raises_no_warning() -> None:
    """The warning is only for excluded rows."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pool = _varied_pool()
        deduplicate(pool)
        pick_diverse(pool, 3)
        select_batch(pool, 5, score_column="score", group_column="grp")


# -- seed range ----------------------------------------------------------------


def test_seed_above_the_picker_limit_is_rejected_up_front() -> None:
    """RDKit's seed is a signed 32-bit int; fail clearly, whatever the pool size."""
    pool = _varied_pool()
    with pytest.raises(ValueError, match="at most"):
        select_batch(pool, 4, seed=2**31)
    with pytest.raises(ValueError, match="at most"):
        select_batch(pool, len(pool) + 5, seed=2**40)
    with pytest.raises(ValueError, match="at most"):
        pick_diverse(pool, 3, seed=2**32)
    assert len(select_batch(pool, 4, seed=2**31 - 1)) == 4


def test_seed_changes_the_diversity_pick() -> None:
    """Without a score to anchor on, the seed is what starts the pick."""
    pool = _varied_pool()
    picks = {tuple(pick_diverse(pool, 3, seed=seed)["smiles"]) for seed in range(8)}
    assert len(picks) > 1


# -- diversity anchor ------------------------------------------------------------


@pytest.mark.parametrize("higher_is_better", [True, False])
def test_best_scoring_compound_always_anchors_the_diversity_pick(
    higher_is_better: bool,
) -> None:
    """Whatever the seed, the best-scoring compound is in the pick."""
    pool = _varied_pool()
    best = "CCCC"
    pool["score"] = 1.0 if higher_is_better else 100.0
    pool.loc[pool["smiles"] == best, "score"] = 100.0 if higher_is_better else 1.0
    for seed in range(6):
        out = pick_diverse(
            pool, 3, score_column="score", higher_is_better=higher_is_better, seed=seed
        )
        assert best in set(out["smiles"])


# -- deduplicate: provenance and caller columns -----------------------------------


def test_deduplicate_is_idempotent_and_keeps_provenance() -> None:
    """Re-running on its own output must not reset the counts or sources."""
    first = deduplicate(
        pd.DataFrame({"smiles": ["CCO", "OCC"], "source": ["search", "enum"]})
    )
    assert first[DUPLICATE_COUNT_COLUMN].tolist() == [2]
    again = deduplicate(first)
    assert again[DUPLICATE_COUNT_COLUMN].tolist() == [2]
    assert again[SOURCES_COLUMN].tolist() == [["enum", "search"]]


def test_deduplicate_accumulates_across_a_later_merge() -> None:
    """Merging new hits into a deduplicated pool adds to it."""
    first = deduplicate(
        pd.DataFrame({"smiles": ["CCO", "OCC"], "source": ["search", "enum"]})
    )
    new = pd.DataFrame({"smiles": ["C(C)O", "CCN"], "source": ["library", "library"]})
    out = deduplicate(merge_candidates([first, new]))
    ethanol = out[out[STRUCTURE_KEY_COLUMN] == "CCO"].iloc[0]
    assert ethanol[DUPLICATE_COUNT_COLUMN] == 3
    assert ethanol[SOURCES_COLUMN] == ["enum", "library", "search"]
    assert out[out[STRUCTURE_KEY_COLUMN] == "CCN"].iloc[0][DUPLICATE_COUNT_COLUMN] == 1


def test_deduplicate_rejects_a_count_or_sources_column_it_cannot_accumulate() -> None:
    """A column of the same name holding something else is refused, not clobbered."""
    with pytest.raises(ValueError, match=DUPLICATE_COUNT_COLUMN):
        deduplicate(_pool(["CCO"], **{DUPLICATE_COUNT_COLUMN: [0]}))
    with pytest.raises(TypeError, match=SOURCES_COLUMN):
        deduplicate(_pool(["CCO"], **{SOURCES_COLUMN: ["x"]}))


def test_deduplicate_leaves_a_user_column_named_score_alone() -> None:
    """The internal sort must not use, then drop, a caller's column."""
    pool = _pool(["CCO", "OCC"], affinity=[1.0, 2.0], _score=[7, 8])
    out = deduplicate(pool, score_column="affinity")
    assert out["_score"].tolist() == [8]
    assert out["affinity"].tolist() == [2.0]


def test_a_missing_score_never_beats_a_present_one() -> None:
    """NaN-scored rows sort last whichever way better points."""
    for higher_is_better in (True, False):
        pool = _pool(
            ["CCO", "OCC", "C(C)O"], score=[float("nan"), 3.0, 2.0], tag=list("abc")
        )
        out = deduplicate(pool, score_column="score", higher_is_better=higher_is_better)
        assert out["tag"].tolist() == (["b"] if higher_is_better else ["c"])


def test_equal_scores_keep_the_first_row() -> None:
    """Ties between duplicates are broken by row order, stably."""
    pool = _pool(["CCO", "OCC"], score=[1.0, 1.0], tag=["first", "second"])
    assert deduplicate(pool, score_column="score")["tag"].tolist() == ["first"]


def test_carbon_free_rows_are_excluded_unless_asked_otherwise() -> None:
    """A bare ion is not a candidate compound, but can be kept on request."""
    with pytest.warns(UserWarning, match="without carbon"):
        assert deduplicate(_pool(["[Na+]", "CCO"]))["smiles"].tolist() == ["CCO"]
    kept = deduplicate(_pool(["[Na+]", "CCO"]), require_carbon=False)
    assert len(kept) == 2


# -- select_batch: how a share is handed on, ties, order --------------------------


def test_unused_coverage_share_goes_to_the_best_scores_not_to_a_fill() -> None:
    """With no group column the coverage share must not become an arbitrary fill."""
    pool = _big_pool(40)
    out = select_batch(pool, 10, score_column="score", seed=0)
    counts = out[SELECTED_BY_COLUMN].value_counts().to_dict()
    assert counts == {"score": 7, "diversity": 3}
    by_score = out[out[SELECTED_BY_COLUMN] == "score"]
    assert set(by_score["score"]) >= set(sorted(pool["score"])[-5:])


def test_fill_is_only_for_true_exhaustion() -> None:
    """Every row a strategy could still take is taken by it, never by a fill."""
    pool = _pool(["CCO", "CCN", "bad one", "also bad"], score=[2.0, 1.0, 5.0, 4.0])
    out = select_batch(pool, 3, score_column="score", drop_unparsable=False)
    by_row = dict(zip(out["smiles"], out[SELECTED_BY_COLUMN], strict=True))
    assert by_row["bad one"] == "score"
    assert by_row["also bad"] == "score"


def _tied_pool() -> pd.DataFrame:
    """Return a pool with many tied scores and one group column."""
    pool = _varied_pool()
    pool["score"] = [float(i // 4) for i in range(len(pool))]
    pool["id"] = [f"id{i}" for i in range(len(pool))]
    return pool


@pytest.mark.parametrize("row_order", range(6))
def test_selection_is_identical_for_every_row_order(row_order: int) -> None:
    """The whole batch, strategy labels included, is independent of row order."""
    pool = _tied_pool()
    kwargs = {"score_column": "score", "group_column": "grp", "seed": 5}
    expected = select_batch(pool, 8, **kwargs)
    shuffled = pool.sample(frac=1, random_state=row_order)
    out = select_batch(shuffled, 8, **kwargs)
    assert sorted(zip(out["id"], out[SELECTED_BY_COLUMN], strict=True)) == sorted(
        zip(expected["id"], expected[SELECTED_BY_COLUMN], strict=True)
    )


@pytest.mark.parametrize("row_order", range(4))
def test_diversity_pick_is_identical_for_every_row_order(row_order: int) -> None:
    """pick_diverse picks the same compounds whatever order they arrive in."""
    pool = _tied_pool()
    expected = pick_diverse(pool, 5, seed=2)
    out = pick_diverse(pool.sample(frac=1, random_state=row_order), 5, seed=2)
    assert set(out["id"]) == set(expected["id"])


def test_ties_in_score_are_broken_by_structure_not_by_position() -> None:
    """Equal scores pick the same compounds in any order, not the first rows."""
    pool = _pool(["CCO", "CCN", "CCC", "CCCC", _BENZENE], tag=list("abcde"))
    pool["score"] = 1.0
    forward = select_batch(pool, 2, score_column="score", shares={"score": 1.0})
    backward = select_batch(
        pool.iloc[::-1], 2, score_column="score", shares={"score": 1.0}
    )
    assert set(forward["smiles"]) == set(backward["smiles"])


def test_a_respelled_structure_is_selected_alike() -> None:
    """Two spellings of one pool give the same batch, by structure."""
    pool = _varied_pool()
    respelled = pool.copy()
    respelled["smiles"] = [
        Chem.MolToRandomSmilesVect(Chem.MolFromSmiles(s), 1, randomSeed=i + 1)[0]
        for i, s in enumerate(pool["smiles"])
    ]
    assert list(respelled["smiles"]) != list(pool["smiles"])

    def canonical(frame: pd.DataFrame) -> set[str]:
        return {Chem.CanonSmiles(s) for s in frame["smiles"]}

    for seed in (0, 1, 2):
        kwargs = {"score_column": "score", "group_column": "grp", "seed": seed}
        assert canonical(select_batch(pool, 6, **kwargs)) == canonical(
            select_batch(respelled, 6, **kwargs)
        )
        assert canonical(pick_diverse(pool, 5, seed=seed)) == canonical(
            pick_diverse(respelled, 5, seed=seed)
        )


def test_coverage_visits_the_best_group_first_whatever_its_name_or_structure() -> None:
    """With one slot, the group holding the best score wins."""
    df = pd.DataFrame(
        {
            "smiles": ["CCC", "CCCC", "CCS"],
            "score": [1.0, 2.0, 100.0],
            "grp": ["x", "y", "z"],
        }
    )
    out = select_batch(
        df, 1, score_column="score", group_column="grp", shares={"coverage": 1.0}
    )
    assert out["grp"].tolist() == ["z"]
    assert out[SELECTED_BY_COLUMN].tolist() == ["coverage"]


def test_coverage_with_lower_is_better_visits_the_lowest_first() -> None:
    """The group order follows the direction of the score."""
    df = pd.DataFrame(
        {
            "smiles": ["CCC", "CCCC", "CCS"],
            "score": [100.0, 50.0, 1.0],
            "grp": ["x", "y", "z"],
        }
    )
    out = select_batch(
        df,
        1,
        score_column="score",
        higher_is_better=False,
        group_column="grp",
        shares={"coverage": 1.0},
    )
    assert out["grp"].tolist() == ["z"]


def test_rows_without_a_group_are_not_eligible_for_coverage() -> None:
    """A null group is not a group."""
    df = pd.DataFrame(
        {
            "smiles": ["CCC", "CCCC", "CCS"],
            "score": [1.0, 2.0, 3.0],
            "grp": [None, "y", None],
        }
    )
    out = select_batch(
        df, 3, score_column="score", group_column="grp", shares={"coverage": 1.0}
    )
    assert out.set_index("smiles")[SELECTED_BY_COLUMN]["CCCC"] == "all"
    picked = select_batch(
        df, 2, score_column="score", group_column="grp", shares={"coverage": 1.0}
    )
    by_row = picked.set_index("smiles")[SELECTED_BY_COLUMN]
    assert by_row["CCCC"] == "coverage"
    assert by_row["CCS"] != "coverage"


def test_equal_scores_are_taken_in_structure_order() -> None:
    """The stable tie-break picks the first structures, not arbitrary ones."""
    pool = _pool(["CCS", "CCC", "CCO", "CCN"], score=[1.0, 1.0, 1.0, 1.0])
    out = select_batch(pool, 2, score_column="score", shares={"score": 1.0})
    assert set(out["smiles"]) == {"CCC", "CCN"}


def test_strategy_column_collision_is_refused() -> None:
    """An existing column of that name is never overwritten."""
    with pytest.raises(ValueError, match="already a column"):
        select_batch(_pool(["CCO"], selected_by=["mine"]), 1)


def test_budget_equal_to_the_pool_takes_everything_as_all() -> None:
    """A pool no larger than the budget is returned whole, labelled all."""
    pool = _varied_pool(6)
    out = select_batch(pool, len(pool), score_column="score")
    assert set(out[SELECTED_BY_COLUMN]) == {"all"}
    assert len(out) == len(pool)
    assert set(select_batch(pool, len(pool) - 1)[SELECTED_BY_COLUMN]) != {"all"}


def test_unparsable_rows_are_excluded_from_a_batch_by_default() -> None:
    """select_batch never gives an unparsable row a slot unless asked."""
    pool = _pool(["CCO", "garbage", "CCN"], score=[1.0, 9.0, 2.0])
    with pytest.warns(UserWarning, match="1 of 3"):
        out = select_batch(pool, 3, score_column="score")
    assert set(out["smiles"]) == {"CCO", "CCN"}
    kept = select_batch(pool, 3, score_column="score", drop_unparsable=False)
    assert set(kept["smiles"]) == {"CCO", "garbage", "CCN"}


def test_a_long_run_of_tied_scores_is_taken_in_structure_order() -> None:
    """The tie-break is stable at any size, not just on a handful of rows."""
    chains = ["C" * length for length in range(1, 41)]
    pool = _pool(chains[::-1], score=1.0)
    out = select_batch(pool, 10, score_column="score", shares={"score": 1.0})
    assert sorted(out["smiles"], key=len) == chains[:10]

    duplicates = _pool(["CCO", "OCC"] * 20, score=1.0, tag=list(range(40)))
    assert deduplicate(duplicates, score_column="score")["tag"].tolist() == [0]


# -- CX extensions: enhanced stereo and long text -----------------------------

_RACEMATE_SPELLINGS = {
    "bare": "C[C@H](N)C(=O)O |&1:1|",
    "coordinates": "C[C@H](N)C(=O)O |(0,0,;1,0,;2,0,;3,0,;4,0,),&1:1|",
    "wedge flag": "C[C@H](N)C(=O)O |(0,0,;1,0.5,;2,0,;3,0,;4,0,),&1:1|",
    "atom property": "C[C@H](N)C(=O)O |atomProp:1.foo.bar,&1:1|",
}


@pytest.mark.parametrize("spelling", sorted(_RACEMATE_SPELLINGS))
def test_only_the_enhanced_stereo_of_a_cx_extension_is_in_the_key(
    spelling: str,
) -> None:
    """Coordinates, wedge flags and atom properties do not change the compound."""
    assert normalize_structure(_RACEMATE_SPELLINGS[spelling]) == normalize_structure(
        _RACEMATE_SPELLINGS["bare"]
    )


def test_one_racemate_written_four_ways_is_one_row() -> None:
    """deduplicate merges the spellings instead of counting one compound four times."""
    out = deduplicate(
        _pool([_RACEMATE_SPELLINGS[k] for k in sorted(_RACEMATE_SPELLINGS)])
    )
    assert len(out) == 1
    assert out[DUPLICATE_COUNT_COLUMN].tolist() == [4]


def test_an_oversized_string_is_refused_without_being_parsed(monkeypatch) -> None:
    """Parsing time is quadratic in length, so the text is bounded before RDKit sees it."""

    def refuse(*args, **kwargs):
        raise AssertionError("an oversized string must not reach the parser")

    monkeypatch.setattr(Chem, "MolFromSmiles", refuse)
    huge = "C" * 200_000
    assert normalize_structure(huge) is None
    pool = _pool([huge])
    with pytest.warns(UserWarning, match="too large|no usable structure"):
        assert deduplicate(pool, drop_unparsable=True).empty
    with pytest.warns(UserWarning):
        assert pick_diverse(pool, 1).empty
    with pytest.warns(UserWarning):
        assert select_batch(pool, 1).empty


def test_a_long_cx_extension_is_not_mistaken_for_a_long_structure(monkeypatch) -> None:
    """Only the SMILES text before the first space counts towards the bound."""
    seen = []
    real = Chem.MolFromSmiles

    def spy(text, *args, **kwargs):
        seen.append(text)
        return real(text, *args, **kwargs)

    monkeypatch.setattr(Chem, "MolFromSmiles", spy)
    long_extension = "CCO |atomProp:0.note." + "x" * 60_000 + "|"
    normalize_structure(long_extension)
    assert seen == [long_extension]


# -- hemi-salts ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "hemi_salt",
    [
        "CCN.CCN.OC(=O)/C=C/C(=O)O",
        "CCN.CCN.OS(=O)(=O)O",
        "[NH3+]CC.[NH3+]CC.[O-]S(=O)(=O)[O-]",
        "CCN.CCN.CCN.Cl",
        "CC[NH3+].CCN.[Cl-]",
        "CCN.CC[NH3+].[Cl-]",
    ],
)
def test_a_hemi_salt_agrees_with_the_free_base(hemi_salt: str) -> None:
    """Two parents to one counter-ion reduce to the parent, not to parent.parent."""
    assert normalize_structure(hemi_salt) == normalize_structure("CCN") == "CCN"
    out = deduplicate(_pool(["CCN", hemi_salt, "CCN.Cl"]))
    assert len(out) == 1
    assert out[DUPLICATE_COUNT_COLUMN].tolist() == [3]


def test_hemi_salt_is_kept_when_salt_stripping_is_off() -> None:
    """With stripping off nothing is removed or collapsed."""
    assert (
        normalize_structure("CCN.CCN.OS(=O)(=O)O", strip_salts=False)
        == "CCN.CCN.O=S(=O)(O)O"
    )


def test_fragments_that_differ_are_never_collapsed() -> None:
    """Enantiomers, or two different compounds, are a real mixture."""
    assert "." in normalize_structure("C[C@H](N)C(=O)O.C[C@@H](N)C(=O)O")
    assert "." in normalize_structure("CCN.CCO")


# -- tautomer stereo handling ---------------------------------------------------------


def test_enol_geometries_stay_distinct_under_tautomer_canonicalization() -> None:
    """(E)- and (Z)-enols are different compounds and must not merge into one ketone."""
    for first, second in [
        ("C/C=C(\\O)C", "C/C=C(/O)C"),
        ("C/C(O)=N/C", "C/C(O)=N\\C"),
    ]:
        assert normalize_structure(
            first, canonical_tautomer=True
        ) != normalize_structure(second, canonical_tautomer=True)
        assert len(deduplicate(_pool([first, second]), canonical_tautomer=True)) == 2


@pytest.mark.parametrize(
    ("trans", "cis"),
    [
        ("C/C=N/O", "C/C=N\\O"),
        ("O/N=C/c1ccccn1", "O/N=C\\c1ccccn1"),
        ("C/C=C/C(C)=O", "C/C=C\\C(C)=O"),
    ],
)
def test_the_geometry_of_a_double_bond_that_can_tautomerize_is_kept(
    trans: str, cis: str
) -> None:
    """An oxime or an enone can move a hydrogen along its chain; its two geometries stay two compounds."""
    keys = [normalize_structure(s, canonical_tautomer=True) for s in (trans, cis)]
    assert keys[0] != keys[1]
    assert all("/" in key or "\\" in key for key in keys)
    assert len(deduplicate(_pool([trans, cis]), canonical_tautomer=True)) == 2


@pytest.mark.parametrize(
    ("keto", "enol"),
    [
        ("C[C@H](F)C(=O)C", "C[C@H](F)C(O)=C"),
        ("C[C@H](F)C(=O)NC", "C[C@H](F)C(O)=NC"),
    ],
)
def test_a_stereo_bearing_tautomer_pair_still_merges(keto: str, enol: str) -> None:
    """A stereocentre that survives tautomerization does not stop the merge."""
    assert normalize_structure(keto, canonical_tautomer=True) == normalize_structure(
        enol, canonical_tautomer=True
    )
    out = deduplicate(_pool([keto, enol]), canonical_tautomer=True)
    assert len(out) == 1
    assert out[DUPLICATE_COUNT_COLUMN].tolist() == [2]
    assert len(deduplicate(_pool([keto, enol]))) == 2


# -- deduplicate passes its normalization options on -------------------------------------


def test_deduplicate_forwards_canonical_tautomer() -> None:
    pool = _pool(["Oc1ccccn1", "O=c1cccc[nH]1"])
    merged = deduplicate(pool, canonical_tautomer=True)
    assert len(merged) == 1
    assert merged[DUPLICATE_COUNT_COLUMN].tolist() == [2]
    assert len(deduplicate(pool)) == 2


def test_deduplicate_forwards_strip_salts() -> None:
    pool = _pool(["CCN", "CCN.Cl"])
    assert len(deduplicate(pool)) == 1
    assert len(deduplicate(pool, strip_salts=False)) == 2


def test_deduplicate_forwards_neutralize() -> None:
    pool = _pool(["CC(=O)O", "CC(=O)[O-]"])
    assert len(deduplicate(pool)) == 1
    assert len(deduplicate(pool, neutralize=False)) == 2


# -- allocate_budget: the largest-remainder rule itself -----------------------------------


def test_leftover_slots_go_to_the_largest_remainders() -> None:
    """13 over 50/30/20 is 6.5 / 3.9 / 2.6: the two leftovers go to the .9 and the .6."""
    assert allocate_budget(13, {"a": 0.5, "b": 0.3, "c": 0.2}) == {
        "a": 6,
        "b": 4,
        "c": 3,
    }


@pytest.mark.parametrize("total", [1, 5, 7])
def test_allocation_ties_do_not_depend_on_the_order_shares_are_given(
    total: int,
) -> None:
    """Equal remainders are settled by name, never by dictionary order."""
    names = ["a", "b", "c"]
    forward = allocate_budget(total, dict.fromkeys(names, 1))
    backward = allocate_budget(total, dict.fromkeys(reversed(names), 1))
    assert forward == backward
    assert sum(forward.values()) == total


# -- select_batch: direction, anchor, seed and missing scores ---------------------------------


def test_lower_is_better_takes_the_lowest_scores() -> None:
    """The score share follows the direction of the score."""
    pool = _big_pool()
    out = select_batch(
        pool,
        5,
        score_column="score",
        higher_is_better=False,
        shares={"score": 1.0},
    )
    assert sorted(out["score"]) == sorted(pool["score"].nsmallest(5))


def test_a_row_with_no_score_is_never_chosen_by_score() -> None:
    """A missing score must not take a score slot, even when slots run short."""
    pool = _pool(
        ["CCO", "CCN", "CCC", "CCCC", "CCS", "CCCl"],
        score=[1.0, float("nan"), 2.0, float("nan"), 3.0, float("nan")],
    )
    out = select_batch(pool, 5, score_column="score", shares={"score": 1.0})
    by_score = out[out[SELECTED_BY_COLUMN] == "score"]
    assert by_score["score"].notna().all()
    assert len(by_score) == 3
    assert len(out) == 5


@pytest.mark.parametrize("higher_is_better", [True, False])
def test_best_scoring_compound_anchors_the_diversity_share_of_a_batch(
    higher_is_better: bool,
) -> None:
    """Through select_batch too, whatever the seed, in either direction."""
    pool = _varied_pool()
    best = "CCCC"
    pool["score"] = 1.0 if higher_is_better else 100.0
    pool.loc[pool["smiles"] == best, "score"] = 100.0 if higher_is_better else 1.0
    for seed in range(6):
        out = select_batch(
            pool,
            3,
            score_column="score",
            higher_is_better=higher_is_better,
            shares={"diversity": 1.0},
            seed=seed,
        )
        assert best in set(out["smiles"])


def test_seed_changes_the_diversity_share_of_a_batch() -> None:
    """Without a score to anchor on, the seed starts the diversity pick."""
    pool = _varied_pool()
    picks = {
        tuple(select_batch(pool, 3, shares={"diversity": 1.0}, seed=seed)["smiles"])
        for seed in range(8)
    }
    assert len(picks) > 1


# -- input order ------------------------------------------------------------------------


def test_deduplicate_returns_survivors_in_input_order_when_scores_reorder_them() -> (
    None
):
    """The best row of each group is chosen by score, but rows keep their input order."""
    pool = _pool(["CCN", "CCO", "OCC", "NCC"], score=[5.0, 1.0, 9.0, 1.0])
    out = deduplicate(pool, score_column="score")
    # OCC (row 2, score 9) beats CCO (row 1) and is ranked ahead of CCN (row 0,
    # score 5) by score, yet CCN still comes first in the output.
    assert out["smiles"].tolist() == ["CCN", "OCC"]
    assert out["score"].tolist() == [5.0, 9.0]


def test_pick_diverse_returns_rows_in_input_order() -> None:
    pool = _varied_pool()
    out = pick_diverse(pool.iloc[::-1], 5, score_column="score")
    assert list(out.index) == sorted(out.index, reverse=True)


def test_equal_structures_tie_by_their_spelling_not_their_position() -> None:
    """Two spellings of one structure with one score: the spelling decides, not the row."""
    for smiles in (["OCC", "CCO"], ["CCO", "OCC"]):
        out = select_batch(
            _pool(smiles, score=[1.0, 1.0], extra=["x", "y"]),
            1,
            score_column="score",
            shares={"score": 1.0},
        )
        assert out["smiles"].tolist() == ["CCO"]


# -- parameters are plumbed through, not left at their defaults -----------------------------------


def test_public_defaults_are_the_documented_ones() -> None:
    """The names and defaults users rely on are literal, not just whatever the constants say."""
    assert (STRUCTURE_KEY_COLUMN, DUPLICATE_COUNT_COLUMN, SOURCES_COLUMN) == (
        "structure_key",
        "duplicate_count",
        "sources",
    )
    assert SELECTED_BY_COLUMN == "selected_by"
    out = deduplicate(_pool(["CCO"]))
    assert {"structure_key", "duplicate_count", "sources"} <= set(out.columns)
    assert "selected_by" in select_batch(_pool(["CCO"]), 1).columns
    import inspect

    from deeporigin.utils import constants

    assert constants.CANDIDATE_MORGAN_RADIUS == 2
    assert constants.CANDIDATE_MORGAN_BITS == 2048
    assert constants.CANDIDATE_DEFAULT_SEED == 0xF00D
    assert inspect.signature(pick_diverse).parameters["seed"].default == 0xF00D
    assert inspect.signature(select_batch).parameters["seed"].default == 0xF00D
    assert inspect.signature(pick_diverse).parameters["radius"].default == 2
    assert inspect.signature(pick_diverse).parameters["n_bits"].default == 2048


def _renamed(pool: pd.DataFrame) -> pd.DataFrame:
    return pool.rename(columns={"smiles": "structure"})


def test_every_function_honours_a_custom_smiles_column() -> None:
    pool = _varied_pool()
    renamed = _renamed(pool)
    assert (
        pick_diverse(renamed, 4, smiles_column="structure", score_column="score")[
            "structure"
        ].tolist()
        == pick_diverse(pool, 4, score_column="score")["smiles"].tolist()
    )
    assert (
        select_batch(
            renamed,
            6,
            smiles_column="structure",
            score_column="score",
            group_column="grp",
        )["structure"].tolist()
        == select_batch(pool, 6, score_column="score", group_column="grp")[
            "smiles"
        ].tolist()
    )
    dups = _renamed(_pool(["CCO", "OCC", "CCN"]))
    assert len(deduplicate(dups, smiles_column="structure")) == 2
    # With drop_unparsable off the parse still has to read the named column.
    kept = select_batch(renamed, 6, smiles_column="structure", drop_unparsable=False)
    assert len(kept) == 6


def test_custom_source_and_strategy_columns_are_honoured() -> None:
    frames = {
        "one": _pool(["CCO"]).rename(columns={}),
        "two": _pool(["OCC"]),
    }
    merged = merge_candidates(frames, source_column="origin")
    assert "origin" in merged.columns
    assert "source" not in merged.columns
    out = deduplicate(merged, source_column="origin")
    assert out[SOURCES_COLUMN].tolist() == [["one", "two"]]
    # The default name would not find these sources.
    assert deduplicate(merged)[SOURCES_COLUMN].tolist() == [[]]

    chosen = select_batch(_varied_pool(), 4, strategy_column="why")
    assert "why" in chosen.columns
    assert SELECTED_BY_COLUMN not in chosen.columns


def test_fingerprint_radius_and_size_change_the_pick() -> None:
    """radius and n_bits each reach the fingerprint rather than being ignored.

    Each is varied on its own, on a pool and count found to be sensitive to it.
    """
    pool = _varied_pool()

    def smiles(count: int, **kwargs) -> list[str]:
        return pick_diverse(pool, count, seed=0, **kwargs)["smiles"].tolist()

    assert smiles(7, radius=0) != smiles(7)
    assert smiles(6, radius=1) != smiles(6)
    assert smiles(3, n_bits=16) != smiles(3)


# -- merge sources, repeated labels and the reason column ---------------------


def test_merge_names_a_source_whose_structure_column_differs() -> None:
    """A LigandSet-shaped frame (``SMILES``) next to a ``smiles`` one is refused.

    Without the check the two halves land in different columns and every row of
    one of them is later excluded as having no structure.
    """
    mine = pd.DataFrame({"id": ["a", "b"], "SMILES": ["CCO", "CCN"]})
    search = _pool(["CCCC", "CCCl"], score=[0.9, 0.8])

    with pytest.raises(KeyError, match=r"'my_ligands'.*'smiles'.*SMILES"):
        merge_candidates({"my_ligands": mine, "search": search}, smiles_column="smiles")
    with pytest.raises(KeyError, match="frame 0"):
        merge_candidates([mine, search], smiles_column="smiles")

    renamed = mine.rename(columns={"SMILES": "smiles"})
    pool = merge_candidates(
        {"my_ligands": renamed, "search": search}, smiles_column="smiles"
    )
    assert len(deduplicate(pool, score_column="score")) == 4


def test_merge_with_an_empty_source_keeps_dtypes_and_raises_no_warning() -> None:
    """A header-only frame, as read_csv gives for no hits, changes nothing."""
    hits = pd.DataFrame({"smiles": [_ASPIRIN, _CAFFEINE], "score": [0.5, 0.6]})
    hits["n"] = [1, 2]
    nothing = pd.DataFrame(columns=["smiles", "score", "n", "extra"])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for frames in ({"a": hits, "b": nothing}, {"b": nothing, "a": hits}):
            merged = merge_candidates(frames)
            assert merged["score"].dtype == "float64"
            assert merged["n"].dtype == "int64"
            assert merged["smiles"].tolist() == hits["smiles"].tolist()
            assert merged["source"].tolist() == ["a", "a"]
            assert "extra" in merged.columns

        both_empty = merge_candidates({"a": nothing, "b": nothing.iloc[:0]})
    assert both_empty.empty
    assert list(both_empty.columns) == ["smiles", "score", "n", "extra", "source"]


@pytest.mark.parametrize(
    "call",
    [
        lambda df: deduplicate(df),
        lambda df: select_batch(df, 3, score_column="score"),
        lambda df: pick_diverse(df, 3),
        lambda df: filter_by_properties(
            df, [PropertyFilter("smiles", minimum=0)], on_missing="drop"
        ),
    ],
)
def test_a_duplicated_column_label_is_refused_by_name(call) -> None:
    """Two columns called ``smiles`` are an error about the label, not the chemistry."""
    base = _pool([_ASPIRIN, _CAFFEINE, _BENZENE, _TOLUENE], score=[1, 2, 3, 4])
    dup = pd.concat([base, base[["smiles"]]], axis=1)
    with pytest.raises(ValueError, match=r"\['smiles'\] appear more than once"):
        call(dup)


def test_a_duplicated_score_label_is_refused_by_name() -> None:
    base = _pool([_ASPIRIN, _CAFFEINE, _BENZENE], score=[1.0, 2.0, 3.0])
    dup = pd.concat([base, base[["score"]]], axis=1)
    with pytest.raises(ValueError, match=r"\['score'\] appear more than once"):
        select_batch(dup, 2, score_column="score")
    with pytest.raises(ValueError, match=r"\['score'\] appear more than once"):
        filter_by_properties(
            dup, [PropertyFilter("score", minimum=1)], on_missing="drop"
        )


def test_a_duplicated_unrelated_label_is_not_an_error() -> None:
    """Only the columns the call actually uses have to be unique."""
    base = _pool([_ASPIRIN, _CAFFEINE, _BENZENE], other=[1.0, 2.0, 3.0])
    dup = pd.concat([base, base[["other"]]], axis=1)
    assert len(select_batch(dup, 2)) == 2


@pytest.mark.parametrize("reason_column", ["smiles", "source"])
def test_reason_column_does_not_overwrite_an_existing_column(reason_column) -> None:
    df = _pool(["CCO", "CCN", "CCC"], mw=[46.0, 45.0, 200.0])
    df["source"] = ["search", "gen", "search"]
    original = df.copy()

    with pytest.raises(ValueError, match=f"'{reason_column}' is already a column"):
        filter_by_properties(
            df,
            [PropertyFilter("mw", maximum=100)],
            on_missing="drop",
            reason_column=reason_column,
        )
    pd.testing.assert_frame_equal(df, original)


# -- merge edge cases, score validation, atom maps ----------------------------


def test_merge_accepts_a_duplicated_label_the_pipeline_does_not_use() -> None:
    """The policy that only the columns a call uses must be unique holds for merge."""
    base = _pool([_ASPIRIN, _CAFFEINE], other=[1, 2])
    dup = pd.concat([base, base[["other"]]], axis=1)

    for frames in ({"a": dup}, [dup], {"a": dup, "b": dup}):
        merged = merge_candidates(frames)
        assert list(merged.columns[:3]) == ["smiles", "other", "other"]
        assert merged["smiles"].tolist() == base["smiles"].tolist() * len(frames)
    assert len(deduplicate(merge_candidates({"a": dup, "b": dup}))) == 2


def test_merge_refuses_a_duplicated_label_across_different_columns_by_name() -> None:
    """Differing columns cannot be matched up through a repeated label."""
    base = _pool([_ASPIRIN, _CAFFEINE], other=[1, 2])
    dup = pd.concat([base, base[["other"]]], axis=1)
    plain = _pool([_BENZENE])
    with pytest.raises(ValueError, match=r"\['other'\]"):
        merge_candidates({"a": dup, "b": plain})


def test_merge_with_smiles_column_accepts_an_empty_ligand_set() -> None:
    """The documented recipe works when nothing has been found yet."""
    nothing = LigandSet(ligands=[]).to_dataframe()
    hits = _pool([_ASPIRIN, _CAFFEINE], score=[0.5, 0.6])

    merged = merge_candidates({"own": nothing, "search": hits}, smiles_column="smiles")
    assert merged["smiles"].tolist() == hits["smiles"].tolist()

    header_only = pd.DataFrame({"SMILES": []})
    merged = merge_candidates(
        {"own": header_only, "search": hits}, smiles_column="smiles"
    )
    assert len(merged) == 2


def test_merge_smiles_column_error_does_not_blame_the_added_source_column() -> None:
    """A populated source without the column names what it really has."""
    wrong = pd.DataFrame({"SMILES": [_ASPIRIN]})
    with pytest.raises(KeyError) as error:
        merge_candidates({"own": wrong}, smiles_column="smiles")
    assert "['SMILES']" in str(error.value)
    assert "'source'" not in str(error.value)


def test_merge_treats_an_all_null_column_as_missing_in_that_source() -> None:
    """A source with no scores must not turn the numeric score into object."""
    hits = _pool([_ASPIRIN, _CAFFEINE], score=[1.0, 2.0])
    nothing_scored = _pool([_BENZENE, _TOLUENE], score=[None, None])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for frames in (
            {"a": hits, "b": nothing_scored},
            {"b": nothing_scored, "a": hits},
        ):
            merged = merge_candidates(frames)
            assert merged["score"].dtype == "float64"
            assert merged["score"].isna().sum() == 2
    only_null = merge_candidates({"b": nothing_scored})
    assert only_null["score"].isna().all()


@pytest.mark.parametrize(
    "call",
    [
        lambda df: deduplicate(df, score_column="label"),
        lambda df: pick_diverse(df, 2, score_column="label"),
        lambda df: select_batch(df, 3, score_column="label"),
    ],
)
def test_a_non_numeric_score_column_is_refused(call) -> None:
    """A wrong-but-existing column must not silently switch scoring off."""
    df = _pool([_ASPIRIN, _CAFFEINE, _BENZENE, _TOLUENE], label=list("abcd"))
    with pytest.raises(TypeError, match="'label' is not numeric"):
        call(df)


@pytest.mark.parametrize(
    "call",
    [
        lambda df, col: deduplicate(df, score_column=col),
        lambda df, col: pick_diverse(df, 2, score_column=col),
        lambda df, col: select_batch(df, 3, score_column=col),
    ],
)
def test_a_partly_numeric_or_empty_score_column_warns(call) -> None:
    df = _pool([_ASPIRIN, _CAFFEINE, _BENZENE, _TOLUENE], mixed=[1, "x", 3, 4])
    df["blank"] = [None, None, None, None]
    with pytest.warns(UserWarning, match="1 of 4 values.*'mixed'"):
        call(df, "mixed")
    with pytest.warns(UserWarning, match="no row has a value.*'blank'"):
        call(df, "blank")


def test_a_numeric_score_with_some_nulls_does_not_warn() -> None:
    df = _pool([_ASPIRIN, _CAFFEINE, _BENZENE, _TOLUENE], score=[1.0, None, 3.0, 4.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        deduplicate(df, score_column="score")
        pick_diverse(df, 2, score_column="score")
        select_batch(df, 3, score_column="score")
        deduplicate(df.iloc[:0], score_column="score")


def test_atom_map_numbers_do_not_keep_one_compound_apart() -> None:
    """Reaction-based enumeration writes atom maps; they are not identity."""
    assert (
        normalize_structure("[CH3:1][CH2:2]O")
        == normalize_structure("[CH3:5][CH2:3]O")
        == "CCO"
    )
    out = deduplicate(_pool(["CCO", "[CH3:1][CH2:2]O", "[CH3:5][CH2:3]O"]))
    assert len(out) == 1
    assert out[DUPLICATE_COUNT_COLUMN].tolist() == [3]


def test_dummy_atom_attachment_numbers_are_kept() -> None:
    """On a dummy atom the number names an attachment point, so it stays."""
    assert normalize_structure("[*:1]CCO") != normalize_structure("[*:2]CCO")
    assert normalize_structure("[*:1]CCO") != normalize_structure("*CCO")


def test_a_half_neutralized_hemi_salt_agrees_with_the_free_acid() -> None:
    """Neutralizing makes the two parent copies identical, so they collapse."""
    assert normalize_structure("CC(=O)[O-].CC(=O)O.[Na+]") == "CC(=O)O"
    out = deduplicate(_pool(["CCN", "CCN.CCN.Cl", "CC[NH3+].CCN.[Cl-]"]))
    assert len(out) == 1


def test_the_seed_has_no_effect_once_a_score_anchors_the_pick() -> None:
    """What the docs say: a score fixes the first pick, so seeds cannot differ."""
    smiles = ["C" * n + "O" for n in range(1, 13)] + ["CCS", "CCCl", "CCBr", "CCF"]
    df = _pool(smiles, score=range(len(smiles)))
    anchored = {
        tuple(pick_diverse(df, 5, score_column="score", seed=s).index)
        for s in range(12)
    }
    free = {tuple(pick_diverse(df, 5, seed=s).index) for s in range(12)}
    assert len(anchored) == 1
    assert len(free) > 1


# -- pinned behaviours: normalization -----------------------------------------


def test_cleanup_merges_two_spellings_of_a_sulfoxide() -> None:
    """RDKit's cleanup rewrites S=O as S+-O-, so both spellings share one key."""
    assert normalize_structure("CS(C)=O") == "C[S+](C)[O-]"
    assert normalize_structure("C[S+](C)[O-]") == "C[S+](C)[O-]"
    assert len(deduplicate(_pool(["CS(C)=O", "C[S+](C)[O-]"]))) == 1


def test_hemi_salt_collapses_after_stripping_even_without_neutralizing() -> None:
    """Removing the counter-ion leaves two identical parents, which become one."""
    assert normalize_structure("CCN.CCN.Cl", neutralize=False) == "CCN"


def test_identical_fragments_are_left_alone_when_salts_are_not_stripped() -> None:
    """Collapsing copies is part of salt stripping; off means off, charges or not."""
    assert normalize_structure("CCN.CCN", strip_salts=False) == "CCN.CCN"
    assert (
        normalize_structure("CCN.CCN.OS(=O)(=O)O", strip_salts=False)
        == "CCN.CCN.O=S(=O)(O)O"
    )


def test_two_enhanced_stereo_groups_are_kept_as_written() -> None:
    """Collapsing the copies would lose a stereo group, so the molecule is left."""
    written = "C[C@H](N)C(=O)O.C[C@H](N)C(=O)O |&1:1,&2:7|"
    assert normalize_structure(written) == written


# -- pinned behaviours: filter_by_properties ----------------------------------


def test_property_filter_describes_each_kind_of_window() -> None:
    assert PropertyFilter("mw", 10, 500).describe() == "10 <= mw <= 500"
    assert PropertyFilter("mw", minimum=10).describe() == "mw >= 10"
    assert PropertyFilter("mw", maximum=500).describe() == "mw <= 500"


def test_the_reason_column_gives_the_exact_text_of_every_failure() -> None:
    df = pd.DataFrame({"mw": [100.0, 5.0, 600.0, None]})
    out = filter_by_properties(
        df,
        [PropertyFilter("mw", 10, 500), PropertyFilter("mw", maximum=50)],
        on_missing="drop",
        reason_column="why",
    )
    assert out["why"].tolist() == [
        "failed mw <= 50",
        "failed 10 <= mw <= 500",
        "failed 10 <= mw <= 500; failed mw <= 50",
        "missing mw; missing mw",
    ]


def test_the_reason_column_leaves_the_input_frame_unchanged() -> None:
    df = pd.DataFrame({"mw": [100.0, 600.0]}, index=[4, 2])
    before = df.copy()
    out = filter_by_properties(
        df, [PropertyFilter("mw", maximum=500)], on_missing="drop", reason_column="why"
    )
    assert out.index.tolist() == [4, 2]
    assert list(df.columns) == ["mw"]
    pd.testing.assert_frame_equal(df, before)


def test_a_non_numeric_filter_column_is_a_type_error_not_a_silent_drop() -> None:
    """Coercing text to NaN would make on_missing='drop' empty the whole pool."""
    df = pd.DataFrame({"tag": ["a", "b", "c"]})
    for policy in ("drop", "keep", "error"):
        with pytest.raises(TypeError, match="'tag' is not numeric"):
            filter_by_properties(
                df, [PropertyFilter("tag", maximum=1)], on_missing=policy
            )


def test_a_negative_max_failures_is_rejected() -> None:
    df = pd.DataFrame({"mw": [1.0]})
    with pytest.raises(ValueError, match="max_failures must not be negative"):
        filter_by_properties(
            df, [PropertyFilter("mw", maximum=5)], on_missing="drop", max_failures=-1
        )


def test_a_nan_bound_is_rejected_on_either_side() -> None:
    with pytest.raises(ValueError, match="NaN minimum"):
        PropertyFilter("mw", minimum=float("nan"))
    with pytest.raises(ValueError, match="NaN maximum"):
        PropertyFilter("mw", maximum=float("nan"))


def test_equal_bounds_are_a_valid_window_of_one_value() -> None:
    df = pd.DataFrame({"mw": [2.0, 3.0, 4.0]})
    window = PropertyFilter("mw", 3, 3)
    assert window.describe() == "3 <= mw <= 3"
    out = filter_by_properties(df, [window], on_missing="drop")
    assert out["mw"].tolist() == [3.0]


@pytest.mark.parametrize("dtype", ["Int64", "Float64"])
def test_nullable_columns_with_na_follow_the_missing_policy(dtype: str) -> None:
    df = pd.DataFrame({"mw": pd.array([5, None, 100], dtype=dtype)})
    window = [PropertyFilter("mw", 1, 10)]
    dropped = filter_by_properties(df, window, on_missing="drop")
    assert dropped["mw"].tolist() == [5]
    kept = filter_by_properties(df, window, on_missing="keep")
    assert kept["mw"].tolist()[0] == 5
    assert len(kept) == 2 and kept["mw"].isna().sum() == 1
    with pytest.raises(ValueError, match="'mw' is missing"):
        filter_by_properties(df, window, on_missing="error")


# -- pinned behaviours: merge_candidates and deduplicate ----------------------


def test_merge_leaves_its_inputs_unchanged() -> None:
    first = _pool(["CCO", "CCN"], score=[1.0, 2.0])
    second = _pool(["CCC"], extra=[None])
    snapshots = (first.copy(), second.copy())
    merge_candidates({"a": first, "b": second})
    pd.testing.assert_frame_equal(first, snapshots[0])
    pd.testing.assert_frame_equal(second, snapshots[1])


def test_merge_leaves_its_inputs_unchanged_with_a_repeated_label() -> None:
    first = pd.DataFrame([["CCO", 1.0, 2.0]], columns=["smiles", "score", "score"])
    second = first.copy()
    merged = merge_candidates({"a": first, "b": second})
    assert merged.index.tolist() == [0, 1]
    assert list(first.columns) == ["smiles", "score", "score"]
    assert "source" not in first.columns and "source" not in second.columns


def test_merge_gives_a_fresh_index_on_every_path() -> None:
    first = _pool(["CCO", "CCN"]).set_axis([5, 3])
    second = _pool(["CCC"]).set_axis([5])
    assert merge_candidates({"a": first, "b": second}).index.tolist() == [0, 1, 2]
    assert merge_candidates({"a": first.iloc[:0], "b": second.iloc[:0]}).index.empty
    repeated_a = pd.DataFrame(
        [["CCO", 1.0, 2.0]], columns=["smiles", "s", "s"], index=[8]
    )
    repeated_b = pd.DataFrame(
        [["CCN", 3.0, 4.0]], columns=["smiles", "s", "s"], index=[8]
    )
    merged = merge_candidates([repeated_a, repeated_b])
    assert merged.index.tolist() == [0, 1]


def test_an_all_null_column_in_every_source_keeps_its_dtype() -> None:
    """Such a column is not cast: it comes out as it went in."""
    as_objects = merge_candidates([_pool(["CCO"], v=[None]), _pool(["CCN"], v=[None])])
    assert as_objects["v"].dtype == object
    as_floats = merge_candidates(
        [_pool(["CCO"], v=[float("nan")]), _pool(["CCN"], v=[float("nan")])]
    )
    assert as_floats["v"].dtype == "float64"
    assert as_objects["v"].isna().all() and as_floats["v"].isna().all()


def test_deduplicate_resets_the_index_whatever_it_was() -> None:
    df = _pool(["CCO", "OCC", "CCN", "CCC"]).set_axis([7, 7, 2, "x"])
    out = deduplicate(df)
    assert out.index.tolist() == [0, 1, 2]
    assert out["smiles"].tolist() == ["CCO", "CCN", "CCC"]


def test_duplicate_count_is_a_whole_number_column() -> None:
    out = deduplicate(_pool(["CCO", "OCC", "CCN"]))
    assert out[DUPLICATE_COUNT_COLUMN].dtype == "int64"
    carried = deduplicate(_pool(["CCO"], duplicate_count=[2.0]))
    assert carried[DUPLICATE_COUNT_COLUMN].dtype == "int64"
    assert carried[DUPLICATE_COUNT_COLUMN].tolist() == [2]
    for bad in (1.5, 0, -2):
        with pytest.raises(ValueError, match="not whole numbers of at least 1"):
            deduplicate(_pool(["CCO"], duplicate_count=[bad]))


def _warning_site(call) -> tuple[str, int]:
    """Return the file and line a single warning raised by ``call`` points at."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call()
    assert len(caught) == 1
    return caught[0].filename, caught[0].lineno


def test_warnings_point_at_the_line_that_made_the_call() -> None:
    """Not this module, a wrapper, or the frame above the caller.

    Each call below is on one line of its own lambda, so the line a warning
    names is the lambda's first line; one frame too high would name the line
    that invoked the lambda instead.
    """
    excluded = _pool(["CCO", "not a smiles"], score=[1.0, 2.0])
    mixed = _pool(["CCO", "CCN"], score=[1.0, "x"])
    unscored = _pool(["CCO", "CCN"], score=[None, None])
    carried = _pool(["CCO", "CCN"])
    carried[STRUCTURE_KEY_COLUMN] = ["LIG-1", "LIG-2"]
    calls = [
        lambda: deduplicate(excluded),
        lambda: select_batch(excluded, 1),
        lambda: pick_diverse(excluded, 1),
        lambda: deduplicate(mixed, score_column="score"),
        lambda: select_batch(mixed, 1, score_column="score"),
        lambda: pick_diverse(mixed, 1, score_column="score"),
        lambda: deduplicate(unscored, score_column="score"),
        lambda: select_batch(unscored, 1, score_column="score"),
        lambda: pick_diverse(unscored, 1, score_column="score"),
        lambda: deduplicate(carried),
    ]
    for call in calls:
        assert _warning_site(call) == (__file__, call.__code__.co_firstlineno)


def test_a_repeated_score_label_is_refused_by_every_function() -> None:
    doubled = pd.DataFrame(
        [["CCO", 1.0, 2.0], ["CCN", 3.0, 4.0]], columns=["smiles", "s", "s"]
    )
    with pytest.raises(ValueError, match=r"\['s'\] appear more than once"):
        deduplicate(doubled, score_column="s")
    with pytest.raises(ValueError, match=r"\['s'\] appear more than once"):
        pick_diverse(doubled, 1, score_column="s")
    with pytest.raises(ValueError, match=r"\['s'\] appear more than once"):
        select_batch(doubled, 1, score_column="s")


def test_a_repeated_label_of_another_type_is_not_mistaken_for_a_named_column() -> None:
    """The integer label 1 and the column named "1" are different labels."""
    frame = pd.DataFrame(
        [["CCO", 5, 6, 1.0], ["CCN", 7, 8, 2.0]], columns=["smiles", 1, 1, "1"]
    )
    assert deduplicate(frame, score_column="1")["smiles"].tolist() == ["CCO", "CCN"]
    assert pick_diverse(frame, 1, score_column="1")["smiles"].tolist() == ["CCN"]
    assert select_batch(frame, 1, score_column="1")["smiles"].tolist() == ["CCN"]

    # A label that really is repeated is still refused, and named as written.
    twice = pd.DataFrame([["CCO", 1.0, 2.0, 3]], columns=["smiles", "1", "1", 1])
    with pytest.raises(ValueError, match=r"\['1'\] appear more than once"):
        deduplicate(twice, score_column="1")


def test_a_non_string_source_is_an_error_not_a_lost_source() -> None:
    for values in ([1, 2, 1], [b"a", b"b", b"a"]):
        df = _pool(["CCO", "OCC", "CCN"], source=values)
        with pytest.raises(TypeError, match="'source' holds .* values"):
            deduplicate(df)


def test_null_sources_are_fine_and_record_nothing() -> None:
    df = _pool(["CCO", "OCC", "CCN"], source=["a", None, float("nan")])
    out = deduplicate(df)
    assert out[SOURCES_COLUMN].tolist() == [["a"], []]


@pytest.mark.parametrize(
    "label", ["source", DUPLICATE_COUNT_COLUMN, SOURCES_COLUMN, STRUCTURE_KEY_COLUMN]
)
def test_a_repeated_bookkeeping_label_is_a_named_error(label: str) -> None:
    """Not a raw pandas error from deep inside: the same message as for a score."""
    doubled = pd.concat(
        [
            _pool(["CCO", "OCC", "CCN"], **{label: [1, 1, 1]}),
            pd.DataFrame({label: [1, 1, 1]}),
        ],
        axis=1,
    )
    with pytest.raises(ValueError, match=rf"\['{label}'\] appear more than once"):
        deduplicate(doubled)


# -- pinned behaviours: pick_diverse and select_batch -------------------------


def test_pick_diverse_returns_input_order_when_count_covers_the_pool() -> None:
    """Rows are processed in structure order but come back as they arrived."""
    df = _pool(["CCO", "c1ccccc1", "CCN"]).set_axis([3, 1, 2])
    assert pick_diverse(df, 3).index.tolist() == [3, 1, 2]
    assert pick_diverse(df, 10).index.tolist() == [3, 1, 2]


def test_select_batch_checks_its_columns_even_when_the_budget_covers_the_pool() -> None:
    df = _pool(["CCO", "CCN", "CCC"])
    with pytest.raises(KeyError, match="typo"):
        select_batch(df, 10, group_column="typo")
    with pytest.raises(KeyError, match="typo"):
        select_batch(df, 10, score_column="typo")


def test_keeping_unparsable_rows_means_no_exclusion_warning() -> None:
    df = _pool(["CCO", "not a smiles", "CCN"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = select_batch(df, 5, drop_unparsable=False)
    assert out.index.tolist() == [0, 1, 2]


def test_unparsable_rows_that_are_kept_fill_last_in_row_order() -> None:
    df = _pool(["CCO", "bad one", "CCN", "bad two", "CCC"])
    out = select_batch(df, 4, drop_unparsable=False)
    assert out.index.tolist() == [0, 1, 2, 4]
    assert out.loc[1, SELECTED_BY_COLUMN] == "fill"
    assert set(out[SELECTED_BY_COLUMN]) - {"fill"} <= {"diversity", "score", "coverage"}


@pytest.mark.parametrize("higher_is_better", [True, False])
def test_equal_anchor_scores_go_to_the_first_structure_in_canonical_order(
    higher_is_better: bool,
) -> None:
    smiles = ["CCO", "CCN", "CCC", "c1ccccc1", "CCCl"]
    df = _pool(smiles, score=[1.0] * len(smiles))
    picked = pick_diverse(
        df, 1, score_column="score", higher_is_better=higher_is_better
    )
    assert picked["smiles"].tolist() == ["CCC"]


# -- filter_by_properties: a missing value under "drop" is one failure --------


def test_a_missing_value_under_drop_is_one_failure_that_max_failures_can_absorb() -> (
    None
):
    """``max_failures`` counts a missing value like a value outside its window.

    So tolerance for one failure also forgives one missing value; leaving it at
    0 is how to drop every compound with a missing value.
    """
    df = pd.DataFrame({"mw": [100.0, None, 900.0], "logp": [1.0, 1.0, 1.0]})
    windows = [PropertyFilter("mw", maximum=500), PropertyFilter("logp", maximum=5)]

    strict = filter_by_properties(df, windows, on_missing="drop")
    assert strict.index.tolist() == [0]

    tolerant = filter_by_properties(df, windows, on_missing="drop", max_failures=1)
    assert tolerant.index.tolist() == [0, 1, 2]

    # Under "keep" a missing value is ignored, not counted, so only the real
    # failure in the last row is what max_failures forgives.
    kept = filter_by_properties(df, windows, on_missing="keep")
    assert kept.index.tolist() == [0, 1]


# -- select_batch: coverage and diversity ------------------------------------

#: Thirty structurally unrelated compounds, so the fingerprint settings matter.
_MIXED_COMPOUNDS = [
    "CC(=O)Nc1ccc(O)cc1",
    "CC(=O)Oc1ccccc1C(=O)O",
    "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "c1ccc2c(c1)ccc1ccccc12",
    "OC(=O)c1ccccc1O",
    "CCN(CC)CCNC(=O)c1ccc(N)cc1",
    "COc1ccc2[nH]cc(CCNC(C)=O)c2c1",
    "CC(C)NCC(O)COc1cccc2ccccc12",
    "Clc1ccc(cc1)C(c1ccccc1)N1CCNCC1",
    "O=C(O)CCCCC1CCSS1",
    "CCCCCCCCCC(=O)O",
    "NC(=O)c1cccnc1",
    "C1CCC(CC1)NC(=O)N",
    "FC(F)(F)c1cc(ccc1)N",
    "CC1=CC(=O)C=CC1=O",
    "c1ccncc1",
    "OCC1OC(O)C(O)C(O)C1O",
    "CC(N)Cc1ccccc1",
    "COC(=O)c1ccccc1",
    "CCOC(=O)CC(=O)OCC",
    "Cn1cnc2c1c(=O)[nH]c(=O)n2C",
    "O=C1NC(=O)c2ccccc12",
    "c1ccc(cc1)S(N)(=O)=O",
    "CC(C)(C)c1ccc(O)cc1",
    "NCCc1c[nH]c2ccc(O)cc12",
    "CC(=O)NC1=CC=C(C=C1)O",
    "BrC1=CC=CC=C1",
    "ClCCCl",
    "C1=CC=C(C=C1)C(=O)N",
]


def test_coverage_takes_the_best_remaining_compound_of_each_group() -> None:
    """The member taken from a group is its best, and the order is best group first."""
    df = pd.DataFrame(
        {
            "smiles": ["CCO", "CCN", "CCC"],
            "score": [0.1, 0.9, 0.5],
            "group": ["a", "a", "b"],
        }
    )
    out = select_batch(
        df,
        2,
        score_column="score",
        group_column="group",
        shares={"coverage": 1.0},
    )
    assert sorted(out["smiles"]) == ["CCC", "CCN"]
    assert set(out[SELECTED_BY_COLUMN]) == {"coverage"}


def test_diversity_uses_the_default_fingerprint_settings() -> None:
    """The batch's diversity share is the pick at radius 2 and 2048 bits."""
    df = _pool(_MIXED_COMPOUNDS)
    expected = pick_diverse(df, 6, seed=0, radius=2, n_bits=2048).index
    out = select_batch(df, 6, shares={"diversity": 1.0}, seed=0)
    assert out.index.tolist() == sorted(expected)

    # The pool is chosen so that these settings really do change the pick.
    for settings in ({"radius": 3}, {"n_bits": 1024}):
        other = pick_diverse(df, 6, seed=0, **settings).index
        assert sorted(other) != sorted(expected), settings


def test_a_score_tie_is_broken_by_canonical_smiles_not_by_spelling() -> None:
    """Two enantiomers written so raw-string order is the reverse of canonical order."""
    df = _pool(["C[C@@H](O)N", "C[C@H](O)N"], score=[1.0, 1.0])
    out = select_batch(df, 1, score_column="score", shares={"score": 1.0})
    assert out["smiles"].tolist() == ["C[C@H](O)N"]


# -- eligibility at the limits -----------------------------------------------


def test_the_smiles_length_cap_is_inclusive() -> None:
    """Text of exactly the cap is parsed; one more character is refused."""
    unit = "C([H])([H])"
    repeats = CANDIDATE_MAX_SMILES_CHARS // len(unit)
    filler = CANDIDATE_MAX_SMILES_CHARS - repeats * len(unit)
    at_the_cap = unit * repeats + "C" * filler
    assert len(at_the_cap) == CANDIDATE_MAX_SMILES_CHARS
    # Within the atom cap, so only the length rule is in play.
    assert repeats + filler <= CANDIDATE_MAX_ATOMS

    assert normalize_structure(at_the_cap) is not None
    assert normalize_structure(at_the_cap + "C") is None


def test_the_character_cap_and_the_atom_cap_are_separate_rules() -> None:
    """Explicit hydrogens make a short chain long to write, not large to hold."""
    wordy = "C([H])([H])" * (CANDIDATE_MAX_ATOMS - 5) + "C"
    assert len(wordy) > CANDIDATE_MAX_SMILES_CHARS
    assert Chem.MolFromSmiles(wordy).GetNumAtoms() <= CANDIDATE_MAX_ATOMS
    assert normalize_structure(wordy) is None


def test_a_structure_with_no_carbon_is_excluded_unless_it_is_allowed() -> None:
    """Water and a bare ion take no slot by default, but can be kept."""
    for bare in ("O", "[Na+]"):
        assert normalize_structure(bare) is None
    assert normalize_structure("O", require_carbon=False) == "O"

    rows = _pool(["CCO", "O", "[Na+]"])
    with pytest.warns(UserWarning, match="2 of 3 rows.*without carbon"):
        assert deduplicate(rows)["smiles"].tolist() == ["CCO"]
    assert len(deduplicate(rows, require_carbon=False)) == 3


def test_a_structure_that_parses_but_fails_cleanup_is_unusable_to_deduplicate() -> None:
    """RDKit parses this, then rejects it as a valence error during cleanup."""
    parses_only = "[NH4+]\\[Ru]"
    assert Chem.MolFromSmiles(parses_only) is not None
    assert normalize_structure(parses_only) is None

    with pytest.warns(UserWarning, match="1 of 2 rows"):
        out = deduplicate(_pool(["CCO", parses_only]))
    assert out["smiles"].tolist() == ["CCO"]


# -- details of provenance, errors and immutability ---------------------------


def test_a_sources_column_of_numpy_arrays_is_accumulated() -> None:
    df = _pool(
        ["CCO", "CCO"],
        sources=[np.array(["a", "b"]), np.array(["c"])],
    )
    assert deduplicate(df)[SOURCES_COLUMN].tolist() == [["a", "b", "c"]]


def test_the_sources_of_a_compound_are_listed_in_sorted_order() -> None:
    """Set order depends on the hash seed, so many names make an accident negligible."""
    names = [f"source-{letter}" for letter in "zyxwvutsrqponmlkjihgfedcba"]
    out = deduplicate(_pool(["CCO"] * len(names), source=names))
    assert out[SOURCES_COLUMN].tolist() == [sorted(names)]


def test_every_missing_column_is_named_at_once() -> None:
    with pytest.raises(KeyError) as raised:
        select_batch(
            _pool(["CCO"]), 1, score_column="no_score", group_column="no_group"
        )
    message = str(raised.value)
    assert "no_score" in message
    assert "no_group" in message


def test_a_negative_budget_is_rejected_even_for_an_empty_pool() -> None:
    with pytest.raises(ValueError, match="budget must not be negative"):
        select_batch(pd.DataFrame({"smiles": []}), -1)


def test_a_property_filter_cannot_be_changed_after_it_is_made() -> None:
    window = PropertyFilter("mw", maximum=500)
    with pytest.raises(dataclasses.FrozenInstanceError):
        window.maximum = 600


# -- numbers that are finite one at a time but not together ------------------


def test_shares_whose_sum_overflows_are_a_named_error() -> None:
    """1e308 + 1e308 is infinite, and the error says so rather than naming NaN."""
    huge = {"score": 1e308, "diversity": 1e308}
    with pytest.raises(ValueError, match="shares must be finite.*sum overflows"):
        allocate_budget(100, huge)
    with pytest.raises(ValueError, match="shares must be finite.*sum overflows"):
        select_batch(_pool(["CCO", "CCN", "CCC"]), 2, shares=huge)

    # Large but summable shares are still fine.
    assert allocate_budget(100, {"score": 1e300, "diversity": 1e300}) == {
        "score": 50,
        "diversity": 50,
    }


@pytest.mark.parametrize("rows", [["CCO", "CCN"], ["CCO", "CCO"]])
def test_an_infinite_duplicate_count_is_rejected(rows: list[str]) -> None:
    """Infinity is not a whole number; it must not wrap or overflow in the cast."""
    df = _pool(rows, duplicate_count=[float("inf"), 2.0])
    with pytest.raises(ValueError, match="not whole numbers of at least 1"):
        deduplicate(df)


@pytest.mark.parametrize(
    ("call", "named"),
    [
        (lambda pool: allocate_budget(True, {"score": 1.0}), "total"),
        (
            lambda pool: allocate_budget(10, {"score": True, "diversity": False}),
            "share 'score'",
        ),
        (lambda pool: pick_diverse(pool, True), "count"),
        (lambda pool: pick_diverse(pool, 1, seed=True), "seed"),
        (lambda pool: pick_diverse(pool, 1, radius=True), "radius"),
        (lambda pool: pick_diverse(pool, 1, n_bits=True), "n_bits"),
        (lambda pool: select_batch(pool, True), "budget"),
        (lambda pool: select_batch(pool, 2, seed=False), "seed"),
        (lambda pool: select_batch(pool, 2, shares={"score": True}), "share 'score'"),
        (
            lambda pool: filter_by_properties(
                pool, [], on_missing="keep", max_failures=True
            ),
            "max_failures",
        ),
        (
            lambda pool: filter_by_properties(
                pool, [], on_missing="keep", max_failures=False
            ),
            "max_failures",
        ),
    ],
    ids=[
        "total",
        "share",
        "count",
        "diverse-seed",
        "diverse-radius",
        "diverse-n-bits",
        "budget",
        "batch-seed",
        "batch-share",
        "filter-max-failures-true",
        "filter-max-failures-false",
    ],
)
def test_a_bool_is_not_read_as_a_number_by_the_public_helpers(call, named) -> None:
    """True would be a budget of 1 and a share of 1, and False a seed of 0: a policy nobody asked for, so it is refused and the argument is named."""
    pool = _pool(["CCO", "CCN", "CCC"])

    with pytest.raises(
        TypeError, match=rf"^{named} must be a number, got bool.*A bool is not accepted"
    ):
        call(pool)


def test_a_number_that_is_not_a_bool_is_still_accepted() -> None:
    """The refusal is of bool only: a whole number and a numpy integer are the numbers they were."""
    pool = _pool(["CCO", "CCN", "CCC"])

    assert allocate_budget(10, {"score": 1.0, "diversity": 1}) == {
        "score": 5,
        "diversity": 5,
    }
    assert len(pick_diverse(pool, np.int64(2), seed=np.int64(0))) == 2
    assert len(select_batch(pool, 2, seed=0)) == 2
    assert len(filter_by_properties(pool, [], on_missing="keep", max_failures=0)) == 3
    assert (
        len(filter_by_properties(pool, [], on_missing="keep", max_failures=np.int64(1)))
        == 3
    )


#: Numbers an annotation lets through although they are none: a numpy time
#: span is a numpy integer, so ``int | np.integer`` takes it, and a complex
#: number is a numpy number, so ``float | int | np.number`` takes that.
_TIME_SPANS = [
    np.timedelta64(5, "s"),
    np.timedelta64(5, "ns"),
    np.timedelta64(5, "D"),
]
_COMPLEX_NUMBERS = [np.complex128(1 + 2j), np.complex64(1 + 2j)]


@pytest.mark.parametrize("odd", _TIME_SPANS, ids=lambda value: str(value.dtype))
@pytest.mark.parametrize(
    ("call", "named"),
    [
        (lambda pool, odd: allocate_budget(odd, {"score": 1.0}), "total"),
        (lambda pool, odd: allocate_budget(10, {"score": odd}), "share 'score'"),
        (lambda pool, odd: pick_diverse(pool, odd), "count"),
        (lambda pool, odd: pick_diverse(pool, 1, seed=odd), "seed"),
        (lambda pool, odd: select_batch(pool, odd), "budget"),
        (lambda pool, odd: select_batch(pool, 2, seed=odd), "seed"),
        (
            lambda pool, odd: select_batch(pool, 2, shares={"score": odd}),
            "share 'score'",
        ),
        (
            lambda pool, odd: filter_by_properties(
                pool, [], on_missing="keep", max_failures=odd
            ),
            "max_failures",
        ),
    ],
    ids=[
        "total",
        "share",
        "count",
        "diverse-seed",
        "budget",
        "batch-seed",
        "batch-share",
        "filter-max-failures",
    ],
)
def test_a_time_span_is_not_read_as_a_number_by_the_public_helpers(
    call, named, odd
) -> None:
    """A time span would count as a whole number of its own unit, so it is refused and the argument is named."""
    pool = _pool(["CCO", "CCN", "CCC"])

    with pytest.raises(
        TypeError, match=rf"^{named} must be a real number, got timedelta64: "
    ):
        call(pool, odd)


@pytest.mark.parametrize(
    "odd", _COMPLEX_NUMBERS, ids=lambda value: type(value).__name__
)
@pytest.mark.parametrize(
    "call",
    [
        lambda pool, odd: allocate_budget(10, {"score": odd}),
        lambda pool, odd: select_batch(pool, 2, shares={"score": odd}),
    ],
    ids=["allocate-budget", "select-batch"],
)
def test_a_complex_number_is_not_read_as_a_share_by_the_public_helpers(
    call, odd
) -> None:
    """A share is annotated as a numpy number, which a complex number is, and it has no order, so it is refused and named."""
    pool = _pool(["CCO", "CCN", "CCC"])

    with pytest.raises(
        TypeError,
        match=rf"^share 'score' must be a real number, got {type(odd).__name__}: ",
    ):
        call(pool, odd)


@pytest.mark.parametrize(
    "odd", [*_TIME_SPANS, *_COMPLEX_NUMBERS], ids=lambda value: str(value.dtype)
)
@pytest.mark.parametrize(
    "bound", ["minimum", "maximum", "exclusive_minimum", "exclusive_maximum"]
)
def test_a_property_window_refuses_a_time_span_or_a_complex_number_as_a_bound(
    bound, odd
) -> None:
    """Each is refused where the window is written and named, not turned into a float (a time span) or taken with a warning (a complex number)."""
    with pytest.raises(
        TypeError,
        match=rf"PropertyFilter\.{bound} on 'mw' must be a number or None, got "
        rf"{type(odd).__name__}",
    ):
        PropertyFilter("mw", **{bound: odd})


def test_the_excluded_rows_warning_asks_about_the_structures_as_well_as_the_names() -> (
    None
):
    """Five causes make a row unusable and only one of them is a column named differently, so the warning does not send the reader to the column names alone."""
    pool = _pool(["CCO", "not a smiles"])

    with pytest.warns(
        UserWarning,
        match=r"Check the structures in those rows and, when several sources were "
        r"merged, that every source names its structure column the same way\.",
    ):
        pick_diverse(pool, 0)


@pytest.mark.parametrize(
    ("settings", "got"),
    [
        ({"n_bits": 0}, "2 and 0"),
        ({"n_bits": -5}, "2 and -5"),
        ({"radius": -1}, "-1 and 2048"),
    ],
)
def test_pick_diverse_rejects_a_fingerprint_that_cannot_exist(settings, got) -> None:
    """RDKit answers these with an unrelated IndexError or OverflowError."""
    df = _pool(["CCO", "CCN", "CCC"])
    with pytest.raises(
        ValueError, match=f"radius must be at least 0 and n_bits at least 1, got {got}"
    ):
        pick_diverse(df, 2, **settings)


@pytest.mark.parametrize("settings", [{"radius": 0}, {"n_bits": 1}])
def test_pick_diverse_accepts_the_smallest_fingerprints(settings) -> None:
    df = _pool(["CCO", "CCN", "CCC"])
    assert len(pick_diverse(df, 2, **settings)) == 2


def test_a_group_column_of_lists_is_a_named_error() -> None:
    """Lists cannot be grouped; the error names the column rather than the type."""
    df = _pool(["CCO", "CCN", "CCC"], group=[["a"], ["a"], ["b"]])
    with pytest.raises(TypeError, match="Column 'group' holds values that cannot be"):
        select_batch(df, 2, group_column="group", shares={"coverage": 1.0})

    # Coverage is the only strategy that groups, so nothing else is affected.
    out = select_batch(
        df.assign(score=[0.3, 0.2, 0.1]),
        2,
        score_column="score",
        group_column="group",
        shares={"score": 1.0},
    )
    assert out["smiles"].tolist() == ["CCO", "CCN"]


# -- text RDKit will not read, and sources that are not frames ----------------

#: Bytes that are not UTF-8, decoded the way a lenient reader does, leave a lone
#: surrogate that RDKit cannot take: it raises instead of returning no molecule.
_LONE_SURROGATES = [
    b"CC\xffO".decode("utf-8", "surrogateescape"),
    "CC\ud800O",
]


@pytest.mark.parametrize("surrogate", _LONE_SURROGATES)
def test_text_rdkit_cannot_read_is_an_unusable_structure_everywhere(surrogate) -> None:
    """One bad cell must be left out with the documented warning, not abort the call."""
    pool = _pool(["CCO", surrogate, "CCN", "CCC"], score=[4.0, 3.0, 2.0, 1.0])
    assert normalize_structure(surrogate) is None

    with pytest.warns(UserWarning, match="deduplicate: 1 of 4 rows have no usable"):
        assert deduplicate(pool)["smiles"].tolist() == ["CCO", "CCN", "CCC"]

    for budget in (2, 10):
        with pytest.warns(
            UserWarning, match="select_batch: 1 of 4 rows have no usable"
        ):
            batch = select_batch(pool, budget, score_column="score")
        assert surrogate not in set(batch["smiles"])
        assert len(batch) == min(budget, 3)
        with pytest.warns(
            UserWarning, match="pick_diverse: 1 of 4 rows have no usable"
        ):
            picked = pick_diverse(pool, budget)
        assert surrogate not in set(picked["smiles"])
        assert len(picked) == min(budget, 3)

    # Keeping unparsable rows keeps this one too, and then nothing is excluded.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert len(select_batch(pool, 4, drop_unparsable=False)) == 4


class _NotAFrame:
    """Stands in for a LigandSet: it has no ``copy`` and does have ``to_dataframe``."""

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame({"smiles": ["CCO"]})


@pytest.mark.parametrize("position", [0, 1, 2])
@pytest.mark.parametrize("shape", ["mapping", "list"])
def test_merge_names_a_source_that_is_not_a_frame_wherever_it_sits(
    shape, position
) -> None:
    """The runtime type check only samples a container, so every source is checked."""
    frames = [_pool(["CCO"]), _pool(["CCN"]), _pool(["CCC"])]
    frames[position] = _NotAFrame()
    supplied = (
        {f"source {i}": frame for i, frame in enumerate(frames)}
        if shape == "mapping"
        else frames
    )
    name = f"source {position}" if shape == "mapping" else f"frame {position}"
    with pytest.raises(
        TypeError, match=rf"Source '{name}' is a _NotAFrame, not a DataFrame\. Call its"
    ):
        merge_candidates(supplied)


def test_merge_does_not_suggest_to_dataframe_for_an_object_without_one() -> None:
    with pytest.raises(TypeError, match=r"is a list, not a DataFrame\.$"):
        merge_candidates({"a": _pool(["CCO"]), "b": ["CCN"], "c": _pool(["CCC"])})


@pytest.mark.parametrize(
    "single",
    [
        pd.DataFrame({"smiles": ["CCO"], "score": [1.0]}),
        pd.Series(["CCO", "CCN"]),
        "CCO",
        b"CCO",
    ],
    ids=["DataFrame", "Series", "str", "bytes"],
)
def test_merge_says_so_when_given_one_frame_instead_of_a_list_of_them(single) -> None:
    """Iterating a lone frame yields its column names, which is not what was meant."""
    with pytest.raises(
        TypeError,
        match=rf"frames must be a mapping .* or a list of DataFrames, not a "
        rf"{type(single).__name__}\. .*list",
    ):
        merge_candidates(single)
    # The same frame wrapped in a list is the documented way to pass it.
    if isinstance(single, pd.DataFrame):
        assert merge_candidates([single]).equals(single)


# -- property windows: arguments are checked when the window is made ----------


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"column": ["mw"], "maximum": 5}, r"PropertyFilter\.column must be a column"),
        ({"column": 5, "maximum": 5}, r"PropertyFilter\.column must be a column"),
        (
            {"column": "mw", "maximum": "500"},
            r"PropertyFilter\.maximum on 'mw' must be a number or None, got str",
        ),
        (
            {"column": "mw", "minimum": "1", "maximum": 5},
            r"PropertyFilter\.minimum on 'mw' must be a number or None, got str",
        ),
        (
            {"column": "mw", "maximum": True},
            r"PropertyFilter\.maximum on 'mw' must be a number or None, got bool",
        ),
        (
            {"column": "mw", "minimum": pd.NA},
            r"PropertyFilter\.minimum on 'mw' must be a number or None, got NAType",
        ),
        (
            {"column": "mw", "maximum": np.array([1, 2])},
            r"PropertyFilter\.maximum on 'mw' must be a number or None, got ndarray",
        ),
        # Only int, float and numpy numbers are accepted, as annotated; every
        # other number type is refused.
        (
            {"column": "mw", "maximum": Decimal("500")},
            r"PropertyFilter\.maximum on 'mw' must be a number or None, got Decimal",
        ),
        (
            {"column": "mw", "minimum": Fraction(1, 2)},
            r"PropertyFilter\.minimum on 'mw' must be a number or None, got Fraction",
        ),
        (
            {"column": "mw", "maximum": np.array(500.0)},
            r"PropertyFilter\.maximum on 'mw' must be a number or None, got ndarray",
        ),
        (
            {"column": "mw", "maximum": np.bool_(True)},
            r"PropertyFilter\.maximum on 'mw' must be a number or None, got bool",
        ),
    ],
)
def test_a_property_window_with_a_bad_argument_is_refused_when_it_is_made(
    kwargs, message
) -> None:
    """Each is refused where it is written, not later inside filter_by_properties."""
    with pytest.raises(TypeError, match=message):
        PropertyFilter(**kwargs)


def test_a_bound_too_large_for_a_float_is_a_named_error() -> None:
    with pytest.raises(
        ValueError, match=r"PropertyFilter\.maximum on 'mw' is too large"
    ):
        PropertyFilter("mw", maximum=10**400)


def test_numpy_numbers_are_still_accepted_as_bounds() -> None:
    df = pd.DataFrame({"mw": [100.0, 500.0, 900.0]})
    window = PropertyFilter("mw", minimum=np.int64(200), maximum=np.float32(600))
    assert filter_by_properties(df, [window], on_missing="drop").index.tolist() == [1]


def test_a_minimum_only_window_keeps_everything_at_or_above_it() -> None:
    """The maximum branch must stay conditional: a missing maximum is no limit."""
    df = pd.DataFrame({"mw": [100.0, 500.0, 900.0, None]})
    window = PropertyFilter("mw", minimum=500)
    dropped = filter_by_properties(df, [window], on_missing="drop")
    kept = filter_by_properties(df, [window], on_missing="keep")
    assert dropped.index.tolist() == [1, 2]
    assert kept.index.tolist() == [1, 2, 3]


@pytest.mark.parametrize("policy", ["Drop", "ignore", None])
def test_an_unknown_missing_value_policy_is_refused(policy) -> None:
    """A typo must not quietly behave like "keep"."""
    df = pd.DataFrame({"mw": [100.0, None]})
    with pytest.raises(BeartypeCallHintParamViolation):
        filter_by_properties(df, [PropertyFilter("mw", maximum=500)], on_missing=policy)


def test_the_reason_column_leaves_a_row_the_tolerance_keeps_empty() -> None:
    """A kept row is explained by nothing, even though it failed one window."""
    df = pd.DataFrame({"mw": [300.0, 600.0, 700.0], "logp": [1.0, 2.0, 9.0]})
    out = filter_by_properties(
        df,
        [PropertyFilter("mw", maximum=500), PropertyFilter("logp", maximum=5)],
        on_missing="drop",
        max_failures=1,
        reason_column="why",
    )
    assert out["why"].tolist() == ["", "", "failed mw <= 500; failed logp <= 5"]


# -- the budget split: ties, the second pass of coverage, huge shares ---------


def test_equal_remainders_give_the_extra_slot_to_the_name_that_sorts_last() -> None:
    equal = {"score": 1.0, "diversity": 1.0, "coverage": 1.0}
    assert allocate_budget(1, equal) == {"score": 1, "diversity": 0, "coverage": 0}
    assert allocate_budget(2, equal) == {"score": 1, "diversity": 1, "coverage": 0}
    assert allocate_budget(4, equal) == {"score": 2, "diversity": 1, "coverage": 1}
    assert allocate_budget(10, equal) == {"score": 4, "diversity": 3, "coverage": 3}
    assert allocate_budget(1, {"a": 1, "b": 1}) == {"a": 0, "b": 1}


def test_a_large_group_takes_the_coverage_share_the_small_ones_leave() -> None:
    """Every group is visited once, best first, then the large one soaks up the rest."""
    pool = _pool(
        ["CCO", "CCN", "CCC", "CCCC", "c1ccccc1", "CCS"],
        score=[0.9, 0.8, 0.7, 0.6, 0.5, 0.4],
        group=["a", "a", "a", "a", "b", "c"],
    )
    for budget, expected in [
        (3, ["CCO", "c1ccccc1", "CCS"]),
        (4, ["CCO", "CCN", "c1ccccc1", "CCS"]),
        (5, ["CCO", "CCN", "CCC", "c1ccccc1", "CCS"]),
    ]:
        batch = select_batch(
            pool,
            budget,
            score_column="score",
            group_column="group",
            shares={"coverage": 1.0},
        )
        assert batch["smiles"].tolist() == expected
        assert set(batch[SELECTED_BY_COLUMN]) == {"coverage"}


def _round_robin_by_the_book(queues: list[list[int]], count: int) -> list[int]:
    """The plain nested loop: one from each queue per depth, skipping empty ones."""
    chosen: list[int] = []
    for depth in range(max((len(queue) for queue in queues), default=0)):
        for queue in queues:
            if depth < len(queue):
                chosen.append(queue[depth])
                if len(chosen) == count:
                    return chosen
    return chosen


def test_the_round_robin_matches_the_plain_nested_loop() -> None:
    rng = np.random.default_rng(0)
    for _ in range(300):
        sizes = rng.integers(0, 6, size=int(rng.integers(0, 8)))
        queues = [list(range(int(size))) for size in sizes]
        for count in (1, 3, 7, 20, 1000):
            assert candidate_selection._round_robin(
                queues, count
            ) == _round_robin_by_the_book(queues, count)


class _CountedQueue(list):
    """A queue that counts how often anyone asks how long it is."""

    asked = 0

    def __len__(self) -> int:
        type(self).asked += 1
        return super().__len__()


def test_the_round_robin_does_not_rescan_exhausted_queues() -> None:
    """Thousands of one-member groups next to one huge group must stay linear.

    Asking every queue at every depth costs the longest queue times the number of
    queues (here about 270,000 asks); leaving an exhausted queue out of the
    rotation costs about the number of rows taken.
    """
    singles = 300
    queues = [_CountedQueue([i]) for i in range(singles)]
    queues.append(_CountedQueue(range(singles, 4 * singles)))
    taken = 3 * singles
    _CountedQueue.asked = 0
    chosen = candidate_selection._round_robin(queues, taken)
    assert len(chosen) == taken
    assert _CountedQueue.asked < 10 * taken


def test_a_single_huge_share_does_not_overflow() -> None:
    """total * share overflowed even though the sum of the shares was finite."""
    assert allocate_budget(5, {"score": 1e308, "diversity": 0.0}) == {
        "score": 5,
        "diversity": 0,
    }
    assert allocate_budget(18, {"a": 1e307, "b": 1e307}) == {"a": 9, "b": 9}
    out = select_batch(
        _big_pool(30),
        20,
        score_column="score",
        shares={"score": 1e308, "diversity": 0.0},
    )
    assert len(out) == 20
    assert set(out[SELECTED_BY_COLUMN]) == {"score"}


def test_a_whole_number_share_too_large_for_a_float_is_a_named_error() -> None:
    with pytest.raises(ValueError, match="shares must be finite.*share 'a'"):
        allocate_budget(4, {"a": 10**400, "b": 1})
    with pytest.raises(ValueError, match="shares must be finite.*share 'score'"):
        select_batch(_big_pool(30), 5, shares={"score": 10**400})


# -- provenance carried in from an earlier deduplicate ------------------------


@pytest.mark.parametrize("carried", [(("b", "a")), {"b", "a"}, np.array(["b", "a"])])
def test_carried_sources_are_accepted_as_a_tuple_a_set_or_an_array(carried) -> None:
    pool = _pool(["CCO"])
    pool[SOURCES_COLUMN] = pd.Series([carried], dtype=object)
    assert deduplicate(pool)[SOURCES_COLUMN].tolist() == [["a", "b"]]


def test_null_members_of_a_carried_sources_list_record_nothing() -> None:
    pool = _pool(["CCO"])
    pool[SOURCES_COLUMN] = pd.Series([["a", None, float("nan")]], dtype=object)
    assert deduplicate(pool)[SOURCES_COLUMN].tolist() == [["a"]]


@pytest.mark.parametrize(
    "carried",
    [["a", 1, None, 2.5], [1, 2], np.array([1, 2]), [["a"]], ("a", 7), {"a", 3}],
)
def test_a_carried_source_that_is_not_a_name_is_an_error_not_a_lost_source(
    carried,
) -> None:
    """Ids carried in place of names are an error, not empty provenance."""
    pool = _pool(["CCO"])
    pool[SOURCES_COLUMN] = pd.Series([carried], dtype=object)
    with pytest.raises(TypeError, match="holds .* values rather than source names"):
        deduplicate(pool)


# -- each distinct structure string is normalized once ------------------------


def test_deduplicate_normalizes_each_distinct_string_once(monkeypatch) -> None:
    """Overlapping hit lists repeat strings; the repeats must cost nothing."""
    seen: list[str] = []
    real = candidate_selection.normalize_structure

    def counting(value, **options):
        seen.append(value)
        return real(value, **options)

    monkeypatch.setattr(candidate_selection, "normalize_structure", counting)
    rows = ["CCO", "CCN", "CCO", "CCN.Cl", "CCO", "CCN", "not a smiles", "not a smiles"]
    pool = _pool(rows, score=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    pool.loc[8] = [None, 9.0]
    with pytest.warns(UserWarning, match="3 of 9 rows have no usable structure"):
        out = deduplicate(pool, score_column="score")

    assert sorted(seen) == sorted(set(rows))
    assert out[STRUCTURE_KEY_COLUMN].tolist() == ["CCO", "CCN"]
    assert out[DUPLICATE_COUNT_COLUMN].tolist() == [3, 3]
    assert out["score"].tolist() == [5.0, 6.0]


# -- small behaviours that nothing else pinned ---------------------------------


def test_neutralizing_does_not_depend_on_stripping_salts() -> None:
    """The two switches are independent, as documented."""
    assert normalize_structure("CC(=O)[O-]", strip_salts=False) == normalize_structure(
        "CC(=O)O", strip_salts=False
    )


def test_pick_diverse_prefers_the_higher_score_by_default() -> None:
    df = _pool(["CCO", "CCN", "CCC", "CCCC"], score=[1.0, 2.0, 3.0, 4.0])
    assert pick_diverse(df, 1, score_column="score")["smiles"].tolist() == ["CCCC"]
    assert pick_diverse(df, 1, score_column="score", higher_is_better=False)[
        "smiles"
    ].tolist() == ["CCO"]


_READY = "--imports finished--"

_QUIET = f"_READY = {_READY!r}\n" + textwrap.dedent(
    """
    import sys
    import warnings

    import pandas as pd

    from deeporigin.drug_discovery.candidate_selection import (
        deduplicate, normalize_structure, pick_diverse, select_batch,
    )

    warnings.simplefilter("ignore")
    sys.stderr.write(_READY + "\\n")
    sys.stderr.flush()
    pool = pd.DataFrame({"smiles": ["CCO", "C(C", "not a smiles", "CCN", "CCC"]})
    assert normalize_structure("C(C") is None
    assert len(deduplicate(pool)) == 3
    assert len(pick_diverse(pool, 2)) == 2
    assert len(select_batch(pool, 2)) == 2
    """
)


def test_unparsable_structures_write_nothing_to_stderr() -> None:
    """RDKit logs each parse failure to stderr; the module keeps that out of a user's log.

    RDKit writes below Python's own streams, so this is checked in a child
    process, where everything it writes lands in the captured stderr. Whatever
    the imports print is the environment's business, so the child marks where
    they end and only what follows the mark must be empty.
    """
    result = subprocess.run(
        [sys.executable, "-c", _QUIET],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-500:]
    _imports, mark, after = result.stderr.partition(f"{_READY}\n")
    assert mark, f"the child never finished its imports: {result.stderr[-500:]!r}"
    assert after == ""


# -- leaving the query out of a pool built from a similarity search -----------


def test_the_documented_way_to_leave_the_query_out_of_a_batch_works() -> None:
    """A search over a library that holds the query returns it as its best hit."""
    query = "CCN"
    hits = _pool(
        ["CCN.Cl", "CCCN", "CCCCN", "NCCO", "NC1CC1"],
        score=[1.0, 0.8, 0.7, 0.6, 0.5],
    )
    pool = deduplicate(hits, score_column="score")

    def best_two(frame):
        return select_batch(
            frame,
            2,
            score_column="score",
            smiles_column="structure_key",
            shares={"score": 1.0},
        )

    assert "CCN" in best_two(pool)["structure_key"].tolist()

    pool = pool[pool["structure_key"] != normalize_structure(query)]
    assert best_two(pool)["structure_key"].tolist() == ["CCCN", "CCCCN"]


# -- property windows compare in the column's own precision -------------------


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_a_property_window_is_inclusive_whatever_the_float_width(dtype: str) -> None:
    """A narrow float column keeps the rows sitting exactly on either bound."""
    df = _pool(["C", "CC", "CCC"], logp=np.array([4.2, 0.1, 500.1], dtype=dtype))

    at_the_minimum = filter_by_properties(
        df, [PropertyFilter("logp", minimum=4.2)], on_missing="keep"
    )
    assert at_the_minimum["smiles"].tolist() == ["C", "CCC"]

    at_the_maximum = filter_by_properties(
        df,
        [PropertyFilter("logp", maximum=500.1)],
        on_missing="keep",
        reason_column="why",
    )
    assert at_the_maximum["why"].tolist() == ["", "", ""]

    one_value = filter_by_properties(
        df, [PropertyFilter("logp", minimum=4.2, maximum=4.2)], on_missing="keep"
    )
    assert one_value["smiles"].tolist() == ["C"]


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_a_float_window_still_excludes_the_values_outside_it(dtype: str) -> None:
    """Keeping the column's own precision does not widen the window."""
    just_outside = np.nextafter(np.array([4.2, 4.2], dtype=dtype), [-np.inf, np.inf])
    df = _pool(["C", "CC"], logp=just_outside)
    out = filter_by_properties(
        df, [PropertyFilter("logp", minimum=4.2, maximum=4.2)], on_missing="keep"
    )
    assert out["smiles"].tolist() == []


def test_a_whole_number_column_too_large_for_a_float_is_compared_exactly() -> None:
    """Above 2**53 a float64 cannot tell two whole numbers apart; the column can."""
    limit = 2**53
    df = _pool(["C", "CC"], count=np.array([limit, limit + 1], dtype="int64"))
    out = filter_by_properties(
        df, [PropertyFilter("count", maximum=limit)], on_missing="keep"
    )
    assert out["smiles"].tolist() == ["C"]


def test_a_whole_number_column_takes_a_fractional_bound_as_written() -> None:
    """A bound between two whole numbers excludes everything above it."""
    df = _pool(["C", "CC", "CCC"], count=np.array([4, 5, 6], dtype="int64"))
    out = filter_by_properties(
        df, [PropertyFilter("count", minimum=4.5, maximum=5.5)], on_missing="keep"
    )
    assert out["smiles"].tolist() == ["CC"]


def test_an_infinite_bound_on_a_whole_number_column_is_still_a_window() -> None:
    """An infinite bound cannot be rounded to a whole number; it still compares."""
    df = _pool(["C", "CC"], count=np.array([1, 2], dtype="int64"))
    assert filter_by_properties(
        df, [PropertyFilter("count", maximum=math.inf)], on_missing="keep"
    )["smiles"].tolist() == ["C", "CC"]
    assert (
        filter_by_properties(
            df, [PropertyFilter("count", minimum=math.inf)], on_missing="keep"
        )["smiles"].tolist()
        == []
    )


def test_a_bound_far_outside_a_whole_number_column_is_not_an_error() -> None:
    """A bound beyond what the column's type can hold compares, it does not raise."""
    df = _pool(["C", "CC"], count=np.array([1, 2], dtype="int64"))
    assert filter_by_properties(
        df, [PropertyFilter("count", maximum=1e300)], on_missing="keep"
    )["smiles"].tolist() == ["C", "CC"]
    assert (
        filter_by_properties(
            df, [PropertyFilter("count", minimum=1e300)], on_missing="keep"
        )["smiles"].tolist()
        == []
    )


@pytest.mark.parametrize("dtype", ["int64", "uint64"])
def test_a_bound_far_below_a_whole_number_column_is_below_every_value(
    dtype: str,
) -> None:
    """A bound beyond the type's floor compares with the sign it was written with."""
    df = _pool(["C", "CC"], count=np.array([1, 2], dtype=dtype))
    for bound_name, kept in (
        ("minimum", ["C", "CC"]),
        ("exclusive_minimum", ["C", "CC"]),
        ("maximum", []),
        ("exclusive_maximum", []),
    ):
        out = filter_by_properties(
            df, [PropertyFilter("count", **{bound_name: -1e300})], on_missing="keep"
        )
        assert out["smiles"].tolist() == kept, bound_name


@pytest.mark.parametrize("dtype", ["int64", "uint64", "Int64"])
def test_a_strict_bound_with_a_fraction_rounds_the_right_way_on_whole_numbers(
    dtype: str,
) -> None:
    """Above 4.5 is 5 and up; below 5.5 is 5 and down."""
    values = (
        pd.array([4, 5, 6], dtype=dtype)
        if dtype == "Int64"
        else np.array([4, 5, 6], dtype=dtype)
    )
    df = _pool(["C", "CC", "CCC"], count=values)

    def kept(**bound: float) -> list[str]:
        return filter_by_properties(
            df, [PropertyFilter("count", **bound)], on_missing="keep"
        )["smiles"].tolist()

    assert kept(exclusive_minimum=4.5) == ["CC", "CCC"]
    assert kept(exclusive_maximum=5.5) == ["C", "CC"]
    assert kept(exclusive_minimum=4.5, exclusive_maximum=5.5) == ["CC"]


def test_a_nullable_float_column_is_compared_at_its_own_width() -> None:
    """A column read as a nullable float keeps the rows sitting on its bounds."""
    df = _pool(["C", "CC", "CCC"], logp=np.array([4.2, 0.1, 500.1], dtype="float32"))
    df["logp"] = df["logp"].astype("Float32")

    at_the_minimum = filter_by_properties(
        df, [PropertyFilter("logp", minimum=4.2)], on_missing="keep"
    )
    assert at_the_minimum["smiles"].tolist() == ["C", "CCC"]

    at_the_maximum = filter_by_properties(
        df,
        [PropertyFilter("logp", maximum=500.1)],
        on_missing="keep",
        reason_column="why",
    )
    assert at_the_maximum["why"].tolist() == ["", "", ""]


def test_a_nullable_whole_number_column_is_compared_exactly() -> None:
    """Above 2**53 a nullable column of whole numbers is still exact."""
    limit = 2**53
    df = _pool(["C", "CC"], count=pd.array([limit, limit + 1], dtype="Int64"))
    out = filter_by_properties(
        df, [PropertyFilter("count", maximum=limit)], on_missing="keep"
    )
    assert out["smiles"].tolist() == ["C"]


def test_a_missing_value_in_a_nullable_column_is_still_missing() -> None:
    """Keeping the column's own width does not lose the missing-value marker."""
    df = _pool(["C", "CC"], logp=pd.array([4.2, None], dtype="Float32"))
    assert filter_by_properties(
        df, [PropertyFilter("logp", minimum=4.2)], on_missing="drop"
    )["smiles"].tolist() == ["C"]
    with pytest.raises(ValueError, match="'logp' is missing"):
        filter_by_properties(
            df, [PropertyFilter("logp", minimum=4.2)], on_missing="error"
        )


@pytest.mark.parametrize("dtype", ["float16", "float32"])
@pytest.mark.parametrize("bound", [1e39, 1e300])
def test_a_bound_too_large_for_a_float_column_compares_quietly(
    dtype: str, bound: float
) -> None:
    """A bound no narrow float can hold is a window, not a numeric warning."""
    df = _pool(["C", "CC"], logp=np.array([1.0, 2.0], dtype=dtype))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        below = filter_by_properties(
            df, [PropertyFilter("logp", maximum=bound)], on_missing="keep"
        )
        above = filter_by_properties(
            df, [PropertyFilter("logp", minimum=bound)], on_missing="keep"
        )
    assert below["smiles"].tolist() == ["C", "CC"]
    assert above["smiles"].tolist() == []


@pytest.mark.parametrize("dtype", ["float16", "float32"])
@pytest.mark.parametrize("bound", [-1e39, -1e300])
def test_a_bound_far_below_a_float_column_compares_quietly(
    dtype: str, bound: float
) -> None:
    """A bound no narrow float can hold, written below the column, is a window."""
    df = _pool(["C", "CC"], logp=np.array([1.0, 2.0], dtype=dtype))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        above = filter_by_properties(
            df, [PropertyFilter("logp", minimum=bound)], on_missing="keep"
        )
        below = filter_by_properties(
            df, [PropertyFilter("logp", maximum=bound)], on_missing="keep"
        )
    assert above["smiles"].tolist() == ["C", "CC"]
    assert below["smiles"].tolist() == []


@pytest.mark.parametrize(
    ("dtype", "edge"),
    [("int64", float(2**63)), ("uint64", float(2**64))],
)
def test_a_bound_on_the_edge_of_a_whole_number_column_compares_exactly(
    dtype: str, edge: float
) -> None:
    """A bound one past the largest value the column can hold is above them all."""
    top = int(edge)
    df = _pool(["C", "CC"], count=np.array([top - 2, top - 1], dtype=dtype))
    assert (
        filter_by_properties(
            df, [PropertyFilter("count", minimum=edge)], on_missing="keep"
        )["smiles"].tolist()
        == []
    )
    assert filter_by_properties(
        df, [PropertyFilter("count", exclusive_maximum=edge)], on_missing="keep"
    )["smiles"].tolist() == ["C", "CC"]


def test_a_wider_bound_is_still_read_at_the_width_of_the_column() -> None:
    """A float64 bound on a float32 column is rounded like a plain float one."""
    df = _pool(["C", "CC", "CCC"], logp=np.array([4.2, 0.1, 500.1], dtype="float32"))
    assert filter_by_properties(
        df, [PropertyFilter("logp", minimum=np.float64(4.2))], on_missing="keep"
    )["smiles"].tolist() == ["C", "CCC"]
    assert filter_by_properties(
        df, [PropertyFilter("logp", maximum=np.float64(500.1))], on_missing="keep"
    )["smiles"].tolist() == ["C", "CC", "CCC"]


def test_a_float_bound_on_a_large_whole_number_column_is_rounded_first() -> None:
    """A bound written as a float still separates two neighbouring whole numbers."""
    limit = 2**53
    df = _pool(["C", "CC"], count=np.array([limit, limit + 1], dtype="int64"))
    assert filter_by_properties(
        df, [PropertyFilter("count", maximum=float(limit))], on_missing="keep"
    )["smiles"].tolist() == ["C"]
    assert filter_by_properties(
        df, [PropertyFilter("count", exclusive_minimum=float(limit))], on_missing="keep"
    )["smiles"].tolist() == ["CC"]


def test_a_missing_whole_number_in_a_nullable_column_is_not_an_error() -> None:
    """A column of whole numbers with a gap in it is read as floats, not refused."""
    df = _pool(["C", "CC", "CCC"], count=pd.array([4, None, 6], dtype="Int64"))
    assert filter_by_properties(
        df, [PropertyFilter("count", minimum=4, maximum=5)], on_missing="drop"
    )["smiles"].tolist() == ["C"]
    assert filter_by_properties(
        df, [PropertyFilter("count", minimum=4, maximum=5)], on_missing="keep"
    )["smiles"].tolist() == ["C", "CC"]


def test_a_column_of_whole_numbers_read_as_objects_is_still_a_window() -> None:
    """Numbers too large for any column type are compared as floats."""
    df = _pool(["C", "CC"], count=pd.Series([1, 2**70], dtype=object))
    assert filter_by_properties(
        df, [PropertyFilter("count", maximum=10)], on_missing="keep"
    )["smiles"].tolist() == ["C"]
    assert filter_by_properties(
        df, [PropertyFilter("count", minimum=10)], on_missing="keep"
    )["smiles"].tolist() == ["CC"]


@pytest.mark.parametrize("dtype", ["int64", "uint64", "Int64", "UInt64"])
@pytest.mark.parametrize("numpy_type", [np.int64, np.uint64])
@pytest.mark.parametrize(
    ("bound_name", "kept"),
    [
        ("minimum", ["CCC", "CCCC"]),
        ("exclusive_minimum", ["CCCC"]),
        ("maximum", ["C", "CC", "CCC"]),
        ("exclusive_maximum", ["C", "CC"]),
    ],
)
def test_a_numpy_whole_number_bound_above_a_float_is_still_exact(
    dtype: str,
    numpy_type: type,
    bound_name: str,
    kept: list[str],
) -> None:
    """A bound handed back by numpy is read at its own width, not through a float."""
    first = 2**54 - 1
    smiles = ["C", "CC", "CCC", "CCCC"]
    df = _pool(smiles, count=pd.array([first + step for step in range(4)], dtype=dtype))
    out = filter_by_properties(
        df,
        [PropertyFilter("count", **{bound_name: numpy_type(first + 2)})],
        on_missing="keep",
    )
    assert out["smiles"].tolist() == kept


@pytest.mark.parametrize("dtype", ["int64", "uint64"])
def test_a_bound_on_the_largest_value_a_column_can_hold_keeps_it(dtype: str) -> None:
    """A bound equal to the column's own ceiling is a bound, not past the type."""
    top = int(np.iinfo(dtype).max)
    df = _pool(["C", "CC"], count=np.array([top - 1, top], dtype=dtype))
    assert filter_by_properties(
        df, [PropertyFilter("count", minimum=top)], on_missing="keep"
    )["smiles"].tolist() == ["CC"]
    assert filter_by_properties(
        df, [PropertyFilter("count", exclusive_maximum=top)], on_missing="keep"
    )["smiles"].tolist() == ["C"]


@pytest.mark.parametrize("dtype", ["int64", "uint64"])
def test_a_bound_on_the_smallest_value_a_column_can_hold_keeps_it(dtype: str) -> None:
    """A bound equal to the column's own floor is a bound, not past the type."""
    bottom = int(np.iinfo(dtype).min)
    df = _pool(["C", "CC"], count=np.array([bottom, bottom + 1], dtype=dtype))
    assert filter_by_properties(
        df, [PropertyFilter("count", maximum=bottom)], on_missing="keep"
    )["smiles"].tolist() == ["C"]
    assert filter_by_properties(
        df, [PropertyFilter("count", exclusive_minimum=bottom)], on_missing="keep"
    )["smiles"].tolist() == ["CC"]


# -- dates are not property values --------------------------------------------


@pytest.mark.parametrize(
    "values",
    [
        pd.to_datetime(["2026-01-01", None, "2026-03-01"]),
        pd.to_timedelta(["1 days", None, "3 days"]),
    ],
)
def test_a_date_column_is_not_numeric_for_a_property_window(values) -> None:
    """Dates convert to nanoseconds, which would silently pass as numbers."""
    df = _pool(["C", "CC", "CCC"], measured=values)
    with pytest.raises(TypeError, match="'measured' is not numeric"):
        filter_by_properties(
            df, [PropertyFilter("measured", maximum=3)], on_missing="drop"
        )


@pytest.mark.parametrize(
    "values",
    [
        pd.to_datetime(["2026-01-01", None, "2026-03-01"]),
        pd.to_timedelta(["1 days", None, "3 days"]),
    ],
)
def test_a_date_column_cannot_rank_a_batch(values) -> None:
    """A date column would rank by nanoseconds and sort a missing date first."""
    df = _pool(["C", "CC", "CCC"], measured=values)
    for call in (
        lambda: select_batch(df, 2, score_column="measured"),
        lambda: pick_diverse(df, 2, score_column="measured"),
        lambda: deduplicate(df, score_column="measured"),
    ):
        with pytest.raises(TypeError, match="score column 'measured' is not numeric"):
            call()


# -- strict property windows ---------------------------------------------------


def test_an_exclusive_maximum_drops_the_rows_sitting_on_the_bound() -> None:
    """A rule written as logp < 5 keeps 4.9 and drops 5.0."""
    df = _pool(["C", "CC", "CCC"], logp=[4.9, 5.0, 5.1])
    strict = filter_by_properties(
        df, [PropertyFilter("logp", exclusive_maximum=5)], on_missing="keep"
    )
    assert strict["smiles"].tolist() == ["C"]
    inclusive = filter_by_properties(
        df, [PropertyFilter("logp", maximum=5)], on_missing="keep"
    )
    assert inclusive["smiles"].tolist() == ["C", "CC"]


def test_an_exclusive_minimum_drops_the_rows_sitting_on_the_bound() -> None:
    """A rule written as rotatable_bonds > 0 drops the rigid compounds."""
    df = _pool(["C", "CC", "CCC"], rotatable=np.array([0, 1, 2], dtype="int64"))
    strict = filter_by_properties(
        df, [PropertyFilter("rotatable", exclusive_minimum=0)], on_missing="keep"
    )
    assert strict["smiles"].tolist() == ["CC", "CCC"]
    inclusive = filter_by_properties(
        df, [PropertyFilter("rotatable", minimum=0)], on_missing="keep"
    )
    assert inclusive["smiles"].tolist() == ["C", "CC", "CCC"]


def test_a_window_can_be_open_on_one_side_and_closed_on_the_other() -> None:
    """0 <= x < 5 keeps the lower bound and drops the upper one."""
    df = _pool(["C", "CC", "CCC", "CCCC"], logp=[-0.1, 0.0, 4.9, 5.0])
    out = filter_by_properties(
        df,
        [PropertyFilter("logp", minimum=0, exclusive_maximum=5)],
        on_missing="keep",
    )
    assert out["smiles"].tolist() == ["CC", "CCC"]


def test_a_strict_window_on_a_narrow_float_column_uses_its_precision() -> None:
    """The row written as the bound itself is excluded, whatever the float width."""
    df = _pool(["C", "CC"], logp=np.array([4.2, 4.1], dtype="float32"))
    out = filter_by_properties(
        df, [PropertyFilter("logp", exclusive_maximum=4.2)], on_missing="keep"
    )
    assert out["smiles"].tolist() == ["CC"]


def test_a_strict_window_on_a_whole_number_column_is_exact_above_a_float() -> None:
    """Above 2**53 the excluded bound is still only the one value."""
    limit = 2**53
    df = _pool(["C", "CC"], count=np.array([limit, limit + 1], dtype="int64"))
    out = filter_by_properties(
        df, [PropertyFilter("count", exclusive_minimum=limit)], on_missing="keep"
    )
    assert out["smiles"].tolist() == ["CC"]


@pytest.mark.parametrize(
    "window, text, outside",
    [
        (PropertyFilter("logp", exclusive_maximum=5), "logp < 5", 5.0),
        (PropertyFilter("logp", exclusive_minimum=0), "logp > 0", 0.0),
        (PropertyFilter("logp", minimum=0, exclusive_maximum=5), "0 <= logp < 5", 5.0),
        (PropertyFilter("logp", exclusive_minimum=0, maximum=5), "0 < logp <= 5", 0.0),
        (
            PropertyFilter("logp", exclusive_minimum=0, exclusive_maximum=5),
            "0 < logp < 5",
            5.0,
        ),
        (PropertyFilter("logp", minimum=0, maximum=5), "0 <= logp <= 5", 5.1),
    ],
)
def test_a_strict_window_describes_itself_with_the_operator_it_applies(
    window, text, outside
) -> None:
    """``describe`` prints the comparison the window makes, for the reason column."""
    assert window.describe() == text
    flagged = filter_by_properties(
        _pool(["C"], logp=[outside]), [window], on_missing="keep", reason_column="why"
    )
    assert flagged["why"].tolist() == [f"failed {text}"]


def test_a_bound_cannot_be_both_inclusive_and_exclusive() -> None:
    """Giving one side twice is a mistake, not a silent choice between them."""
    for kwargs in (
        {"minimum": 1, "exclusive_minimum": 2},
        {"maximum": 1, "exclusive_maximum": 2},
    ):
        with pytest.raises(ValueError, match="either inclusive or exclusive"):
            PropertyFilter("logp", **kwargs)


def test_a_strict_window_with_no_room_in_it_is_refused() -> None:
    """A bound excluded from both sides accepts nothing, so it is a mistake."""
    for kwargs in (
        {"minimum": 5, "exclusive_maximum": 5},
        {"exclusive_minimum": 5, "maximum": 5},
        {"exclusive_minimum": 5, "exclusive_maximum": 5},
    ):
        with pytest.raises(ValueError, match="window no value can fall in"):
            PropertyFilter("logp", **kwargs)
    with pytest.raises(ValueError, match="has minimum 6 above maximum 5"):
        PropertyFilter("logp", exclusive_minimum=6, exclusive_maximum=5)
    # Inclusive bounds that meet are a window of exactly one value, as before.
    assert PropertyFilter("logp", minimum=5, maximum=5).describe() == "5 <= logp <= 5"


@pytest.mark.parametrize("name", ["exclusive_minimum", "exclusive_maximum"])
def test_an_exclusive_bound_is_checked_like_an_inclusive_one(name: str) -> None:
    """The new bounds go through the same checks as the ones they mirror."""
    with pytest.raises(ValueError, match=f"has a NaN {name}"):
        PropertyFilter("logp", **{name: float("nan")})
    with pytest.raises(TypeError, match=f"PropertyFilter.{name} on 'logp' must be"):
        PropertyFilter("logp", **{name: "5"})
    with pytest.raises(ValueError, match=f"PropertyFilter.{name} on 'logp' is too"):
        PropertyFilter("logp", **{name: 10**400})


# -- diversity across several passes of one batch ------------------------------


def _twin_pool(scaffolds: int = 30) -> pd.DataFrame:
    """Return a pool of enantiomer pairs: one fingerprint, two spellings each."""
    heads = ["C", "CC", "CCC", "CCCC", "CC(C)", "CC(C)C", "c1ccccc1", "Cc1ccccc1"]
    tails = ["N", "NC", "NCC", "O", "OC", "OCC", "S", "SC", "F", "Cl"]
    smiles: list[str] = []
    for head in heads:
        for tail in tails:
            core = head + "[C@{}H](O)C(=O)" + tail
            smiles += [core.format(""), core.format("@")]
            if len(smiles) == 2 * scaffolds:
                return _pool(smiles)
    raise AssertionError("not enough scaffolds")


def _fingerprints(frame: pd.DataFrame) -> list[str]:
    """Return the Morgan fingerprint of every row, as text."""
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    return [
        generator.GetFingerprint(Chem.MolFromSmiles(smiles)).ToBitString()
        for smiles in frame["smiles"]
    ]


def test_a_batch_never_takes_two_copies_of_one_structure_twice_over() -> None:
    """A share handed to diversity a second time must not undo the first pass.

    Every scaffold is in the pool as both enantiomers, which share a
    fingerprint, so a diversity pass that knows nothing of an earlier one
    re-picks structures the batch already holds while untouched scaffolds
    remain.
    """
    pool = _twin_pool()
    batch = select_batch(pool, 20)
    assert len(batch) == 20
    assert len(set(_fingerprints(batch))) == 20
    assert batch[SELECTED_BY_COLUMN].tolist() == ["diversity"] * 20


def test_a_default_batch_of_only_diversity_matches_one_pick_of_the_same_size() -> None:
    """With no score and no group every slot is diversity's, picked in one go."""
    pool = _twin_pool()
    batch = select_batch(pool, 20)
    one_pass = pick_diverse(pool, 20)
    assert batch["smiles"].tolist() == one_pass["smiles"].tolist()


def test_a_second_diversity_pass_extends_the_first_one() -> None:
    """A score share that runs out mid-way reaches diversity twice over.

    Score takes the four rows that carry a score, hands six slots on to
    diversity, and the four coverage cannot use come back to diversity as a
    second pass. The rows diversity takes must still all be different
    structures.
    """
    pool = _twin_pool()
    pool["score"] = [
        float(position) if position < 4 else None for position in pool.index
    ]
    batch = select_batch(pool, 20, score_column="score")
    labels = batch[SELECTED_BY_COLUMN].tolist()
    assert labels.count("score") == 4
    diverse = batch[batch[SELECTED_BY_COLUMN] == "diversity"]
    assert len(diverse) == 16
    assert len(set(_fingerprints(diverse))) == 16


def test_a_pool_is_parsed_once_for_a_whole_batch(monkeypatch) -> None:
    """Every diversity pass of one batch reads the structures parsed up front."""
    pool = _twin_pool()
    pool["score"] = [float(position) for position in pool.index]
    pool["grp"] = ["a", "b"] * (len(pool) // 2)
    calls = 0
    original = candidate_selection._parse_eligible

    def counted(value):
        nonlocal calls
        calls += 1
        return original(value)

    monkeypatch.setattr(candidate_selection, "_parse_eligible", counted)
    for kwargs in ({}, {"score_column": "score", "group_column": "grp"}):
        calls = 0
        select_batch(pool, 20, **kwargs)
        assert calls == len(pool)


def test_pick_diverse_reports_unusable_rows_even_when_nothing_is_asked_for() -> None:
    """A zero-count probe is how a caller checks a structure column; it must speak."""
    pool = _pool(["CCO", "not a smiles"])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        picked = pick_diverse(pool, 0)
    assert picked.empty
    assert len(caught) == 1
    assert "1 of 2 rows have no usable structure" in str(caught[0].message)


def test_an_empty_pool_has_nothing_to_report() -> None:
    """A frame with no rows cannot have unusable ones, whatever is asked of it."""
    empty = _pool([])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert pick_diverse(empty, 0).empty
        assert pick_diverse(empty, 3).empty
        assert select_batch(empty, 3).empty
    assert caught == []


def test_one_round_of_hand_on_leaves_nothing_a_second_round_could_take() -> None:
    """A strategy takes every row it can, so offering the same slots again is idle.

    The pool holds three rows and five slots are handed on, so every strategy
    runs dry and two slots come back unplaced. Offering those two to each
    strategy once more places none of them.
    """
    work = _pool(["CCO", "CCN", "CCC"], score=[1.0, 2.0, None], grp=["a", None, None])
    positions, fingerprints, _ = candidate_selection._parse_in_structure_order(
        work["smiles"].to_numpy(dtype=object), candidate_selection._morgan_generator()
    )
    state = candidate_selection._Selection(
        remaining=work.iloc[positions],
        score_column="score",
        higher_is_better=True,
        group_column="grp",
        structures=dict(zip(positions, fingerprints, strict=True)),
        seed=0,
    )

    left = state.hand_on(5)

    assert left == 2
    assert len(state.taken) == 3
    assert all(
        state.run(strategy, left) == 0 for strategy in CANDIDATE_SELECTION_STRATEGIES
    )


# -- source names are names, whatever the mapping was keyed on ----------------


@pytest.mark.parametrize(
    "key, name",
    [(1, "1"), (None, "None"), (("a", "b"), "('a', 'b')"), (2.5, "2.5")],
)
def test_a_source_key_that_is_not_a_string_is_written_as_one(key, name) -> None:
    """The source column holds names, so the next step is not handed a surprise."""
    merged = merge_candidates({key: _pool(["CCO"]), "other": _pool(["CCN"])})
    assert merged["source"].tolist() == [name, "other"]
    assert deduplicate(merged)[SOURCES_COLUMN].tolist() == [[name], ["other"]]


def test_the_source_name_in_an_error_is_the_one_written_to_the_column() -> None:
    """A source named in a message is named the same way in the frame."""
    with pytest.raises(KeyError, match=r"Source '7' has no column 'smiles'"):
        merge_candidates({7: pd.DataFrame({"SMILES": ["CCO"]})}, smiles_column="smiles")


# -- a warning names the caller's line, with or without assertions ------------

_WARNING_SITES = textwrap.dedent(
    """
    import sys
    import warnings

    import pandas as pd

    from deeporigin.drug_discovery.candidate_selection import (
        deduplicate, pick_diverse, select_batch,
    )

    excluded = pd.DataFrame({"smiles": ["CCO", "not a smiles"], "score": [1.0, 2.0]})
    mixed = pd.DataFrame({"smiles": ["CCO", "CCN"], "score": [1.0, "x"]})
    unscored = pd.DataFrame({"smiles": ["CCO", "CCN"], "score": [None, None]})
    calls = [
        lambda: deduplicate(excluded),
        lambda: select_batch(excluded, 1),
        lambda: pick_diverse(excluded, 1),
        lambda: deduplicate(mixed, score_column="score"),
        lambda: select_batch(mixed, 1, score_column="score"),
        lambda: pick_diverse(mixed, 1, score_column="score"),
        lambda: deduplicate(unscored, score_column="score"),
        lambda: select_batch(unscored, 1, score_column="score"),
        lambda: pick_diverse(unscored, 1, score_column="score"),
    ]

    wrong = []
    for call in calls:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            call()
        want = ("<string>", call.__code__.co_firstlineno)
        got = (caught[0].filename, caught[0].lineno)
        if got != want:
            wrong.append((want, got, str(caught[0].message)[:60]))

    if wrong:
        print(wrong)
    sys.exit(3 if wrong else 0)
    """
)


@pytest.mark.parametrize("arguments", [[], ["-O"]])
def test_a_warning_names_the_calling_line_with_assertions_off(arguments) -> None:
    """The type checker's wrapper frame is absent under -O, so counting to it fails.

    Every warning must name the line that made the call, whether or not that
    wrapper is on the stack, so the level is counted rather than assumed. The
    check runs in a child process because -O is an interpreter-wide switch.
    """
    result = subprocess.run(
        [sys.executable, *arguments, "-c", _WARNING_SITES],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, (
        f"warnings pointed at the wrong line with {arguments or 'no'} flags: "
        f"{result.stdout[-700:]}{result.stderr[-300:]}"
    )


# -- a structure key the caller brought along ---------------------------------


def test_deduplicate_says_so_when_it_overwrites_a_key_column_of_its_own() -> None:
    """A pool built elsewhere can carry a column of that name holding identifiers."""
    pool = _pool(["CCO", "CCN"])
    pool[STRUCTURE_KEY_COLUMN] = ["LIG-1", "LIG-2"]
    with pytest.warns(UserWarning, match="already held a value for 2 of 2 rows"):
        out = deduplicate(pool)
    assert out[STRUCTURE_KEY_COLUMN].tolist() == ["CCO", "CCN"]


def test_rewriting_the_same_structure_key_is_not_worth_a_warning() -> None:
    """Deduplicating an earlier result recomputes the same keys; that is routine."""
    once = deduplicate(_pool(["CCO", "CCN.Cl", "CCO"]))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        twice = deduplicate(once)
        # The normalized key is itself a structure, so reading it back is routine too.
        deduplicate(once, smiles_column=STRUCTURE_KEY_COLUMN)
    assert caught == []
    assert twice[STRUCTURE_KEY_COLUMN].tolist() == once[STRUCTURE_KEY_COLUMN].tolist()


@pytest.mark.parametrize(
    "cell", [[1, 2], np.array([1, 2]), {"a": 1}], ids=["list", "array", "mapping"]
)
def test_a_container_in_the_key_column_is_replaced_and_said_so(cell: object) -> None:
    """A cell that is not a scalar is no structure key, and must not fail the step."""
    pool = _pool(["CCO", "CCN"])
    pool[STRUCTURE_KEY_COLUMN] = pd.Series([cell, "CCN"], dtype="object")
    with pytest.warns(UserWarning, match="already held a value for 1 of 2 rows"):
        out = deduplicate(pool)
    assert out[STRUCTURE_KEY_COLUMN].tolist() == ["CCO", "CCN"]


def test_a_key_column_of_nulls_is_not_a_key_that_was_overwritten() -> None:
    """Only a value that was there and changed is worth saying anything about."""
    pool = _pool(["CCO", "CCN"])
    pool[STRUCTURE_KEY_COLUMN] = [None, "CCN"]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        deduplicate(pool)
    assert caught == []


# -- the exact shape of what comes back ---------------------------------------


def test_deduplicate_returns_exactly_the_columns_it_promises() -> None:
    """The caller's columns and the three this step adds, in that order.

    Nothing else: a leaked index column from resetting the index, or a helper
    column of this module's own, would travel into every later step and into
    whatever the caller writes the pool out as.
    """
    pool = _pool(["CCO", "OCC", "CCN"], score=[1.0, 2.0, 3.0], source=["a", "b", "c"])
    out = deduplicate(pool, score_column="score")
    assert list(out.columns) == [
        "smiles",
        "score",
        "source",
        STRUCTURE_KEY_COLUMN,
        DUPLICATE_COUNT_COLUMN,
        SOURCES_COLUMN,
    ]
    assert out.index.tolist() == [0, 1]
    # Running it again adds nothing further, whatever the index was.
    assert list(deduplicate(out.set_index("smiles", drop=False)).columns) == list(
        out.columns
    )


# -- warnings that one thread asks not to see ---------------------------------


def _warning_calls() -> list:
    """Calls that each raise one warning, one for every place the module warns."""
    excluded = pd.DataFrame({"smiles": ["CCO", "not a smiles"], "score": [1.0, 2.0]})
    mixed = pd.DataFrame({"smiles": ["CCO", "CCN"], "score": [1.0, "x"]})
    unscored = pd.DataFrame({"smiles": ["CCO", "CCN"], "score": [None, None]})
    held = _pool(["CCO", "CCN"])
    held[STRUCTURE_KEY_COLUMN] = ["LIG-1", "LIG-2"]
    return [
        lambda: deduplicate(excluded),
        lambda: select_batch(excluded, 1),
        lambda: deduplicate(mixed, score_column="score"),
        lambda: select_batch(unscored, 1, score_column="score"),
        lambda: deduplicate(held),
    ]


@pytest.mark.parametrize("index", range(5))
def test_a_thread_can_keep_the_warnings_of_its_own_calls_from_being_shown(
    index: int,
) -> None:
    """Every place that warns is covered, and the warning is back when the block ends."""
    call = _warning_calls()[index]
    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("always")
        call()
        with candidate_selection._quiet():
            call()
        call()
    assert len(shown) == 2


def test_quiet_is_a_property_of_the_thread_that_asked_for_it() -> None:
    """A call that another thread makes meanwhile still warns."""
    call = _warning_calls()[0]
    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("always")
        with candidate_selection._quiet():
            other = threading.Thread(target=call)
            other.start()
            other.join(30)
            call()
    assert len(shown) == 1


def test_quiet_blocks_nest_and_end_with_the_error_that_leaves_them() -> None:
    """Only the outermost block turns the warnings back on, and an error turns them on too."""
    call = _warning_calls()[0]
    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("always")
        with candidate_selection._quiet():
            with candidate_selection._quiet():
                call()
            call()
        assert shown == []
        with pytest.raises(RuntimeError, match="boom"):
            with candidate_selection._quiet():
                raise RuntimeError("boom")
        call()
    assert len(shown) == 1


def test_quiet_leaves_the_warning_filters_of_the_process_alone() -> None:
    """Those belong to every thread, and a rule that one thread puts back can be undone by another."""
    before = list(warnings.filters)
    held = warnings.filters
    call = _warning_calls()[0]
    with candidate_selection._quiet():
        assert warnings.filters is held
        assert list(warnings.filters) == before
        call()
        assert warnings.filters is held
        assert list(warnings.filters) == before
    assert warnings.filters is held
    assert list(warnings.filters) == before
