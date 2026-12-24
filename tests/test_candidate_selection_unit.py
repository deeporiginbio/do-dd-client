"""Unit tests for candidate_selection (no platform client)."""

from __future__ import annotations

import warnings

import pandas as pd
import pytest
from rdkit import Chem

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
from deeporigin.utils.constants import (
    CANDIDATE_DEFAULT_BUDGET_SHARES as DEFAULT_BUDGET_SHARES,
)
from deeporigin.utils.constants import (
    CANDIDATE_DUPLICATE_COUNT_COLUMN as DUPLICATE_COUNT_COLUMN,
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


# --- regression tests for review findings -----------------------------------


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


def test_genuine_two_component_mixture_is_not_reduced():
    assert normalize_structure("CCO.CCN") == normalize_structure("CCN.CCO")
    assert "." in normalize_structure("CCO.CCN")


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


# --- review round 1 ---------------------------------------------------------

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
    assert normalize_structure("C" * 5001) is None
    assert normalize_structure("C" * 50) is not None
    with pytest.warns(UserWarning, match="too large"):
        assert deduplicate(_pool(["C" * 5001, "CCO"]))["smiles"].tolist() == ["CCO"]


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
