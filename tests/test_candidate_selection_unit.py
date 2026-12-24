"""Unit tests for candidate_selection (no platform client)."""

from __future__ import annotations

import pandas as pd
import pytest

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
