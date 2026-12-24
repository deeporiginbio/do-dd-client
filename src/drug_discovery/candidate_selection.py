"""Merge, filter and select candidate compounds.

Pure cheminformatics helpers for narrowing a large pool of generated or
retrieved compounds down to a batch worth running expensive calculations on.
Nothing here touches the platform: every function takes and returns a
:class:`pandas.DataFrame`, so it can be unit-tested offline and composed in
whatever order a caller needs.

The steps are independent and usable alone:

- :func:`merge_candidates` and :func:`deduplicate` combine results from several
  sources into one pool, keyed on a normalized structure.
- :func:`filter_by_properties` applies numeric property windows, with an
  explicit rule for compounds whose property is missing.
- :func:`select_batch` cuts a pool down to a fixed budget, splitting that budget
  between the best-scoring compounds, a structurally diverse spread, and
  coverage of the distinct groups present.

Three deliberate design choices, each because the alternative hides information
from whoever reads the output:

**Missing properties are never dropped silently.** :func:`filter_by_properties`
requires ``on_missing``; there is no default. A compound with no value for a
filtered property has not failed that filter.

**Selection records why.** :func:`select_batch` returns a ``selected_by`` column
and hands on any share a strategy could not fill, so an unfillable share is
visible in the output rather than absorbed.

**Selection is repeatable.** The same pool and seed give the same batch, and the
batch does not depend on the order the rows arrive in. Pools built from a dict,
a set or an unordered query therefore select identically.

Usage::

    from deeporigin.drug_discovery.candidate_selection import (
        PropertyFilter, deduplicate, filter_by_properties, merge_candidates,
        select_batch,
    )

    pool = merge_candidates({"search": search_hits, "enumeration": analogues})
    pool = deduplicate(pool, score_column="similarity")
    pool = filter_by_properties(
        pool,
        [PropertyFilter("molecular_weight", maximum=500),
         PropertyFilter("logp", minimum=-1, maximum=5)],
        on_missing="drop",
    )
    batch = select_batch(pool, budget=2000, score_column="similarity", seed=0)
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Any, Literal

from beartype import beartype
import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.SaltRemover import SaltRemover
from rdkit.SimDivFilters import rdSimDivPickers

from deeporigin.utils.constants import (
    CANDIDATE_DEFAULT_BUDGET_SHARES,
    CANDIDATE_DEFAULT_SEED,
    CANDIDATE_DUPLICATE_COUNT_COLUMN,
    CANDIDATE_MORGAN_BITS,
    CANDIDATE_MORGAN_RADIUS,
    CANDIDATE_SELECTED_BY_COLUMN,
    CANDIDATE_SELECTION_STRATEGIES,
    CANDIDATE_SOURCES_COLUMN,
    CANDIDATE_STRUCTURE_KEY_COLUMN,
)

#: What to do with a compound whose filtered property has no value.
MissingValuePolicy = Literal["drop", "keep", "error"]

#: Any whole number, including the numpy integers pandas hands back.
_Int = int | np.integer

#: Any real number, including numpy scalars.
_Real = float | int | np.number


@dataclass(frozen=True)
class PropertyFilter:
    """An inclusive numeric window on one property column.

    At least one bound must be given. Both bounds are inclusive, so a filter
    written from a published rule of thumb keeps the compounds that rule
    describes rather than narrowly excluding its endpoints.

    Attributes:
        column: Name of the DataFrame column to test.
        minimum: Lowest acceptable value, or ``None`` for no lower bound.
        maximum: Highest acceptable value, or ``None`` for no upper bound.
    """

    column: str
    minimum: float | int | None = None
    maximum: float | int | None = None

    def __post_init__(self) -> None:
        """Reject a filter that would accept everything, nothing, or is undefined.

        Raises:
            ValueError: If both bounds are ``None``, a bound is NaN, or the
                window is inverted.
        """
        if self.minimum is None and self.maximum is None:
            raise ValueError(
                f"PropertyFilter on {self.column!r} needs a minimum, a maximum, or both."
            )
        for name, bound in (("minimum", self.minimum), ("maximum", self.maximum)):
            if bound is not None and math.isnan(float(bound)):
                raise ValueError(
                    f"PropertyFilter on {self.column!r} has a NaN {name}; "
                    "every comparison with NaN is false, so it would keep everything."
                )
        if (
            self.minimum is not None
            and self.maximum is not None
            and self.minimum > self.maximum
        ):
            raise ValueError(
                f"PropertyFilter on {self.column!r} has minimum {self.minimum} "
                f"above maximum {self.maximum}."
            )

    def describe(self) -> str:
        """Return a short human-readable form of this window."""
        if self.minimum is None:
            return f"{self.column} <= {self.maximum}"
        if self.maximum is None:
            return f"{self.column} >= {self.minimum}"
        return f"{self.minimum} <= {self.column} <= {self.maximum}"


@lru_cache(maxsize=1)
def _salt_remover() -> SaltRemover:
    """Return RDKit's salt remover, built once."""
    return SaltRemover()


@lru_cache(maxsize=1)
def _uncharger() -> rdMolStandardize.Uncharger:
    """Return a charge neutralizer, built once."""
    return rdMolStandardize.Uncharger()


@lru_cache(maxsize=1)
def _tautomer_enumerator() -> rdMolStandardize.TautomerEnumerator:
    """Return a tautomer canonicalizer that keeps stereochemistry.

    RDKit's default drops stereo at any stereocentre next to a tautomerizable
    carbonyl, which would silently merge enantiomers of most amino acids and
    ketones. Both stereo removals are switched off.
    """
    enumerator = rdMolStandardize.TautomerEnumerator()
    enumerator.SetRemoveSp3Stereo(False)
    enumerator.SetRemoveBondStereo(False)
    return enumerator


@beartype
def normalize_structure(
    smiles: str,
    *,
    strip_salts: bool = True,
    neutralize: bool = True,
    canonical_tautomer: bool = False,
    require_carbon: bool = True,
) -> str | None:
    """Return a canonical SMILES suitable for comparing two compounds.

    A plain RDKit round-trip is not enough to decide that two rows are the same
    compound: a salt form, a charged form and a tautomer of one structure all
    canonicalize differently. This applies the normalizations that make those
    agree, so :func:`deduplicate` collapses them. It is deliberately
    conservative: where it cannot tell whether two structures are the same
    compound it keeps them apart, because a missed duplicate costs a docking
    slot but a false merge silently deletes a real candidate.

    Stereochemistry is always preserved, as are isotopes: ``[13CH4]`` and
    ``C`` are different keys. Unspecified stereochemistry is not the same as
    specified stereochemistry.

    This differs from :func:`deeporigin.drug_discovery.chemistry.canonicalize_smiles`,
    which only round-trips one structure and raises on invalid input; this
    returns ``None`` instead, so a whole pool can be processed.

    Args:
        smiles: Structure to normalize.
        strip_salts: Remove counter-ions and solvents that appear in RDKit's
            standard salt list, so a hydrochloride and its free base agree.
            Fragments not on that list are kept: a drug with an unusual
            counter-ion stays distinct from its free base rather than being
            guessed at, and a genuine two-component mixture is never reduced to
            one of its components.
        neutralize: Remove formal charges where the structure allows it, so a
            carboxylate and its acid agree. Quaternary ammoniums cannot be
            neutralized and stay distinct.
        canonical_tautomer: Map to a canonical tautomer. Off by default: it is
            markedly slower, and whether two tautomers should count as one
            compound depends on what the caller is going to do with them.
            Stereochemistry is retained.
        require_carbon: Return ``None`` for a structure with no carbon atom,
            such as a bare counter-ion or an inorganic species, which should
            not take a slot in a pool of candidate compounds.

    Returns:
        The normalized canonical SMILES, or ``None`` if the structure could not
        be parsed, survived normalization empty, or contains no carbon while
        ``require_carbon`` is set.
    """
    with rdBase.BlockLogs():
        return _normalize_inner(
            smiles,
            strip_salts=strip_salts,
            neutralize=neutralize,
            canonical_tautomer=canonical_tautomer,
            require_carbon=require_carbon,
        )


def _normalize_inner(
    smiles: str,
    *,
    strip_salts: bool,
    neutralize: bool,
    canonical_tautomer: bool,
    require_carbon: bool,
) -> str | None:
    """Do the normalization. The caller suppresses RDKit's logs around this."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        mol = rdMolStandardize.Cleanup(mol)
        if strip_salts:
            mol = _salt_remover().StripMol(mol, dontRemoveEverything=True)
        if neutralize:
            mol = _uncharger().uncharge(mol)
        if canonical_tautomer:
            mol = _tautomer_enumerator().Canonicalize(mol)
        if mol is None or mol.GetNumAtoms() == 0:
            return None
        if require_carbon and not any(a.GetAtomicNum() == 6 for a in mol.GetAtoms()):
            return None
        return Chem.MolToSmiles(mol, canonical=True)
    except (
        ValueError,
        RuntimeError,
        Chem.AtomValenceException,
        Chem.KekulizeException,
    ):
        return None


@beartype
def merge_candidates(
    frames: Mapping[str, pd.DataFrame] | Iterable[pd.DataFrame],
    *,
    source_column: str = "source",
) -> pd.DataFrame:
    """Concatenate candidate frames from several sources into one pool.

    Columns are unioned, so a column present in only one source is kept and is
    null elsewhere. Nothing is deduplicated here: call :func:`deduplicate` next.

    Args:
        frames: Either a mapping of source name to frame, in which case each
            row is labelled with its source, or any iterable of frames, in which
            case no label is added unless the frames already carry one.
        source_column: Column to write the source name into. An existing column
            of that name in a source frame is kept as-is.

    Returns:
        One frame containing every input row, with a fresh index.

    Raises:
        ValueError: If no frames are given.
    """
    if isinstance(frames, Mapping):
        parts = []
        for name, frame in frames.items():
            copy = frame.copy()
            if source_column not in copy.columns:
                copy[source_column] = name
            parts.append(copy)
    else:
        parts = [frame.copy() for frame in frames]

    if not parts:
        raise ValueError("merge_candidates needs at least one frame.")
    return pd.concat(parts, ignore_index=True, sort=False)


@beartype
def deduplicate(
    df: pd.DataFrame,
    *,
    smiles_column: str = "smiles",
    score_column: str | None = None,
    higher_is_better: bool = True,
    source_column: str = "source",
    strip_salts: bool = True,
    neutralize: bool = True,
    canonical_tautomer: bool = False,
    require_carbon: bool = True,
    drop_unparsable: bool = True,
) -> pd.DataFrame:
    """Collapse rows that describe the same compound.

    Rows are keyed on :func:`normalize_structure`, so salt forms, charge states
    and (optionally) tautomers of one compound collapse together rather than
    each taking a slot in a later budget.

    When ``score_column`` is given the best-scoring row of each group is kept; a
    row with no score never beats one that has one. Otherwise the first row is
    kept. Either way the surviving row gains a count of how many rows collapsed
    into it and the set of sources it was seen in, so a compound found by two
    independent routes stays visible as such.

    Args:
        df: Candidate pool.
        smiles_column: Column holding each row's structure.
        score_column: Column to choose the surviving row by. ``None`` keeps the
            first row of each group in input order.
        higher_is_better: Whether a larger ``score_column`` value is better.
        source_column: Column naming where a row came from, if present.
        strip_salts: Passed to :func:`normalize_structure`.
        neutralize: Passed to :func:`normalize_structure`.
        canonical_tautomer: Passed to :func:`normalize_structure`.
        require_carbon: Passed to :func:`normalize_structure`.
        drop_unparsable: Drop rows with no usable structure: unparsable, empty,
            or (with ``require_carbon``) containing no carbon. When ``False``
            they are kept, each as its own group, and their structure key is
            null.

    Returns:
        One row per distinct compound, with the structure key, duplicate count
        and sources columns added. Input order is preserved and the index is
        reset.

    Raises:
        KeyError: If ``smiles_column`` or ``score_column`` is not a column.
    """
    _require_columns(df, [smiles_column] + ([score_column] if score_column else []))

    work = df.reset_index(drop=True).copy()
    keys = [
        normalize_structure(
            value,
            strip_salts=strip_salts,
            neutralize=neutralize,
            canonical_tautomer=canonical_tautomer,
            require_carbon=require_carbon,
        )
        if isinstance(value, str)
        else None
        for value in work[smiles_column]
    ]
    work[CANDIDATE_STRUCTURE_KEY_COLUMN] = pd.Series(
        keys, index=work.index, dtype="object"
    )

    if drop_unparsable:
        work = work[work[CANDIDATE_STRUCTURE_KEY_COLUMN].notna()].copy()

    # Every row gets a group id. A row with no structure key is its own group, so
    # two unparsable rows are never collapsed into each other.
    group = pd.Series(
        [
            key if isinstance(key, str) else f"\x00unparsed:{position}"
            for position, key in zip(
                work.index, work[CANDIDATE_STRUCTURE_KEY_COLUMN], strict=True
            )
        ],
        index=work.index,
        dtype="object",
    )

    counts = group.map(group.value_counts())

    if source_column in work.columns:
        sources_by_group = work.groupby(group, sort=False)[source_column].agg(
            lambda values: sorted({v for v in values if isinstance(v, str)})
        )
    else:
        sources_by_group = None

    if score_column is None:
        ranked = work
    else:
        scores = pd.to_numeric(work[score_column], errors="coerce")
        ranked = work.assign(_score=scores).sort_values(
            "_score",
            ascending=not higher_is_better,
            kind="mergesort",
            na_position="last",
        )
    survivors = ranked[~group.loc[ranked.index].duplicated(keep="first")].drop(
        columns=["_score"], errors="ignore"
    )

    survivors = survivors.copy()
    survivors[CANDIDATE_DUPLICATE_COUNT_COLUMN] = counts.loc[survivors.index].astype(
        "int64"
    )
    if sources_by_group is not None:
        survivors[CANDIDATE_SOURCES_COLUMN] = group.loc[survivors.index].map(
            sources_by_group
        )
    else:
        survivors[CANDIDATE_SOURCES_COLUMN] = [[] for _ in range(len(survivors))]

    return survivors.sort_index().reset_index(drop=True)


@beartype
def filter_by_properties(
    df: pd.DataFrame,
    filters: Sequence[PropertyFilter],
    *,
    on_missing: MissingValuePolicy,
    max_failures: _Int = 0,
    reason_column: str | None = None,
) -> pd.DataFrame:
    """Keep the compounds whose properties fall inside the given windows.

    ``on_missing`` has no default on purpose. A compound with no measured value
    for a filtered property has not failed that filter, and silently treating
    the two the same is how a pool shrinks for reasons nobody can explain.

    Args:
        df: Candidate pool.
        filters: Windows to apply. An empty sequence keeps everything.
        on_missing: What to do when a filtered property is null for a row.
            ``"drop"`` counts it as a failure, ``"keep"`` ignores it, and
            ``"error"`` raises. Use ``"error"`` when the pool is supposed to have
            been fully computed; it is checked for every filter before any row is
            judged, so it does not depend on which other filters a row fails.
        max_failures: How many filters a compound may fail and still be kept.
            The default of 0 requires every filter to pass. Lipinski's rule of
            five, for instance, tolerates one violation: pass the four windows
            with ``max_failures=1``.
        reason_column: When given, no rows are removed. Instead every row is
            returned with this column set to why it would have been dropped (every
            failed window, joined by ``"; "``), or an empty string if it would
            have been kept. Use this to show a user why a pool shrank.

    Returns:
        Either the surviving rows, or, with ``reason_column``, every row plus the
        reason column. Input order and index are preserved.

    Raises:
        KeyError: If a filter names a column the frame does not have.
        TypeError: If a filtered column is not numeric.
        ValueError: If ``max_failures`` is negative, or ``on_missing`` is
            ``"error"`` and a value is missing.
    """
    max_failures = int(max_failures)
    if max_failures < 0:
        raise ValueError(f"max_failures must not be negative, got {max_failures}.")
    _require_columns(df, [f.column for f in filters])

    numeric: dict[str, np.ndarray] = {}
    for property_filter in filters:
        column = property_filter.column
        if column in numeric:
            continue
        try:
            converted = pd.to_numeric(df[column], errors="raise")
        except (ValueError, TypeError) as error:
            raise TypeError(
                f"Column {column!r} is not numeric, so it cannot be filtered on."
            ) from error
        numeric[column] = converted.to_numpy(dtype="float64", na_value=np.nan)

    if on_missing == "error":
        for column, values in numeric.items():
            if np.isnan(values).any():
                raise ValueError(
                    f"{column!r} is missing for at least one compound and "
                    "on_missing is 'error'."
                )

    size = len(df)
    failure_count = np.zeros(size, dtype="int64")
    reasons: list[list[str]] = [[] for _ in range(size)]

    with np.errstate(invalid="ignore"):
        for property_filter in filters:
            values = numeric[property_filter.column]
            missing = np.isnan(values)
            failed = np.zeros(size, dtype=bool)
            if property_filter.minimum is not None:
                failed |= values < property_filter.minimum
            if property_filter.maximum is not None:
                failed |= values > property_filter.maximum
            missing_fails = (
                missing if on_missing == "drop" else np.zeros(size, dtype=bool)
            )

            failure_count += failed.astype("int64") + missing_fails.astype("int64")
            for position in np.flatnonzero(failed):
                reasons[position].append(f"failed {property_filter.describe()}")
            for position in np.flatnonzero(missing_fails):
                reasons[position].append(f"missing {property_filter.column}")

    kept = failure_count <= max_failures

    if reason_column is not None:
        out = df.copy()
        out[reason_column] = [
            "" if kept[position] else "; ".join(reasons[position])
            for position in range(size)
        ]
        return out
    return df.iloc[np.flatnonzero(kept)].copy()


@beartype
def allocate_budget(total: _Int, shares: Mapping[str, _Real]) -> dict[str, int]:
    """Split a whole-number budget across named shares.

    Uses the largest-remainder method, so the parts always sum to ``total``
    exactly rather than losing or gaining a compound to rounding.

    Args:
        total: Number of slots to divide. Must not be negative.
        shares: Share per name. Need not sum to 1; they are normalized. Shares
            must not be negative and at least one must be positive.

    Returns:
        A whole number of slots per name, summing to ``total``.

    Raises:
        ValueError: If ``total`` is negative, ``shares`` is empty, any share is
            negative, or all shares are zero.
    """
    total = int(total)
    if total < 0:
        raise ValueError(f"total must not be negative, got {total}.")
    if not shares:
        raise ValueError("shares must name at least one strategy.")
    values = {name: float(value) for name, value in shares.items()}
    if any(value < 0 for value in values.values()):
        raise ValueError(f"shares must not be negative, got {dict(shares)}.")

    denominator = sum(values.values())
    if denominator <= 0:
        raise ValueError("at least one share must be positive.")

    exact = {name: total * value / denominator for name, value in values.items()}
    allocation = {name: int(value) for name, value in exact.items()}

    remaining = total - sum(allocation.values())
    if remaining:
        by_remainder = sorted(
            exact, key=lambda name: (exact[name] - allocation[name], name), reverse=True
        )
        for name in by_remainder[:remaining]:
            allocation[name] += 1
    return allocation


@beartype
def pick_diverse(
    df: pd.DataFrame,
    count: _Int,
    *,
    smiles_column: str = "smiles",
    score_column: str | None = None,
    higher_is_better: bool = True,
    seed: _Int = CANDIDATE_DEFAULT_SEED,
    radius: int = CANDIDATE_MORGAN_RADIUS,
    n_bits: int = CANDIDATE_MORGAN_BITS,
) -> pd.DataFrame:
    """Pick a structurally spread-out subset, using RDKit's MaxMin algorithm.

    MaxMin repeatedly takes the compound furthest from everything already
    picked, which gives a spread across the pool rather than a cluster around
    whatever scored best. That is also its weakness: it is drawn to outliers, so
    a pool containing junk fragments or odd structures will have them picked
    early. Apply :func:`filter_by_properties` first so the pool it sees is
    already drug-like.

    The pick is repeatable: the same pool and seed give the same subset, and the
    subset does not depend on the order of the rows, because compounds are
    considered in structure order. With ``score_column`` the best-scoring
    compound is always the first pick, so the seed only breaks ties between
    equally spread choices rather than deciding where the pick starts.

    Rows whose structure cannot be parsed are not eligible. Cost grows with the
    pool size times ``count``; expect minutes, not seconds, for a six-figure pool.

    Args:
        df: Pool to pick from.
        count: How many to pick. More than the pool holds returns the whole
            eligible pool.
        smiles_column: Column holding each row's structure.
        score_column: Column to anchor the first pick on. ``None`` leaves the
            starting point to the seed.
        higher_is_better: Whether a larger score is better.
        seed: Seed for the picker. Must not be negative, because RDKit treats a
            negative seed as 'random' and the pick would stop being repeatable.
        radius: Morgan fingerprint radius.
        n_bits: Morgan fingerprint length.

    Returns:
        The picked rows, in input order, with their original index.

    Raises:
        KeyError: If a named column is not in the frame.
        ValueError: If ``count`` or ``seed`` is negative.
    """
    count = int(count)
    seed = int(seed)
    _require_columns(df, [smiles_column] + ([score_column] if score_column else []))
    if count < 0:
        raise ValueError(f"count must not be negative, got {count}.")
    _require_nonnegative_seed(seed)
    if count == 0 or df.empty:
        return df.iloc[0:0].copy()

    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    smiles_values = df[smiles_column].to_numpy(dtype=object)

    positions: list[int] = []
    fingerprints = []
    with rdBase.BlockLogs():
        for position in _stable_positions(smiles_values):
            value = smiles_values[position]
            if not isinstance(value, str):
                continue
            mol = Chem.MolFromSmiles(value)
            if mol is None:
                continue
            positions.append(position)
            fingerprints.append(generator.GetFingerprint(mol))

    if not fingerprints:
        return df.iloc[0:0].copy()
    if count >= len(fingerprints):
        return df.iloc[sorted(positions)].copy()

    first_picks: list[int] = []
    if score_column is not None:
        scores = pd.to_numeric(df[score_column], errors="coerce").to_numpy(
            dtype="float64"
        )
        scored = [
            (index, scores[position])
            for index, position in enumerate(positions)
            if not np.isnan(scores[position])
        ]
        if scored:
            choose = max if higher_is_better else min
            first_picks = [choose(scored, key=lambda pair: pair[1])[0]]

    picked = rdSimDivPickers.MaxMinPicker().LazyBitVectorPick(
        fingerprints,
        len(fingerprints),
        count,
        firstPicks=first_picks,
        seed=seed,
    )
    chosen = sorted(positions[int(index)] for index in picked)
    return df.iloc[chosen].copy()


@beartype
def select_batch(
    df: pd.DataFrame,
    budget: _Int,
    *,
    score_column: str | None = None,
    higher_is_better: bool = True,
    group_column: str | None = None,
    smiles_column: str = "smiles",
    shares: Mapping[str, _Real] | None = None,
    seed: _Int = CANDIDATE_DEFAULT_SEED,
    strategy_column: str = CANDIDATE_SELECTED_BY_COLUMN,
    drop_unparsable: bool = True,
) -> pd.DataFrame:
    """Cut a pool down to a budget, balancing score, diversity and coverage.

    The budget is split three ways:

    - **score** takes the best-scoring compounds outright.
    - **diversity** takes a structurally spread subset of what is left, anchored
      on the best-scoring remaining compound, so the batch is not all one
      chemotype. See :func:`pick_diverse` for its bias towards outliers.
    - **coverage** takes the best remaining compound from each distinct group in
      ``group_column``, round-robin, so every group is represented before any
      group gets a second slot. Groups are visited best first, so when the share
      is smaller than the number of groups it is the strongest groups that are
      represented. This is a coarse notion of coverage: within a group it takes
      the best by score, which may be near-duplicates, and a very large group
      does not crowd out small ones but does soak up whatever share is left once
      they are exhausted. Rows with no group are not eligible for it.

    A strategy that cannot fill its share hands the remainder on in the order
    score, diversity, coverage. This happens routinely: coverage does nothing
    without ``group_column``, and both coverage and diversity run out when the
    pool is small. If every strategy runs dry while budget remains, the rest is
    taken in structure order and labelled ``fill``. A pool no larger than the
    budget is returned whole, labelled ``all``. Every row records which in
    ``strategy_column``, so a share that never filled is visible in the output.

    The result is repeatable and independent of row order: the same pool and
    seed give the same batch, and ties in score are broken by structure rather
    than by position.

    Args:
        df: Candidate pool, already filtered.
        budget: Total compounds to select.
        score_column: Column to rank by. ``None`` disables the score strategy
            and hands its share on. Rows with no score are never chosen by score.
        higher_is_better: Whether a larger score is better.
        group_column: Column naming each compound's group, for coverage.
            ``None`` disables the coverage strategy and hands its share on.
        smiles_column: Column holding each row's structure, for diversity.
        shares: Split of the budget. Defaults to
            :data:`~deeporigin.utils.constants.CANDIDATE_DEFAULT_BUDGET_SHARES`
            (0.5 / 0.3 / 0.2).
        seed: Seed for the diversity pick. Must not be negative.
        strategy_column: Column to record which strategy took each row. Must
            not already be a column.
        drop_unparsable: Exclude rows whose structure cannot be parsed. They
            cannot be run through a calculation, so by default they never take
            a slot.

    Returns:
        The selected rows in input order and with their original index, with
        ``strategy_column`` added. Works with any index, including a duplicated
        or non-monotonic one.

    Raises:
        KeyError: If a named column is not in the frame.
        ValueError: If ``budget`` or ``seed`` is negative, ``shares`` names an
            unknown strategy, or ``strategy_column`` already exists.
    """
    budget = int(budget)
    seed = int(seed)
    if budget < 0:
        raise ValueError(f"budget must not be negative, got {budget}.")
    _require_nonnegative_seed(seed)

    needed = [smiles_column]
    if score_column is not None:
        needed.append(score_column)
    if group_column is not None:
        needed.append(group_column)
    _require_columns(df, needed)
    if strategy_column in df.columns:
        raise ValueError(
            f"{strategy_column!r} is already a column; pass a different strategy_column."
        )

    resolved_shares = (
        dict(shares) if shares is not None else dict(CANDIDATE_DEFAULT_BUDGET_SHARES)
    )
    unknown = sorted(set(resolved_shares) - set(CANDIDATE_SELECTION_STRATEGIES))
    if unknown:
        raise ValueError(
            f"Unknown selection strategies {unknown}. "
            f"Allowed: {list(CANDIDATE_SELECTION_STRATEGIES)}"
        )

    # Everything below works on a frame whose labels are the row positions, so
    # selection never depends on what the caller's index looks like. The
    # caller's own index is restored from `df` at the end.
    work = df.reset_index(drop=True)

    if drop_unparsable:
        eligible = _parsable_positions(work[smiles_column].to_numpy(dtype=object))
        pool = work.iloc[eligible]
    else:
        pool = work
    # Fixed processing order, so ties and picks do not depend on row order.
    pool = pool.iloc[_stable_positions(pool[smiles_column].to_numpy(dtype=object))]

    if budget == 0 or pool.empty:
        taken: dict[int, str] = {}
    elif budget >= len(pool):
        taken = {int(label): "all" for label in pool.index}
    else:
        taken = _split_budget(
            pool,
            budget,
            resolved_shares,
            score_column=score_column,
            higher_is_better=higher_is_better,
            group_column=group_column,
            smiles_column=smiles_column,
            seed=seed,
        )

    positions = sorted(taken)
    selected = df.iloc[positions].copy()
    selected[strategy_column] = [taken[position] for position in positions]
    return selected


def _split_budget(
    pool: pd.DataFrame,
    budget: int,
    shares: Mapping[str, float],
    *,
    score_column: str | None,
    higher_is_better: bool,
    group_column: str | None,
    smiles_column: str,
    seed: int,
) -> dict[int, str]:
    """Run the strategies over ``pool`` and return ``{row label: strategy}``."""
    quotas = allocate_budget(budget, shares)
    remaining = pool
    taken: dict[int, str] = {}
    carry = 0

    for strategy in CANDIDATE_SELECTION_STRATEGIES:
        quota = quotas.get(strategy, 0) + carry
        carry = 0
        if quota <= 0:
            continue

        if strategy == "score":
            labels = _pick_by_score(remaining, quota, score_column, higher_is_better)
        elif strategy == "diversity":
            labels = pick_diverse(
                remaining,
                quota,
                smiles_column=smiles_column,
                score_column=score_column,
                higher_is_better=higher_is_better,
                seed=seed,
            ).index
        else:
            labels = _pick_for_coverage(
                remaining, quota, group_column, score_column, higher_is_better
            )

        for label in labels:
            taken[int(label)] = strategy
        carry = quota - len(labels)
        remaining = remaining.drop(index=list(labels))

    if carry > 0:
        # Every strategy ran dry while budget remained. Fill from what is left,
        # in structure order, and say so rather than pretending a strategy chose.
        for label in list(remaining.index)[:carry]:
            taken[int(label)] = "fill"
    return taken


def _pick_by_score(
    df: pd.DataFrame,
    count: int,
    score_column: str | None,
    higher_is_better: bool,
) -> pd.Index:
    """Return the labels of the ``count`` best-scoring rows."""
    if score_column is None or df.empty or count <= 0:
        return pd.Index([])
    scores = pd.to_numeric(df[score_column], errors="coerce")
    scored = df[scores.notna()].assign(_score=scores[scores.notna()])
    if scored.empty:
        return pd.Index([])
    ordered = scored.sort_values(
        "_score", ascending=not higher_is_better, kind="mergesort"
    )
    return ordered.head(count).index


def _pick_for_coverage(
    df: pd.DataFrame,
    count: int,
    group_column: str | None,
    score_column: str | None,
    higher_is_better: bool,
) -> pd.Index:
    """Return labels spreading ``count`` slots across the distinct groups.

    Takes the best remaining row of each group in turn, so every group is
    represented before any group receives a second slot. Groups are visited in
    the order of their best member, so a share smaller than the number of groups
    goes to the strongest groups rather than to whichever sort first by name.
    """
    if group_column is None or df.empty or count <= 0:
        return pd.Index([])

    grouped = df[df[group_column].notna()]
    if grouped.empty:
        return pd.Index([])

    if score_column is not None:
        scores = pd.to_numeric(grouped[score_column], errors="coerce")
        grouped = grouped.assign(_score=scores).sort_values(
            "_score",
            ascending=not higher_is_better,
            kind="mergesort",
            na_position="last",
        )

    # Insertion order is the visiting order: best group first.
    queues: dict[Any, list[int]] = {}
    for label, group in zip(grouped.index, grouped[group_column], strict=True):
        queues.setdefault(group, []).append(int(label))

    chosen: list[int] = []
    while len(chosen) < count:
        progressed = False
        for queue in queues.values():
            if not queue:
                continue
            chosen.append(queue.pop(0))
            progressed = True
            if len(chosen) == count:
                break
        if not progressed:
            break
    return pd.Index(chosen)


def _parsable_positions(values: np.ndarray) -> list[int]:
    """Return the positions whose value is a SMILES string RDKit can parse."""
    positions: list[int] = []
    with rdBase.BlockLogs():
        for position, value in enumerate(values):
            if isinstance(value, str) and Chem.MolFromSmiles(value) is not None:
                positions.append(position)
    return positions


def _stable_positions(values: Sequence[Any]) -> list[int]:
    """Return positions ordered by structure string, then by position.

    Processing rows in this order, rather than in the order they arrived, is
    what makes selection independent of row order. Non-string values sort last.
    """
    return sorted(
        range(len(values)),
        key=lambda i: (
            not isinstance(values[i], str),
            values[i] if isinstance(values[i], str) else "",
            i,
        ),
    )


def _require_nonnegative_seed(seed: int) -> None:
    """Raise if ``seed`` would make RDKit pick at random.

    Raises:
        ValueError: If ``seed`` is negative.
    """
    if seed < 0:
        raise ValueError(
            f"seed must not be negative, got {seed}. RDKit treats a negative seed "
            "as 'random', which would make the pick unrepeatable."
        )


def _require_columns(df: pd.DataFrame, columns: Iterable[str]) -> None:
    """Raise if any named column is absent.

    Raises:
        KeyError: Naming every missing column at once, rather than the first.
    """
    missing = sorted({column for column in columns if column not in df.columns})
    if missing:
        raise KeyError(
            f"DataFrame is missing column(s) {missing}. Present: {list(df.columns)}"
        )
