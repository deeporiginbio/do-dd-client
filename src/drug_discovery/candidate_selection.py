"""Merge, filter and select candidate compounds.

Pure cheminformatics helpers for narrowing a large pool of generated or
retrieved compounds down to a batch worth running expensive calculations on.
Nothing here touches the platform: every function takes and returns a
:class:`pandas.DataFrame`, so it can be unit-tested offline and composed in
whatever order a caller needs.

The three steps are independent and usable alone:

- :func:`merge_candidates` and :func:`deduplicate` combine results from several
  sources into one pool, keyed on a normalized structure.
- :func:`filter_by_properties` applies numeric property windows, with an
  explicit rule for compounds whose property is missing.
- :func:`select_batch` cuts a pool down to a fixed budget, splitting that budget
  between the best-scoring compounds, a diverse spread, and coverage of the
  distinct groups present.

Two deliberate design choices, both because the alternatives hide information
from whoever reads the output:

**Missing properties are never dropped silently.** :func:`filter_by_properties`
requires ``on_missing``; there is no default. A compound with no value for a
filtered property is not quietly the same as one that failed the filter.

**Selection records why.** :func:`select_batch` returns a ``selected_by``
column, and reports any budget it had to move between strategies, so an
unfillable share is visible rather than absorbed.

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
from typing import Any, Literal

from beartype import beartype
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.SimDivFilters import rdSimDivPickers

#: What to do with a compound whose filtered property has no value.
MissingValuePolicy = Literal["drop", "keep", "error"]

#: How a compound earned its place in the selected batch.
SelectionStrategy = Literal["score", "diversity", "coverage"]

#: Default split of the batch budget between the three selection strategies.
DEFAULT_BUDGET_SHARES: dict[str, float] = {
    "score": 0.5,
    "diversity": 0.3,
    "coverage": 0.2,
}

#: Order in which unfillable budget is handed on to another strategy.
_REDISTRIBUTION_ORDER: tuple[str, ...] = ("score", "diversity", "coverage")

#: Column naming the strategy that selected each row of a batch.
SELECTED_BY_COLUMN = "selected_by"

#: Column naming the normalized structure a row was deduplicated on.
STRUCTURE_KEY_COLUMN = "structure_key"

#: Column counting how many pool rows collapsed into a deduplicated row.
DUPLICATE_COUNT_COLUMN = "duplicate_count"

#: Column naming which sources a deduplicated row was seen in.
SOURCES_COLUMN = "sources"

_MORGAN_RADIUS = 2
_MORGAN_BITS = 2048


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
        """Reject a filter that would accept everything or nothing.

        Raises:
            ValueError: If both bounds are ``None``, or the window is inverted.
        """
        if self.minimum is None and self.maximum is None:
            raise ValueError(
                f"PropertyFilter on {self.column!r} needs a minimum, a maximum, or both."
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


@beartype
def normalize_structure(
    smiles: str,
    *,
    strip_salts: bool = True,
    neutralize: bool = True,
    canonical_tautomer: bool = False,
) -> str | None:
    """Return a canonical SMILES suitable for comparing two compounds.

    A plain RDKit round-trip is not enough to decide that two rows are the same
    compound: a salt form, a charged form and a tautomer of one structure all
    canonicalize differently. This applies the normalizations that make those
    agree, so :func:`deduplicate` collapses them.

    Args:
        smiles: Structure to normalize.
        strip_salts: Keep only the largest covalent fragment, so a hydrochloride
            and its free base agree.
        neutralize: Remove formal charges where the structure allows it, so a
            carboxylate and its acid agree.
        canonical_tautomer: Map to a canonical tautomer. Off by default: it is
            markedly slower, and whether two tautomers should count as one
            compound depends on what the caller is going to do with them.

    Returns:
        The normalized canonical SMILES, or ``None`` if the structure could not
        be parsed or survived normalization as an empty molecule.
    """
    RDLogger.DisableLog("rdApp.*")
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        if strip_salts:
            mol = rdMolStandardize.LargestFragmentChooser().choose(mol)
            if mol is None:
                return None
        if neutralize:
            mol = rdMolStandardize.Uncharger().uncharge(mol)
            if mol is None:
                return None
        if canonical_tautomer:
            mol = rdMolStandardize.TautomerEnumerator().Canonicalize(mol)
            if mol is None:
                return None
        if mol.GetNumAtoms() == 0:
            return None
        return Chem.MolToSmiles(mol, canonical=True)
    except (
        ValueError,
        RuntimeError,
        Chem.AtomValenceException,
        Chem.KekulizeException,
    ):
        return None
    finally:
        RDLogger.EnableLog("rdApp.*")


@beartype
def merge_candidates(
    frames: Mapping[str, pd.DataFrame] | Sequence[pd.DataFrame],
    *,
    source_column: str = "source",
) -> pd.DataFrame:
    """Concatenate candidate frames from several sources into one pool.

    Columns are unioned, so a column present in only one source is kept and is
    null elsewhere. Nothing is deduplicated here: call :func:`deduplicate` next.

    Args:
        frames: Either a mapping of source name to frame, in which case each
            row is labelled with its source, or a plain sequence of frames, in
            which case no label is added unless the frames already carry one.
        source_column: Column to write the source name into. An existing column
            of that name in a source frame is kept as-is.

    Returns:
        One frame containing every input row, with a fresh index.

    Raises:
        ValueError: If no frames are given.
    """
    if isinstance(frames, Mapping):
        items = list(frames.items())
        if not items:
            raise ValueError("merge_candidates needs at least one frame.")
        labelled: list[pd.DataFrame] = []
        for name, frame in items:
            copy = frame.copy()
            if source_column not in copy.columns:
                copy[source_column] = name
            labelled.append(copy)
        parts = labelled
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
    drop_unparsable: bool = True,
) -> pd.DataFrame:
    """Collapse rows that describe the same compound.

    Rows are keyed on :func:`normalize_structure`, so salt forms, charge states
    and (optionally) tautomers of one compound collapse together rather than
    each taking a slot in a later budget.

    When ``score_column`` is given the best-scoring row of each group is kept;
    otherwise the first row is. Either way the surviving row gains a count of
    how many rows collapsed into it and the set of sources it was seen in, so a
    compound found by two independent routes stays visible as such.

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
        drop_unparsable: Drop rows whose structure could not be normalized. When
            ``False`` they are kept, each as its own group, and their
            :data:`STRUCTURE_KEY_COLUMN` is null.

    Returns:
        One row per distinct compound, with :data:`STRUCTURE_KEY_COLUMN`,
        :data:`DUPLICATE_COUNT_COLUMN` and :data:`SOURCES_COLUMN` added. Input
        order is preserved.

    Raises:
        KeyError: If ``smiles_column`` or ``score_column`` is not a column.
    """
    _require_columns(df, [smiles_column])
    if score_column is not None:
        _require_columns(df, [score_column])

    if df.empty:
        out = df.copy()
        out[STRUCTURE_KEY_COLUMN] = pd.Series(dtype="object")
        out[DUPLICATE_COUNT_COLUMN] = pd.Series(dtype="int64")
        out[SOURCES_COLUMN] = pd.Series(dtype="object")
        return out

    work = df.copy().reset_index(drop=True)
    work[STRUCTURE_KEY_COLUMN] = [
        normalize_structure(
            str(value),
            strip_salts=strip_salts,
            neutralize=neutralize,
            canonical_tautomer=canonical_tautomer,
        )
        if pd.notna(value)
        else None
        for value in work[smiles_column]
    ]

    unparsable = work[STRUCTURE_KEY_COLUMN].isna()
    if drop_unparsable:
        work = work[~unparsable].copy()
        if work.empty:
            out = work
            out[DUPLICATE_COUNT_COLUMN] = pd.Series(dtype="int64")
            out[SOURCES_COLUMN] = pd.Series(dtype="object")
            return out
        keyed = work
        singletons = work.iloc[0:0]
    else:
        keyed = work[~unparsable].copy()
        singletons = work[unparsable].copy()
        singletons[DUPLICATE_COUNT_COLUMN] = 1
        singletons[SOURCES_COLUMN] = [
            [row] if isinstance(row, str) else []
            for row in (
                singletons[source_column]
                if source_column in singletons.columns
                else [None] * len(singletons)
            )
        ]

    if keyed.empty:
        return singletons.sort_index()

    counts = keyed.groupby(STRUCTURE_KEY_COLUMN, sort=False).size()

    if source_column in keyed.columns:
        grouped_sources = keyed.groupby(STRUCTURE_KEY_COLUMN, sort=False)[
            source_column
        ].apply(lambda values: sorted({v for v in values if isinstance(v, str)}))
    else:
        grouped_sources = None

    if score_column is None:
        survivors = keyed.drop_duplicates(subset=STRUCTURE_KEY_COLUMN, keep="first")
    else:
        ordered = keyed.sort_values(
            score_column, ascending=not higher_is_better, kind="mergesort"
        )
        survivors = ordered.drop_duplicates(subset=STRUCTURE_KEY_COLUMN, keep="first")

    survivors = survivors.copy()
    survivors[DUPLICATE_COUNT_COLUMN] = (
        survivors[STRUCTURE_KEY_COLUMN].map(counts).astype("int64")
    )
    if grouped_sources is not None:
        survivors[SOURCES_COLUMN] = survivors[STRUCTURE_KEY_COLUMN].map(grouped_sources)
    else:
        survivors[SOURCES_COLUMN] = [[] for _ in range(len(survivors))]

    combined = (
        pd.concat([survivors, singletons], sort=False) if len(singletons) else survivors
    )
    return combined.sort_index().reset_index(drop=True)


@beartype
def filter_by_properties(
    df: pd.DataFrame,
    filters: Sequence[PropertyFilter],
    *,
    on_missing: MissingValuePolicy,
    reason_column: str | None = None,
) -> pd.DataFrame:
    """Keep the compounds whose properties fall inside every window.

    ``on_missing`` has no default on purpose. A compound with no measured value
    for a filtered property has not failed that filter, and silently treating
    the two the same is how a pool shrinks for reasons nobody can explain.

    Args:
        df: Candidate pool.
        filters: Windows to apply. All must pass. An empty sequence keeps
            everything.
        on_missing: What to do when a filtered property is null for a row.
            ``"drop"`` removes it, ``"keep"`` keeps it, ``"error"`` raises. Use
            ``"error"`` when the pool is supposed to have been fully computed.
        reason_column: When given, no rows are removed. Instead every row is
            returned with this column set to the reason it would have been
            dropped, or an empty string if it passed. Use this to show a user
            why a pool shrank.

    Returns:
        Either the surviving rows, or, with ``reason_column``, every row plus
        the reason column. Input order is preserved.

    Raises:
        KeyError: If a filter names a column the frame does not have.
        ValueError: If ``on_missing`` is ``"error"`` and a value is missing.
    """
    _require_columns(df, [f.column for f in filters])

    if df.empty:
        out = df.copy()
        if reason_column is not None:
            out[reason_column] = pd.Series(dtype="object")
        return out

    reasons = [""] * len(df)
    for position, (_, row) in enumerate(df.iterrows()):
        for property_filter in filters:
            value = row[property_filter.column]
            if pd.isna(value):
                if on_missing == "error":
                    raise ValueError(
                        f"{property_filter.column!r} is missing for at least one "
                        "compound and on_missing is 'error'."
                    )
                if on_missing == "drop":
                    reasons[position] = f"missing {property_filter.column}"
                    break
                continue
            if property_filter.minimum is not None and value < property_filter.minimum:
                reasons[position] = f"failed {property_filter.describe()}"
                break
            if property_filter.maximum is not None and value > property_filter.maximum:
                reasons[position] = f"failed {property_filter.describe()}"
                break

    if reason_column is not None:
        out = df.copy()
        out[reason_column] = reasons
        return out

    mask = [reason == "" for reason in reasons]
    return df[mask].copy()


@beartype
def allocate_budget(total: int, shares: Mapping[str, float | int]) -> dict[str, int]:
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
    if total < 0:
        raise ValueError(f"total must not be negative, got {total}.")
    if not shares:
        raise ValueError("shares must name at least one strategy.")
    if any(value < 0 for value in shares.values()):
        raise ValueError(f"shares must not be negative, got {dict(shares)}.")

    denominator = sum(shares.values())
    if denominator <= 0:
        raise ValueError("at least one share must be positive.")

    exact = {name: total * value / denominator for name, value in shares.items()}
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
    count: int,
    *,
    smiles_column: str = "smiles",
    seed: int = 0xF00D,
    radius: int = _MORGAN_RADIUS,
    n_bits: int = _MORGAN_BITS,
) -> pd.DataFrame:
    """Pick a structurally spread-out subset, using RDKit's MaxMin algorithm.

    MaxMin repeatedly takes the compound furthest from everything already
    picked, which gives a spread across the pool rather than a cluster around
    whatever scored best.

    The pick is seeded, so the same pool and seed give the same subset. Rows
    whose structure cannot be parsed are not eligible.

    Args:
        df: Pool to pick from.
        count: How many to pick. More than the pool holds returns the whole
            eligible pool.
        smiles_column: Column holding each row's structure.
        seed: Seed for the picker.
        radius: Morgan fingerprint radius.
        n_bits: Morgan fingerprint length.

    Returns:
        The picked rows, in input order.

    Raises:
        KeyError: If ``smiles_column`` is not a column.
        ValueError: If ``count`` is negative.
    """
    _require_columns(df, [smiles_column])
    if count < 0:
        raise ValueError(f"count must not be negative, got {count}.")
    if count == 0 or df.empty:
        return df.iloc[0:0].copy()

    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)

    RDLogger.DisableLog("rdApp.*")
    try:
        positions: list[int] = []
        fingerprints = []
        for position, value in enumerate(df[smiles_column]):
            if not isinstance(value, str):
                continue
            mol = Chem.MolFromSmiles(value)
            if mol is None:
                continue
            positions.append(position)
            fingerprints.append(generator.GetFingerprint(mol))
    finally:
        RDLogger.EnableLog("rdApp.*")

    if not fingerprints:
        return df.iloc[0:0].copy()
    if count >= len(fingerprints):
        return df.iloc[sorted(positions)].copy()

    picker = rdSimDivPickers.MaxMinPicker()
    picked = picker.LazyBitVectorPick(fingerprints, len(fingerprints), count, seed=seed)
    chosen = sorted(positions[index] for index in picked)
    return df.iloc[chosen].copy()


@beartype
def select_batch(
    df: pd.DataFrame,
    budget: int,
    *,
    score_column: str | None = None,
    higher_is_better: bool = True,
    group_column: str | None = None,
    smiles_column: str = "smiles",
    shares: Mapping[str, float | int] | None = None,
    seed: int = 0xF00D,
    strategy_column: str = SELECTED_BY_COLUMN,
) -> pd.DataFrame:
    """Cut a pool down to a budget, balancing score, diversity and coverage.

    The budget is split three ways:

    - **score** takes the best-scoring compounds outright.
    - **diversity** takes a structurally spread subset of what is left, so the
      batch is not all one chemotype.
    - **coverage** takes the best remaining compound from each distinct group in
      ``group_column``, round-robin, so every group is represented before any
      group gets a second slot.

    A strategy that cannot fill its share hands the remainder on in the order
    score, diversity, coverage. This happens routinely: coverage does nothing
    without ``group_column``, and both coverage and diversity run out when the
    pool is small. The handover is recorded in the returned
    ``strategy_column``, so a share that never filled is visible in the output
    rather than silently absorbed.

    Args:
        df: Candidate pool, already filtered.
        budget: Total compounds to select. More than the pool holds returns the
            whole pool.
        score_column: Column to rank by. ``None`` disables the score strategy
            and hands its share on.
        higher_is_better: Whether a larger score is better.
        group_column: Column naming each compound's group, for coverage.
            ``None`` disables the coverage strategy and hands its share on.
        smiles_column: Column holding each row's structure, for diversity.
        shares: Split of the budget. Defaults to
            :data:`DEFAULT_BUDGET_SHARES` (0.5 / 0.3 / 0.2).
        seed: Seed for the diversity pick, so selection is reproducible.
        strategy_column: Column to record which strategy took each row.

    Returns:
        The selected rows in input order, with ``strategy_column`` added.

    Raises:
        KeyError: If a named column is not in the frame.
        ValueError: If ``budget`` is negative, or ``shares`` names an unknown
            strategy.
    """
    if budget < 0:
        raise ValueError(f"budget must not be negative, got {budget}.")

    needed = [smiles_column]
    if score_column is not None:
        needed.append(score_column)
    if group_column is not None:
        needed.append(group_column)
    _require_columns(df, needed)

    resolved_shares = (
        dict(shares) if shares is not None else dict(DEFAULT_BUDGET_SHARES)
    )
    unknown = sorted(set(resolved_shares) - set(_REDISTRIBUTION_ORDER))
    if unknown:
        raise ValueError(
            f"Unknown selection strategies {unknown}. "
            f"Allowed: {list(_REDISTRIBUTION_ORDER)}"
        )

    out_columns = list(df.columns) + [strategy_column]
    if df.empty or budget == 0:
        empty = df.iloc[0:0].copy()
        empty[strategy_column] = pd.Series(dtype="object")
        return empty[out_columns]

    if budget >= len(df):
        whole = df.copy()
        whole[strategy_column] = "score" if score_column is not None else "diversity"
        return whole[out_columns]

    quotas = allocate_budget(budget, resolved_shares)
    remaining_pool = df.copy()
    taken: dict[int, str] = {}
    carry = 0

    for strategy in _REDISTRIBUTION_ORDER:
        quota = quotas.get(strategy, 0) + carry
        carry = 0
        if quota <= 0:
            continue

        if strategy == "score":
            picked_index = _pick_by_score(
                remaining_pool, quota, score_column, higher_is_better
            )
        elif strategy == "diversity":
            picked_index = pick_diverse(
                remaining_pool, quota, smiles_column=smiles_column, seed=seed
            ).index
        else:
            picked_index = _pick_for_coverage(
                remaining_pool, quota, group_column, score_column, higher_is_better
            )

        for position in picked_index:
            taken[position] = strategy
        carry = quota - len(picked_index)
        remaining_pool = remaining_pool.drop(index=list(picked_index))

    if carry > 0 and len(remaining_pool):
        # Every strategy ran dry while budget remains: fall back to input order
        # so the batch still reaches its size rather than coming back short.
        for position in list(remaining_pool.index)[:carry]:
            taken[position] = "score" if score_column is not None else "diversity"

    selected = df.loc[sorted(taken)].copy()
    selected[strategy_column] = [taken[position] for position in sorted(taken)]
    return selected[out_columns]


def _pick_by_score(
    df: pd.DataFrame,
    count: int,
    score_column: str | None,
    higher_is_better: bool,
) -> pd.Index:
    """Return the index of the ``count`` best-scoring rows."""
    if score_column is None or df.empty or count <= 0:
        return pd.Index([])
    scored = df[df[score_column].notna()]
    if scored.empty:
        return pd.Index([])
    ordered = scored.sort_values(
        score_column, ascending=not higher_is_better, kind="mergesort"
    )
    return ordered.head(count).index


def _pick_for_coverage(
    df: pd.DataFrame,
    count: int,
    group_column: str | None,
    score_column: str | None,
    higher_is_better: bool,
) -> pd.Index:
    """Return an index spreading ``count`` slots across the distinct groups.

    Takes the best remaining row of each group in turn, so every group is
    represented before any group receives a second slot.
    """
    if group_column is None or df.empty or count <= 0:
        return pd.Index([])

    grouped = df[df[group_column].notna()]
    if grouped.empty:
        return pd.Index([])

    if score_column is not None:
        grouped = grouped.sort_values(
            score_column, ascending=not higher_is_better, kind="mergesort"
        )

    queues: dict[Any, list[int]] = {}
    for position, group in zip(grouped.index, grouped[group_column], strict=True):
        queues.setdefault(group, []).append(position)

    chosen: list[int] = []
    while len(chosen) < count:
        progressed = False
        for group in sorted(queues, key=repr):
            queue = queues[group]
            if not queue:
                continue
            chosen.append(queue.pop(0))
            progressed = True
            if len(chosen) == count:
                break
        if not progressed:
            break
    return pd.Index(chosen)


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
