"""Check ``select_batch`` against a plain model of the passes it documents.

A batch is cut in passes. Score takes the best scores, diversity a structural
spread of what is left, coverage one row per group in turn. A share a pass
cannot fill is handed on, and rows are filled in structure order only when
every pass has run dry. Everything in that description except which rows a
diversity pass takes is a fixed rule, so the model below computes it and the
labels must agree with the function row for row.

A diversity pass is held to a weaker standard that is still exact: some order
of its rows starts from the rows the pass was given (earlier diversity rows,
then the best-scoring candidate) and takes, at every step, a row whose smallest
distance to what is picked is the largest among the candidates left. Ties make
more than one order valid, so the check searches for one. When the rows labelled
diversity could come from two passes, every first-pass set that is itself valid
is tried.

The pools are built from a fixed recipe, so a failure repeats, and the number of
pools per run is small enough for a unit test. ``allocate_budget`` is trusted
here for the quotas because its own tests check it against exact arithmetic.
"""

from collections import OrderedDict
from dataclasses import dataclass
import functools
import random
from typing import Any

import pandas as pd
import pytest
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from deeporigin.drug_discovery.candidate_selection import allocate_budget, select_batch
from deeporigin.utils.constants import (
    CANDIDATE_DEFAULT_BUDGET_SHARES,
    CANDIDATE_MORGAN_BITS,
    CANDIDATE_MORGAN_RADIUS,
    CANDIDATE_SELECTION_STRATEGIES,
)

pytestmark = pytest.mark.filterwarnings("ignore:select_batch:UserWarning")

SEEDS = tuple(range(8))
POOLS_PER_SEED = 40
TIE = 1e-12
SCAFFOLDS = (
    "{a}c1ccc({b})cc1",
    "{a}c1ccncc1{b}",
    "{a}c1ccc2[nH]c({b})cc2c1",
    "{a}c1ccc({b})s1",
    "{a}C1CCN({b})CC1",
    "{a}C1CCC({b})CC1",
    "{a}c1ccc(-c2ccc({b})cc2)cc1",
    "{a}C(=O)N{b}",
    "{a}c1cccc2ccccc12",
)
# Ring closures inside a substituent use digit 9 so they never meet the scaffold's.
SUBSTITUENTS = (
    "F",
    "Cl",
    "Br",
    "C",
    "CC",
    "O",
    "OC",
    "N",
    "N(C)C",
    "C#N",
    "C(=O)O",
    "C(=O)N",
    "S(=O)(=O)C",
    "C(F)(F)F",
    "c9ccccc9",
    "C9CC9",
    "OCC",
    "[N+](=O)[O-]",
)
UNUSABLE = (None, "", "not a structure", "C(")
SHARE_CHOICES = (
    None,
    None,
    {"score": 1},
    {"diversity": 1},
    {"coverage": 1},
    {"score": 1, "coverage": 1},
    {"diversity": 2, "score": 1},
    {"score": 0.2, "diversity": 0.3, "coverage": 0.5},
)


def usable_molecule(value: Any) -> Chem.Mol | None:
    """Parse a structure the way a usable one is defined.

    Args:
        value: A cell of the structure column.

    Returns:
        The molecule, or ``None`` for a value that is not text, does not parse
        or parses to a molecule with no atoms (an empty string does).
    """
    if not isinstance(value, str):
        return None
    mol = Chem.MolFromSmiles(value)
    return mol if mol is not None and mol.GetNumAtoms() > 0 else None


@functools.cache
def structures() -> tuple[str, ...]:
    """Build the structures every pool draws from.

    Returns:
        Distinct canonical SMILES made by putting two substituents on one of
        several scaffolds, in a fixed order.
    """
    rng = random.Random(2024)
    found: dict[str, None] = {}
    for _ in range(20_000):
        recipe = rng.choice(SCAFFOLDS).format(
            a=rng.choice(SUBSTITUENTS), b=rng.choice(SUBSTITUENTS)
        )
        mol = Chem.MolFromSmiles(recipe)
        if mol is not None:
            found.setdefault(Chem.MolToSmiles(mol), None)
        if len(found) == 400:
            break
    return tuple(found)


@dataclass
class Case:
    """One pool and the options a batch is cut with.

    Attributes:
        written: Each row's structure as written, or an unusable value.
        scores: Each row's score, ``None`` for a row with none, or ``None`` for
            no score column at all.
        groups: Each row's group, ``None`` for a row with none, or ``None`` for
            no group column at all.
        higher_is_better: Whether a larger score is better.
        budget: How many rows to select.
        shares: The share of the budget per strategy, or ``None`` for the default.
        drop_unparsable: Whether rows with no usable structure are left out.
        index: The index labels of the frame.
    """

    written: list[Any]
    scores: list[float | None] | None
    groups: list[str | None] | None
    higher_is_better: bool
    budget: int
    shares: dict[str, float] | None
    drop_unparsable: bool
    index: list[int]

    def frame(self, order: list[int] | None = None) -> pd.DataFrame:
        """Return the pool as a frame, with each row's position in ``pos``.

        Args:
            order: The rows to take, in the order to take them; all rows in
                their own order when omitted.

        Returns:
            The frame ``select_batch`` is given.
        """
        rows = range(len(self.written)) if order is None else order
        data: dict[str, list[Any]] = {
            "smiles": [self.written[i] for i in rows],
            "pos": list(rows),
        }
        if self.scores is not None:
            data["score"] = [
                float("nan") if self.scores[i] is None else self.scores[i] for i in rows
            ]
        if self.groups is not None:
            data["group"] = [self.groups[i] for i in rows]
        return pd.DataFrame(data, index=[self.index[i] for i in rows])

    def options(self) -> dict[str, Any]:
        """Return the keyword arguments ``select_batch`` is called with.

        Returns:
            The options of this case.
        """
        options: dict[str, Any] = {
            "strategy_column": "how",
            "higher_is_better": self.higher_is_better,
            "drop_unparsable": self.drop_unparsable,
        }
        if self.scores is not None:
            options["score_column"] = "score"
        if self.groups is not None:
            options["group_column"] = "group"
        if self.shares is not None:
            options["shares"] = self.shares
        return options

    def select(self, order: list[int] | None = None) -> dict[int, str]:
        """Run ``select_batch`` and read the result by row position.

        Args:
            order: The rows to give it, in the order to give them.

        Returns:
            The strategy that took each selected row, by the row's position in
            the pool.
        """
        chosen = select_batch(self.frame(order), self.budget, **self.options())
        return {
            int(pos): how for pos, how in zip(chosen["pos"], chosen["how"], strict=True)
        }


def draw_case(rng: random.Random) -> Case:
    """Draw a pool and a set of options.

    Args:
        rng: The source of randomness.

    Returns:
        A pool of 6 to 30 distinct structures, sometimes spelled another way
        and sometimes with rows that have no usable structure, with scores and
        groups present, partly missing or absent.
    """
    size = rng.randint(6, 30)
    written: list[Any] = []
    for canonical in rng.sample(structures(), size):
        mol = Chem.MolFromSmiles(canonical)
        respelt = Chem.MolToSmiles(mol, doRandom=True, canonical=False)
        written.append(respelt if rng.random() < 0.4 else canonical)
    if rng.random() < 0.15:
        for position in rng.sample(range(size), rng.randint(1, 3)):
            written[position] = rng.choice(UNUSABLE)
    scores: list[float | None] | None = None
    if rng.random() < 0.75:
        values = rng.sample(range(1000), size)
        missing = set(rng.sample(range(size), rng.randint(1, size - 1)))
        gaps = rng.random() < 0.3
        scores = [
            None if gaps and i in missing else float(v) for i, v in enumerate(values)
        ]
    groups: list[str | None] | None = None
    if rng.random() < 0.75:
        count = rng.randint(1, 6)
        groups = [
            None if rng.random() < 0.15 else f"g{rng.randrange(count)}"
            for _ in range(size)
        ]
    return Case(
        written=written,
        scores=scores,
        groups=groups,
        higher_is_better=rng.random() < 0.5,
        budget=rng.choice([rng.randint(1, size - 1)] * 8 + [0, size, size + 3]),
        shares=rng.choice(SHARE_CHOICES),
        drop_unparsable=rng.random() < 0.7,
        index=list(range(size))
        if rng.random() < 0.5
        else [rng.randrange(5) for _ in range(size)],
    )


class Distances:
    """Distances between the fingerprints of a case, as diversity measures them."""

    def __init__(self, written: list[Any]) -> None:
        """Fingerprint every usable row.

        Args:
            written: Each row's structure as written.
        """
        generator = rdFingerprintGenerator.GetMorganGenerator(
            radius=CANDIDATE_MORGAN_RADIUS, fpSize=CANDIDATE_MORGAN_BITS
        )
        self.prints = {
            i: generator.GetFingerprint(mol)
            for i, value in enumerate(written)
            if (mol := usable_molecule(value)) is not None
        }
        self.seen: dict[tuple[int, int], float] = {}

    def __call__(self, first: int, second: int) -> float:
        """Return the Tanimoto distance between two rows.

        Args:
            first: A row position.
            second: Another row position.

        Returns:
            One minus their Tanimoto similarity.
        """
        key = (first, second) if first < second else (second, first)
        if key not in self.seen:
            self.seen[key] = 1.0 - DataStructs.TanimotoSimilarity(
                self.prints[first], self.prints[second]
            )
        return self.seen[key]


def spreads(
    distance: Distances,
    candidates: list[int],
    allowed: list[int],
    already: list[int],
    anchor: int | None,
    size: int,
) -> set[frozenset[int]]:
    """Return every set a max-min pass could take.

    Args:
        distance: The distances between rows.
        candidates: The rows the pass chooses among.
        allowed: The rows worth trying, a subset of the candidates.
        already: Rows taken by an earlier pass, which the new pass starts from.
        anchor: The row the pass is told to take first, if any.
        size: How many rows the pass takes, the anchor included.

    Returns:
        Each set of ``size`` rows (not counting ``already``) that some order
        reaches by taking, at every step, a row furthest from what is picked.
    """
    found: set[frozenset[int]] = set()
    start = frozenset(already) | ({anchor} if anchor is not None else frozenset())

    @functools.cache
    def walk(done: frozenset[int]) -> None:
        """Extend a picked set by every row that is greedy-optimal."""
        taken = done - frozenset(already)
        if len(taken) >= size:
            found.add(taken)
            return
        gap = {
            row: min(distance(row, other) for other in done)
            for row in candidates
            if row not in done
        }
        if not gap:
            return
        best = max(gap.values())
        for row in allowed:
            if row in gap and gap[row] >= best - TIE:
                walk(done | {row})

    if start:
        walk(start)
    else:
        for row in allowed:
            walk(frozenset([row]))
    return found


class Model:
    """The passes ``select_batch`` documents, run on one case in plain Python."""

    def __init__(self, case: Case) -> None:
        """Work out the pool, its order and the quotas.

        Args:
            case: The pool and options.
        """
        self.case = case
        written = case.written
        usable = [i for i, value in enumerate(written) if usable_molecule(value)]
        self.canonical = {
            i: Chem.MolToSmiles(usable_molecule(written[i])) for i in usable
        }
        by_structure = sorted(usable, key=lambda i: (self.canonical[i], written[i], i))
        unusable = [i for i in range(len(written)) if i not in self.canonical]
        self.pool = by_structure if case.drop_unparsable else by_structure + unusable
        self.quotas = allocate_budget(
            case.budget, case.shares or dict(CANDIDATE_DEFAULT_BUDGET_SHARES)
        )

    def best_first(self, rows: list[int]) -> list[int]:
        """Order rows best score first; ties and missing scores keep their order.

        Args:
            rows: Row positions.

        Returns:
            The same rows, best first, those with no score last.
        """
        scores = self.case.scores
        if scores is None:
            return list(rows)

        def key(row: int) -> tuple[bool, float]:
            """Sort key: rows with a score first, better scores first."""
            value = scores[row]
            if value is None:
                return (True, 0.0)
            return (False, -value if self.case.higher_is_better else value)

        return sorted(rows, key=key)

    def coverage(self, remaining: list[int], quota: int) -> list[int]:
        """Take one row per group in turn, best group and best row first.

        Args:
            remaining: The rows still in play.
            quota: How many rows to take at most.

        Returns:
            The rows taken.
        """
        groups = self.case.groups
        if groups is None:
            return []
        queues: OrderedDict[str, list[int]] = OrderedDict()
        for row in self.best_first([i for i in remaining if groups[i] is not None]):
            queues.setdefault(groups[row], []).append(row)
        taken: list[int] = []
        depth = 0
        active = list(queues.values())
        while active and len(taken) < quota:
            for queue in active:
                taken.append(queue[depth])
                if len(taken) == quota:
                    return taken
            depth += 1
            active = [queue for queue in active if len(queue) > depth]
        return taken

    def anchor(self, candidates: list[int]) -> int | None:
        """Return the best-scoring candidate, if any has a score.

        Args:
            candidates: The rows a diversity pass chooses among.

        Returns:
            The row to start the pass from, or ``None``.
        """
        scores = self.case.scores
        if scores is None:
            return None
        scored = [i for i in candidates if scores[i] is not None]
        if not scored:
            return None
        pick = max if self.case.higher_is_better else min
        return pick(scored, key=lambda i: scores[i])

    def run(
        self, first_diversity: frozenset[int], later_diversity: frozenset[int]
    ) -> tuple[
        dict[int, str], list[tuple[list[int], list[int], list[int], int | None, int]]
    ]:
        """Run the passes, given the rows each diversity pass takes.

        Args:
            first_diversity: What a first diversity pass takes, when it takes
                fewer rows than it has candidates.
            later_diversity: The rows labelled diversity that the first pass
                did not take; a second pass takes the ones still in play.

        Returns:
            The label of every selected row by position, and for each diversity
            pass its candidates, its rows, the rows it started from, its
            anchor and how many rows it was asked for.
        """
        case = self.case
        labels: dict[int, str] = {}
        passes: list[tuple[list[int], list[int], list[int], int | None, int]] = []
        remaining = list(self.pool)

        def run(strategy: str, quota: int) -> int:
            """Take up to ``quota`` rows with ``strategy`` and return how many."""
            if quota <= 0:
                return 0
            rows: list[int]
            if strategy == "score":
                scored = [
                    i
                    for i in self.best_first(remaining)
                    if case.scores and case.scores[i] is not None
                ]
                rows = scored[:quota]
            elif strategy == "coverage":
                rows = self.coverage(remaining, quota)
            else:
                candidates = [i for i in remaining if i in self.canonical]
                if not candidates:
                    return 0
                already = sorted(i for i, how in labels.items() if how == "diversity")
                want = min(quota, len(candidates))
                if want == len(candidates):
                    rows = candidates
                elif not already:
                    rows = sorted(first_diversity)
                else:
                    rows = sorted(later_diversity & set(candidates))
                anchor = self.anchor(candidates) if want < len(candidates) else None
                passes.append((candidates, rows, already, anchor, want))
            for row in rows:
                labels[row] = strategy
                remaining.remove(row)
            return len(rows)

        carry = 0
        for strategy in CANDIDATE_SELECTION_STRATEGIES:
            quota = self.quotas.get(strategy, 0) + carry
            carry = quota - run(strategy, quota)
        for strategy in CANDIDATE_SELECTION_STRATEGIES:
            carry -= run(strategy, carry)
        for row in remaining[:carry]:
            labels[row] = "fill"
        return labels, passes


def disagreement(case: Case, got: dict[int, str]) -> str | None:
    """Say how a result differs from what the documented passes give.

    Args:
        case: The pool and options.
        got: The strategy that took each row of the result, by position.

    Returns:
        ``None`` when the result is one the passes can give, else a sentence on
        how it is not.
    """
    model = Model(case)
    if case.budget == 0 or not model.pool:
        return None if not got else f"{len(got)} rows returned for nothing to select"
    if case.budget >= len(model.pool):
        whole = {row: "all" for row in model.pool}
        return (
            None if got == whole else "a pool within the budget is not returned whole"
        )
    distance = Distances(case.written)
    taken = {row for row, how in got.items() if how == "diversity"}
    _, probe = model.run(frozenset(), frozenset())
    options: list[tuple[frozenset[int], frozenset[int]]] = [(frozenset(), frozenset())]
    if probe:
        candidates, _, _, anchor, want = probe[0]
        if want == len(candidates):
            options = [(frozenset(candidates), frozenset(taken - set(candidates)))]
        else:
            firsts = spreads(distance, candidates, sorted(taken), [], anchor, want)
            options = [(first, frozenset(taken - first)) for first in firsts]
    reason = "no first diversity pass can take exactly the rows labelled diversity"
    for first, later in options:
        labels, passes = model.run(first, later)
        if labels != got:
            wrong = {
                row: (got.get(row), labels.get(row))
                for row in set(got) | set(labels)
                if got.get(row) != labels.get(row)
            }
            reason = f"labels differ at {len(wrong)} rows, for example {dict(list(wrong.items())[:3])}"
            continue
        reason = ""
        for candidates, rows, already, anchor, want in passes[1:]:
            if want < len(candidates):
                found = spreads(
                    distance, candidates, sorted(rows), already, anchor, want
                )
                if frozenset(rows) not in found:
                    reason = "a later diversity pass does not continue the earlier one"
        if not reason:
            return None
    return reason


def cases(seed: int) -> list[Case]:
    """Draw the pools of one seed.

    Args:
        seed: The seed.

    Returns:
        The pools, the same every time.
    """
    rng = random.Random(seed)
    return [draw_case(rng) for _ in range(POOLS_PER_SEED)]


def describe(case: Case) -> str:
    """Summarise a case for a failure message.

    Args:
        case: The pool and options.

    Returns:
        One line with the options and the pool.
    """
    return (
        f"budget={case.budget} shares={case.shares} drop_unparsable={case.drop_unparsable} "
        f"higher_is_better={case.higher_is_better} scores={case.scores} groups={case.groups} "
        f"written={case.written}"
    )


def test_the_pools_have_enough_distinct_structures_to_vary() -> None:
    """The recipe yields a pool large enough that cases differ."""
    pool = structures()
    assert len(pool) == 400
    assert len(set(pool)) == 400


@pytest.mark.parametrize("seed", SEEDS)
def test_a_batch_is_what_the_documented_passes_give(seed: int) -> None:
    """Every row's label, and the validity of each diversity pass, agree."""
    for case in cases(seed):
        problem = disagreement(case, case.select())
        assert problem is None, f"{problem}: {describe(case)}"


@pytest.mark.parametrize("seed", SEEDS)
def test_a_batch_does_not_depend_on_the_order_of_the_rows(seed: int) -> None:
    """Giving the same rows in another order selects the same rows alike."""
    rng = random.Random(seed + 1000)
    for case in cases(seed):
        if not case.drop_unparsable and not all(
            usable_molecule(value) for value in case.written
        ):
            continue  # rows with no structure keep their position, which is the point
        order = list(range(len(case.written)))
        rng.shuffle(order)
        first = {case.written[p]: how for p, how in case.select().items()}
        again = {case.written[p]: how for p, how in case.select(order).items()}
        assert first == again, describe(case)


def test_a_second_diversity_pass_is_exercised_by_the_pools() -> None:
    """Some pools hand a share on to a second diversity pass, so that path is checked."""
    seen = 0
    for seed in SEEDS:
        for case in cases(seed):
            model = Model(case)
            if case.budget == 0 or case.budget >= len(model.pool):
                continue
            _, passes = model.run(frozenset(), frozenset())
            seen += len(passes) > 1
    assert seen > 0


def test_a_share_no_pass_can_use_is_filled_in_structure_order() -> None:
    """When every pass runs dry the rest of the budget is filled and labelled so."""
    rng = random.Random(5)
    case = Case(
        written=rng.sample(structures(), 6) + ["not a structure", None],
        scores=None,
        groups=None,
        higher_is_better=True,
        budget=7,
        shares=None,
        drop_unparsable=False,
        index=list(range(8)),
    )
    got = case.select()
    assert sorted(got.values()) == ["diversity"] * 6 + ["fill"]
    assert [pos for pos, how in got.items() if how == "fill"] == [6]
    assert disagreement(case, got) is None


def test_a_group_column_with_no_value_gives_the_coverage_share_to_the_next_pass() -> (
    None
):
    """When every row's group is empty there is nothing for coverage to spread over."""
    rng = random.Random(6)
    size = 10
    case = Case(
        written=rng.sample(structures(), size),
        scores=[float(position) for position in range(size)],
        groups=[None] * size,
        higher_is_better=True,
        budget=6,
        shares={"score": 0.25, "diversity": 0.25, "coverage": 0.5},
        drop_unparsable=False,
        index=list(range(size)),
    )

    got = case.select()

    assert len(got) == 6
    assert "coverage" not in got.values()
    assert disagreement(case, got) is None
