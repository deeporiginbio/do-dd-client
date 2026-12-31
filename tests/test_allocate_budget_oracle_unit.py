"""Check ``allocate_budget`` against a largest-remainder split in exact arithmetic.

The split is a plain rule: every name gets the whole part of its exact quota,
and the slots left over go to the names with the largest remainders, the name
that sorts last winning a tie. The checks below compute that rule on fractions
and require the function to agree, which a float computation does not do when
two remainders are equal on paper and one of them is a hair larger in floats.
"""

from fractions import Fraction
import math
import random

import pytest

from deeporigin.drug_discovery.candidate_selection import allocate_budget

NAMES = ("a", "b", "coverage", "diversity", "score", "z")
CASES = 20_000


def written(value: float | int) -> Fraction:
    """Read a share as the decimal the caller wrote.

    Args:
        value: A share.

    Returns:
        Its value as a fraction: an integer as it is, a float as the shortest
        decimal that reads back as it.
    """
    return Fraction(value) if isinstance(value, int) else Fraction(repr(value))


def exact_quotas(total: int, shares: dict[str, float | int]) -> dict[str, Fraction]:
    """Work out what each name is owed, as a fraction of a slot.

    Args:
        total: The slots to divide.
        shares: The share of each name.

    Returns:
        The exact quota of each name.
    """
    weights = {name: written(value) for name, value in shares.items()}
    whole = sum(weights.values())
    return {name: total * weight / whole for name, weight in weights.items()}


def exact_split(total: int, shares: dict[str, float | int]) -> dict[str, int]:
    """Split ``total`` by the largest-remainder rule, in exact arithmetic.

    Args:
        total: The slots to divide.
        shares: The share of each name.

    Returns:
        The slots of each name.
    """
    quotas = exact_quotas(total, shares)
    slots = {name: math.floor(quota) for name, quota in quotas.items()}
    leftover = total - sum(slots.values())
    ranked = sorted(quotas, key=lambda name: (quotas[name] - slots[name], name))
    for name in reversed(ranked[len(ranked) - leftover :] if leftover else []):
        slots[name] += 1
    return slots


def random_case(rng: random.Random) -> tuple[int, dict[str, float | int]]:
    """Draw a budget and shares of one of three kinds.

    Args:
        rng: The source of randomness.

    Returns:
        The budget and the shares: whole numbers, decimals of one to three
        places, or a few decimals that do not sit exactly in a float.
    """
    while True:
        names = rng.sample(NAMES, rng.randint(1, 5))
        kind = rng.random()
        if kind < 0.4:
            shares: dict[str, float | int] = {n: rng.randint(0, 20) for n in names}
        elif kind < 0.8:
            shares = {n: round(rng.random(), rng.randint(1, 3)) for n in names}
        else:
            choices = (0.1, 0.2, 0.3, 0.7, 1 / 3, 0.25, 0.5, 1.0)
            shares = {n: rng.choice(choices) for n in names}
        if any(value > 0 for value in shares.values()):
            break
    total = rng.choice(
        [rng.randint(0, 30), rng.randint(0, 1_000), rng.randint(0, 100_000)]
    )
    return total, shares


@pytest.mark.parametrize(
    ("total", "shares", "expected"),
    [
        # 0.5 and 3.5 tie on paper; the name that sorts last takes the slot.
        (4, {"a": 0.1, "diversity": 0.7}, {"a": 0, "diversity": 4}),
        # Whole-number shares: the quotas are 4.8, 5.6, 1.6 and 16, so ``score``
        # and ``a`` tie for the second slot and ``score`` sorts last.
        (
            28,
            {"z": 6, "score": 7, "a": 2, "diversity": 20},
            {"z": 5, "score": 6, "a": 1, "diversity": 16},
        ),
        # 0.3 is a hair below three tenths in a float, 0.5 is exact: on paper
        # ``score`` and ``diversity`` tie at one half and ``score`` sorts last.
        (
            18_370,
            {"b": 0.2, "a": 1.0, "score": 0.3, "diversity": 0.5},
            {"b": 1_837, "a": 9_185, "score": 2_756, "diversity": 4_592},
        ),
        # The quotas are 233.538..., 61.538... and 276.92...: the two remainders
        # that tie are those of ``b`` and ``diversity``; ``diversity`` sorts last.
        (
            572,
            {"b": 0.759, "diversity": 0.2, "z": 0.9},
            {"b": 233, "diversity": 62, "z": 277},
        ),
    ],
)
def test_a_tie_on_paper_is_decided_by_the_name_not_by_rounding(
    total: int, shares: dict[str, float | int], expected: dict[str, int]
) -> None:
    """Two remainders that are equal on paper give the slot to the name that sorts last."""
    assert exact_split(total, shares) == expected
    assert allocate_budget(total, shares) == expected


def test_the_split_is_the_exact_largest_remainder_split() -> None:
    """The function agrees with the rule computed on fractions in every random case."""
    rng = random.Random(20261231)
    wrong = []
    for _ in range(CASES):
        total, shares = random_case(rng)
        if allocate_budget(total, shares) != exact_split(total, shares):
            wrong.append((total, shares))

    assert not wrong, f"{len(wrong)} of {CASES} differ, the first: {wrong[:3]}"


def test_every_part_is_the_floor_or_the_ceiling_of_its_exact_quota() -> None:
    """The parts sum to the budget and none strays from its quota by a whole slot."""
    rng = random.Random(7)
    for _ in range(CASES):
        total, shares = random_case(rng)
        parts = allocate_budget(total, shares)
        quotas = exact_quotas(total, shares)

        assert sum(parts.values()) == total, (total, shares, parts)
        for name, quota in quotas.items():
            assert math.floor(quota) <= parts[name] <= math.ceil(quota), (
                total,
                shares,
                parts,
            )
            assert shares[name] > 0 or parts[name] == 0, (total, shares, parts)


def test_the_order_the_shares_are_given_in_changes_nothing() -> None:
    """The same shares in another order split the budget the same way."""
    rng = random.Random(11)
    for _ in range(2_000):
        total, shares = random_case(rng)
        names = list(shares)
        rng.shuffle(names)
        shuffled = {name: shares[name] for name in names}

        assert allocate_budget(total, shuffled) == allocate_budget(total, shares)
