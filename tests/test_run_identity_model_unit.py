"""Model-based checks of the rule that adopts, refuses or creates a step.

Every set of up to three executions at one position, each under this call's
inputs or under other inputs and in any of the states a listing shows, is put to
:func:`select_execution`, and the answer is judged by what a call may do with it
where money is concerned, not by the selection code:

* It never creates the step while an execution at the position holds, or will
  hold, something to read back: the same ligands would be docked and paid for
  twice.
* It never refuses a step whose position holds nothing but attempts that left
  nothing behind: an input the tool rejected must be correctable.
* It adopts what it owns first, whatever else the position holds: the oldest
  execution whose quote was confirmed, and when none was, the oldest parked
  quote. A parked quote is never chosen beside a twin that is already paid for,
  or the call would confirm its own quote and pay for the position twice.
* The order the rows arrive in does not change the answer, and neither does an
  attempt that left nothing behind.
"""

from __future__ import annotations

from collections.abc import Iterator
import functools
import itertools
from typing import Any

import pandas as pd
import pytest

from deeporigin.drug_discovery.run_identity import (
    EXECUTION_STEP_DOCK,
    committed_cost,
    counts_toward_cost,
    list_run_executions,
    param_hash,
    select_execution,
)
from deeporigin.exceptions import RunMismatchError
from tests.test_run_identity_unit import (
    CANCELLED,
    COMPLETED,
    FAILED,
    FAILED_QUOTATION,
    INDEX,
    INSUFFICIENT_FUNDS,
    PROJECT,
    QUOTED,
    REJECTION,
    RUN_ID,
    RUNNING,
    STARTED,
    FakeClient,
    make_dto,
)

THIS = {"ligands": ["a", "b"], "round": 0}
OTHER = {"ligands": ["z"], "round": 0}
THIS_HASH = param_hash(THIS)

CREATED = "Created"
QUEUED = "Queued"

KINDS: dict[str, dict[str, Any]] = {
    "created": {"status": CREATED, "quote": 1.0},
    "queued": {"status": QUEUED, "quote": 1.0},
    "quoted": {"status": QUOTED, "quote": 1.0},
    "running": {"status": RUNNING, "started": STARTED, "quote": 1.0},
    "completed": {"status": COMPLETED, "started": STARTED, "quote": 1.0},
    "failed_ran": {
        "status": FAILED,
        "started": STARTED,
        "reason": "a pod died",
        "quote": 1.0,
    },
    "failed_rejected": {"status": FAILED, "reason": REJECTION},
    "cancelled_early": {"status": CANCELLED, "quote": 1.0},
    "cancelled_ran": {"status": CANCELLED, "started": STARTED, "quote": 1.0},
    "cancelled_billed": {
        "status": CANCELLED,
        "billing": {"transactionId": "t-1"},
        "quote": 1.0,
    },
    "failed_quotation": {"status": FAILED_QUOTATION},
    "insufficient_funds": {"status": INSUFFICIENT_FUNDS, "quote": 1.0},
}

LIVE = {"created", "queued", "quoted", "running", "completed"}
"""Work that a call with the same inputs takes over as it is."""
CONFIRMED_LIVE = LIVE - {"quoted"}
"""Live work whose quote was confirmed: it is paid for, or will be, whatever its age."""
READ_BACK = {"failed_ran", "cancelled_ran"}
"""Ended after it ran: its result is read back, never made again, when asked to."""
HOLDS_RESULTS = {"created", "queued", "running", "completed"} | READ_BACK
"""Has run, is running or will run: another call may not make it again."""
DEAD = {"failed_rejected", "cancelled_early", "failed_quotation", "insufficient_funds"}
"""Left nothing behind and cost nothing: nothing to protect, nothing to adopt."""
WORTH_SOMETHING = set(KINDS) - DEAD
"""Under other inputs, stops the call: a quote to confirm or a payment made."""

SLOTS = [(kind, own) for own in (True, False) for kind in KINDS]
"""Every execution a position can hold, as (kind, under this call's inputs)."""


def listing() -> pd.DataFrame:
    """List one execution per slot, each created a second after the one before.

    Returns:
        The executions of the run, with the slot number as the ``execution_id``.
    """
    dtos = []
    for number, (kind, own) in enumerate(SLOTS):
        dtos.append(
            make_dto(
                execution_id=f"slot-{number:02d}",
                params=THIS if own else OTHER,
                created=f"2026-01-01T10:00:{number:02d}.000Z",
                **KINDS[kind],
            )
        )
    return list_run_executions(FakeClient(dtos), run_id=RUN_ID, project_id=PROJECT)


ROWS = listing()
assert len(ROWS) == len(SLOTS), "every slot must be listed"
assert set(ROWS["execution_id"]) == {f"slot-{n:02d}" for n in range(len(SLOTS))}
SLOT_OF = {f"slot-{n:02d}": n for n in range(len(SLOTS))}


@functools.cache
def answer(slots: tuple[int, ...], adopt_failed: bool, reverse: bool = False) -> Any:
    """Ask the rule about a position that holds the executions of some slots.

    Args:
        slots: The slots the position holds.
        adopt_failed: Whether a call that reads back failed work is asking.
        reverse: Whether the rows arrive newest first.

    Returns:
        The slot of the execution adopted, ``"create"`` when it returns nothing,
        or ``"refuse"`` when it raises the refusal.
    """
    rows = ROWS.iloc[list(reversed(slots) if reverse else slots)]
    try:
        chosen = select_execution(
            rows,
            step=EXECUTION_STEP_DOCK,
            index=INDEX,
            hash=THIS_HASH,
            adopt_failed=adopt_failed,
        )
    except RunMismatchError:
        return "refuse"
    return "create" if chosen is None else SLOT_OF[chosen["execution_id"]]


REPRESENTATIVES = (
    ("completed", True),
    ("quoted", True),
    ("failed_ran", True),
    ("cancelled_billed", True),
    ("cancelled_early", True),
    ("completed", False),
    ("quoted", False),
    ("failed_ran", False),
    ("cancelled_billed", False),
    ("failed_quotation", False),
)
"""One kind of each behaviour, under the call's inputs and under other inputs.

Positions of three executions are drawn from these only, so that the
enumeration stays fast; positions of one and two use every kind.
"""
REPRESENTATIVE_SLOTS = tuple(SLOTS.index(slot) for slot in REPRESENTATIVES)


def positions(sizes: tuple[int, ...]) -> Iterator[tuple[int, ...]]:
    """Enumerate the sets of slots of the given sizes, in slot order.

    Args:
        sizes: How many executions a position holds.

    Yields:
        The slots of one position: every kind for up to two executions, the
        representative kinds for three.
    """
    for size in sizes:
        pool = REPRESENTATIVE_SLOTS if size >= 3 else range(len(SLOTS))
        yield from itertools.combinations(sorted(pool), size)


def kinds_of(slots: tuple[int, ...], own: bool) -> list[str]:
    """Name the kinds of the executions of a position under the inputs asked about.

    Args:
        slots: The slots the position holds.
        own: Whether to take the ones under this call's inputs.

    Returns:
        Their kinds, oldest first.
    """
    return [SLOTS[s][0] for s in slots if SLOTS[s][1] == own]


def slot_of(slots: tuple[int, ...], own: bool, wanted: set[str]) -> int | None:
    """Find the oldest execution of the given kinds under the inputs asked about.

    Args:
        slots: The slots the position holds.
        own: Whether to look at this call's inputs.
        wanted: The kinds.

    Returns:
        Its slot, or ``None``.
    """
    return next(
        (s for s in slots if SLOTS[s][1] == own and SLOTS[s][0] in wanted), None
    )


def broken(found: list[str]) -> str:
    """Make the failure message of a check that collected its counter-examples.

    Args:
        found: The counter-examples, as text.

    Returns:
        A message with the first few.
    """
    return f"{len(found)} counter-example(s), the first: " + " | ".join(found[:5])


def describe(slots: tuple[int, ...], adopt_failed: bool, got: Any) -> str:
    """Spell out one counter-example.

    Args:
        slots: The slots the position holds.
        adopt_failed: What the call asked for.
        got: What the rule answered.

    Returns:
        The text.
    """
    held = ", ".join(
        f"{'own' if SLOTS[s][1] else 'other'} {SLOTS[s][0]}" for s in slots
    )
    return f"[{held}] adopt_failed={adopt_failed} -> {got}"


def test_a_step_is_never_created_beside_something_that_holds_a_result() -> None:
    """A call that reads back failed work creates only where nothing was run or parked."""
    found = []
    for slots in positions((1, 2, 3)):
        got = answer(slots, adopt_failed=True)
        if got != "create":
            continue
        held = {SLOTS[s][0] for s in slots}
        if held & (HOLDS_RESULTS | {"quoted"}):
            found.append(describe(slots, True, got))
    assert not found, broken(found)


def test_a_free_step_is_created_again_only_where_no_other_inputs_ran() -> None:
    """A call that does not read back failed work recreates its own failures, not beside other inputs."""
    found = []
    for slots in positions((1, 2, 3)):
        got = answer(slots, adopt_failed=False)
        own = kinds_of(slots, True)
        other = kinds_of(slots, False)
        if got == "create" and (set(other) & WORTH_SOMETHING or set(own) & LIVE):
            found.append(describe(slots, False, got))
    assert not found, broken(found)


def test_a_step_is_refused_only_beside_other_inputs_that_are_worth_something() -> None:
    """The refusal needs an execution of other inputs that can be adopted or was paid for, and nothing of its own to take."""
    found = []
    for slots in positions((1, 2, 3)):
        for adopt_failed in (False, True):
            got = answer(slots, adopt_failed)
            own = kinds_of(slots, True)
            other = kinds_of(slots, False)
            takes_own = bool(set(own) & LIVE) or (
                adopt_failed and bool(set(own) & READ_BACK)
            )
            should_refuse = bool(set(other) & WORTH_SOMETHING) and not takes_own
            if (got == "refuse") != should_refuse:
                found.append(describe(slots, adopt_failed, got))
    assert not found, broken(found)


def test_a_call_adopts_its_oldest_confirmed_execution_then_its_oldest_quote_then_its_oldest_failed_one() -> (
    None
):
    """What the call owns is taken before anything else is looked at: a confirmed execution beats a parked quote, and the oldest of a kind wins."""
    found = []
    for slots in positions((1, 2, 3)):
        for adopt_failed in (False, True):
            got = answer(slots, adopt_failed)
            want = slot_of(slots, True, CONFIRMED_LIVE)
            if want is None:
                want = slot_of(slots, True, LIVE)
            if want is None and adopt_failed:
                want = slot_of(slots, True, READ_BACK)
            if want is not None and got != want:
                found.append(describe(slots, adopt_failed, got) + f" (wanted {want})")
            if want is None and isinstance(got, int):
                found.append(describe(slots, adopt_failed, got) + " (nothing to adopt)")
    assert not found, broken(found)


def test_the_answer_does_not_depend_on_the_order_the_rows_arrive_in() -> None:
    """Rows are ordered by the rule itself, so a listing served the other way round gives the same answer."""
    found = []
    for slots in positions((1, 2, 3)):
        for adopt_failed in (False, True):
            forward = answer(slots, adopt_failed)
            backward = answer(slots, adopt_failed, reverse=True)
            if forward != backward:
                found.append(describe(slots, adopt_failed, f"{forward} vs {backward}"))
    assert not found, broken(found)


@pytest.mark.parametrize("adopt_failed", [False, True])
def test_an_attempt_that_left_nothing_behind_never_changes_the_answer(
    adopt_failed: bool,
) -> None:
    """A rejected create, a failed quote or a quote cancelled before it ran is invisible to the rule."""
    dead = [s for s, (kind, _) in enumerate(SLOTS) if kind in DEAD]
    found = []
    for slots in positions((0, 1)):
        base = answer(slots, adopt_failed) if slots else "create"
        for extra in dead:
            if extra in slots:
                continue
            got = answer(tuple(sorted(slots + (extra,))), adopt_failed)
            if got != base:
                found.append(
                    describe(slots + (extra,), adopt_failed, f"{got} not {base}")
                )
    assert not found, broken(found)


@pytest.mark.parametrize("adopt_failed", [False, True])
def test_other_inputs_that_are_worth_something_turn_a_creation_into_a_refusal(
    adopt_failed: bool,
) -> None:
    """Adding such an execution leaves an adoption alone and stops a creation."""
    worth = [
        s for s, (kind, own) in enumerate(SLOTS) if not own and kind in WORTH_SOMETHING
    ]
    found = []
    for slots in positions((0, 1)):
        base = answer(slots, adopt_failed) if slots else "create"
        for extra in worth:
            if extra in slots:
                continue
            got = answer(tuple(sorted(slots + (extra,))), adopt_failed)
            want = "refuse" if base == "create" else base
            if got != want:
                found.append(
                    describe(slots + (extra,), adopt_failed, f"{got} not {want}")
                )
    assert not found, broken(found)


def test_the_model_covers_what_the_rule_can_answer() -> None:
    """The enumeration reaches an adoption, a creation and a refusal for each flag, so it cannot pass by never reaching one."""
    seen: dict[bool, set[str]] = {False: set(), True: set()}
    for slots in positions((1, 2, 3)):
        for adopt_failed in (False, True):
            got = answer(slots, adopt_failed)
            seen[adopt_failed].add("adopt" if isinstance(got, int) else got)
    assert seen == {
        False: {"adopt", "create", "refuse"},
        True: {"adopt", "create", "refuse"},
    }


COUNTED = {
    "created",
    "queued",
    "running",
    "completed",
    "failed_ran",
    "cancelled_ran",
    "cancelled_billed",
}
"""Kinds whose quote is part of the committed cost: confirmed, or shown to have run."""


def test_what_the_rule_calls_worth_something_is_paid_for_or_a_parked_quote() -> None:
    """The cost ledger and the selection rule agree on which executions cost something.

    An execution that left nothing behind adds nothing to the committed cost
    (a rejected create is judged by its status alone, but it carries no quote
    to add), and the only execution the selection rule protects without it being
    counted is a quote that still waits for its confirm.
    """
    counted = {
        SLOTS[number][0]
        for number in range(len(SLOTS))
        if SLOTS[number][1] and counts_toward_cost(ROWS.iloc[number])
    }
    assert counted == COUNTED | {"failed_rejected"}
    assert "quote" not in KINDS["failed_rejected"]
    assert DEAD.isdisjoint(COUNTED)
    assert WORTH_SOMETHING - COUNTED == {"quoted"}


def test_the_committed_cost_adds_up_the_quotes_of_the_kinds_that_count() -> None:
    """One docking execution of every kind, each quoted at 1.0 but the rejected create, costs one per counted kind."""
    own = [number for number in range(len(SLOTS)) if SLOTS[number][1]]
    assert committed_cost(ROWS.iloc[own]) == pytest.approx(float(len(COUNTED)))
