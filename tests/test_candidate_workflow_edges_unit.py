"""Unit tests for the edges of the candidate workflow's rules, one at a time.

Each test sits on a boundary or a branch that the broader tests do not reach: a
token that lasts exactly as long as a step needs, a warning for a run of one
row, an argument that is not a mapping, a docking that leaves rows unscored.
The helpers are those of the broader unit tests.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import logging
import threading
import time
from types import SimpleNamespace

import pandas as pd
import pytest

from deeporigin.drug_discovery import candidate_workflow
from deeporigin.drug_discovery.candidate_workflow import (
    _as_written,
    _checked_mapping,
    _filtered_warning,
    _TokenGuard,
)
from deeporigin.exceptions import ApprovalError, StageError, TokenExpiryError
from deeporigin.utils.constants import (
    CANDIDATE_REASON_DUPLICATE,
    CANDIDATE_REASON_UNPARSABLE_STRUCTURE,
    CANDIDATE_STRUCTURE_KEY_COLUMN,
)
from tests.test_candidate_workflow_unit import (
    EXECUTION_STEP_SEARCH,
    PROJECT,
    RUN_ID,
    FakePlatform,
    ScriptedDocking,
    ScriptedRegistration,
    _FreeStep,
    dock_dto,
    dto_of,
    make_dto,
    make_workflow,
    rig,
    runner_of,
    step_of,
    unsigned_token,
)

# -- the token guard ----------------------------------------------------------------


def test_a_token_that_lasts_exactly_as_long_as_a_step_needs_is_enough(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The margin is part of what the step needs: a token that covers it to the second is accepted."""
    monkeypatch.setattr(candidate_workflow.time, "time", lambda: 1_000.0)
    client = SimpleNamespace(token=unsigned_token(1_000.0 + 600.0 + 30.0))
    guard = _TokenGuard(client, margin_seconds=30.0, min_start_seconds=0.0)

    guard.check(required=600.0)

    client.token = unsigned_token(1_000.0 + 600.0 + 29.0)
    with pytest.raises(TokenExpiryError):
        guard.check(required=600.0)


# -- arguments --------------------------------------------------------------------


@pytest.mark.parametrize("value", [5, "shares", ["score", 1.0], (1, 2)])
def test_an_argument_that_is_not_a_mapping_is_refused_by_name(value: object) -> None:
    """A value of any other type is refused before anything reads it, and the error names the argument."""
    with pytest.raises(ValueError, match="shares must be a mapping or None"):
        _checked_mapping("shares", value)


def test_a_mapping_or_nothing_is_taken_as_it_is() -> None:
    """``None`` and any mapping pass through unchanged."""
    shares = {"score": 1.0}

    assert _checked_mapping("shares", None) is None
    assert _checked_mapping("shares", shares) is shares


# -- the warning for an assembly whose checks removed most of its rows --------------


def _assembly(
    n_in: int, rejected: int, repeated: int = 0
) -> candidate_workflow.StageCount:
    """Build the count of an assembly that took ``n_in`` rows and removed some of them."""
    reasons = {}
    if rejected:
        reasons[CANDIDATE_REASON_UNPARSABLE_STRUCTURE] = rejected
    if repeated:
        reasons[CANDIDATE_REASON_DUPLICATE] = repeated
    removed = rejected + repeated
    return candidate_workflow.StageCount(
        "assemble", n_in, n_in - removed, removed, 0, 0, reasons
    )


def test_a_run_of_one_row_that_the_checks_removed_gets_the_warning() -> None:
    """One row of one is all of them, so the warning is not left out because the run is small."""
    text = _filtered_warning(_assembly(1, rejected=1))

    assert text is not None
    assert "removed 1 of 1 candidate rows" in text


def test_an_assembly_that_took_nothing_has_no_warning() -> None:
    """There is no share of nothing."""
    assert _filtered_warning(_assembly(0, rejected=0)) is None


def test_the_warning_is_for_more_than_the_share_the_checks_may_remove() -> None:
    """Exactly the share is accepted; one row more is warned about."""
    n_in = 10
    allowed = int(candidate_workflow._FILTERED_WARNING_FRACTION * n_in)

    assert _filtered_warning(_assembly(n_in, rejected=allowed)) is None
    assert _filtered_warning(_assembly(n_in, rejected=allowed + 1)) is not None


def test_rows_that_repeat_another_row_do_not_count_towards_the_warning() -> None:
    """A row that repeats another leaves in every run: it is no check removing it."""
    assert _filtered_warning(_assembly(10, rejected=0, repeated=9)) is None


# -- what a call returns ---------------------------------------------------------------


def test_a_status_cannot_be_changed_by_the_caller(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The status is a report of the run at one moment, not a handle on it."""
    status = rig(monkeypatch).workflow.status()

    with pytest.raises(FrozenInstanceError):
        status.max_cost = 0.0  # type: ignore[misc]


# -- docking that leaves rows unscored --------------------------------------------------


def test_docking_that_leaves_candidates_unscored_says_so_in_the_log(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Rows that end without a score are counted by their status in one warning."""
    docking = ScriptedDocking(
        [{"status": "skipped", "reason": "cost_cap"}, {"status": "failed"}]
    )
    setup = rig(monkeypatch, fake_docking=docking)

    with caplog.at_level(logging.WARNING, logger=candidate_workflow.logger.name):
        setup.workflow.run(max_cost=100.0)

    messages = [record.getMessage() for record in caplog.records]
    assert any(
        message.startswith("docking left candidates without a score")
        and "skipped: 1" in message
        and "failed: 1" in message
        for message in messages
    )


def test_docking_that_scores_every_candidate_logs_no_such_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A run with nothing left unscored does not warn about it."""
    setup = rig(monkeypatch)

    with caplog.at_level(logging.WARNING, logger=candidate_workflow.logger.name):
        setup.workflow.run(max_cost=100.0)

    assert not any(
        "docking left candidates without a score" in record.getMessage()
        for record in caplog.records
    )


# -- an approval error that carries no docking result ------------------------------------


def test_an_approval_error_without_a_docking_result_reaches_the_caller_as_it_is(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A refusal made before any docking has a table to keep leaves the registered candidates as they were."""
    error = ApprovalError(
        "the quotes are above the cap", quoted=99.0, committed=0.0, cap=3.0
    )
    setup = rig(monkeypatch, fake_docking=ScriptedDocking(error=error))

    with pytest.raises(ApprovalError) as raised:
        setup.workflow.run(max_cost=3.0)

    assert raised.value is error
    assert raised.value.outcome is None
    assert len(setup.workflow.candidates) == 6
    assert "dock_status" not in setup.workflow.candidates.columns


# -- a read that stops with a workflow error ----------------------------------------------


def test_a_workflow_error_raised_by_a_read_is_not_worded_again() -> None:
    """A read that already stops with a workflow error keeps its own words and its stage."""
    step = step_of(EXECUTION_STEP_SEARCH, "ecfp4")
    platform = FakePlatform([dto_of(step)])

    def refuse(dto: dict) -> None:
        raise StageError("the rows are for another structure", stage="search")

    step = _FreeStep(**{**vars(step), "read": refuse})

    with pytest.raises(StageError) as raised:
        runner_of(platform).run([step])

    assert "for another structure" in str(raised.value)
    assert "could not be read" not in str(raised.value)
    assert raised.value.stage == "search"


# -- the two free stages run side by side --------------------------------------------------


def test_a_stage_that_fails_stops_the_other_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The error of one stage is raised as soon as it happens and the other stage is told to stop."""
    workflow = make_workflow()
    workflow._client = FakePlatform([])
    entered = threading.Event()
    seen: dict[str, object] = {}

    def slow(runner: object, factory: object) -> list:
        seen["runner"] = runner
        entered.set()
        runner._stop.wait(4.0)  # type: ignore[attr-defined]
        return []

    def broken(runner: object, factory: object) -> list:
        entered.wait(2.0)
        raise StageError("the enumeration stage failed", stage="enumerate")

    monkeypatch.setattr(workflow, "_search_stage", slow)
    monkeypatch.setattr(workflow, "_enumeration_stage", broken)
    started = time.perf_counter()

    with pytest.raises(StageError, match="the enumeration stage failed"):
        workflow._run_free_steps()

    assert time.perf_counter() - started < 2.0
    assert seen["runner"]._stop.is_set()  # type: ignore[attr-defined]


# -- the dropped rows of the screen, named as their sources wrote them -----------------------


def test_the_screens_dropped_rows_are_mapped_back_to_the_structures_as_written() -> (
    None
):
    """A screened table that holds just the two columns is enough to map the keys back."""
    screened = pd.DataFrame(
        {"smiles": ["OC", "CCO"], CANDIDATE_STRUCTURE_KEY_COLUMN: ["CO", "CCO"]}
    )
    dropped = pd.DataFrame({"smiles": ["CO", "never screened"], "reason": ["a", "b"]})

    got = _as_written(dropped, screened)

    assert got["smiles"].tolist() == ["OC", "never screened"]
    assert got["reason"].tolist() == ["a", "b"]
    assert dropped["smiles"].tolist() == ["CO", "never screened"]


def test_dropped_rows_stay_as_they_are_when_the_screened_table_cannot_map_them() -> (
    None
):
    """Without both columns in the screened table there is nothing to map through."""
    dropped = pd.DataFrame({"smiles": ["CO"], "reason": ["a"]})

    for screened in (
        pd.DataFrame({"smiles": ["OC"]}),
        pd.DataFrame({CANDIDATE_STRUCTURE_KEY_COLUMN: ["CO"]}),
        pd.DataFrame({"other": [1]}),
    ):
        assert _as_written(dropped, screened) is dropped


def test_no_dropped_rows_are_returned_as_they_are() -> None:
    """An empty listing is handed back, however the screened table looks."""
    dropped = pd.DataFrame({"smiles": [], "reason": []})
    screened = pd.DataFrame({"smiles": ["OC"], CANDIDATE_STRUCTURE_KEY_COLUMN: ["CO"]})

    assert _as_written(dropped, screened) is dropped


# -- a run that has its free steps but has not docked ------------------------------------------


def free_step_row() -> dict:
    """Return the execution of one search of the run, as a listing shows it."""
    return make_dto(
        run_id=RUN_ID,
        step=EXECUTION_STEP_SEARCH,
        index="mcs",
        session=RUN_ID,
        project=PROJECT,
    )


def test_free_steps_alone_do_not_make_the_run_a_docked_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With searches on the platform and no docking yet, the pool is not compared with the project's ligands."""
    setup = rig(monkeypatch, n=6, rows=[free_step_row()], missing=6)

    setup.workflow.run(max_cost=100.0)

    assert setup.lookups.calls == []
    assert len(setup.registration.calls) == 1


def test_free_steps_alone_do_not_hide_the_layout_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The first docking call makes the layout whether or not the free steps were run by an earlier call."""
    setup = rig(
        monkeypatch,
        n=6,
        rows=[free_step_row()],
        fake_registration=ScriptedRegistration(unresolved=[5]),
    )

    with caplog.at_level(logging.WARNING, logger=candidate_workflow.logger.name):
        setup.workflow.run(max_cost=100.0)

    warned = [
        record.getMessage()
        for record in caplog.records
        if "docking layout" in record.getMessage()
    ]
    assert len(warned) == 1 and "1 of 6" in warned[0] and RUN_ID in warned[0]
    assert len(setup.docking.calls[0]["candidates"]) == 5


# -- what the tag that names the hit holds ---------------------------------------------------------


@pytest.mark.parametrize("ligand_id", ["", None, 7, ["L1"]])
def test_a_hit_with_no_usable_ligand_id_is_named_by_its_structure(
    ligand_id: object,
) -> None:
    """Only a non-empty text id names the hit; anything else falls back to the structure."""
    workflow = make_workflow()
    workflow._reference_ligand = SimpleNamespace(id=ligand_id)
    workflow._hit_smiles = "OCC"

    assert workflow._parent_label() == "CCO"


def test_a_hit_with_a_ligand_id_is_named_by_it() -> None:
    """The ligand id is the better name: it does not change with how the structure is written."""
    workflow = make_workflow()
    workflow._reference_ligand = SimpleNamespace(id="L-1")
    workflow._hit_smiles = "OCC"

    assert workflow._parent_label() == "L-1"


def test_a_hit_that_cannot_be_normalised_is_named_as_it_was_written() -> None:
    """When the structure has no normal form the text itself is the name, never nothing."""
    workflow = make_workflow()
    workflow._reference_ligand = None
    workflow._hit_smiles = "not a structure"

    assert workflow._parent_label() == "not a structure"


# -- cancelling ----------------------------------------------------------------------------------


def test_cancel_reports_the_cancellation_and_reads_no_docking_results() -> None:
    """A cancelled run is reported from the listing alone: no docking scores are read for it."""
    quote = dock_dto("QUOTED", quote=2.0, index="r0-s0")
    workflow = make_workflow()
    workflow._client = FakePlatform([quote])

    status = workflow.cancel()

    assert not any("docking results" in note for note in status.notes)
    assert status.has_gaps is None


# -- taking the annotation back from the ligands that left the final batch -----------------------


def _second_call_with_a_smaller_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> SimpleNamespace:
    """Run a call of four final candidates, then a call of the same run with two, and return the second."""
    first = rig(monkeypatch, n=6, final_size=4, run_name="my-run")
    first.workflow.run(max_cost=100.0)
    return rig(
        monkeypatch, n=6, final_size=2, run_name="my-run", platform=first.platform
    )


def _annotate_notes(setup: SimpleNamespace) -> tuple[str, ...]:
    """Return the notes of the annotate stage of the last call."""
    stage = next(s for s in setup.workflow._stages if s.stage == "annotate")
    return tuple(stage.notes)


def test_a_retraction_that_works_reports_no_failure(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """When every ligand that left the final batch is updated, nothing is said to have failed."""
    second = _second_call_with_a_smaller_batch(monkeypatch)

    with caplog.at_level(logging.WARNING, logger=candidate_workflow.logger.name):
        second.workflow.run(max_cost=100.0)

    notes = _annotate_notes(second)
    assert "retracted:2" in notes
    assert not any(note.startswith("retraction_failed") for note in notes)
    assert not any(
        "still carry the name and rank" in record.getMessage()
        for record in caplog.records
    )


def test_a_retraction_the_platform_answers_in_part_counts_both_sides(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A ligand the platform names as updated is counted as taken back, and the others as not."""
    second = _second_call_with_a_smaller_batch(monkeypatch)

    def answer(updates: list[dict]) -> dict:
        """Name only the first ligand of a retraction as updated; answer every other update in full."""
        retraction = not str(updates[0]["set"]["name"]).startswith("my-run-")
        kept = updates[:1] if retraction else updates
        return {"data": [{"id": entry["id"]} for entry in kept]}

    second.platform.entities.answer = answer

    with caplog.at_level(logging.WARNING, logger=candidate_workflow.logger.name):
        second.workflow.run(max_cost=100.0)

    notes = _annotate_notes(second)
    assert "retracted:1" in notes
    assert "retraction_failed:1" in notes
    assert any(
        record.getMessage().startswith("1 ligand(s) that left the final batch")
        for record in caplog.records
    )
