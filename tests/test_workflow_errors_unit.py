"""Unit tests for the workflow exceptions."""

from __future__ import annotations

import pytest

import deeporigin.exceptions
from deeporigin.exceptions import (
    RUN_MISMATCH_FIX,
    ApprovalError,
    DeepOriginException,
    RegistrationError,
    RunMismatchError,
    StageError,
    TokenExpiryError,
    WorkflowError,
)

_MESSAGE = "no candidates are left"


def test_stage_error_is_a_deep_origin_exception_with_stage() -> None:
    """A stage error is a workflow error and a DeepOriginException that names its stage."""
    error = StageError(_MESSAGE, stage="assemble", fix="check the filters")

    assert isinstance(error, WorkflowError)
    assert isinstance(error, DeepOriginException)
    assert error.stage == "assemble"
    assert error.status is None
    assert error.level == "warning"
    assert error.title == "Workflow stopped"
    assert error.footer == "check the filters"
    assert error.user_message == _MESSAGE


def test_workflow_error_str_contains_message() -> None:
    """The text of the error carries the message and the fix, and the status is kept."""
    status = object()
    error = WorkflowError(_MESSAGE, stage="dock", status=status, fix="resume the run")

    text = str(error)

    assert _MESSAGE in text
    assert "resume the run" in text
    assert error.stage == "dock"
    assert error.status is status
    with pytest.raises(WorkflowError, match="no candidates"):
        raise error


def test_workflow_error_defaults_leave_stage_status_and_fix_empty() -> None:
    """Only the message is required."""
    error = WorkflowError(_MESSAGE)

    assert error.stage is None
    assert error.status is None
    assert error.footer is None
    assert str(error).count(_MESSAGE) == 1


def test_registration_error_defaults_and_attributes() -> None:
    """A registration error is a workflow error of the register stage with zero counts."""
    error = RegistrationError("stopped")

    assert isinstance(error, WorkflowError)
    assert error.stage == "register"
    assert (error.registered, error.unresolved, error.remaining) == (0, 0, 0)
    assert error.outcome is None
    assert error.user_message == "stopped"


def test_registration_error_keeps_its_counts_outcome_and_fix() -> None:
    """The counts, the partial result and the fix are kept as given."""
    partial = object()

    error = RegistrationError(
        "too many unresolved",
        registered=9,
        unresolved=1,
        remaining=3,
        outcome=partial,
        fix="call again",
    )

    assert (error.registered, error.unresolved, error.remaining) == (9, 1, 3)
    assert error.outcome is partial
    assert error.footer == "call again"
    with pytest.raises(WorkflowError, match="too many unresolved"):
        raise error


def test_run_mismatch_error_names_the_step_and_suggests_a_new_run_id() -> None:
    """A run mismatch is a workflow error that keeps its step and position."""
    error = RunMismatchError("inputs changed", step="dock", index="r0-s1")

    assert isinstance(error, WorkflowError)
    assert isinstance(error, DeepOriginException)
    assert (error.step, error.index) == ("dock", "r0-s1")
    assert error.stage is None
    assert error.level == "warning"
    assert error.user_message == "inputs changed"
    assert "new run id" in error.footer
    with pytest.raises(WorkflowError, match="inputs changed"):
        raise error


def test_run_mismatch_error_without_a_step_and_with_its_own_fix() -> None:
    """The step and position may be left out, and the fix may be replaced."""
    error = RunMismatchError("another project", fix="use the first project")

    assert (error.step, error.index) == ("", "")
    assert error.footer == "use the first project"


def test_approval_error_defaults_and_attributes() -> None:
    """An approval error is a workflow error that carries no amounts until it is given them."""
    error = ApprovalError("the quotes are above the cap")

    assert isinstance(error, WorkflowError)
    assert isinstance(error, DeepOriginException)
    assert error.quoted is None
    assert error.committed == 0.0
    assert error.cap is None
    assert error.outcome is None
    assert error.stage is None
    assert error.level == "warning"
    assert error.user_message == "the quotes are above the cap"


def test_approval_error_keeps_its_amounts_outcome_stage_and_fix() -> None:
    """The amounts, the partial outcome, the stage and the fix are kept as given."""
    partial = object()
    error = ApprovalError(
        "over the cap",
        quoted=12.5,
        committed=3.0,
        cap=10.0,
        outcome=partial,
        stage="dock",
        fix="raise the cap",
    )

    assert (error.quoted, error.committed, error.cap) == (12.5, 3.0, 10.0)
    assert error.outcome is partial
    assert error.stage == "dock"
    assert error.footer == "raise the cap"
    assert "raise the cap" in str(error)
    with pytest.raises(WorkflowError, match="over the cap"):
        raise error


def test_token_expiry_error_defaults_leave_the_numbers_unknown() -> None:
    """A token expiry error is a workflow error that needs only a message."""
    error = TokenExpiryError("the token is about to expire")

    assert isinstance(error, WorkflowError)
    assert isinstance(error, DeepOriginException)
    assert error.seconds_left is None
    assert error.required == 0.0
    assert error.stage is None
    assert error.footer is None
    assert error.level == "warning"
    assert error.user_message == "the token is about to expire"


def test_token_expiry_error_keeps_the_numbers_stage_status_and_fix() -> None:
    """The seconds left, the seconds required, the stage, the state and the fix are kept as given."""
    snapshot = object()
    error = TokenExpiryError(
        "too close to expiry",
        seconds_left=120.5,
        required=7200.0,
        stage="search",
        status=snapshot,
        fix="build a new client",
    )

    assert (error.seconds_left, error.required) == (120.5, 7200.0)
    assert error.stage == "search"
    assert error.status is snapshot
    assert error.footer == "build a new client"
    assert "build a new client" in str(error)
    with pytest.raises(WorkflowError, match="too close"):
        raise error


def test_run_mismatch_error_is_not_a_stage_error() -> None:
    """A mismatch is not a stage that can be resumed: calling again cannot help.

    A stage error says the step is called again once its arguments or its
    sources are corrected; a run whose inputs changed has to be given a new run
    id or its earlier inputs, so code that resumes every stage error must not
    resume this one.
    """
    error = RunMismatchError("inputs changed", step="dock", index="r0-s1")

    assert isinstance(error, WorkflowError)
    assert not isinstance(error, StageError)
    assert "RunMismatchError" in deeporigin.exceptions.__all__


def test_the_advice_a_run_mismatch_error_gives_by_default_is_a_public_name() -> None:
    """The docstring of ``fix`` points to the constant, so a caller can import it."""
    exported = deeporigin.exceptions.__all__

    assert "RUN_MISMATCH_FIX" in exported
    assert all(hasattr(deeporigin.exceptions, name) for name in exported)
    assert RunMismatchError("inputs changed").footer == (
        deeporigin.exceptions.RUN_MISMATCH_FIX
    )


def test_run_mismatch_error_carries_the_stage_and_status_like_its_siblings() -> None:
    """The raiser can say which stage stopped and in what state, as elsewhere."""
    state = object()

    error = RunMismatchError(
        "inputs changed", step="dock", index="r0-s1", stage="dock", status=state
    )

    assert error.stage == "dock"
    assert error.status is state


def test_run_mismatch_error_default_advice_can_be_replaced_or_dropped() -> None:
    """No ``fix`` means the standard advice; an empty one means no advice at all."""
    assert RunMismatchError("inputs changed").footer == RUN_MISMATCH_FIX
    assert "new run id" in RUN_MISMATCH_FIX

    silent = RunMismatchError("inputs changed", fix="")

    assert not silent.footer
    assert silent.user_message == "inputs changed"
    assert "new run id" not in str(silent)
