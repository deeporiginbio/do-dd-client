"""Unit tests for the workflow exceptions."""

from __future__ import annotations

import pytest

from deeporigin.exceptions import (
    DeepOriginException,
    RegistrationError,
    StageError,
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
