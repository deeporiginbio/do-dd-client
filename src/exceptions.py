"""custom exceptions to surface better errors in notebooks"""

import html
import sys

from deeporigin.utils.display import _supports_color

__all__ = [
    "DeepOriginException",
    "PlatformRestrictionError",
    "WorkflowError",
    "StageError",
    "RegistrationError",
    "RunMismatchError",
    "ApprovalError",
    "TokenExpiryError",
    "RUN_MISMATCH_FIX",
    "MethodDeprecatedError",
    "install_silent_error_handler",
]


class MethodDeprecatedError(ValueError):
    """Raised when a deprecated method is called. Use the suggested replacement instead."""


class DeepOriginException(Exception):
    """Stops execution without showing a traceback, displays a styled error card."""

    def __init__(
        self,
        title="Error",
        message=None,
        fix=None,
        level="danger",
        *,
        http_status: int | None = None,
        response_data: object = None,
    ):
        super().__init__(message or title)
        self.title = title
        self.body = message or ""
        self.footer = fix
        # accepted: danger | warning | info | success | secondary
        self.level = level
        # Machine-readable evidence, kept out of notebook/console formatting.
        self.http_status = http_status
        self.response_data = response_data

    @property
    def user_message(self) -> str:
        """Plain error text for integrations, independent of notebook formatting."""
        return self.body or self.title

    def __str__(self) -> str:
        """Format exception for display. Returns minimal output in notebooks (where HTML rendering is handled separately) or formatted console output otherwise."""
        # Try to use IPython display if available (for notebooks)
        try:
            from IPython import get_ipython

            ip = get_ipython()
            if ip is not None and "pytest" not in sys.modules:
                # Prefer full detail in tracebacks and logging; the HTML card is separate.
                lines = [self.title]
                if self.body:
                    lines.append(self.body)
                if self.footer:
                    lines.append(self.footer)
                return "\n".join(lines)
        except ImportError:
            # IPython is not available; fall back to console output formatting below.
            pass

        # Format for console output
        lines = []

        # Add colored title if terminal supports it
        if _supports_color():
            level_colors = {
                "danger": "\033[91m",  # Red
                "warning": "\033[93m",  # Yellow
                "info": "\033[94m",  # Blue
                "success": "\033[92m",  # Green
                "secondary": "\033[90m",  # Gray
            }
            reset = "\033[0m"
            color = level_colors.get(self.level, reset)
            lines.append(f"{color}{self.title}{reset}")
        else:
            lines.append(self.title)

        # Add body
        if self.body:
            lines.append(self.body)

        # Add footer/fix if present
        if self.footer:
            if _supports_color():
                lines.append(f"\033[2m{self.footer}\033[0m")  # Dimmed text
            else:
                lines.append(self.footer)

        return "\n".join(lines)


class PlatformRestrictionError(DeepOriginException):
    """The platform rejected an operation under its licensing or billing rules."""

    def __init__(
        self,
        message: str,
        *,
        action: str | None = None,
        http_status=None,
        response_data=None,
    ):
        super().__init__(
            title="Operation blocked",
            message=message,
            fix=action,
            level="warning",
            http_status=http_status,
            response_data=response_data,
        )
        self.action = action

    @property
    def user_message(self) -> str:
        if not self.action:
            return self.body
        if not self.body:
            return self.action
        separator = (
            " " if self.body.rstrip().endswith((".", "!", "?", ":", ";")) else ". "
        )
        return f"{self.body.rstrip()}{separator}{self.action}"

    def __str__(self) -> str:
        return self.user_message


class WorkflowError(DeepOriginException):
    """A multi-step workflow stopped before it finished.

    Attributes:
        stage: Name of the stage that stopped, or ``None`` if it is not known.
        status: Snapshot of the workflow state when it stopped, or ``None``.
            It is typed loosely because the status type belongs to the code
            that raises the error.
    """

    def __init__(
        self,
        message: str,
        *,
        stage: str | None = None,
        status: object | None = None,
        fix: str | None = None,
    ):
        """Store the message, the stage that stopped and what to do about it.

        Args:
            message: What went wrong.
            stage: Name of the stage that stopped.
            status: Snapshot of the workflow state when it stopped.
            fix: What the caller can do next.
        """
        super().__init__(
            title="Workflow stopped",
            message=message,
            fix=fix,
            level="warning",
        )
        self.stage = stage
        self.status = status


class StageError(WorkflowError):
    """A stage could not finish.

    Raised where one step of a run stops without a result to carry on with: an
    empty pool, a rejection that is not specific to one row, an interrupt, a
    timeout and similar stops. ``stage`` names the step and ``fix`` says what
    the caller can do next.

    What to do about it depends on the step, and the message says so. A step
    that is a computation, such as assembling a pool, is simply called again
    once its arguments or its sources are corrected; nothing was left behind.
    """


class RegistrationError(WorkflowError):
    """Registering candidates as platform ligands stopped before any docking.

    It is raised before the first write when the project has no room for the
    new ligands, or when a look-up of the project's ligands cannot be trusted;
    while the writing goes on, after a chunk whose create merged into an
    existing ligand, after a single-row chunk whose ligand the look-up could
    not find, after a run of single-row chunks that left no ligand at all
    (``LIGAND_REGISTRATION_PROBE_ROWS`` of them), and when a look-up answer
    stops being a listing part way through; and after the last write when too
    many candidates could not be matched to a ligand. Ligands that were created
    stay in every case. Calling the registration again finds them and sends
    nothing for them, except where the stop is about a look-up that cannot see
    them or about rows that leave no ligand: there the message says what has to
    change first.

    Attributes:
        registered: Candidates that have a platform ligand (created or found)
            when the stop came after the first write. It is 0 for a stop before
            it, even though the look-ups for existing ligands have already run
            by then.
        unresolved: Candidates that could not be matched to a ligand.
        remaining: Candidates that still have to be created: those in chunks
            that were never sent. It is set for the stop because the project has
            no room for the new ligands and for every stop during the writing.
            It is 0 for the other stops.
        outcome: The partial result of a stop after the first write, or ``None``
            for a stop before it. It is typed loosely because the result type
            belongs to the code that raises the error.
    """

    def __init__(
        self,
        message: str,
        *,
        registered: int = 0,
        unresolved: int = 0,
        remaining: int = 0,
        outcome: object | None = None,
        fix: str | None = None,
    ):
        """Store the message, the counts and the partial result.

        Args:
            message: What went wrong.
            registered: Candidates that have a platform ligand (0 for a stop
                before the first write).
            unresolved: Candidates that could not be matched to a ligand.
            remaining: Candidates that still have to be created.
            outcome: The partial result, if there is one (none for a stop
                before the first write).
            fix: What the caller can do next.
        """
        super().__init__(message, stage="register", fix=fix)
        self.registered = registered
        self.unresolved = unresolved
        self.remaining = remaining
        self.outcome = outcome


RUN_MISMATCH_FIX = (
    "Use a new run id to start a new run, or restore the earlier inputs to "
    "continue this one."
)
"""What :class:`RunMismatchError` advises when the raiser gives no ``fix``."""


class RunMismatchError(WorkflowError):
    """A run id was used again for work it does not match.

    Every platform step of a run is recognised by its name, and the name carries
    a short hash of the step's inputs. Finding an execution of the same step and
    position under another hash, one the run could still adopt or has already
    paid for, means the run was started with other inputs, so it must not adopt
    that execution. Where a run id is bound to something else it no longer
    matches, such as another project, the raiser leaves ``step`` and ``index``
    empty; a step that has no position sets ``step`` alone.

    Attributes:
        step: The step whose inputs changed (``""`` when no step is involved).
        index: The position of the step (``""`` when no step is involved, and
            also when the step has no position).
    """

    def __init__(
        self,
        message: str,
        *,
        step: str = "",
        index: str = "",
        stage: str | None = None,
        status: object | None = None,
        fix: str | None = None,
    ):
        """Store the message, the step, its position and the state it stopped in.

        Args:
            message: What went wrong.
            step: The step whose inputs changed.
            index: The position of the step.
            stage: Name of the stage that stopped, as on every workflow error.
            status: Snapshot of the workflow state when it stopped.
            fix: What the caller can do next. ``None`` means
                :data:`RUN_MISMATCH_FIX`; an empty string means no advice at
                all.
        """
        super().__init__(
            message,
            stage=stage,
            status=status,
            fix=(RUN_MISMATCH_FIX if fix is None else fix),
        )
        self.step = step
        self.index = index


class ApprovalError(WorkflowError):
    """A step that costs money was stopped because it was not approved.

    Raised before anything is confirmed when the quotes of a set of executions,
    added to what the run has already committed, are above the spending cap the
    caller gave. Nothing was spent by the stop. Quotes are free, so raising the
    cap and calling again quotes the work again at no cost.

    It is also raised when a step that was expected to cost nothing is found
    parked as a quote, which no cap would have let through: the message names
    the step, and ``quoted``, ``committed`` and ``cap`` are then the defaults
    below, because no cap was being applied.

    Attributes:
        quoted: What was held against the cap: the total of the quotes that were
            refused, or the estimate of a stop that came before anything was
            quoted. The message says which of the two it is, and a stop on an
            estimate says so in those words. ``None`` when neither is known, as
            for a step that was never meant to be quoted at all.
        committed: What the run had already committed when it stopped.
        cap: The spending cap that applied, or ``None`` when there was none.
        outcome: The partial result when the stop came after some work had been
            read back, or ``None``. It is typed loosely because the result type
            belongs to the code that raises the error.
    """

    def __init__(
        self,
        message: str,
        *,
        quoted: float | None = None,
        committed: float = 0.0,
        cap: float | None = None,
        outcome: object | None = None,
        stage: str | None = None,
        fix: str | None = None,
    ):
        """Store the message and the amounts that decided the stop.

        Args:
            message: What went wrong.
            quoted: What was held against the cap: the total of the refused
                quotes, or the estimate when the stop came before anything was
                quoted. ``None`` when neither is known, as for a step that was
                never meant to be quoted.
            committed: What the run had already committed.
            cap: The spending cap, or ``None`` when there was none.
            outcome: The partial result, if there is one.
            stage: Name of the stage that stopped.
            fix: What the caller can do next.
        """
        super().__init__(message, stage=stage, fix=fix)
        self.quoted = quoted
        self.committed = committed
        self.cap = cap
        self.outcome = outcome


class TokenExpiryError(WorkflowError):
    """The access token is too close to its expiry for the work that was asked.

    The client reads its token once and never refreshes it, and every request is
    refused once the token has expired. A long run is therefore stopped early,
    before new work is created, instead of failing half way. Work that already
    runs on the platform carries on, and the run can be resumed with a fresh
    client and the same run id.

    Attributes:
        seconds_left: Seconds until the token expires, or ``None`` when that is
            not known.
        required: Seconds the next step needs at least, not counting the safety
            margin.
    """

    def __init__(
        self,
        message: str,
        *,
        seconds_left: float | None = None,
        required: float = 0.0,
        stage: str | None = None,
        status: object | None = None,
        fix: str | None = None,
    ):
        """Store the message and the numbers that decided the stop.

        Args:
            message: What went wrong.
            seconds_left: Seconds until the token expires, or ``None`` if unknown.
            required: Seconds the next step needs at least.
            stage: Name of the stage that stopped.
            status: Snapshot of the workflow state when it stopped.
            fix: What the caller can do next.
        """
        super().__init__(message, stage=stage, status=status, fix=fix)
        self.seconds_left = seconds_left
        self.required = required


def _silent_error_handler(shell, etype, evalue, tb, tb_offset=None):
    """Display a styled error card using Bootstrap 5.3.0."""
    try:
        from IPython.display import HTML, display
    except ImportError:
        # Fallback to console output if IPython not available
        print(str(evalue), file=sys.stderr)
        return []

    esc_title = html.escape(str(evalue.title), quote=False)
    esc_body = html.escape(str(evalue.body or ""), quote=False)
    esc_footer = html.escape(str(evalue.footer), quote=False) if evalue.footer else ""
    footer_html = (
        f'<div class="card-footer text-muted">{esc_footer}</div>' if esc_footer else ""
    )

    card_html = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    </head>
    <body>
        <div class="container-fluid px-0">
            <div class="card border-{evalue.level} mb-3 shadow-sm" style="max-width: 42rem;">
                <div class="card-header bg-{evalue.level} text-white fw-bold">
                    {esc_title}
                </div>
                <div class="card-body">
                    <div class="card-text">
                        {esc_body}
                    </div>
                </div>
                {footer_html}
            </div>
        </div>
    </body>
    </html>
    """
    display(HTML(card_html))
    return []  # suppress traceback completely


def install_silent_error_handler() -> bool:
    """Install a custom error handler for IPython notebooks that displays a styled error card."""
    try:
        from IPython import get_ipython
    except ImportError:
        return False
    ip = get_ipython()
    if ip is None or "pytest" in sys.modules:
        return False
    ip.set_custom_exc((DeepOriginException,), _silent_error_handler)
    return True


install_silent_error_handler()
