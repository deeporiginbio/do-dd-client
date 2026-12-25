"""Constants for platform API operations."""

from typing import Literal, get_args

LEGACY_SUCCEEDED_STATUS = "Succeeded"
CANONICAL_SUCCESS_STATUS = "Completed"

PlatformStatus = Literal[
    "Quoted",
    "Created",
    "Queued",
    "Running",
    "Completed",
    "Succeeded",
    "Failed",
    "Cancelled",
    "InsufficientFunds",
    "FailedQuotation",
]

ALLOWED_STATUS_TRANSITIONS: dict[str | None, set[str]] = {
    None: {"Quoted", "Created"},
    "Quoted": {"Created", "Queued", "Running", "Cancelled"},
    "Created": {"Queued", "Running", "Failed", "Cancelled"},
    "Queued": {"Running", "Failed", "Cancelled"},
    "Running": {"Completed", "Failed", "Cancelled"},
    "Completed": set(),
    "Succeeded": set(),
    "Failed": set(),
    "Cancelled": set(),
    "InsufficientFunds": set(),
    "FailedQuotation": set(),
}

# Terminal states for tool executions
TERMINAL_STATES = {
    "Completed",
    "Succeeded",
    "Failed",
    "Cancelled",
    "Quoted",
    "InsufficientFunds",
    "FailedQuotation",
}

# Non-terminal states for tool executions
NON_TERMINAL_STATES = {"Created", "Queued", "Running"}

# Statuses tools-service writes only once the create POST has answered, or as its
# answer. A status missing here, including one added later, keeps recovery waiting.
CREATE_ANSWERED_STATES = frozenset(
    {
        "Completed",
        "Succeeded",
        "Failed",
        "Cancelled",
        "FailedQuotation",
        "InsufficientFunds",
        "PendingCallback",
        "Suspended",
        "Finishing",
    }
)

# ``estimatorOutput.method`` of a run tools-service queues as a workflow; its
# create POST answers before the run reaches ``Running``.
WORKFLOW_EXECUTION_METHOD = "workflow"

# Non-failed states for tool executions
NON_FAILED_STATES = {"Completed", "Running", "Queued", "Created"}


def normalize_platform_status(status: str | None) -> str | None:
    """Map legacy ``Succeeded`` to canonical ``Completed``.

    Args:
        status: Raw platform execution status from an API DTO.

    Returns:
        Normalized status, or ``None`` when ``status`` is ``None``.
    """
    if status == LEGACY_SUCCEEDED_STATUS:
        return CANONICAL_SUCCESS_STATUS
    return status


def is_success_status(status: str | None) -> bool:
    """Return whether ``status`` is a terminal-success execution state.

    Args:
        status: Platform execution status (raw or normalized).

    Returns:
        ``True`` for ``Completed`` or legacy ``Succeeded``.
    """
    return status in {CANONICAL_SUCCESS_STATUS, LEGACY_SUCCEEDED_STATUS}


def display_platform_status(status: str | None) -> str:
    """Return the user-facing label for a platform execution status.

    Args:
        status: Platform execution status (raw or normalized).

    Returns:
        Display label; legacy ``Succeeded`` is shown as ``Completed``.
    """
    if status is None or not str(status).strip():
        return "New"
    normalized = normalize_platform_status(str(status).strip())
    return normalized if normalized is not None else "New"


# Possible providers for files that work with the tools API
PROVIDER = Literal["ufa", "s3"]

# Activity-history visibility for a tool execution. `hidden` opts a run out of
# user-facing activity views; the run, its results and its billing still exist
# and stay visible to admin/audit. Mirrors the platform `ExecutionVisibility`
# enum (tools-service) -- an implicit cross-service contract, so these strings
# must stay equal to the server's.
ExecutionVisibility = Literal["visible", "hidden"]

# Derived from the Literal rather than restated, so the contract has exactly one
# source of truth: adding a state to `ExecutionVisibility` cannot leave the
# runtime check behind (which would accept a value statically and then reject it
# with a misleading ValueError).
EXECUTION_VISIBILITY_VALUES: frozenset[str] = frozenset(get_args(ExecutionVisibility))

# Single registry for platform tools: iterate ``TOOL_KEYS_AND_VERSIONS``
# to verify tools are registered (see keys per entry below).
# Optional fields are omitted when not applicable.
TOOL_KEYS_AND_VERSIONS: dict[str, dict[str, str]] = {
    "docking": {
        "tool_key": "deeporigin.docking",
        "tool_version": "4",
    },
    "constrained_docking": {
        "tool_key": "deeporigin.constrained-docking",
        "tool_version": "3",
    },
    "pocket_finder": {
        "tool_key": "deeporigin.pocket-finder",
        "tool_version": "3",
    },
    "mol_props": {
        "tool_key": "deeporigin.mol-props-combined",
        "tool_version": "3",
    },
    "protonation": {
        "tool_key": "deeporigin.mol-props-protonation",
        "tool_version": "1",
    },
    "konnektor": {
        "tool_key": "deeporigin.konnektor",
        "tool_version": "2",
    },
    "abfe": {
        "tool_key": "deeporigin.abfe-end-to-end",
        "tool_version": "3",
    },
    "rbfe": {
        "tool_key": "deeporigin.rbfe",
        "tool_version": "3",
    },
    "sysprep": {
        "tool_key": "deeporigin.system-prep",
        "tool_version": "2",
    },
    "protein_prep": {
        "tool_key": "deeporigin.protein-prep",
        "tool_version": "11",
    },
    "patent": {
        "tool_key": "deeporigin.draco",
        "tool_version": "1",
    },
    "enumerator": {
        "tool_key": "deeporigin.enumerator",
        "tool_version": "1",
    },
    "ligand_search": {
        "tool_key": "deeporigin.ligand-search",
        "tool_version": "3",
    },
    "admet": {
        "tool_key": "deeporigin.admet-properties",
        "tool_version": "2",
    },
    "metabolism": {
        "tool_key": "deeporigin.metabolism",
        "tool_version": "8",
    },
    "structure_report": {
        "tool_key": "deeporigin.structure-report",
        "tool_version": "3",
    },
    "uniprot_discovery": {
        "tool_key": "deeporigin.uniprot-discovery",
        "tool_version": "1",
    },
    "import_dataset": {
        "tool_key": "deeporigin.import-dataset",
        "tool_version": "4",
    },
    "secondary_pharma": {
        "tool_key": "deeporigin.secondary-pharma",
        "tool_version": "3",
    },
}
