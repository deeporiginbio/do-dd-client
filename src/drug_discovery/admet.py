"""Admet -- predict admet-now endpoints for ligands.

Backed by the platform tool ``deeporigin.admet-properties``. One :class:`Admet`
instance is configured with ligands (or an empty list for project-wide workflow
runs scoped to ``client.project_id``), then executed with a blocking
:meth:`run` (≤100 ligands) or asynchronous :meth:`start` (101+ ligands or
project-wide).

Construction fetches the live tool definition and copies its endpoint enum
into :attr:`properties`. Trim that list before :meth:`run` or :meth:`start`.
``tool_version`` is pinned to major ``"2"``.

Usage::

    from deeporigin.drug_discovery import Admet, Ligand

    ligand = Ligand.from_smiles("CCO")
    admet = Admet(ligands=[ligand])
    admet.properties = ["hERG_classification", "AMES_classification"]
    df = admet.run()

Ligands that already have predictions, or that got no prediction from this
method and admet-now version on an earlier run, are skipped by the tool, so
their values are not in that execution's :meth:`get_results`. Load stored
predictions from any past execution with :meth:`Admet.fetch_results`::

    df = Admet.fetch_results([ligand], properties=admet.properties)

Pass ``recompute=True`` to :meth:`run` or :meth:`start` to predict every ligand
again (sent to the tool as its ``recompute`` input).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any, Literal, Self
import warnings

from beartype import beartype
import pandas as pd

from deeporigin.drug_discovery.execution import Execution
from deeporigin.drug_discovery.execution_mixins import (
    AsyncExecutableMixin,
    SyncExecutableMixin,
)
from deeporigin.drug_discovery.ligand_list_file import (
    ligand_payloads,
    ligand_rows_from_inputs,
    ligands_from_rows,
    upload_ligand_list,
)
from deeporigin.drug_discovery.ligand_results import (
    backfill_smiles_from_ligands,
    fetch_result_records,
    normalize_ligands,
    platform_ligand_ids,
    resolve_client,
    unique_preserve_order,
)
from deeporigin.drug_discovery.notebook_watch_mixin import NotebookWatchMixin
from deeporigin.drug_discovery.structures.entity import remember_client
from deeporigin.drug_discovery.structures.ligand import Ligand, LigandSet
from deeporigin.exceptions import DeepOriginException
from deeporigin.platform.client import DeepOriginClient
from deeporigin.platform.constants import TOOL_KEYS_AND_VERSIONS, is_success_status
from deeporigin.platform.errors import raise_for_platform_restriction
from deeporigin.platform.project_scope import require_client_project_id
from deeporigin.utils.constants import (
    ADMET_EXECUTION_TIMEOUT_SECONDS,
    ADMET_LIGAND_LIST_UPLOAD_PREFIX,
    ADMET_MIN_BATCH_SIZE,
    ADMET_RESULT_EXPLORER_PAGE_SIZE,
    ADMET_WORKFLOW_LIGAND_THRESHOLD,
    INLINE_LIGAND_CAP,
    QUOTE_APPROVE_AMOUNT,
)
from deeporigin.utils.deprecation import resolve_recompute

_ADMET_ID_COLUMNS: tuple[str, ...] = ("ligand_id", "smiles")
_ADMET_ENUM_MISSING = (
    "Admet tool definition is missing a non-empty properties enum "
    "(inputs.properties.properties.items.enum)."
)
_RESULT_TYPE_ADMET = "admetproperty"
_RESULT_TYPE_ADMET_FAILURE = "admetfailure"


def _endpoints_from_definition(definition: dict[str, Any]) -> list[str]:
    """Return Admet endpoint names from a platform tool definition."""

    inputs = definition.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError(_ADMET_ENUM_MISSING)
    schema_properties = inputs.get("properties")
    if not isinstance(schema_properties, dict):
        raise ValueError(_ADMET_ENUM_MISSING)
    properties_field = schema_properties.get("properties")
    if not isinstance(properties_field, dict):
        raise ValueError(_ADMET_ENUM_MISSING)
    items = properties_field.get("items")
    if not isinstance(items, dict):
        raise ValueError(_ADMET_ENUM_MISSING)
    enum = items.get("enum")
    if not isinstance(enum, list) or not enum:
        raise ValueError(_ADMET_ENUM_MISSING)
    names = [item for item in enum if isinstance(item, str) and item]
    if len(names) != len(enum) or len(set(names)) != len(names):
        raise ValueError(_ADMET_ENUM_MISSING)
    return list(names)


def _validate_admet_properties(
    properties: list[str] | tuple[str, ...],
    *,
    allowed: frozenset[str],
) -> list[str]:
    """Return a copy of *properties* or raise if the selection is invalid."""

    if not properties:
        raise ValueError("properties must be non-empty.")
    if len(properties) != len(set(properties)):
        raise ValueError("properties must not contain duplicates.")
    unknown = set(properties) - allowed
    if unknown:
        by_lower = {name.lower(): name for name in allowed}
        hints = {
            u: by_lower[u.lower()] for u in sorted(unknown) if u.lower() in by_lower
        }
        hint = f" Did you mean {hints}?" if hints else ""
        raise ValueError(
            f"Unknown ADMET properties {sorted(unknown)}.{hint} "
            f"Allowed: {sorted(allowed)}"
        )
    return list(properties)


def _execution_predictions(dto: dict[str, Any]) -> list[dict[str, Any]]:
    """Return per-ligand prediction rows from an admet-properties execution DTO."""

    job_outputs = dto.get("jobOutputs")
    if not isinstance(job_outputs, dict):
        return []
    for key in ("admet_properties", "predictions"):
        rows = job_outputs.get(key)
        if isinstance(rows, list):
            return [row for row in rows if isinstance(row, dict)]
    return []


def _job_output_admet_rows(dto: dict[str, Any]) -> list[dict[str, Any]]:
    """Return prediction dict rows from ``jobOutputs`` on *dto*."""

    return _execution_predictions(dto)


def _rows_from_result_explorer(response: Any) -> list[dict[str, Any]]:
    """Extract flat ADMET prediction rows from a result-explorer response."""

    if not isinstance(response, dict):
        return []
    records = response.get("data")
    if not isinstance(records, list):
        return []
    rows: list[dict[str, Any]] = []
    for record in records:
        if not isinstance(record, dict):
            continue
        data = record.get("data")
        if isinstance(data, dict):
            rows.extend(_expand_admet_payload(data))
    return rows


def _expand_admet_payload(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Return flat ADMET rows from a result-explorer ``data`` payload."""

    nested = payload.get("admetproperties")
    if isinstance(nested, list):
        return [item for item in nested if isinstance(item, dict)]
    if "ligand_id" in payload or any(
        k.endswith(("_classification", "_regression")) for k in payload
    ):
        return [payload]
    return []


def _is_admet_property(column: str) -> bool:
    """True when *column* names an admet-now endpoint."""

    return column.endswith(("_classification", "_regression"))


def _merge_records_by_ligand(records: list[Any]) -> list[dict[str, Any]]:
    """Collapse result-explorer records into one row per ``ligand_id``.

    Each record may hold any subset of endpoints, from any execution or tool
    version. Records are applied oldest to newest by ``measured_at``, so the
    newest non-null value of each endpoint wins.
    """

    dict_records = [r for r in records if isinstance(r, dict)]
    dict_records.sort(key=lambda r: str(r.get("measured_at") or ""))
    merged: dict[str, dict[str, Any]] = {}
    for record in dict_records:
        data = record.get("data")
        if not isinstance(data, dict):
            continue
        for row in _expand_admet_payload(data):
            ligand_id = row.get("ligand_id")
            if not isinstance(ligand_id, str):
                continue
            target = merged.setdefault(ligand_id, {})
            target.update({k: v for k, v in row.items() if v is not None})
    return list(merged.values())


def _timed_rows(
    records: list[Any],
    expand: Callable[[dict[str, Any]], list[Any]],
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield ``(measured_at, row)`` for each row with a ``ligand_id`` in *records*."""

    for record in records:
        data = record.get("data") if isinstance(record, dict) else None
        if not isinstance(data, dict):
            continue
        at = str(record.get("measured_at") or "")
        for row in expand(data):
            if isinstance(row, dict) and isinstance(row.get("ligand_id"), str):
                yield at, row


def _failure_payload_rows(payload: dict[str, Any]) -> list[Any]:
    """Return ``AdmetFailure`` rows from a result-explorer ``data`` payload."""

    nested = payload.get("admetfailures")
    return nested if isinstance(nested, list) else [payload]


def _newest_value_times(records: list[Any]) -> dict[tuple[str, str], str]:
    """Return the newest ``measured_at`` per ``(ligand_id, property)`` with a value."""

    newest: dict[tuple[str, str], str] = {}
    for at, row in _timed_rows(records, _expand_admet_payload):
        for name, value in row.items():
            if value is not None and _is_admet_property(name):
                key = (row["ligand_id"], name)
                newest[key] = max(newest.get(key, ""), at)
    return newest


def _failed_properties(
    *,
    value_records: list[Any],
    failure_records: list[Any],
) -> dict[str, set[str]]:
    """Return, per ``ligand_id``, the properties whose newest attempt failed.

    An ``admetfailure`` row lists the properties admet-now returned empty for one
    ligand. It counts only while no stored value for that property is newer by
    ``measured_at``, so a later run that predicted it (e.g. ``recompute=True``) wins.
    """

    newest_value = _newest_value_times(value_records)
    failed: dict[str, set[str]] = {}
    for at, row in _timed_rows(failure_records, _failure_payload_rows):
        names = row.get("properties")
        for name in names if isinstance(names, list) else []:
            key = (row["ligand_id"], name)
            if isinstance(name, str) and (
                key not in newest_value or at > newest_value[key]
            ):
                failed.setdefault(row["ligand_id"], set()).add(name)
    return failed


def _fetch_problems(
    *,
    ligand_list: list[Ligand],
    ligand_ids: list[str],
    rows: list[dict[str, Any]],
    properties: list[str] | tuple[str, ...] | None,
    failed: dict[str, set[str]],
    failed_hint: str,
) -> list[str]:
    """Return the warning clauses :meth:`Admet.fetch_results` reports, if any."""

    found = {row["ligand_id"] for row in rows}
    problems: list[str] = []
    no_id = len(ligand_list) - len(platform_ligand_ids(ligand_list))
    if no_id:
        problems.append(f"{no_id} ligand(s) have no platform id")
    # A ligand with only failures is "never predicted" unless they cover
    # every requested property.
    not_found = [
        lig
        for lig in ligand_ids
        if lig not in found
        and not (
            lig in failed and (properties is None or set(properties) <= failed[lig])
        )
    ]
    if not_found:
        problems.append(
            f"{len(not_found)} ligand(s) have no stored predictions ({not_found[:5]})"
        )
    missing = {
        row["ligand_id"]: props
        for row in rows
        if (
            props := [
                p
                for p in properties or ()
                if row.get(p) is None and p not in failed.get(row["ligand_id"], set())
            ]
        )
    }
    if missing:
        problems.append(
            f"{len(missing)} ligand(s) lack some requested properties "
            f"({dict(list(missing.items())[:5])}); those values are NaN"
        )
    if failed:
        problems.append(failed_hint)
    return problems


def _admet_dataframe(
    rows: list[dict[str, Any]],
    properties: list[str] | tuple[str, ...] | None,
) -> pd.DataFrame:
    """Order *rows* as id columns, then *properties* (or every endpoint found).

    Requested properties absent from *rows* become ``NaN`` columns; endpoints
    not in *properties* are dropped.
    """

    df = pd.DataFrame(rows)
    if properties is not None:
        property_cols = list(properties)
    else:
        property_cols = sorted(
            col
            for col in df.columns
            if col not in _ADMET_ID_COLUMNS and _is_admet_property(col)
        )
    ordered = [c for c in _ADMET_ID_COLUMNS if c in df.columns] + property_cols
    extra = [c for c in df.columns if c not in ordered and not _is_admet_property(c)]
    return df.reindex(columns=ordered + extra)


def _skipped_ligand_count(dto: dict[str, Any], key: str = "skipped_ligands") -> int:
    """Return the total ``toolProgress[key]`` in the progress tree, else 0.

    The tool reports ligands skipped for already having predictions as
    ``skipped_ligands`` and ligands skipped after an earlier failed attempt as
    ``known_failures``. Inline runs report at ``progressReport.toolProgress``;
    workflow runs report per chunk pod under ``children``, so sum across nodes.
    """

    # ponytail: a retried pod would be counted twice; dedupe by displayName if retries show up.
    def counts(node: Any) -> Iterator[int]:
        """Yield ``key`` from *node* and its descendants."""
        if not isinstance(node, dict):
            return
        tool_progress = node.get("toolProgress")
        if isinstance(tool_progress, dict):
            skipped = tool_progress.get(key)
            if isinstance(skipped, int):
                yield skipped
        children = node.get("children")
        if isinstance(children, list):
            for child in children:
                yield from counts(child)

    return sum(counts(dto.get("progressReport")))


def _properties_from_inputs(
    inputs: dict[str, Any],
) -> tuple[str, ...] | None:
    """Restore recorded properties, or ``None`` when the payload omitted them."""

    if "properties" not in inputs or inputs.get("properties") is None:
        return None
    raw = inputs.get("properties")
    if not isinstance(raw, list):
        raise ValueError("Cannot rehydrate Admet: stored properties is not a list.")
    if not raw:
        raise ValueError("Cannot rehydrate Admet: stored properties is empty.")
    names: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item:
            raise ValueError(
                "Cannot rehydrate Admet: stored properties must be non-empty strings."
            )
        names.append(item)
    if len(names) != len(set(names)):
        raise ValueError(
            "Cannot rehydrate Admet: stored properties must not contain duplicates."
        )
    return tuple(names)


def _ligands_from_inputs(
    inputs: dict[str, Any],
    *,
    client: DeepOriginClient | None = None,
) -> list[Ligand]:
    """Rebuild ligands from stored admet ``userInputs``."""

    project = inputs.get("project")
    if isinstance(project, dict) and project.get("id"):
        return []

    rows = ligand_rows_from_inputs(inputs, client=client, label="Admet")
    if not rows:
        raise ValueError(
            "Cannot rehydrate Admet: stored inputs have no ligands, ligands_file, "
            "or project."
        )
    return remember_client(ligands_from_rows(rows, label="Admet"), client)


class Admet(
    Execution,
    SyncExecutableMixin,
    AsyncExecutableMixin,
    NotebookWatchMixin,
):
    """Predict admet-now ADMET endpoints via ``deeporigin.admet-properties``.

    ADMET prediction fields are **not** written onto ligands (contrast with
    :class:`~deeporigin.drug_discovery.molprops.Molprops`). ``run()`` and
    ``start()`` may register ligands on the platform (assigning ``id`` /
    ``project``) via :meth:`_ensure_platform_inputs`, except quote-only
    ``run(quote=True)`` which sends SMILES without syncing first.

    Use :meth:`run` for at most
    :data:`~deeporigin.utils.constants.INLINE_LIGAND_CAP` ligands
    (blocking served path). For larger batches, call :meth:`start`, then
    :meth:`wait` or :meth:`watch`, then :meth:`get_results`. Project-wide runs
    use :class:`Admet` with ``ligands=[]`` and ``client.project_id`` set; call
    :meth:`start` only.

    :meth:`get_results` returns only what that execution computed. Use
    :meth:`fetch_results` to load stored predictions for ligands from any past
    execution without starting a job.

    Attributes:
        ligands: Ligands whose SMILES are sent to the tool (empty for project runs).
        properties: Endpoint names for this run.
        method: Inference path — ``togo`` (default) or ``maplight``.
        batch_size: Ligands per workflow pod on file and project runs, or
            ``None`` for the tool default.
    """

    tool_key: str = TOOL_KEYS_AND_VERSIONS["admet"]["tool_key"]

    @beartype
    def __init__(
        self,
        *,
        ligands: list[Ligand] | LigandSet,
        method: Literal["maplight", "togo"] = "togo",
        batch_size: int | None = None,
        client: DeepOriginClient | None = None,
        tool_version: str = TOOL_KEYS_AND_VERSIONS["admet"]["tool_version"],
    ) -> None:
        """Configure an ADMET prediction run.

        Fetches the live tool definition and fills :attr:`properties` with its
        endpoint enum. Pass ``ligands=[]`` for a project-wide workflow run
        (requires ``client.project_id``).

        ``batch_size`` sets ligands per workflow pod (``batchSize``) on file
        and project runs; a smaller value fans out to more pods. It is ignored
        on inline runs, which never fan out. ``None`` uses the tool default.

        Args:
            ligands: Ligands to predict, or ``[]`` for every ligand in the
                client's project.
            method: Prediction method. Defaults to ``"togo"``.
            batch_size: Ligands per workflow pod on file and project runs.
            client: Optional API client. Uses the default if not provided.
            tool_version: Platform tool version. Defaults to the pinned major
                version in :data:`TOOL_KEYS_AND_VERSIONS`.

        Raises:
            ValueError: If ``batch_size`` is below the tool minimum (50).
        """
        if batch_size is not None and batch_size < ADMET_MIN_BATCH_SIZE:
            raise ValueError(
                f"batch_size must be at least {ADMET_MIN_BATCH_SIZE} (got {batch_size})."
            )
        super().__init__(client=client)
        self.tool_version = tool_version
        if isinstance(ligands, LigandSet):
            self._ligands: list[Ligand] = list(ligands.ligands)
        else:
            self._ligands = list(ligands)
        endpoints = self._fetch_definition_endpoints()
        self._allowed_endpoints: frozenset[str] | None = frozenset(endpoints)
        self._properties: list[str] | tuple[str, ...] | None = list(endpoints)
        self._method = method
        self._batch_size = batch_size
        self._remote_ligands_file: str | None = None
        self._recompute: bool = False

    @property
    def ligands(self) -> list[Ligand]:
        """Ligands targeted by this run (read-only)."""
        return self._ligands

    @property
    def method(self) -> str:
        """Selected admet-now inference method."""
        return self._method

    @property
    def batch_size(self) -> int | None:
        """Ligands per workflow pod, or ``None`` for the tool default."""
        return self._batch_size

    def _is_project_run(self) -> bool:
        """True when this instance targets all ligands in ``client.project_id``."""

        return len(self._ligands) == 0

    @property
    def properties(self) -> list[str] | tuple[str, ...] | None:
        """Endpoint names for this run."""
        return self._properties

    @properties.setter
    def properties(self, value: list[str]) -> None:
        """Replace the draft endpoint list with a non-empty unique subset."""
        if getattr(self, "_id", None) is not None:
            raise AttributeError(
                "cannot assign to 'properties': execution id is already set"
            )
        allowed = getattr(self, "_allowed_endpoints", None)
        if allowed is None:
            raise ValueError(
                "properties can only be set on an Admet that loaded a tool definition."
            )
        self._properties = _validate_admet_properties(value, allowed=allowed)

    def _fetch_definition_endpoints(self) -> list[str]:
        """Return endpoint names from the live admet-properties tool definition."""
        if self.client.tools is None:
            raise RuntimeError("DeepOriginClient has no tools API")
        definition = self.client.tools.get(
            tool_key=self.tool_key,
            tool_version=self.tool_version,
        )
        return _endpoints_from_definition(definition)

    def update_from_dto(self, dto: dict[str, Any]) -> None:
        """Apply execution fields from ``dto`` and freeze ``properties``."""
        super().update_from_dto(dto)
        properties = getattr(self, "_properties", None)
        if self._id is not None and isinstance(properties, list):
            self._properties = tuple(properties)

    def duplicate(self, *, client: DeepOriginClient | None = None) -> Self:
        """Copy configuration into a new draft with writable ``properties``."""
        new = super().duplicate(client=client)
        if isinstance(getattr(new, "_properties", None), tuple):
            new._properties = list(new._properties)
        if getattr(new, "_allowed_endpoints", None) is None:
            endpoints = new._fetch_definition_endpoints()
            new._allowed_endpoints = frozenset(endpoints)
            if new._properties is None:
                new._properties = list(endpoints)
        new._remote_ligands_file = None
        if not hasattr(new, "status"):
            new.status = None
        return new

    def _ensure_properties_for_run(self) -> None:
        """Validate in-place edits before submitting the execution."""
        if self._properties is None:
            return
        values = list(self._properties)
        allowed = getattr(self, "_allowed_endpoints", None)
        if allowed is not None:
            self._properties = _validate_admet_properties(values, allowed=allowed)
            return
        if not values:
            raise ValueError("properties must be non-empty.")
        if len(values) != len(set(values)):
            raise ValueError("properties must not contain duplicates.")

    def _ensure_platform_inputs(self) -> None:
        """Register ligands on the data platform when a ligand list is present."""

        if not self._ligands:
            return
        LigandSet(ligands=self._ligands).sync(lazy=True, client=self.client)

    def _ensure_ligands_file_uploaded(self) -> str:
        """Upload ligands JSON to UFA once and return the remote path."""

        if self._remote_ligands_file is None:
            self._remote_ligands_file = upload_ligand_list(
                ligand_payloads(self._ligands),
                client=self.client,
                prefix=ADMET_LIGAND_LIST_UPLOAD_PREFIX,
            )
        return self._remote_ligands_file

    def _make_inputs(self) -> dict[str, Any]:
        """Build tool ``inputs`` matching the admet-properties schema."""

        inputs: dict[str, Any] = {}
        if self._method != "togo":
            inputs["method"] = self._method
        if self._properties is not None:
            inputs["properties"] = list(self._properties)
        if self._recompute:
            inputs["recompute"] = True
        workflow_run = self._is_project_run() or len(self._ligands) > INLINE_LIGAND_CAP
        if workflow_run and self._batch_size is not None:
            inputs["batchSize"] = self._batch_size

        if self._is_project_run():
            project_id = require_client_project_id(self.client)
            inputs["project"] = {"id": project_id}
            return inputs

        n = len(self._ligands)
        if n > INLINE_LIGAND_CAP:
            remote = self._ensure_ligands_file_uploaded()
            inputs["ligands_file"] = remote
            inputs["ligands_count"] = n
            return inputs

        inputs["ligands"] = ligand_payloads(self._ligands)
        return inputs

    def _make_payload(
        self,
        *,
        approve_amount: int | None,
        sync: bool,
    ) -> dict[str, Any]:
        """Build the body dict for ``client.executions.create``."""
        payload: dict[str, Any] = {
            "inputs": self._make_inputs(),
            "outputs": {},
            "metadata": {},
            "sync": sync,
        }
        if approve_amount is not None:
            payload["approveAmount"] = approve_amount
        return payload

    def _create_execution(
        self,
        *,
        data: dict[str, Any],
    ) -> dict[str, Any]:
        """Submit ``data`` with the extended ADMET POST timeout."""
        resolved_key = self.tool_key
        resolved_version = getattr(self, "tool_version", None)
        if not resolved_key or not resolved_version:
            raise ValueError(
                "tool_key and tool_version are required for execution create"
            )
        return self.client.executions.create(  # ty:ignore[unresolved-attribute]
            tool_key=resolved_key,
            tool_version=resolved_version,
            data=data,
            timeout=ADMET_EXECUTION_TIMEOUT_SECONDS,
        )

    def _ensure_run_ligand_count(self) -> None:
        """Raise if :meth:`run` is used with a workflow-scale batch."""

        if self._is_project_run():
            raise ValueError(
                "run() cannot target a project-wide ADMET job. "
                "Use start() with ligands=[] and client.project_id set."
            )
        n = len(self._ligands)
        if n >= ADMET_WORKFLOW_LIGAND_THRESHOLD:
            raise ValueError(
                f"run() supports at most {INLINE_LIGAND_CAP} ligands "
                f"(got {n}). Use start() then wait() or watch()."
            )

    def _ensure_start_preconditions(self) -> None:
        """Raise if :meth:`start` is not valid for this configuration."""

        if self._is_project_run():
            require_client_project_id(self.client)
            return
        n = len(self._ligands)
        if n >= ADMET_WORKFLOW_LIGAND_THRESHOLD:
            return
        raise ValueError(
            f"start() requires at least {ADMET_WORKFLOW_LIGAND_THRESHOLD} ligands "
            f"or ligands=[] for a project-wide run (got {n}). Use run() for smaller "
            f"batches."
        )

    def _fetch_output_rows(
        self,
        *,
        dto: dict[str, Any] | None,
    ) -> list[dict[str, Any]]:
        """Load ADMET rows from result-explorer, else ``jobOutputs``."""

        exec_id = getattr(self, "_id", None)

        if exec_id is not None:
            try:
                response = super().get_results(
                    result_type=_RESULT_TYPE_ADMET,
                    limit=None,
                    page_size=ADMET_RESULT_EXPLORER_PAGE_SIZE,
                )
                rows = _rows_from_result_explorer(response)
                if rows:
                    return rows
            except Exception:
                pass

        if dto is None:
            if exec_id is None:
                raise ValueError(
                    "Cannot get results: no execution has been started (id is None)."
                )
            dto = self.client.executions.get(  # ty:ignore[unresolved-attribute]
                exec_id
            )
        return _job_output_admet_rows(dto)

    @beartype
    def run(
        self,
        *,
        quote: bool = False,
        approve_amount: int | None = None,
        recompute: bool = False,
        force: bool | None = None,
    ) -> pd.DataFrame | Admet | None:
        """Execute admet-properties synchronously and return predictions.

        With ``quote=True`` (or ``approve_amount=-1``), requests a cost estimate
        only, updates execution fields from the platform DTO, and returns
        ``self`` without running inference.

        When the platform responds with ``Quoted`` status, updates this instance
        and returns ``None``. Call :meth:`~deeporigin.drug_discovery.execution.Execution.confirm`
        to proceed, then :meth:`get_results`.

        Args:
            quote: Request a cost estimate only.
            approve_amount: Spend cap sent as ``approveAmount``.
            recompute: Predict every ligand, including ligands with stored
                predictions or a recorded failure for this method and
                admet-now version (skipped by default).
            force: Deprecated name of ``recompute``.

        Returns:
            A :class:`pandas.DataFrame` on success, ``self`` when quoting, or
            ``None`` when the run is waiting for confirmation.
        """
        self._ensure_run_ligand_count()
        self._ensure_properties_for_run()
        self._recompute = resolve_recompute(recompute, force, stacklevel=4)
        resolved_amount = QUOTE_APPROVE_AMOUNT if quote else approve_amount
        if resolved_amount != QUOTE_APPROVE_AMOUNT:
            self._ensure_platform_inputs()
        dto = self._create_execution(
            data=self._make_payload(approve_amount=resolved_amount, sync=True),
        )
        self.update_from_dto(dto)

        if quote or resolved_amount == QUOTE_APPROVE_AMOUNT:
            return self

        if self.status == "Quoted":
            return None

        if not is_success_status(self.status):
            raise_for_platform_restriction(dto)
            raise DeepOriginException(
                title="ADMET prediction did not complete",
                message=(
                    f"Admet execution ended in {self.status!r} state "
                    f"(execution id {self.id!r}). When status is Quoted, call "
                    f"confirm() then get_results()."
                ),
            )

        cost = Execution._quotation_total(dto)
        if cost is not None and cost > 0:
            self._cost = cost

        return self.get_results(dto)

    def _start_impl(
        self,
        *,
        approve_amount: int | None = None,
        recompute: bool = False,
        force: bool | None = None,
        **kwargs: Any,
    ) -> None:
        """Submit admet-properties as a persisted async execution.

        Args:
            approve_amount: Spend cap sent as ``approveAmount``.
            recompute: Predict every ligand, including ligands with stored
                predictions or a recorded failure (see :meth:`run`).
            force: Deprecated name of ``recompute``.
            **kwargs: Unused extra keyword arguments from the mixin.
        """

        del kwargs
        self._recompute = resolve_recompute(recompute, force, stacklevel=4)
        self._ensure_start_preconditions()
        self._ensure_properties_for_run()
        self._ensure_platform_inputs()
        execution_dto = self._create_execution(
            data=self._make_payload(approve_amount=approve_amount, sync=False),
        )
        if execution_dto.get("executionId") is None:
            raise ValueError("Execution response must contain 'executionId'") from None

        self.update_from_dto(execution_dto)

    @beartype
    def get_results(self, dto: dict[str, Any] | None = None) -> pd.DataFrame:
        """Return the predictions computed by this execution as a DataFrame.

        Ligands the tool skipped are not included, and a warning names how
        many: load those that already had predictions with
        :meth:`fetch_results`; rerun with ``recompute=True`` to retry those an
        earlier run got no prediction for.

        Raises:
            DeepOriginException: If this execution produced no prediction rows.
        """

        if dto is None and self.id is not None:
            dto = self.client.executions.get(self.id)  # ty:ignore[unresolved-attribute]
        rows = self._fetch_output_rows(dto=dto)
        skipped = _skipped_ligand_count(dto or {})
        known_failures = _skipped_ligand_count(dto or {}, key="known_failures")
        # Project runs have no job.ligands to pass back.
        ligands_arg = "job.ligands" if self._ligands else "<the ligands you ran>"
        hints: list[str] = []
        if skipped:
            hints.append(
                f"{skipped} ligand(s) were skipped because they already have "
                f"predictions. Load them with Admet.fetch_results({ligands_arg}, "
                f"properties=job.properties)."
            )
        if known_failures:
            hints.append(
                f"{known_failures} ligand(s) were skipped because an earlier run "
                f"got no prediction for them. Rerun with recompute=True to retry them."
            )
        fetch_hint = " ".join(hints)
        if not rows:
            if fetch_hint:
                message = (
                    f"Admet execution {self.id!r} computed no new predictions: "
                    f"{fetch_hint}"
                )
            else:
                message = (
                    f"Admet execution {self.id!r} returned no admet_properties "
                    f"rows from the data platform or jobOutputs."
                )
            raise DeepOriginException(
                title="ADMET predictions missing", message=message
            )
        if fetch_hint:
            warnings.warn(f"Results are incomplete: {fetch_hint}", stacklevel=2)

        return _admet_dataframe(rows, self._properties)

    @classmethod
    @beartype
    def fetch_results(
        cls,
        ligands: Ligand | list[Ligand] | LigandSet,
        *,
        properties: list[str] | tuple[str, ...] | None = None,
        client: DeepOriginClient | None = None,
    ) -> pd.DataFrame:
        """Load stored ADMET predictions for *ligands* from any past execution.

        Does not start an execution. Queries by platform ``ligand_id`` (ligands
        without an id are skipped) and merges every stored prediction into one
        row per ligand; when an endpoint was predicted more than once, the
        newest value wins regardless of tool version. Recorded failures
        (``admetfailure`` rows, from any method or admet-now version) are read
        too: a property whose newest attempt came back empty is reported
        separately, since ``recompute=True`` retries it.

        Args:
            ligands: A ligand, list, or :class:`LigandSet`.
            properties: Endpoints to return. ``None`` returns every endpoint
                found.
            client: Optional API client. Uses the default if not provided.

        Returns:
            DataFrame with ``ligand_id``, ``smiles``, then one column per
            endpoint. Ligands with no id or no stored predictions are left
            out, and requested endpoints with no stored value are ``NaN``;
            both are reported with a warning, which names the ligands whose
            last attempt failed apart from those never predicted.

        Raises:
            ValueError: If *ligands* is empty or *properties* names an endpoint
                the tool does not define.
            DeepOriginException: If none of *ligands* has stored predictions.
        """

        ligand_list = normalize_ligands(ligands)
        if not ligand_list:
            raise ValueError("Admet.fetch_results requires at least one ligand.")
        resolved = resolve_client(client)
        if properties is not None:
            definition = resolved.tools.get(  # ty:ignore[unresolved-attribute]
                tool_key=cls.tool_key,
                tool_version=TOOL_KEYS_AND_VERSIONS["admet"]["tool_version"],
            )
            properties = _validate_admet_properties(
                properties, allowed=frozenset(_endpoints_from_definition(definition))
            )
        ligand_ids = unique_preserve_order(platform_ligand_ids(ligand_list))
        records = fetch_result_records(
            resolved,
            ligand_ids=ligand_ids,
            tool_key=cls.tool_key,
            result_type=_RESULT_TYPE_ADMET,
            page_size=ADMET_RESULT_EXPLORER_PAGE_SIZE,
            select=["id", "tool_version", "data", "compute_job_id", "measured_at"],
        )

        failure_records = fetch_result_records(
            resolved,
            ligand_ids=ligand_ids,
            tool_key=cls.tool_key,
            result_type=_RESULT_TYPE_ADMET_FAILURE,
            page_size=ADMET_RESULT_EXPLORER_PAGE_SIZE,
            select=["data", "measured_at"],
        )
        failed = _failed_properties(
            value_records=records, failure_records=failure_records
        )
        if properties is not None:
            failed = {
                lid: names & set(properties)
                for lid, names in failed.items()
                if names & set(properties)
            }
        failed_examples = {
            lid: sorted(names) for lid, names in list(failed.items())[:5]
        }
        failed_hint = (
            f"{len(failed)} ligand(s) got no prediction for some properties on "
            f"their last attempt ({failed_examples}); a plain rerun retries them "
            f"after an admet-now update, recompute=True retries them now"
        )

        rows = backfill_smiles_from_ligands(
            _merge_records_by_ligand(records), ligands=ligand_list
        )
        if not rows:
            message = (
                f"No stored ADMET predictions for any of the "
                f"{len(ligand_list)} ligand(s) ({len(ligand_ids)} with a "
                f"platform id). Run Admet on them first."
            )
            if failed:
                message += f" {failed_hint}."
            raise DeepOriginException(
                title="ADMET predictions missing", message=message
            )

        problems = _fetch_problems(
            ligand_list=ligand_list,
            ligand_ids=ligand_ids,
            rows=rows,
            properties=properties,
            failed=failed,
            failed_hint=failed_hint,
        )
        if problems:
            warnings.warn(
                "ADMET predictions incomplete: " + "; ".join(problems) + ".",
                stacklevel=2,
            )

        return _admet_dataframe(rows, properties)

    @classmethod
    def from_dto(
        cls,
        dto: dict[str, Any],
        *,
        client: DeepOriginClient | None = None,
    ) -> Self:
        """Construct an ``Admet`` from a tools execution DTO."""

        instance = super().from_dto(dto, client=client)
        inputs: dict[str, Any] = dto.get("userInputs") or dto.get("inputs") or {}
        instance._ligands = _ligands_from_inputs(inputs, client=instance.client)
        instance._properties = _properties_from_inputs(inputs)
        instance._allowed_endpoints = None
        method = inputs.get("method")
        instance._method = method if method in ("maplight", "togo") else "togo"
        raw_batch = inputs.get("batchSize")
        instance._batch_size = raw_batch if isinstance(raw_batch, int) else None
        instance._recompute = inputs.get("recompute") is True
        remote = inputs.get("ligands_file")
        if isinstance(remote, str) and remote.strip():
            instance._remote_ligands_file = remote.strip()
        return instance
