"""Metabolism -- predict sites of metabolism for ligands.

Backed by the platform tool ``deeporigin.metabolism``. One :class:`Metabolism`
instance is configured with ligands, then executed with a blocking
:meth:`run` (small batches) or asynchronous :meth:`start` (larger batches).
:meth:`run` returns a :class:`pandas.DataFrame` of Metabolism site rows
(atom, enzyme, site probability). :meth:`get_molecules` returns
molecule-level ``confidence_tier`` rows for **this execution**.

Class-level :meth:`fetch_results` / :meth:`fetch_molecules` load indexed
rows for a ligand set from the data platform (any past jobs) by
``ligand_id``. Before ``run`` / ``start``, if every ligand has a platform id
and every id already has a Metabolism molecule, the client refuses (no
execution). If the job still proceeds and any id is already indexed, it
warns. Pass ``recompute=True`` to :meth:`run` or :meth:`start` to recompute ligands
that already have indexed ``MetabolismMolecule`` rows (workflow skip filter).

The tool scores every cytochrome P450 isoform it supports; the client does
not select or filter enzymes. Ligands
are not mutated. Payload ``id`` is sent only when
:attr:`~deeporigin.drug_discovery.structures.ligand.Ligand.id` is already set.

Batches larger than the platform Inline ligand cap
(:data:`~deeporigin.utils.constants.INLINE_LIGAND_CAP`) dump a
Ligand list file to UFA and submit ``inputs.ligands_file`` on
:meth:`start` (transparent to the caller).

Sync usage (blocking; fewer than 30 ligands)::

    from deeporigin.drug_discovery import Metabolism, Ligand

    job = Metabolism(ligands=Ligand.from_smiles("CCO"))
    sites = job.run()
    mols = job.get_molecules()

Async usage (30 or more ligands, or any size)::

    job = Metabolism(ligands=ligands)
    job.start()
    await job.watch()  # or job.wait()
    sites = job.get_results()
    mols = job.get_molecules()

Fetch indexed rows without starting a job::

    sites = Metabolism.fetch_results(ligands=ligands)
    mols = Metabolism.fetch_molecules(ligands=ligands)
"""

from __future__ import annotations

import math
from typing import Any, Self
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
from deeporigin.utils.constants import (
    INLINE_LIGAND_CAP,
    METABOLISM_EXECUTION_TIMEOUT_SECONDS,
    METABOLISM_RESULT_EXPLORER_PAGE_SIZE,
    METABOLISM_WORKFLOW_LIGAND_THRESHOLD,
)
from deeporigin.utils.deprecation import resolve_recompute

_SITE_COLUMNS: tuple[str, ...] = (
    "ligand_id",
    "smiles",
    "atom_index",
    "enzyme",
    "probability",
)
_MOLECULE_COLUMNS: tuple[str, ...] = (
    "ligand_id",
    "smiles",
    "confidence_tier",
)
# Platform catalog base entities (``filter.result_type`` = x-data-type base,
# not ``x-result-group``). Matches toolbox MetabolismMolecule skip filter.
_RESULT_TYPE_SITES = "metabolismsite"
_RESULT_TYPE_MOLECULES = "metabolismmolecule"
_LIGAND_LIST_UPLOAD_PREFIX = "metabolism/ligand-lists/"


def _normalize_ligands(
    ligands: Ligand | list[Ligand] | LigandSet,
) -> list[Ligand]:
    """Return a list of ligands from a constructor ``ligands=`` value.

    Args:
        ligands: A single ligand, a list, or a :class:`LigandSet`.

    Returns:
        A new list of the ligands to score.

    Raises:
        ValueError: If the result is empty.
    """

    out = normalize_ligands(ligands)
    if not out:
        raise ValueError("Metabolism requires at least one ligand.")
    return out


def _metabolism_default_name(ligand_count: int) -> str:
    """Build a short human-readable label for a Metabolism execution.

    Args:
        ligand_count: Number of ligands in the run.

    Returns:
        A string such as ``Site of Metabolism for 12 ligands``.
    """
    suffix = "ligand" if ligand_count == 1 else "ligands"
    return f"Site of Metabolism for {ligand_count} {suffix}"


def _job_output_rows(dto: dict[str, Any], *, key: str) -> list[dict[str, Any]]:
    """Return dict rows from ``jobOutputs[key]``.

    Args:
        dto: Execution payload from ``executions.create`` / ``executions.get``.
        key: ``sites`` or ``molecules``.

    Returns:
        Dict rows, or an empty list when the key is missing or not a list.
    """

    job_outputs = dto.get("jobOutputs")
    if not isinstance(job_outputs, dict):
        return []
    rows = job_outputs.get(key)
    if not isinstance(rows, list):
        return []
    return [row for row in rows if isinstance(row, dict)]


def _rows_from_result_explorer(response: Any) -> list[dict[str, Any]]:
    """Extract nested ``data`` payloads from a result-explorer search response.

    Expands whole-schema wrappers (``metabolismmolecules`` / ``metabolismsites``
    lists) the same way the toolbox skip filter does. Flat molecule/site
    dicts pass through unchanged.

    Args:
        response: Return value of :meth:`deeporigin.platform.results.Results.get`.

    Returns:
        Dict rows from each record's ``data`` field, or an empty list.
    """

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
            rows.extend(_expand_metabolism_payload(data))
    return rows


def _expand_metabolism_payload(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Return flat Metabolism site/molecule dicts from a result ``data`` payload.

    Args:
        payload: Nested ``data`` object from a result-explorer record.

    Returns:
        One or more row dicts. Empty when the payload is not a recognized shape.
    """

    for wrapper_key in ("metabolismmolecules", "metabolismsites"):
        nested = payload.get(wrapper_key)
        if isinstance(nested, list):
            return [item for item in nested if isinstance(item, dict)]
    # Flat MQ / HTTP row shapes.
    if "confidence_tier" in payload or "enzyme" in payload or "atom_index" in payload:
        return [payload]
    return []


def _normalize_site_row(row: dict[str, Any]) -> dict[str, Any]:
    """Copy a site row and map legacy ``confidence`` to ``probability``."""
    out = dict(row)
    if "probability" not in out and "confidence" in out:
        out["probability"] = out["confidence"]
    return out


def _validate_site_result_filters(
    *,
    top_k: int | None,
    min_prob: float | None,
) -> None:
    """Validate mutually exclusive Metabolism site DataFrame filters."""
    if top_k is not None and min_prob is not None:
        raise ValueError(
            "Metabolism site filters are mutually exclusive; pass only one of "
            "top_k or min_prob."
        )
    if top_k is not None:
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise ValueError("top_k must be an integer >= 1.")
        if top_k < 1:
            raise ValueError("top_k must be an integer >= 1.")
    if min_prob is not None:
        if isinstance(min_prob, bool):
            raise ValueError("min_prob must be a finite number in [0, 1].")
        if not isinstance(min_prob, int | float):
            raise ValueError("min_prob must be a finite number in [0, 1].")
        prob = float(min_prob)
        if not math.isfinite(prob) or prob < 0.0 or prob > 1.0:
            raise ValueError("min_prob must be a finite number in [0, 1].")


def _apply_site_result_filters(
    df: pd.DataFrame,
    *,
    top_k: int | None,
    min_prob: float | None,
) -> pd.DataFrame:
    """Filter site rows per ``(ligand_id, smiles, enzyme)`` group."""
    _validate_site_result_filters(top_k=top_k, min_prob=min_prob)
    if top_k is None and min_prob is None:
        return df
    if df.empty:
        return df
    if "probability" not in df.columns:
        raise ValueError("Metabolism site rows are missing probability values.")
    group_cols = [col for col in ("ligand_id", "smiles", "enzyme") if col in df.columns]
    if not group_cols:
        group_cols = ["enzyme"]
    pieces: list[pd.DataFrame] = []
    for _, group in df.groupby(group_cols, dropna=False):
        sorted_group = group.sort_values(
            ["probability", "atom_index"],
            ascending=[False, True],
        )
        if top_k is not None:
            pieces.append(sorted_group.head(top_k))
        else:
            pieces.append(sorted_group[sorted_group["probability"] >= float(min_prob)])
    if not pieces:
        return df.iloc[0:0].copy()
    return pd.concat(pieces, ignore_index=True)


def _sites_dataframe(
    rows: list[dict[str, Any]],
    *,
    top_k: int | None = None,
    min_prob: float | None = None,
) -> pd.DataFrame:
    """Build a site DataFrame with optional client-side filters."""
    normalized = [_normalize_site_row(row) for row in rows]
    df = _ordered_dataframe(normalized, columns=_SITE_COLUMNS).reset_index(drop=True)
    return _apply_site_result_filters(df, top_k=top_k, min_prob=min_prob)


def _ordered_dataframe(
    rows: list[dict[str, Any]],
    *,
    columns: tuple[str, ...],
) -> pd.DataFrame:
    """Build a DataFrame with *columns* first, then any extras.

    Args:
        rows: Result dicts.
        columns: Preferred column order.

    Returns:
        A DataFrame with the requested columns that exist, then extras.
        When *rows* is empty, returns an empty DataFrame with *columns*.
    """

    if not rows:
        return pd.DataFrame(columns=list(columns))
    df = pd.DataFrame(rows)
    ordered = [c for c in columns if c in df.columns]
    extra = [c for c in df.columns if c not in ordered]
    return df[ordered + extra]


def _ligands_from_inputs(
    inputs: dict[str, Any],
    *,
    client: DeepOriginClient | None = None,
) -> list[Ligand]:
    """Rebuild ligands from stored metabolism ``userInputs``.

    Prefers inline ``ligands`` when present. Otherwise downloads and parses
    ``ligands_file`` from UFA.

    Args:
        inputs: ``userInputs`` or ``inputs`` from an execution DTO.
        client: Required when rehydrating from ``ligands_file``.

    Returns:
        Ligands with SMILES and optional platform ids restored.

    Raises:
        ValueError: If ligands are missing, the file cannot be loaded, or a
            row has no SMILES.
    """

    rows = ligand_rows_from_inputs(inputs, client=client, label="Metabolism")
    if not rows:
        raise ValueError("Cannot rehydrate Metabolism: stored inputs have no ligands.")
    return remember_client(ligands_from_rows(rows, label="Metabolism"), client)


def _reject_classmethod_results_call(
    receiver: object,
    *,
    instance_method: str,
    fetch_method: str,
) -> None:
    """Reject ``Metabolism.get_* (ligands)`` mistaken for ``fetch_*``.

    ``get_results`` / ``get_molecules`` are instance methods. Calling them on
    the class with a ligand argument binds that argument as ``self`` and
    produces a confusing ``AttributeError``. Detect that pattern and point
    callers at the class-level ``fetch_*`` helpers.

    Args:
        receiver: The ``self`` value passed into the instance method.
        instance_method: Name of the instance method that was called.
        fetch_method: Matching class-level ``fetch_*`` method name.

    Raises:
        TypeError: If *receiver* looks like ligands rather than a
            :class:`Metabolism` instance.
    """

    if isinstance(receiver, Metabolism):
        return
    if isinstance(receiver, (Ligand, LigandSet)) or (
        isinstance(receiver, list)
        and (len(receiver) == 0 or isinstance(receiver[0], Ligand))
    ):
        raise TypeError(
            f"Metabolism.{instance_method}() is an instance method for one "
            f"execution (job.{instance_method}()). To load indexed rows across "
            f"past jobs, use Metabolism.{fetch_method}(ligands=...)."
        )


def _rows_for_ligand_ids(
    client: DeepOriginClient,
    *,
    ligand_ids: list[str],
    result_type: str,
) -> list[dict[str, Any]]:
    """Load result-explorer ``data`` payloads for *ligand_ids* and *result_type*.

    Args:
        client: Platform API client.
        ligand_ids: Platform ligand ids to query (may be empty).
        result_type: Catalog base entity (e.g. ``metabolismsite``).

    Returns:
        Nested ``data`` dicts from matching records (may be empty/partial).
    """

    records = fetch_result_records(
        client,
        ligand_ids=ligand_ids,
        tool_key=TOOL_KEYS_AND_VERSIONS["metabolism"]["tool_key"],
        result_type=result_type,
        page_size=METABOLISM_RESULT_EXPLORER_PAGE_SIZE,
    )
    return _rows_from_result_explorer({"data": records})


def _ligand_ids_with_metabolism_molecule(
    client: DeepOriginClient,
    *,
    ligand_ids: list[str],
) -> set[str]:
    """Return the subset of *ligand_ids* that have indexed MetabolismMolecule rows.

    Args:
        client: Platform API client.
        ligand_ids: Platform ligand ids to check.

    Returns:
        Ids that appear on at least one ``metabolismmolecule`` row.
    """

    found: set[str] = set()
    unique_ids = unique_preserve_order(ligand_ids)
    if not unique_ids:
        return found

    id_set = set(unique_ids)
    for row in _rows_for_ligand_ids(
        client,
        ligand_ids=unique_ids,
        result_type=_RESULT_TYPE_MOLECULES,
    ):
        ligand_id = row.get("ligand_id")
        if isinstance(ligand_id, str) and ligand_id in id_set:
            found.add(ligand_id)
    return found


def _fetch_dataframe_for_ligands(
    *,
    ligands: Ligand | list[Ligand] | LigandSet,
    client: DeepOriginClient | None,
    result_type: str,
    columns: tuple[str, ...],
) -> pd.DataFrame:
    """Query indexed Metabolism rows for *ligands* and return a DataFrame.

    Missing ``smiles`` values are filled from the input ligands by matching
    ``ligand_id`` (MQ-indexed rows omit Caller SMILES).

    Args:
        ligands: Ligands whose platform ids are queried.
        client: Optional API client.
        result_type: ``metabolismsite`` or ``metabolismmolecule``.
        columns: Preferred column order.

    Returns:
        DataFrame of matching rows (possibly empty / partial).
    """

    resolved = resolve_client(client)
    ligand_list = _normalize_ligands(ligands)
    rows = _rows_for_ligand_ids(
        resolved,
        ligand_ids=platform_ligand_ids(ligand_list),
        result_type=result_type,
    )
    rows = backfill_smiles_from_ligands(rows, ligands=ligand_list)
    return _ordered_dataframe(rows, columns=columns).reset_index(drop=True)


class Metabolism(
    Execution,
    SyncExecutableMixin,
    AsyncExecutableMixin,
    NotebookWatchMixin,
):
    """Predict sites of metabolism for ligands via ``deeporigin.metabolism``.

    The tool scores every cytochrome P450 isoform it supports. Ligands are
    **not** mutated (contrast with
    :class:`~deeporigin.drug_discovery.molprops.Molprops`).

    Use :meth:`run` for fewer than
    :data:`~deeporigin.utils.constants.METABOLISM_WORKFLOW_LIGAND_THRESHOLD`
    ligands (blocking). For larger batches, call :meth:`start`, then
    :meth:`wait` or :meth:`watch`, then :meth:`get_results` /
    :meth:`get_molecules` (data platform first, ``jobOutputs`` fallback).
    Batches above
    :data:`~deeporigin.utils.constants.INLINE_LIGAND_CAP` upload a
    Ligand list file and pass ``ligands_file`` instead of inline ``ligands``.

    Use :meth:`fetch_results` / :meth:`fetch_molecules` to read indexed rows
    for a ligand set without starting a job.

    Attributes:
        ligands: Ligands whose SMILES are sent to the tool.
        name: Execution label, set from the ligand count unless overridden.
    """

    tool_key: str = TOOL_KEYS_AND_VERSIONS["metabolism"]["tool_key"]

    @beartype
    def __init__(
        self,
        *,
        ligands: Ligand | list[Ligand] | LigandSet,
        client: DeepOriginClient | None = None,
        tool_version: str = TOOL_KEYS_AND_VERSIONS["metabolism"]["tool_version"],
        name: str | None = None,
    ) -> None:
        """Configure a site-of-metabolism run for one or more ligands.

        Args:
            ligands: A ligand, a list of ligands, or a :class:`LigandSet`.
            client: Optional API client. Uses the default if not provided.
            tool_version: Platform tool version. Defaults to the pinned major
                version in :data:`TOOL_KEYS_AND_VERSIONS`.
            name: Optional execution label. When omitted, set from the ligand
                count (e.g. ``Site of Metabolism for 5 ligands``).

        Raises:
            ValueError: If no ligands are provided.
        """
        super().__init__(client=client)
        self.tool_version = tool_version
        self._ligands: list[Ligand] = _normalize_ligands(ligands)
        self._remote_ligands_file: str | None = None
        self._recompute: bool = False
        self.name = (
            name if name is not None else _metabolism_default_name(len(self._ligands))
        )

    @property
    def ligands(self) -> list[Ligand]:
        """Ligands targeted by this run (read-only)."""
        return self._ligands

    @classmethod
    @beartype
    def fetch_results(
        cls,
        ligands: Ligand | list[Ligand] | LigandSet,
        *,
        client: DeepOriginClient | None = None,
        top_k: int | None = None,
        min_prob: float | None = None,
    ) -> pd.DataFrame:
        """Load indexed Metabolism site rows for *ligands* (any past jobs).

        Queries the data platform by platform ``ligand_id``. Does not start an
        execution. Ligands without an id contribute no filter keys; missing
        indexed rows are omitted (partial or empty tables are OK). Missing
        ``smiles`` on indexed rows is filled from *ligands* by ``ligand_id``.

        Args:
            ligands: A ligand, list, or :class:`LigandSet`.
            client: Optional API client. Uses the default if not provided.

        Returns:
            DataFrame with preferred columns ``ligand_id``, ``smiles``,
            ``atom_index``, ``enzyme``, and ``probability``. Optional ``top_k`` or
            ``min_prob`` filter rows client-side without rerunning the tool.
            Returns rows from all indexed jobs (history-preserving).
        """
        df = _fetch_dataframe_for_ligands(
            ligands=ligands,
            client=client,
            result_type=_RESULT_TYPE_SITES,
            columns=_SITE_COLUMNS,
        )
        rows = df.to_dict("records")
        return _sites_dataframe(rows, top_k=top_k, min_prob=min_prob)

    @classmethod
    @beartype
    def fetch_molecules(
        cls,
        ligands: Ligand | list[Ligand] | LigandSet,
        *,
        client: DeepOriginClient | None = None,
    ) -> pd.DataFrame:
        """Load indexed Metabolism molecule rows for *ligands* (any past jobs).

        Queries the data platform by platform ``ligand_id``. Does not start an
        execution. Partial or empty tables are OK when some ligands lack an id
        or have no indexed ``MetabolismMolecule``. Missing ``smiles`` on
        indexed rows is filled from *ligands* by ``ligand_id``.

        Args:
            ligands: A ligand, list, or :class:`LigandSet`.
            client: Optional API client. Uses the default if not provided.

        Returns:
            DataFrame with preferred columns ``ligand_id``, ``smiles``, and
            ``confidence_tier``.
        """
        return _fetch_dataframe_for_ligands(
            ligands=ligands,
            client=client,
            result_type=_RESULT_TYPE_MOLECULES,
            columns=_MOLECULE_COLUMNS,
        )

    def _ensure_ligands_file_uploaded(self) -> str:
        """Upload ligands JSON to UFA once and return the remote path.

        Caches the remote key on ``_remote_ligands_file`` so a repeated call
        does not re-upload.
        """

        if self._remote_ligands_file is None:
            self._remote_ligands_file = upload_ligand_list(
                ligand_payloads(self._ligands),
                client=self.client,
                prefix=_LIGAND_LIST_UPLOAD_PREFIX,
            )
        return self._remote_ligands_file

    def _make_inputs(self) -> dict[str, Any]:
        """Build tool ``inputs`` matching the metabolism schema.

        Batches larger than
        :data:`~deeporigin.utils.constants.INLINE_LIGAND_CAP`
        upload a Ligand list file and return ``ligands_file``; smaller batches
        send inline ``ligands``.
        """

        if len(self._ligands) > INLINE_LIGAND_CAP:
            inputs: dict[str, Any] = {
                "ligands_file": self._ensure_ligands_file_uploaded(),
            }
        else:
            inputs = {"ligands": ligand_payloads(self._ligands)}
        if self._recompute:
            inputs["force"] = True  # the tool's own input is still named force
        return inputs

    def _make_payload(
        self,
        *,
        approve_amount: int | None,
        sync: bool,
    ) -> dict[str, Any]:
        """Build the body dict for ``client.executions.create``.

        Args:
            approve_amount: Must be ``None``; Metabolism has no quote/billing
                path (see :meth:`_start_impl`).
            sync: ``True`` for blocking :meth:`run`; ``False`` for :meth:`start`.

        Raises:
            ValueError: If ``approve_amount`` is not ``None``.
        """
        if approve_amount is not None:
            raise ValueError(
                "Metabolism has no quote/approve_amount support; "
                "call run() or start() without quote=True or approve_amount."
            )
        payload: dict[str, Any] = {
            "inputs": self._make_inputs(),
            "outputs": {},
            "metadata": {},
            "sync": sync,
        }
        if self.name is not None:
            payload["name"] = self.name
        return payload

    def _create_execution(
        self,
        *,
        data: dict[str, Any],
    ) -> dict[str, Any]:
        """Submit ``data`` with the extended Metabolism POST timeout."""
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
            timeout=METABOLISM_EXECUTION_TIMEOUT_SECONDS,
        )

    def _ensure_run_ligand_count(self) -> None:
        """Raise if :meth:`run` is used with a workflow-scale batch.

        Raises:
            ValueError: If there are
                :data:`~deeporigin.utils.constants.METABOLISM_WORKFLOW_LIGAND_THRESHOLD`
                or more ligands.
        """
        n = len(self._ligands)
        if n >= METABOLISM_WORKFLOW_LIGAND_THRESHOLD:
            raise ValueError(
                f"run() supports fewer than "
                f"{METABOLISM_WORKFLOW_LIGAND_THRESHOLD} ligands "
                f"(got {n}). Use start() then wait() or watch()."
            )

    def _preflight_already_scored(self, *, sync: bool, recompute: bool = False) -> None:
        """Refuse or warn based on indexed MetabolismMolecule coverage.

        Refuses when every ligand has a platform id and every id already has
        a Metabolism molecule. When the job still proceeds and at least one
        id is already indexed, emits a :class:`UserWarning`.

        Args:
            sync: ``True`` when called from :meth:`run` (path-aware warn copy).

        Raises:
            DeepOriginException: If nothing remains to compute.
        """
        if recompute:
            return

        ligand_ids = platform_ligand_ids(self._ligands)
        all_have_ids = len(ligand_ids) == len(self._ligands)
        if not ligand_ids:
            return

        scored = _ligand_ids_with_metabolism_molecule(
            self.client,  # ty:ignore[invalid-argument-type]
            ligand_ids=ligand_ids,
        )
        if all_have_ids and all(ligand_id in scored for ligand_id in ligand_ids):
            n = len(self._ligands)
            raise DeepOriginException(
                title="Metabolism already scored",
                message=(
                    f"All {n} ligands already have MetabolismMolecule values; "
                    "nothing to compute. Use Metabolism.fetch_results(...) and "
                    "Metabolism.fetch_molecules(...) to load indexed rows."
                ),
                fix=(
                    "Call Metabolism.fetch_results(ligands=...) / "
                    "fetch_molecules(ligands=...) instead of run() or start()."
                ),
            )

        scored_count = sum(1 for ligand_id in ligand_ids if ligand_id in scored)
        if scored_count == 0:
            return

        total = len(self._ligands)
        if sync:
            detail = (
                "The sync path may recompute those ligands. "
                "Use Metabolism.fetch_results / fetch_molecules to read "
                "existing rows without starting a job."
            )
        else:
            detail = (
                "The workflow may skip already-indexed ligands. "
                "Use Metabolism.fetch_results / fetch_molecules for the full "
                "set; instance get_results / get_molecules only return this "
                "job's new rows."
            )
        warnings.warn(
            (
                f"{scored_count} of {total} ligands already have indexed "
                f"MetabolismMolecule results. {detail}"
            ),
            UserWarning,
            stacklevel=3,
        )

    @beartype
    def run(
        self,
        *,
        recompute: bool = False,
        force: bool | None = None,
        top_k: int | None = None,
        min_prob: float | None = None,
    ) -> pd.DataFrame:
        """Execute metabolism synchronously and return site rows.

        Blocks until the job finishes. Requires fewer than
        :data:`~deeporigin.utils.constants.METABOLISM_WORKFLOW_LIGAND_THRESHOLD`
        ligands; use :meth:`start` for larger batches. There is no
        ``quote=True`` path. The sites table includes every enzyme the tool
        scored.

        Refuses before create when every ligand has a platform id and every
        id already has a Metabolism molecule (use :meth:`fetch_results`
        instead). Pass ``recompute=True`` to run them anyway.

        Args:
            recompute: Compute ligands that already have indexed molecules.
            force: Deprecated name of ``recompute``.
            top_k: Keep at most this many sites per molecule.
            min_prob: Keep only sites at or above this probability.

        Returns:
            A :class:`pandas.DataFrame` of Metabolism site rows.

        Raises:
            DeepOriginException: If all ligands are already scored, the
                execution did not complete successfully, or no site rows
                could be parsed.
            ValueError: If there are 30 or more ligands.
        """
        _validate_site_result_filters(top_k=top_k, min_prob=min_prob)
        self._ensure_run_ligand_count()
        self._recompute = resolve_recompute(recompute, force, stacklevel=4)
        self._preflight_already_scored(sync=True, recompute=self._recompute)
        dto = self._create_execution(
            data=self._make_payload(approve_amount=None, sync=True)
        )
        self.update_from_dto(dto)

        if not is_success_status(self.status):
            raise DeepOriginException(
                title="Metabolism prediction did not complete",
                message=(
                    f"Metabolism execution ended in {self.status!r} state "
                    f"(execution id {self.id!r})."
                ),
            )

        return self.get_results(dto, top_k=top_k, min_prob=min_prob)

    def _start_impl(
        self,
        *,
        approve_amount: int | None = None,
        recompute: bool = False,
        force: bool | None = None,
        **kwargs: Any,
    ) -> None:
        """Submit metabolism as a persisted async execution (``sync=False``).

        Sets :attr:`id`, :attr:`status`, and :attr:`_dto` from the platform
        response. Poll :meth:`sync`, block with :meth:`wait`, or use
        :meth:`watch` in Jupyter until the execution reaches a terminal state,
        then call :meth:`get_results`.

        Args:
            approve_amount: Must be ``None``; Metabolism has no quote/billing
                path. ``start(quote=True)`` or an explicit ``approve_amount``
                raises rather than silently running for real.
            **kwargs: Unused extra keyword arguments from the mixin.

        Raises:
            ValueError: If ``approve_amount`` is not ``None``.
            DeepOriginException: If every ligand is already scored.
        """
        del kwargs
        self._recompute = resolve_recompute(recompute, force, stacklevel=4)
        self._preflight_already_scored(sync=False, recompute=self._recompute)
        execution_dto = self._create_execution(
            data=self._make_payload(approve_amount=approve_amount, sync=False)
        )
        execution_id = execution_dto.get("executionId")
        if execution_id is None:
            raise ValueError("Execution response must contain 'executionId'") from None

        self._dto = execution_dto
        self._id = execution_id
        self.status = execution_dto.get("status")

    def _require_rows(
        self,
        rows: list[dict[str, Any]],
        *,
        kind: str,
        key: str,
    ) -> None:
        """Raise if *rows* is empty.

        Args:
            rows: Parsed result-explorer or jobOutputs rows.
            kind: Human label for the error title (``sites`` or ``molecules``).
            key: Output key that was read (``sites`` or ``molecules``).

        Raises:
            DeepOriginException: If *rows* is empty.
        """
        if rows:
            return
        raise DeepOriginException(
            title=f"Metabolism {kind} missing",
            message=(
                f"Metabolism execution {self.id!r} returned no {key} rows "
                f"from the data platform or jobOutputs."
            ),
        )

    def _fetch_output_rows(
        self,
        *,
        result_type: str,
        job_outputs_key: str,
        dto: dict[str, Any] | None,
    ) -> list[dict[str, Any]]:
        """Load sites/molecules from result-explorer, else ``jobOutputs``.

        Async workflow runs typically index rows only in the data platform.
        Sync HTTP runs usually return the same rows in ``jobOutputs``. Prefer
        result-explorer when this instance has an execution id; fall back to
        ``jobOutputs`` from *dto* or a fresh ``executions.get``.

        Args:
            result_type: Platform catalog base entity
                (``metabolismsite`` or ``metabolismmolecule``).
            job_outputs_key: ``sites`` or ``molecules``.
            dto: Optional execution payload for the jobOutputs fallback.

        Returns:
            Dict rows, or an empty list when neither source has data.

        Raises:
            ValueError: If :attr:`id` is unset and ``dto`` is omitted.
        """
        exec_id = getattr(self, "_id", None)

        if exec_id is not None:
            try:
                response = super().get_results(
                    result_type=result_type,
                    limit=None,
                    page_size=METABOLISM_RESULT_EXPLORER_PAGE_SIZE,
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
        return _job_output_rows(dto, key=job_outputs_key)

    @beartype
    def get_results(
        self,
        dto: dict[str, Any] | None = None,
        *,
        top_k: int | None = None,
        min_prob: float | None = None,
    ) -> pd.DataFrame:
        """Return this execution's Metabolism site rows as a DataFrame.

        Prefers data-platform result-explorer rows for this execution
        (``result_type=metabolismsite``), then falls back to
        ``jobOutputs.sites``. Includes every enzyme the tool scored.

        For indexed sites across any past jobs (no execution required), use
        :meth:`fetch_results` instead of calling this on the class with
        ligands.

        Args:
            dto: Optional execution payload from ``executions.create`` /
                ``executions.get`` used only for the jobOutputs fallback.

        Returns:
            DataFrame with ``ligand_id``, ``smiles``, ``atom_index``,
            ``enzyme``, and ``probability``. Optional ``top_k`` or ``min_prob``
            filter rows client-side. This execution's rows are authoritative
            after a forced rerun.

        Raises:
            TypeError: If called as ``Metabolism.get_results(ligands)``.
            ValueError: If :attr:`id` is unset and ``dto`` is omitted.
            DeepOriginException: If no site rows could be parsed.
        """
        _reject_classmethod_results_call(
            self,
            instance_method="get_results",
            fetch_method="fetch_results",
        )
        rows = self._fetch_output_rows(
            result_type=_RESULT_TYPE_SITES,
            job_outputs_key="sites",
            dto=dto,
        )
        self._require_rows(rows, kind="sites", key="sites")
        return _sites_dataframe(rows, top_k=top_k, min_prob=min_prob)

    @beartype
    def get_molecules(self, dto: dict[str, Any] | None = None) -> pd.DataFrame:
        """Return molecule-level ``confidence_tier`` rows as a DataFrame.

        Prefers data-platform result-explorer rows for this execution
        (``result_type=metabolismmolecule``), then falls back to
        ``jobOutputs.molecules``. One row per scored SMILES.

        For indexed molecules across any past jobs (no execution required),
        use :meth:`fetch_molecules` instead of calling this on the class
        with ligands.

        Args:
            dto: Optional execution payload from ``executions.create`` /
                ``executions.get`` used only for the jobOutputs fallback.

        Returns:
            DataFrame with ``ligand_id``, ``smiles``, and ``confidence_tier``.

        Raises:
            TypeError: If called as ``Metabolism.get_molecules(ligands)``.
            ValueError: If :attr:`id` is unset and ``dto`` is omitted.
            DeepOriginException: If no molecule rows could be parsed.
        """
        _reject_classmethod_results_call(
            self,
            instance_method="get_molecules",
            fetch_method="fetch_molecules",
        )
        rows = self._fetch_output_rows(
            result_type=_RESULT_TYPE_MOLECULES,
            job_outputs_key="molecules",
            dto=dto,
        )
        self._require_rows(rows, kind="molecules", key="molecules")
        return _ordered_dataframe(rows, columns=_MOLECULE_COLUMNS)

    @classmethod
    def from_dto(
        cls,
        dto: dict[str, Any],
        *,
        client: DeepOriginClient | None = None,
    ) -> Self:
        """Construct a ``Metabolism`` from a tools execution DTO.

        Restores ligands from ``userInputs`` (falling back to ``inputs``).
        When only ``ligands_file`` is present, downloads and parses that UFA
        Ligand list file.

        Args:
            dto: Execution payload (same shape as ``client.executions.get``).
            client: Optional API client. Uses the default if not provided.

        Returns:
            A :class:`Metabolism` with ``id``, lifecycle fields, and ligands set.

        Raises:
            ValueError: If stored inputs have no ligands, or ``ligands_file``
                cannot be downloaded or parsed.
        """
        instance = super().from_dto(dto, client=client)
        inputs: dict[str, Any] = dto.get("userInputs") or dto.get("inputs") or {}
        instance._ligands = _ligands_from_inputs(
            inputs,
            client=instance.client,  # ty:ignore[invalid-argument-type]
        )
        remote = inputs.get("ligands_file")
        if isinstance(remote, str) and remote.strip():
            instance._remote_ligands_file = remote.strip()
        return instance
