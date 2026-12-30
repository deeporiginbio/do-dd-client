"""SecondaryPharmacology -- score ligands against a baked off-target panel.

Backed by the platform tool ``deeporigin.secondary-pharma``, which offers two
mutually exclusive scoring methods, chosen at construction:

- ``"ligand-ml"`` -- served, synchronous XGBoost booster scoring. Use :meth:`run`.
- ``"docking"`` -- asynchronous Argo workflow. Use :meth:`start` (and
  :meth:`watch` in Jupyter).

The tool schema has no ``inputs.sync`` field (unlike ``deeporigin.docking``), so
``method`` alone decides the execution mode. :meth:`get_results` returns a
:class:`pandas.DataFrame` either way: for each of the run's ligands and panel
members, the latest stored result. The rows the run computed itself come from
whichever source holds them (ligand-ml prefers the run's ``jobOutputs``, docking
the result explorer, each falling back to the other) and the rest are stored
results it reused. :meth:`fetch_results` instead reads every stored result for a
ligand, across all the runs that produced them, older ones included. For the
docked poses themselves, use :meth:`get_poses`; each pose carries the path of
its verified panel receptor in ``pose.props["receptor_local_path"]`` when the
run recorded one. :meth:`show_panel_pose` shows one in its pocket.

Usage::

    from deeporigin.drug_discovery import SecondaryPharmacology, Ligand

    ligand = Ligand.from_smiles("CCO")

    ml = SecondaryPharmacology(ligands=[ligand], method="ligand-ml")
    df = ml.run()

    dock = SecondaryPharmacology(ligands=[ligand], method="docking", effort=2)
    dock.start()
    dock.wait()
    df = dock.get_results()  # pose_score, binding_energy, etc.

A run computes only the ligand x panel-member cells with no stored result in the
project. A stored result counts whichever ``panel_version``, ``model_version`` or
docking ``effort`` produced it, so a run at a higher ``effort`` does not redock a
cell docked at a lower one. Pass ``recompute=True`` to :meth:`run` or :meth:`start`
to compute every cell again. :meth:`get_results` returns, for each ligand and panel
member of the run, the latest stored result: the cells the run computed and the
ones it reused. Older results of a cell stay stored and are read with
:meth:`fetch_results` (``latest=False``).
"""

from __future__ import annotations

from asyncio import Task
from collections.abc import Callable, Iterable, Iterator
import contextlib
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any, Literal, Self

from beartype import beartype
import pandas as pd

from deeporigin.drug_discovery.execution import (
    Execution,
    _execution_outputs_dict,
    _stamps_run_project,
)
from deeporigin.drug_discovery.execution_mixins import (
    AsyncExecutableMixin,
    SyncExecutableMixin,
)
from deeporigin.drug_discovery.ligand_list_file import (
    ligand_rows_from_inputs,
    ligands_from_rows,
    ligands_input,
)
from deeporigin.drug_discovery.ligand_results import (
    fetch_result_records,
    normalize_ligands,
    platform_ligand_ids,
    resolve_client,
)
from deeporigin.drug_discovery.notebook_watch_mixin import NotebookWatchMixin
from deeporigin.drug_discovery.structures.ligand import Ligand, LigandSet
from deeporigin.drug_discovery.structures.pose import Pose, PoseSet
from deeporigin.exceptions import DeepOriginException
from deeporigin.platform.client import DeepOriginClient
from deeporigin.platform.constants import (
    TERMINAL_STATES,
    TOOL_KEYS_AND_VERSIONS,
    is_success_status,
)
from deeporigin.utils.constants import (
    INLINE_LIGAND_CAP,
    SECONDARY_PHARMA_RESULT_EXPLORER_PAGE_SIZE,
)

_UNIPROTS_ENUM_MISSING = (
    "SecondaryPharmacology tool definition is missing a non-empty uniprots enum "
    "(inputs.properties.uniprots.items.enum)."
)

#: Row count for :meth:`SecondaryPharmacology.get_panel`'s default preview.
_PANEL_PREVIEW_ROWS = 10

#: Columns of a panel member, in :meth:`PanelSelection.to_frame` order.
_MEMBER_COLUMNS: tuple[str, ...] = (
    "uniprot_id",
    "gene_name",
    "type",
    "pdb_id",
    "receptor_file_path",
    "methods",
)

#: Gene names shown by ``repr(PanelSelection)`` before it elides the rest.
_SELECTION_PREVIEW_MEMBERS = 5
_NO_TOOLS_API = "DeepOriginClient has no tools API"


def _member_record(member: dict[str, Any]) -> dict[str, Any]:
    """Return one panel member with every column of ``_MEMBER_COLUMNS``.

    Args:
        member: A member as the tool definition or ``members.json`` lists it.

    Returns:
        The member with ``None`` (``[]`` for ``methods``) where its source records
        nothing.
    """
    return {
        "uniprot_id": member["uniprot_id"],
        "gene_name": member.get("gene_name") or member["uniprot_id"],
        "type": member.get("type"),
        "pdb_id": member.get("pdb_id"),
        "receptor_file_path": member.get("path"),
        "methods": list(member.get("methods") or []),
    }


def _uniprots_from_definition(definition: dict[str, Any]) -> list[str]:
    """Return the panel's UniProt accessions from a platform tool definition.

    Reads JSON Schema ``inputs.properties.uniprots.items.enum``.

    Args:
        definition: Tool definition dict from ``client.tools.get``.

    Returns:
        UniProt accessions in definition order.

    Raises:
        ValueError: If the enum is missing, empty, or not a list of strings.
    """
    inputs = definition.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError(_UNIPROTS_ENUM_MISSING)
    schema_properties = inputs.get("properties")
    if not isinstance(schema_properties, dict):
        raise ValueError(_UNIPROTS_ENUM_MISSING)
    uniprots_field = schema_properties.get("uniprots")
    if not isinstance(uniprots_field, dict):
        raise ValueError(_UNIPROTS_ENUM_MISSING)
    items = uniprots_field.get("items")
    if not isinstance(items, dict):
        raise ValueError(_UNIPROTS_ENUM_MISSING)
    enum = items.get("enum")
    if not isinstance(enum, list) or not enum:
        raise ValueError(_UNIPROTS_ENUM_MISSING)
    names = [item for item in enum if isinstance(item, str) and item]
    if len(names) != len(enum) or len(set(names)) != len(names):
        raise ValueError(_UNIPROTS_ENUM_MISSING)
    return list(names)


def _panel_from_definition(definition: dict[str, Any]) -> list[dict[str, str]]:
    """Return ``{"uniprot_id", "gene_name"}`` rows for the panel in a tool definition.

    Gene names come from ``inputs.properties.uniprots.items.x-enum-display-names``
    (optional metadata); an accession missing from that mapping falls back to
    itself so a display-name gap can't turn into a missing panel member.
    """
    accessions = _uniprots_from_definition(definition)
    display_names = (
        definition["inputs"]["properties"]["uniprots"].get("x-enum-display-names") or {}
    )
    return [
        {"uniprot_id": accession, "gene_name": display_names.get(accession, accession)}
        for accession in accessions
    ]


def _validate_uniprots(
    uniprots: list[str],
    *,
    allowed: frozenset[str],
) -> list[str]:
    """Return a copy of *uniprots* or raise if the selection is invalid."""
    if not uniprots:
        raise ValueError("uniprots must be non-empty when provided.")
    if len(uniprots) != len(set(uniprots)):
        raise ValueError("uniprots must not contain duplicates.")
    unknown = set(uniprots) - allowed
    if unknown:
        raise ValueError(
            f"Unknown UniProt accessions {sorted(unknown)}. Allowed: {sorted(allowed)}"
        )
    return list(uniprots)


def _docking_ligand_row(lig: Ligand) -> dict[str, Any]:
    """Build one ligand entry for the docking path (id and smiles only).

    Assumes ``lig.id`` is already set -- call ``self.ligands`` synced (see
    :meth:`SecondaryPharmacology._ensure_platform_inputs`) before this runs.
    Mirrors ``Docking._ligand_tool_input_row`` exactly.
    """
    return {"id": lig.id, "smiles": lig.smiles}


def _ligand_ml_ligand_rows(ligands: list[Ligand]) -> list[dict[str, Any]]:
    """Build ligand entries for the ligand-ml path (served straight from SMILES).

    ``id`` is omitted when unset, not fabricated -- a fake id would publish
    to the platform keyed to a nonexistent Ligand. Use ``ligand_smiles`` to
    join results for an unsynced ligand.
    """
    rows: list[dict[str, Any]] = []
    for lig in ligands:
        row: dict[str, Any] = {"smiles": lig.smiles or ""}
        if lig.id is not None:
            row["id"] = lig.id
        rows.append(row)
    return rows


def _ligands_from_inputs(
    inputs: dict[str, Any],
    *,
    client: DeepOriginClient | None = None,
) -> list[Ligand]:
    """Rebuild ligands from stored secondary-pharma ``userInputs``.

    Reads inline ``ligands``, or downloads ``ligands_file`` (raises
    ``ValueError`` if it cannot be loaded). Returns an empty list (rather than
    raising, unlike ``Admet``'s equivalent) when neither is present -- a valid,
    expected shape for ``self_test`` runs.
    """
    rows = ligand_rows_from_inputs(inputs, client=client, label="SecondaryPharmacology")
    return ligands_from_rows(rows, label="SecondaryPharmacology")


# Result-explorer stores this table's rows under result_type="panelpose" --
# lowercased PanelPose (x-data-type), no separator. Same convention as the
# named result_type constants in platform/results.py (e.g. "preparedsystem"
# for PreparedSystem, "abferesult" for ABFEResult, "metabolismsite" for
# MetabolismSite) -- confirmed there rather than assumed here.
_PANEL_POSE_RESULT_TYPE = "panelpose"
_LIGAND_ML_RESULT_TYPE = "ligandmlprediction"

_RESULT_TYPE_BY_METHOD = {
    "docking": _PANEL_POSE_RESULT_TYPE,
    "ligand-ml": _LIGAND_ML_RESULT_TYPE,
}

# Record-level fields that say which run wrote a row. Selected and carried only
# by fetch_results, which spans executions; get_results leaves them out.
_PROVENANCE_FIELDS: tuple[str, ...] = ("measured_at", "compute_job_id", "tool_version")

# Both methods are read back as one table, so the shared keys lead and each
# method's own fields follow. Every field either method publishes is listed, so
# the frame has the same columns however many methods answered -- a column the
# answering method does not produce reads as NaN rather than being absent.
_FETCH_COLUMNS: tuple[str, ...] = (
    # Shared.
    "method",
    "ligand_id",
    "ligand_smiles",
    "uniprot_id",
    "gene_name",
    "type",
    # Ligand-ml.
    "p_active",
    # Docking.
    "pose_score",
    "binding_energy",
    "best_pose",
    "panel_version",
    "effort",
    "file_path",
    "receptor_file_path",
    "structure_sha256",
    "pdb_id",
    "pocket_center",
    "box_size_x",
    "box_size_y",
    "box_size_z",
    # Which run wrote the row (fetch_results only).
    *_PROVENANCE_FIELDS,
)


def _rows_from_records(
    response: Any,
    *,
    carry: tuple[str, ...] = (),
) -> list[dict[str, Any]]:
    """Flatten a result-explorer response into row dicts.

    Each record nests the tool's row under ``data``; the record's own ``id`` is
    carried onto the row so a caller can trace it back.

    Args:
        response: Return value of :meth:`deeporigin.platform.results.Results.get`.
        carry: Record-level field names to copy onto each row.

    Returns:
        One dict per record that carried a ``data`` object.
    """
    records = response.get("data") if isinstance(response, dict) else None
    if not isinstance(records, list):
        return []
    rows: list[dict[str, Any]] = []
    for rec in records:
        if not isinstance(rec, dict):
            continue
        data = rec.get("data")
        if not isinstance(data, dict):
            continue
        row = dict(data)
        if rec.get("id") is not None:
            row["id"] = str(rec["id"])
        for field in carry:
            if rec.get(field) is not None:
                row[field] = rec[field]
        rows.append(row)
    return rows


def _validate_panel_file_path(panel_file: str) -> str:
    """Return a normalized panel file path, or raise if it isn't safe to fetch.

    Panel files (receptors, catalogs) live under ``protected/``, and the path builds
    both a request URL and a local cache path, so anything outside ``protected/`` or
    containing ``..``, ``%``, ``?``, ``#``, or NUL is refused.

    Args:
        panel_file: A ``receptor_file_path`` from a panel-pose row, or a catalog path.

    Returns:
        The path with backslashes and repeated or leading slashes normalized away.

    Raises:
        DeepOriginException: If the path isn't safe to fetch.
    """
    from deeporigin.platform.files import _normalize_remote_path

    try:
        remote = _normalize_remote_path(panel_file.strip())
    except ValueError:
        remote = ""
    if (
        not remote.startswith("protected/")
        or "%" in remote
        or "?" in remote
        or "#" in remote
    ):
        raise DeepOriginException(
            title="Invalid panel file path",
            message=(
                f"Panel file path {panel_file!r} must be under 'protected/' and "
                "must not contain '..', '%', '?', '#', or NUL."
            ),
        )
    return remote


def _download_protected_panel_file(
    client: DeepOriginClient,
    remote_path: str,
    *,
    lazy: bool = False,
) -> str:
    """Download a panel file (receptor, catalog) from the ``protected`` org namespace.

    Panel files are published to ``/files/protected/panels/<volume_key>/...``, and
    ``receptor_file_path`` uses that same string. They are not under the caller's
    org, so ``Files.download`` would request ``/files/<caller>/protected/...`` and
    404.

    Args:
        client: API client (needs read access to the protected org).
        remote_path: Path of the file under ``protected/``.
        lazy: Skip the download when the file is already cached locally.

    Returns:
        Local path to the cached file.

    Raises:
        DeepOriginException: If ``remote_path`` fails
            :func:`_validate_panel_file_path`, or the file can't be cached.
    """
    from deeporigin.utils.env import _ensure_do_folder

    remote = _validate_panel_file_path(remote_path)
    from deeporigin.platform.files import _assert_path_under_root

    root = _ensure_do_folder()
    dest = root / remote
    try:
        # Refuse symlinks (e.g. ~/.deeporigin/protected -> /outside) before any
        # read, mkdir or write.
        _assert_path_under_root(dest, root)
        if lazy and dest.is_file():
            return str(dest)
    except (OSError, ValueError) as exc:
        raise DeepOriginException(
            title="Panel file could not be cached",
            message=f"Could not check the local copy of {remote}: {exc}",
        ) from exc

    response = client._get(f"/files/{remote}")
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        # Write beside the target and swap in, so an interrupted or concurrent
        # download never leaves (or exposes) a partial cache file.
        tmp = tempfile.NamedTemporaryFile(dir=dest.parent, suffix=".tmp", delete=False)
        try:
            with tmp:
                tmp.write(response.content)
            os.replace(tmp.name, dest)
        except BaseException:
            os.unlink(tmp.name)
            raise
    except (OSError, ValueError) as exc:
        raise DeepOriginException(
            title="Panel file could not be cached",
            message=f"Could not store {remote} locally: {exc}",
        ) from exc
    return str(dest)


class _NoRowsError(DeepOriginException):
    """No source held a run's rows. Expected when the run found every cell stored."""


# Columns of a run's table, in order. A table holds rows the run computed and
# stored rows it reused, so the order is fixed rather than whatever source led.
_TABLE_COLUMNS: tuple[str, ...] = tuple(
    col for col in _FETCH_COLUMNS if col != "method" and col not in _PROVENANCE_FIELDS
)

# Fields only the other method fills; dropped from a stored frame so a reused
# table has the columns of a computed one instead of empty ones.
_FIELDS_OF_THE_OTHER_METHOD: dict[str, tuple[str, ...]] = {
    "ligand-ml": (
        "pose_score",
        "binding_energy",
        "best_pose",
        "effort",
        "file_path",
        "receptor_file_path",
        "structure_sha256",
        "pdb_id",
        "pocket_center",
        "box_size_x",
        "box_size_y",
        "box_size_z",
    ),
    "docking": ("p_active",),
}


def _recompute_input(value: Any) -> bool:
    """Whether a stored ``recompute`` input asks to recompute, read as the tool reads it."""
    return value is True or (isinstance(value, str) and value.strip().lower() == "true")


def _explorer_rows(
    exec_id: str | None,
    *,
    client: DeepOriginClient,
    result_type: str,
) -> list[dict[str, Any]]:
    """Read one execution's rows from result-explorer.

    Args:
        exec_id: Platform execution ID, or ``None`` for no indexed source.
        client: API client.
        result_type: Catalog base entity, e.g. ``panelpose``.

    Returns:
        Flattened row dicts, or an empty list when ``exec_id`` is ``None``.
    """
    if exec_id is None:
        return []
    return _rows_from_records(
        client.results.get(
            compute_job_id=exec_id,
            result_type=result_type,
            limit=None,
        )
    )


def _job_output_rows(
    exec_id: str | None,
    *,
    client: DeepOriginClient,
    outputs_key: str,
    dto: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Read one execution's rows from its ``jobOutputs``.

    Args:
        exec_id: Platform execution ID, used to fetch the payload when ``dto``
            is ``None``.
        client: API client.
        outputs_key: ``jobOutputs`` key, e.g. ``panel_poses``.
        dto: Execution payload, if one is already at hand.

    Returns:
        Row dicts as published, or an empty list when neither a payload nor an
        id is available.
    """
    if dto is None:
        if exec_id is None:
            return []
        dto = client.executions.get(exec_id)  # ty:ignore[unresolved-attribute]
    raw = _execution_outputs_dict(dto).get(outputs_key)
    if not isinstance(raw, list):
        return []
    return [dict(item) for item in raw if isinstance(item, dict)]


def _load_execution_rows(
    exec_id: str | None,
    *,
    client: DeepOriginClient,
    result_type: str,
    outputs_key: str,
    dto: dict[str, Any] | None = None,
    prefer_outputs: bool = False,
) -> list[dict[str, Any]]:
    """Load one execution's rows, from result-explorer or ``jobOutputs``.

    Whichever source is tried first, the other is the fallback, so a run is
    readable as long as either holds its rows.

    Docking leads with result-explorer: it is an async Argo workflow, which
    usually persists rows only there (mirroring
    :func:`~deeporigin.drug_discovery.docking_common.load_docking_poses_from_execution`).
    Ligand-ml leads with ``jobOutputs`` (``prefer_outputs``): it is served
    synchronously, so the response carries every row before indexing has
    necessarily caught up, and reading the index first could return a partial set.

    Args:
        exec_id: Platform execution ID, or ``None`` to read ``dto`` alone.
        client: API client.
        result_type: Catalog base entity, e.g. ``panelpose``.
        outputs_key: Matching ``jobOutputs`` key, e.g. ``panel_poses``.
        dto: Optional execution payload. Saves a GET when ``jobOutputs`` is read.
        prefer_outputs: Read ``jobOutputs`` before result-explorer.

    Returns:
        Flattened row dicts (each result-explorer record's nested ``data``
        merged with its ``id``; ``jobOutputs`` rows as published).

    Raises:
        DeepOriginException: If no rows could be loaded from either source.
    """
    explorer = (
        "result-explorer",
        lambda: _explorer_rows(exec_id, client=client, result_type=result_type),
        f" returned zero {result_type} rows",
    )
    outputs = (
        "jobOutputs",
        lambda: _job_output_rows(
            exec_id, client=client, outputs_key=outputs_key, dto=dto
        ),
        f".{outputs_key} is empty",
    )
    if exec_id is None:
        # Nothing to query the index by, so it is not a source here and must
        # not appear in the failure message as though it had been consulted.
        sources = (outputs,)
    elif prefer_outputs:
        sources = (outputs, explorer)
    else:
        sources = (explorer, outputs)

    errors: list[str] = []
    for label, load, empty_suffix in sources:
        try:
            rows = load()
        except Exception as exc:
            errors.append(f"{label}: {exc}")
            continue
        if rows:
            return rows
        errors.append(f"{label}{empty_suffix}")

    detail = "; ".join(errors)
    where = f"execution {exec_id!r}" if exec_id is not None else "the supplied payload"
    raise _NoRowsError(
        title="SecondaryPharmacology results missing",
        message=f"No {outputs_key} rows could be loaded for {where}. {detail}.",
    )


def _load_panel_pose_rows(
    exec_id: str,
    *,
    client: DeepOriginClient,
    dto: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Load this execution's ``panel_poses`` rows."""
    return _load_execution_rows(
        exec_id,
        client=client,
        result_type=_PANEL_POSE_RESULT_TYPE,
        outputs_key="panel_poses",
        dto=dto,
    )


def _load_ligand_ml_rows(
    exec_id: str | None,
    *,
    client: DeepOriginClient,
    dto: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Load this execution's ``ligand_ml_predictions`` rows, ``jobOutputs`` first."""
    return _load_execution_rows(
        exec_id,
        client=client,
        result_type=_LIGAND_ML_RESULT_TYPE,
        outputs_key="ligand_ml_predictions",
        dto=dto,
        prefer_outputs=True,
    )


def _fetch_verified_receptor(
    client: DeepOriginClient,
    receptor_remote: str,
    row: dict[str, Any],
    *,
    verify: bool,
) -> str:
    """Download a panel receptor (cache-first) and verify it against its row digest.

    A cached copy that fails the check is fetched once more before the mismatch is
    raised, so a corrupt cache file can't wedge later calls.

    Args:
        client: API client.
        receptor_remote: ``receptor_file_path`` from a panel-pose row.
        row: Panel pose row that may carry ``structure_sha256``.
        verify: When ``False``, skip digest verification.

    Returns:
        Local path to the verified receptor PDB.

    Raises:
        DeepOriginException: If the path is invalid, or the fresh download doesn't
            match ``structure_sha256``.
    """
    expected = row.get("structure_sha256")
    expected = expected.strip().lower() if verify and isinstance(expected, str) else ""

    def sha256_of(path: str) -> str:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    local = _download_protected_panel_file(client, receptor_remote, lazy=True)
    if expected and sha256_of(local) != expected:
        local = _download_protected_panel_file(client, receptor_remote, lazy=False)
        if (actual := sha256_of(local)) != expected:
            raise DeepOriginException(
                title="Panel receptor digest mismatch",
                message=f"Downloaded receptor has sha256 {actual}, expected {expected}.",
            )
    return local


def _panel_pose_lookup_hint(*, match_count: int, who_key: str) -> str:
    """Return a user-facing hint when a panel pose row lookup fails or is ambiguous."""
    if match_count == 0:
        hint = "Inspect get_results() for available pairs."
    elif who_key == "ligand_smiles":
        hint = "Several ligands share this SMILES."
    else:
        hint = "Use uniprot_id to pick one."
    if who_key == "ligand_smiles":
        hint += " Pass ligand_id from get_results() instead."
    return hint


def _ligand_match_key(
    *, ligand_id: str | None, ligand: Ligand | None
) -> tuple[str, str]:
    """Return the row column and value that identify a ligand.

    Raises:
        ValueError: If neither an id nor a SMILES is at hand.
    """
    ligand_id = ligand_id or (ligand.id if ligand is not None else None)
    if ligand_id is not None:
        return "ligand_id", ligand_id
    if ligand is not None and ligand.smiles:
        return "ligand_smiles", ligand.smiles
    raise ValueError("Provide ligand_id or a ligand with an id or SMILES.")


def _panel_version_from_rows(rows: list[dict[str, Any]]) -> str | None:
    """The panel version a run's result rows were docked against, if they name one.

    Docking rows carry the ``volume_key`` of the panel the pod mounted
    (``panel_version``); volumes are immutable, so it identifies the exact targets.
    Rows from before it was recorded carry none.

    Args:
        rows: Flattened panel-pose result rows.

    Returns:
        The single version the rows name, or ``None``.

    Raises:
        DeepOriginException: If the rows name more than one version.
    """
    versions = {
        str(row["panel_version"]).strip()
        for row in rows
        if isinstance(row.get("panel_version"), str) and row["panel_version"].strip()
    }
    if len(versions) > 1:
        raise DeepOriginException(
            title="Mixed panel versions",
            message=f"Result rows name more than one panel version: {sorted(versions)}.",
        )
    return next(iter(versions), None)


def _panel_members_for_version(
    client: DeepOriginClient, panel_version: str
) -> list[dict[str, Any]]:
    """Load an immutable panel version's members from the protected catalog.

    Reads ``protected/panels/<panel_version>/members.json``. Versions never change,
    so it is cached locally; an unreadable cached copy is fetched once more.

    Args:
        client: API client (needs read access to the protected org).
        panel_version: The panel's ``volume_key``.

    Returns:
        One record per member, with the columns of ``_MEMBER_COLUMNS``.

    Raises:
        DeepOriginException: If the catalog can't be loaded or isn't a non-empty
            list of members with accessions.
    """
    if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9._-]*", panel_version):
        raise DeepOriginException(
            title="Invalid panel version",
            message=(
                f"Panel version {panel_version!r} must be a single name of letters, "
                "digits, '.', '_' or '-'."
            ),
        )
    remote = f"protected/panels/{panel_version}/members.json"
    for lazy in (True, False):
        try:
            local = _download_protected_panel_file(client, remote, lazy=lazy)
        except DeepOriginException as exc:
            raise DeepOriginException(
                title="Panel catalog unavailable",
                message=f"Could not load {remote}: {exc}",
            ) from exc
        try:
            members = json.loads(Path(local).read_text())["members"]
            if not members:
                raise ValueError("the catalog lists no members")
            return [_member_record(member) for member in members]
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            error = exc
    raise DeepOriginException(
        title="Panel catalog unreadable",
        message=f"{remote} is not a valid panel catalog: {error}",
    ) from error


def _apply_panel_pose_display_name(pose: Pose, row: dict[str, Any]) -> None:
    """Set ``pose.name`` from gene symbol and binding energy when available.

    Args:
        pose: Docked pose to label for the viewer.
        row: Panel pose result row.
    """
    gene = row.get("gene_name") or row.get("uniprot_id")
    binding_energy = row.get("binding_energy")
    if binding_energy is not None:
        try:
            pose.name = f"{gene} ({float(binding_energy):.2f} kcal/mol)"
        except (TypeError, ValueError):
            pose.name = str(gene)
    elif gene:
        pose.name = str(gene)


def _render_panel_pose_molstar_html(
    *,
    receptor_local: str,
    pose: Pose,
    height: int,
):
    """Build Mol* HTML for one panel receptor with a docked pose overlay.

    Args:
        receptor_local: Local path to the panel receptor PDB.
        pose: Downloaded docked pose.
        height: Iframe height in pixels.

    Returns:
        Result of :func:`~deeporigin.utils.notebook.render_html`.
    """
    from deeporigin.drug_discovery.docking_common import ligand_payloads_for_viewer
    from deeporigin.utils.notebook import render_html
    from deeporigin.viz.molstar_html import render_protein_with_poses_html

    ligand_payloads = ligand_payloads_for_viewer(pose)
    html = render_protein_with_poses_html(
        pdb_path=receptor_local,
        ligand_payloads=ligand_payloads,
    )
    return render_html(html, height=height)


def _ligand_plot_labels(ligands: list[Ligand]) -> dict[str, str]:
    """Map each ligand's smiles to a short, unique plot label.

    Dedupes by smiles first so repeated ligands don't collide with
    themselves.
    """
    labels: dict[str, str] = {}
    seen_labels: set[str] = set()
    for i, lig in enumerate(ligands):
        if lig.smiles in labels:
            continue
        base = lig.name or (f"...{lig.id[-6:]}" if lig.id else f"ligand {i}")
        label = base
        n = 2
        while label in seen_labels:
            label = f"{base} ({n})"
            n += 1
        seen_labels.add(label)
        labels[lig.smiles] = label
    return labels


def _secondary_pharma_default_name(
    *,
    method: str,
    ligands: list[Ligand],
    uniprots: list[str] | tuple[str, ...] | None,
    self_test: bool,
) -> str:
    """Build a short human-readable label, e.g. ``SecondaryPharma (docking): 12 ligands vs full panel``."""
    if self_test:
        target = "self-test"
    else:
        n = len(ligands)
        target = f"{n} ligand" + ("" if n == 1 else "s")
    if uniprots:
        n_panel = len(uniprots)
        panel = f"{n_panel} panel target" + ("" if n_panel == 1 else "s")
    else:
        panel = "full panel"
    return f"SecondaryPharma ({method}): {target} vs {panel}"


def _panel_annotations(
    definition: dict[str, Any] | None,
) -> tuple[dict[str, dict[str, Any]], str | None]:
    """Return what a tool definition says about its panel.

    Args:
        definition: Tool definition dict from ``client.tools.get``, or ``None``.

    Returns:
        Each member's family and methods by accession (``x-panel-members``), and
        the panel version the definition scores (``x-panel-version``). Anything
        missing or malformed is left out.
    """
    schema: Any = definition
    for key in ("inputs", "properties", "uniprots"):
        schema = schema.get(key) if isinstance(schema, dict) else None
    if not isinstance(schema, dict):
        return {}, None
    described = schema.get("x-panel-members")
    named = schema.get("x-panel-version")
    return (
        {k: v for k, v in described.items() if isinstance(v, dict)}
        if isinstance(described, dict)
        else {},
        named if isinstance(named, str) and named else None,
    )


def _panel_members(
    client: DeepOriginClient, *, version: str | None, tool_version: str
) -> list[dict[str, Any]]:
    """Return the members of a panel version, or of the panel a tool version scores.

    The tool definition's ``uniprots`` input lists the current panel: its members,
    the panel version it scores (``x-panel-version``) and each member's family and
    methods (``x-panel-members``). A panel version's own catalog lists its
    structures. So a member's family and methods are known for the panel version
    the tool definition names, and its structure for any published version.

    Args:
        client: API client.
        version: An immutable panel version, or ``None`` for the current panel.
        tool_version: Platform tool version whose definition is read.

    Returns:
        One record per member, with the columns of ``_MEMBER_COLUMNS``.

    Raises:
        DeepOriginException: If ``version`` is given and its catalog can't be
            loaded, or it is not and the tool definition can't be. Each read
            otherwise does without the source it can't reach: the current panel
            lists without structures, a panel version without family and methods.
    """
    definition: dict[str, Any] | None = None
    try:
        if client.tools is None:
            raise RuntimeError(_NO_TOOLS_API)
        definition = client.tools.get(
            tool_key=TOOL_KEYS_AND_VERSIONS["secondary_pharma"]["tool_key"],
            tool_version=tool_version,
        )
    except (DeepOriginException, RuntimeError):
        # A panel version's catalog lists its members without the definition.
        if version is None:
            raise
    described, named = _panel_annotations(definition)

    if version is None:
        members = _panel_from_definition(definition)
        structures = {}
        if named:
            # Structures are an extra here: the definition alone lists the panel.
            with contextlib.suppress(DeepOriginException):
                structures = {
                    m["uniprot_id"]: m
                    for m in _panel_members_for_version(client, named)
                }
    else:
        members = _panel_members_for_version(client, version)
        structures = {m["uniprot_id"]: m for m in members}
        if version != named:
            described = {}
    return [
        _member_record(
            {
                **structures.get(member["uniprot_id"], {}),
                **member,
                **described.get(member["uniprot_id"], {}),
                "path": structures.get(member["uniprot_id"], {}).get(
                    "receptor_file_path"
                ),
            }
        )
        for member in members
    ]


def _copy_member(member: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of a member record that shares no list with the original."""
    copied = dict(member)
    if "methods" in copied:
        copied["methods"] = list(copied["methods"] or [])
    return copied


class PanelSelection:
    """An ordered set of panel members that composes with ``|``, ``-`` and ``&``.

    Returned by :class:`Panel`. Pass one as ``uniprots=`` to
    :class:`SecondaryPharmacology`, or read its accessions from :attr:`uniprots`.
    A selection is a fixed list of members: it does not follow later panel changes.

    Each member has ``uniprot_id``, ``gene_name``, ``type`` (its family),
    ``pdb_id``, ``receptor_file_path`` and ``methods`` (the scoring methods that
    cover it). ``type`` and ``methods`` are known for the current panel; they are
    ``None`` and empty for an earlier panel version.
    """

    def __init__(self, members: Iterable[dict[str, Any]] = ()) -> None:
        """Hold ``members`` in order, keeping the first of any repeated accession.

        Args:
            members: Member records, each with at least ``uniprot_id``.
        """
        self._members: dict[str, dict[str, Any]] = {}
        for member in members:
            self._members.setdefault(member["uniprot_id"], _copy_member(member))

    @property
    def uniprots(self) -> list[str]:
        """UniProt accessions of the selected members, in order."""
        return list(self._members)

    def to_frame(self) -> pd.DataFrame:
        """Return the selection as a table, one row per member.

        Returns:
            A :class:`pandas.DataFrame` with ``uniprot_id``, ``gene_name``, ``type``,
            ``pdb_id``, ``receptor_file_path`` and ``methods``.
        """
        return pd.DataFrame(list(self), columns=list(_MEMBER_COLUMNS))

    def __or__(self, other: PanelSelection) -> PanelSelection:
        """Members of either selection: this one's first, then the other's new ones."""
        if not isinstance(other, PanelSelection):
            return NotImplemented
        return PanelSelection([*self, *other])

    def __sub__(self, other: PanelSelection) -> PanelSelection:
        """Members of this selection that are not in ``other``."""
        if not isinstance(other, PanelSelection):
            return NotImplemented
        return PanelSelection(m for m in self if m["uniprot_id"] not in other._members)

    def __and__(self, other: PanelSelection) -> PanelSelection:
        """Members of this selection that are also in ``other``."""
        if not isinstance(other, PanelSelection):
            return NotImplemented
        return PanelSelection(m for m in self if m["uniprot_id"] in other._members)

    def __contains__(self, member: object) -> bool:
        """Whether a UniProt accession, or a member record, is in the selection."""
        if isinstance(member, dict):
            member = member.get("uniprot_id")
        return member in self._members

    def __len__(self) -> int:
        """Number of selected members."""
        return len(self._members)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        """Iterate over a copy of each member record, in order."""
        return (_copy_member(member) for member in self._members.values())

    def __repr__(self) -> str:
        """Member count and the first few gene names."""
        names = [member["gene_name"] for member in self._members.values()]
        preview = ", ".join(names[:_SELECTION_PREVIEW_MEMBERS])
        if len(names) > _SELECTION_PREVIEW_MEMBERS:
            preview += ", ..."
        noun = "member" if len(names) == 1 else "members"
        return f"PanelSelection({len(names)} {noun}{': ' if names else ''}{preview})"

    def _repr_html_(self) -> str:
        """Render as a table in Jupyter."""
        return self.to_frame()._repr_html_()


class Panel:
    """The secondary-pharmacology panel: its members, their families and methods.

    Every method reads the current panel by default. Pass ``version`` (for example
    a result row's ``panel_version``) to read exactly the panel a run used. Member
    families and methods come from the tool's own panel, not from platform
    proteins, and are known for the current panel only.

    Usage::

        from deeporigin.drug_discovery import Panel, SecondaryPharmacology

        Panel.families()
        selection = Panel.search(family="kinase") - Panel.get("EGFR")
        job = SecondaryPharmacology(
            ligands=[ligand], method="ligand-ml", uniprots=selection
        )
    """

    @classmethod
    def list(
        cls,
        version: str | None = None,
        *,
        tool_version: str = TOOL_KEYS_AND_VERSIONS["secondary_pharma"]["tool_version"],
        client: DeepOriginClient | None = None,
    ) -> PanelSelection:
        """Return every member of the panel.

        Args:
            version: An immutable panel version to read instead of the current panel.
            tool_version: Platform tool version whose panel is the current one.
                With ``version``, family and methods are filled in when that
                is the panel version this tool version scores.
            client: Optional API client. Uses the default if not provided.

        Returns:
            All members, in panel order.

        Raises:
            DeepOriginException: If ``version`` is malformed or its catalog can't be
                loaded.
        """
        if client is None:
            client = DeepOriginClient()
        return PanelSelection(
            _panel_members(client, version=version, tool_version=tool_version)
        )

    @classmethod
    def search(
        cls,
        query: str | None = None,
        *,
        family: str | None = None,
        method: Literal["docking", "ligand-ml"] | None = None,
        version: str | None = None,
        tool_version: str = TOOL_KEYS_AND_VERSIONS["secondary_pharma"]["tool_version"],
        client: DeepOriginClient | None = None,
    ) -> PanelSelection:
        """Return the members matching every filter given.

        Text matches ignore case and match anywhere in the value, so
        ``family="kinase"`` selects ``Enzyme (kinase)``.

        Args:
            query: Text to find in the accession, gene name or family.
            family: Text to find in the family (``type``).
            method: Keep only members this scoring method covers.
            version: An immutable panel version to read instead of the current panel.
            tool_version: Platform tool version whose panel is the current one.
                With ``version``, family and methods are filled in when that
                is the panel version this tool version scores.
            client: Optional API client. Uses the default if not provided.

        Returns:
            The matching members, in panel order. Empty when nothing matches.

        Raises:
            DeepOriginException: If ``family`` or ``method`` is given and is not
                recorded for that panel, or the catalog can't be loaded.
        """
        selection = cls.list(version, tool_version=tool_version, client=client)
        members = list(selection)
        if family is not None:
            _require_member_metadata(members, "type")
        if method is not None:
            _require_member_metadata(members, "methods")
        if family is not None:
            members = [m for m in members if _contains(m["type"], family)]
        if method is not None:
            members = [m for m in members if method in m["methods"]]
        if query is not None:
            members = [
                m
                for m in members
                if any(
                    _contains(m[column], query)
                    for column in ("uniprot_id", "gene_name", "type")
                )
            ]
        return PanelSelection(members)

    @classmethod
    def families(
        cls,
        *,
        version: str | None = None,
        tool_version: str = TOOL_KEYS_AND_VERSIONS["secondary_pharma"]["tool_version"],
        client: DeepOriginClient | None = None,
    ) -> pd.DataFrame:
        """Return each family in the panel with its member count.

        Args:
            version: An immutable panel version to read instead of the current panel.
            tool_version: Platform tool version whose panel is the current one.
                With ``version``, family and methods are filled in when that
                is the panel version this tool version scores.
            client: Optional API client. Uses the default if not provided.

        Returns:
            A :class:`pandas.DataFrame` with ``type`` and ``members``, largest
            family first.

        Raises:
            DeepOriginException: If families are not recorded for that panel, or
                its catalog can't be loaded.
        """
        selection = cls.list(version, tool_version=tool_version, client=client)
        members = list(selection)
        _require_member_metadata(members, "type")
        counts: dict[str, int] = {}
        for member in members:
            if member["type"]:
                counts[member["type"]] = counts.get(member["type"], 0) + 1
        ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        return pd.DataFrame(ordered, columns=["type", "members"])

    @classmethod
    def get(
        cls,
        member: str,
        *,
        version: str | None = None,
        tool_version: str = TOOL_KEYS_AND_VERSIONS["secondary_pharma"]["tool_version"],
        client: DeepOriginClient | None = None,
    ) -> PanelSelection:
        """Return one member by UniProt accession or gene name.

        Args:
            member: A UniProt accession (``"P00533"``) or gene name (``"EGFR"``),
                in any case. The panel records no other aliases.
            version: An immutable panel version to read instead of the current panel.
            tool_version: Platform tool version whose panel is the current one.
                With ``version``, family and methods are filled in when that
                is the panel version this tool version scores.
            client: Optional API client. Uses the default if not provided.

        Returns:
            A selection holding that one member.

        Raises:
            DeepOriginException: If no member has that accession or gene name, or
                the catalog can't be loaded.
        """
        wanted = member.strip().casefold()
        selection = cls.list(version, tool_version=tool_version, client=client)
        found = [
            m
            for m in selection
            if wanted in (m["uniprot_id"].casefold(), m["gene_name"].casefold())
        ]
        if not found:
            raise DeepOriginException(
                title="Unknown panel member",
                message=(
                    f"No panel member has the accession or gene name {member!r}. "
                    "Panel.search() finds members by partial name."
                ),
            )
        return PanelSelection(found)


def _contains(value: str | None, text: str) -> bool:
    """Whether ``text`` occurs in ``value``, ignoring case."""
    return value is not None and text.strip().casefold() in value.casefold()


def _require_member_metadata(members: list[dict[str, Any]], column: str) -> None:
    """Raise if no member records ``column``, so a filter on it can't match nothing silently.

    Args:
        members: Panel member records.
        column: ``"type"`` or ``"methods"``.

    Raises:
        DeepOriginException: If every member's ``column`` is empty.
    """
    if any(member[column] for member in members):
        return
    what = "family" if column == "type" else "scoring methods"
    raise DeepOriginException(
        title="Panel metadata unavailable",
        message=(
            f"Each member's {what} is not recorded for this panel: it is known "
            "for the current panel of a recent tool version. Panel.list() still "
            "returns the members."
        ),
    )


def _selected_uniprots(
    uniprots: list[str] | PanelSelection | None,
) -> list[str] | None:
    """Return the accessions of a ``uniprots`` argument given as a list or selection.

    Raises:
        ValueError: If a selection is empty. An empty list means the whole panel,
            and a set expression that matched nothing must not widen to that.
    """
    if not isinstance(uniprots, PanelSelection):
        return uniprots
    if not uniprots:
        raise ValueError(
            "The panel selection is empty. Pass uniprots=None for the whole panel."
        )
    return uniprots.uniprots


class SecondaryPharmacology(
    Execution, SyncExecutableMixin, AsyncExecutableMixin, NotebookWatchMixin
):
    """Score ligands against a baked secondary-pharmacology panel.

    Attributes:
        ligands: Ligands to score. Empty only when :attr:`self_test` is ``True``.
        method: Scoring path for this instance -- ``"docking"`` (async workflow,
            use :meth:`start`) or ``"ligand-ml"`` (served, use :meth:`run`).
        uniprots: Panel accessions to restrict scoring to, or ``None`` for the
            whole panel. Validated against the live tool definition's enum.
        effort: Docking effort level (1 = fastest, 5 = most thorough). Ignored
            on the ligand-ml path.
            A stored result is reused whatever ``effort`` produced it; pass
            ``recompute=True`` to dock at this effort anyway.
        batch_size: Panel cells (ligand x target) packed per docking leaf --
            a soft cap; a single target's cells are never split across
            leaves. Ignored on the ligand-ml path.
        self_test: When ``True``, runs a served ligand-ml health-check
            against the full panel with a baked test ligand and ignores
            :attr:`ligands`. Not supported with ``method="docking"``.
    """

    tool_key: str = TOOL_KEYS_AND_VERSIONS["secondary_pharma"]["tool_key"]
    effort: int = 1

    @beartype
    def __init__(
        self,
        *,
        ligands: list[Ligand] | LigandSet | None = None,
        method: Literal["docking", "ligand-ml"] | None = None,
        uniprots: list[str] | PanelSelection | None = None,
        effort: int = 1,
        batch_size: int = 30,
        self_test: bool = False,
        tool_version: str = TOOL_KEYS_AND_VERSIONS["secondary_pharma"]["tool_version"],
        client: DeepOriginClient | None = None,
        name: str | None = None,
    ) -> None:
        """Configure a secondary-pharmacology panel run for one or more ligands.

        Args:
            ligands: Ligands to score. Required unless ``self_test=True``.
            method: ``"docking"`` (async, use :meth:`start`) or ``"ligand-ml"``
                (served, use :meth:`run`). No default -- pick deliberately.
            uniprots: Panel accessions to restrict to, as a list or a
                :class:`PanelSelection` from :class:`Panel`. Validated against the
                live tool definition. ``None`` or an empty list scores the whole
                panel; an empty selection is an error.
            effort: Docking effort level (1-5). Ignored on the ligand-ml path.
                A stored result is reused whatever ``effort`` produced it; pass
                ``recompute=True`` to :meth:`start` to dock at this effort anyway.
            batch_size: Panel cells (ligand x target) packed per docking leaf
                (default 30, matching the platform's own default) -- a soft
                cap, not a hard split: a single target's cells always stay
                together in one leaf even if that leaf exceeds this.
            self_test: When ``True``, ``ligands`` is not required; the platform
                runs a served ligand-ml health-check against the full panel
                with a baked test ligand. Not supported with
                ``method="docking"`` -- the platform always routes a
                self_test run through the served path regardless of
                ``method``.
            tool_version: Platform tool version. Defaults to the pinned major
                version in :data:`TOOL_KEYS_AND_VERSIONS`.
            client: Optional API client.
            name: Optional execution label. When omitted, generated from
                ``method``, ligand count (or ``self_test``), and ``uniprots``.

        Raises:
            ValueError: If ``method`` is omitted, if ``ligands`` is
                empty/omitted and ``self_test`` is ``False``, if
                ``self_test`` is ``True`` and ``ligands`` is also given, if
                ``self_test`` is ``True`` and ``method="docking"``, if
                ``batch_size`` is not a positive integer, or if ``uniprots``
                names accessions outside the live panel.
        """
        if batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")
        if method is None:
            raise ValueError("method is required: 'docking' or 'ligand-ml'.")

        if isinstance(ligands, LigandSet):
            resolved_ligands: list[Ligand] = list(ligands.ligands)
        elif ligands is not None:
            resolved_ligands = list(ligands)
        else:
            resolved_ligands = []

        if not resolved_ligands and not self_test:
            raise ValueError("ligands is required unless self_test=True.")
        if resolved_ligands and self_test:
            raise ValueError(
                "ligands is ignored when self_test=True (the platform scores "
                "a baked test ligand instead) -- pass one or the other, not both."
            )
        if self_test and method == "docking":
            raise ValueError(
                "self_test=True is not supported with method='docking': the "
                "platform always routes a self_test run through the served "
                "ligand-ml path regardless of method, so no docking-shaped "
                "result is ever produced -- use method='ligand-ml' instead."
            )

        uniprots = _selected_uniprots(uniprots)
        super().__init__(client=client)
        self.tool_version = tool_version
        self.effort = effort
        self._batch_size = batch_size
        self._method = method
        self._self_test = self_test
        self._ligands = resolved_ligands
        self._recompute: bool = False

        allowed = self._fetch_definition_uniprots()
        self._allowed_uniprots: frozenset[str] | None = frozenset(allowed)
        self._definition_order: list[str] | None = list(allowed)
        self._panel_version: str | None = None
        self._lookup_rows: tuple[str, list[dict[str, Any]]] | None = None
        self._uniprots: list[str] | tuple[str, ...] | None = (
            _validate_uniprots(uniprots, allowed=self._allowed_uniprots)
            if uniprots
            else None
        )
        self.name = (
            name
            if name is not None
            else _secondary_pharma_default_name(
                method=self._method,
                ligands=self._ligands,
                uniprots=self._uniprots,
                self_test=self._self_test,
            )
        )

    @property
    def ligands(self) -> list[Ligand]:
        """Ligands targeted by this run (read-only)."""
        return self._ligands

    @property
    def method(self) -> str:
        """Scoring path for this instance (``"docking"`` or ``"ligand-ml"``)."""
        return self._method

    @property
    def self_test(self) -> bool:
        """Whether this run scores the baked test ligand against the full panel."""
        return self._self_test

    @property
    def batch_size(self) -> int:
        """Panel cells packed per docking leaf (default 30). Read-only.

        Ignored on the ligand-ml path.
        """
        return self._batch_size

    @property
    def uniprots(self) -> list[str] | tuple[str, ...] | None:
        """Panel accessions this run is restricted to, or ``None`` for the whole panel.

        A mutable list on a draft instance. After an execution ``id`` is set, a
        tuple. ``None`` when unset or a rehydrated execution omitted the field.
        """
        return self._uniprots

    @uniprots.setter
    def uniprots(self, value: list[str] | PanelSelection | None) -> None:
        """Replace the draft accession list, or clear it with ``None``."""
        if getattr(self, "_id", None) is not None:
            raise AttributeError(
                "cannot assign to 'uniprots': execution id is already set"
            )
        value = _selected_uniprots(value)
        if value is None:
            self._uniprots = None
            return
        allowed = getattr(self, "_allowed_uniprots", None)
        if allowed is None:
            raise ValueError(
                "uniprots can only be set on a SecondaryPharmacology that "
                "loaded a tool definition."
            )
        self._uniprots = _validate_uniprots(value, allowed=allowed)

    @property
    def panel_version(self) -> str | None:
        """The panel version this run's results were produced against (docking only).

        Read from the run's own results, so it is set once they're loaded
        (:meth:`get_results`, :meth:`get_poses` or a gap check) and ``None`` before
        that, for ligand-ml runs, and for runs from before results named their panel.
        A run that reused every cell wrote no rows, so it names no panel and its
        gap checks use the live panel. Reused cells may come from other panel
        versions. What you asked for (:attr:`uniprots`) is left as requested.
        """
        return self._panel_version

    def __repr__(self) -> str:
        """Return a concise summary of this secondary-pharma execution's configuration."""
        parts = ["SecondaryPharmacology("]
        parts.append(f"  method={self._method!r},")
        if self._self_test:
            parts.append("  self_test=True,")
        else:
            parts.append(f"  ligands={len(self._ligands)},")
        if self._uniprots:
            parts.append(f"  uniprots={list(self._uniprots)!r},")
        else:
            parts.append("  uniprots=full panel,")
        if self._method == "docking":
            parts.append(f"  effort={self.effort},")
            parts.append(f"  batch_size={self._batch_size},")
        hint = (
            "call start() to execute asynchronously"
            if self._method == "docking"
            else "call run() to execute synchronously"
        )
        parts.append(f")  # {hint}")
        return "\n".join(parts)

    @classmethod
    def get_panel(
        cls,
        *,
        full: bool = False,
        panel_version: str | None = None,
        tool_version: str = TOOL_KEYS_AND_VERSIONS["secondary_pharma"]["tool_version"],
        client: DeepOriginClient | None = None,
    ) -> pd.DataFrame:
        """Return the current scoring panel, or an earlier version of it.

        No ligand or instance needed. Pass ``panel_version`` (e.g. a run's
        :attr:`panel_version`) to get exactly the panel that run used, even if the panel
        has changed since. Both methods validate ``uniprots`` against this same panel
        today; they may grow separate catalogs later.

        Args:
            full: Return every member instead of a preview.
            panel_version: An immutable panel version to look up instead of the current
                panel.
            tool_version: Platform tool version to look up (ignored when
                ``panel_version`` is given). Defaults to the pinned major version in
                :data:`TOOL_KEYS_AND_VERSIONS`.
            client: Optional API client. Uses the default if not provided.

        Returns:
            A :class:`pandas.DataFrame` with one row per member (``uniprot_id``,
            ``gene_name``).

        Raises:
            DeepOriginException: If ``panel_version`` is malformed or its catalog can't
                be loaded.
        """
        if client is None:
            client = DeepOriginClient()
        if panel_version is not None:
            members = _panel_members_for_version(client, panel_version)
        else:
            if client.tools is None:
                raise RuntimeError(_NO_TOOLS_API)
            definition = client.tools.get(
                tool_key=cls.tool_key, tool_version=tool_version
            )
            members = _panel_from_definition(definition)
        df = pd.DataFrame(members, columns=["uniprot_id", "gene_name"])
        if full or len(df) <= _PANEL_PREVIEW_ROWS:
            return df
        print(
            f"Showing {_PANEL_PREVIEW_ROWS} of {len(df)} panel members -- "
            "call get_panel(full=True) for the complete table."
        )
        return df.head(_PANEL_PREVIEW_ROWS)

    def _fetch_definition_uniprots(self) -> list[str]:
        """Return panel accessions from the live secondary-pharma tool definition."""
        if self.client.tools is None:
            raise RuntimeError(_NO_TOOLS_API)
        definition = self.client.tools.get(
            tool_key=self.tool_key,
            tool_version=self.tool_version,
        )
        return _uniprots_from_definition(definition)

    def update_from_dto(self, dto: dict[str, Any]) -> None:
        """Apply execution fields from ``dto``, freeze ``uniprots``, drop a stale panel version."""
        previous_id = getattr(self, "_id", None)
        super().update_from_dto(dto)
        if self._id != previous_id:
            self._panel_version = None
        uniprots = getattr(self, "_uniprots", None)
        if self._id is not None and isinstance(uniprots, list):
            self._uniprots = tuple(uniprots)

    def _load_rows(self, dto: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        """Load this docking run's table and note which panel its own rows used.

        Args:
            dto: Optional execution payload, forwarded to :func:`_load_panel_pose_rows`.

        Returns:
            The latest stored panel-pose row for each of the run's ligands and
            members (see :meth:`_run_rows`); sets :attr:`panel_version` from the
            rows the run itself wrote.

        Raises:
            DeepOriginException: If no rows load, or the run's own rows name
                several panel versions.
        """
        exec_id = self._ensure_id()

        def own() -> list[dict[str, Any]]:
            rows = _load_panel_pose_rows(exec_id, client=self.client, dto=dto)
            version = _panel_version_from_rows(rows)
            if version is not None:
                self._panel_version = version
            return rows

        return self._run_rows(own, dto=dto)

    def _members(self) -> list[str]:
        """Panel accessions this run covers, in panel order.

        In order: the subset the run asked for; the panel version named by its own
        results (immutable, so a later panel change can't cause false gaps); else the
        panel listed when this object was configured, or the live one. Looked up once
        per run object.
        """
        if self._uniprots:
            return list(self._uniprots)
        cache: dict[Any, list[str]] = self.__dict__.setdefault("_members_cache", {})
        key = self._panel_version
        if key not in cache:
            if key is not None:
                cache[key] = [
                    member["uniprot_id"]
                    for member in _panel_members_for_version(self.client, key)
                ]
            else:
                cache[key] = list(
                    getattr(self, "_definition_order", None)
                    or self._fetch_definition_uniprots()
                )
        return list(cache[key])

    def _stored_rows(self, members: list[str]) -> list[dict[str, Any]]:
        """Latest stored row per ligand and member, from any execution.

        A run computes only the cells with no stored result, so the rest sit in
        earlier executions. Reads the client's project only, like every result
        lookup, and only the run's own members, as the tool does when it plans.
        Empty for a ligand without a platform id or a ``self_test`` run.
        """
        if self._self_test or not self._ligands:
            return []
        # One index read per run object: plot, gap checks and poses all ask again.
        # Results another run stores later show on a fresh object (or from_id). The
        # client's project is part of the key: the lookup is scoped to it.
        key = (
            tuple(lig.id for lig in self._ligands),
            tuple(members),
            self._id,
            self.client.project_id,
        )
        cached = getattr(self, "_stored_cache", None)
        if cached is not None and cached[0] == key:
            return [dict(row) for row in cached[1]]
        stored = type(self)._fetch_frame(
            self._ligands,
            method=self._method,
            latest=True,
            client=self.client,
            # A docking row's id becomes its pose's id, as for rows the run wrote.
            keep_id=self._method == "docking",
        )
        rows: list[dict[str, Any]] = []
        if not stored.empty:
            stored = stored[stored["uniprot_id"].isin(members)]
            stored = stored.drop(
                columns=[
                    "method",
                    *_PROVENANCE_FIELDS,
                    *_FIELDS_OF_THE_OTHER_METHOD[self._method],
                ],
                errors="ignore",
            )
            rows = stored.to_dict("records")
        self._stored_cache = (key, rows)
        return [dict(row) for row in rows]

    def _reported_nothing_due(self, dto: dict[str, Any] | None) -> bool:
        """Whether a served ligand-ml response says it scored no cell.

        Ligand-ml answers synchronously, so its response carries a
        ``ligand_ml_predictions`` list, empty when every cell was stored. A response
        without the key is a failed read, not a run that found everything stored.
        """
        payload = (
            dto if dto is not None else self.client.executions.get(self._ensure_id())  # ty:ignore[unresolved-attribute]
        )
        return isinstance(
            _execution_outputs_dict(payload).get("ligand_ml_predictions"), list
        )

    def _run_rows(
        self,
        load: Callable[[], list[dict[str, Any]]],
        *,
        dto: dict[str, Any] | None,
    ) -> list[dict[str, Any]]:
        """This run's table: the latest stored row for each of its ligands and members.

        ``load`` reads the rows the run wrote itself. They fill any cell the index
        does not hold yet. With ``recompute`` the run wrote every cell, so its own
        rows are the table and nothing stored is read. Rows come out in the order of
        the run's ligands, then its panel members.

        A succeeded run that wrote no rows found every cell stored, or could not
        compute some (those cells have no row; see :meth:`get_missing_pairs`). A
        served ligand-ml response must say so; a docking run's rows are waited for by
        :meth:`wait`. Anything else raises, as does a run that did not succeed or an
        empty table.

        Raises:
            DeepOriginException: If the run's rows could not be read, or the table
                would be empty.
        """
        own, error = self._own_rows(load, dto)
        if self._recompute:
            return self._in_run_order(own, None)
        members = self._members_or_own(own)
        return self._with_stored_rows(own, members, error)

    def _own_rows(
        self,
        load: Callable[[], list[dict[str, Any]]],
        dto: dict[str, Any] | None,
    ) -> tuple[list[dict[str, Any]], _NoRowsError | None]:
        """Read the rows this run wrote, tolerating a run that wrote none.

        Returns:
            The rows and the error from reading them, which is only kept for a
            succeeded run that may legitimately have written none.

        Raises:
            _NoRowsError: If the run wrote no rows and that is not explained, or the
                run did not succeed, or it recomputed.
        """
        try:
            return load(), None
        except _NoRowsError as error:
            succeeded = is_success_status(
                (dto or {}).get("status") or getattr(self, "status", None)
            )
            if self._recompute or not succeeded:
                raise
            if self._method == "ligand-ml" and not self._reported_nothing_due(dto):
                raise
            return [], error

    def _members_or_own(self, own: list[dict[str, Any]]) -> list[str]:
        """The panel members of this run, or those its own rows name if the panel is unreadable."""
        try:
            return self._members()
        except DeepOriginException:
            if not own:
                raise
            return list(dict.fromkeys(row.get("uniprot_id") for row in own))

    def _with_stored_rows(
        self,
        own: list[dict[str, Any]],
        members: list[str],
        error: _NoRowsError | None,
    ) -> list[dict[str, Any]]:
        """The stored row for each cell, with this run's own rows filling the rest.

        Raises:
            _NoRowsError: If the table would be empty.
        """
        covered = {(row.get("ligand_id"), row.get("uniprot_id")) for row in own}
        needed = {
            (lig.id, member)
            for lig in self._ligands
            if lig.id is not None
            for member in members
        }
        stored = [] if needed <= covered and not error else self._stored_rows(members)
        have = {(row.get("ligand_id"), row.get("uniprot_id")) for row in stored}
        rows = stored + [
            row
            for row in own
            if (row.get("ligand_id"), row.get("uniprot_id")) not in have
        ]
        if not rows:
            raise _NoRowsError(
                title="SecondaryPharmacology results missing",
                message=(
                    "This run wrote no rows and no stored result covers its ligands "
                    "and panel members. Rows may not be indexed yet; stored results "
                    "are read with SecondaryPharmacology.fetch_results()."
                ),
            )
        return self._in_run_order(rows, members)

    def _in_run_order(
        self, rows: list[dict[str, Any]], members: list[str] | None
    ) -> list[dict[str, Any]]:
        """Order rows by the run's ligands, then its panel members (stable)."""
        ligand_pos = {
            lig.id: i for i, lig in enumerate(self._ligands) if lig.id is not None
        }
        member_pos = {m: i for i, m in enumerate(members or [])}
        return sorted(
            rows,
            key=lambda row: (
                ligand_pos.get(row.get("ligand_id"), len(ligand_pos)),
                member_pos.get(row.get("uniprot_id"), len(member_pos)),
            ),
        )

    def _table(self, rows: list[dict[str, Any]]) -> pd.DataFrame:
        """A run's rows as a frame: ``method`` first, then the fixed column order.

        ``id`` is the result-explorer row key; ligand-ml leaves it out, as does
        :meth:`fetch_results`. ``p_affinity`` is unused by every current panel member.
        """
        drop = ["p_affinity", *(["id"] if self._method == "ligand-ml" else [])]
        df = pd.DataFrame(rows).drop(columns=drop, errors="ignore")
        lead = [col for col in _TABLE_COLUMNS if col in df.columns]
        df = df[lead + [col for col in df.columns if col not in lead]]
        df.insert(0, "method", self._method)
        return df

    def _ensure_method(self, expected: str, *, alternative_call: str) -> None:
        """Raise if this instance's :attr:`method` does not match *expected*."""
        if self._method != expected:
            raise ValueError(
                f"method={self._method!r}: use {alternative_call}() instead."
            )

    def _ensure_platform_inputs(self) -> None:
        """Sync ligands to the data platform so every row has a persisted id.

        Every submitting path needs them: docking (as in
        ``Docking._ensure_platform_inputs``), any batch above
        :data:`~deeporigin.utils.constants.INLINE_LIGAND_CAP` (a Ligand list
        file), and ligand-ml, whose result rows reach the index only when they
        carry a ligand id. A row published without one is returned over HTTP
        but never indexed, so :meth:`fetch_results` could never find it.
        """
        if not self._ligands:
            return
        LigandSet(ligands=self._ligands).sync(lazy=True, client=self.client)

    def _validate_effort(self) -> None:
        """Raise if :attr:`effort` is outside 1-5.

        The schema declares ``effort`` as a plain top-level input with no
        conditional relaxation for the ligand-ml path, so an out-of-range
        value is rejected there too, even though the tool ignores it once
        it's within range -- checked on both :meth:`run` and :meth:`start`.
        """
        if not 1 <= self.effort <= 5:
            raise DeepOriginException(
                f"effort must be between 1 and 5 inclusive, got {self.effort}"
            )

    def _ensure_uniprots_for_run(self) -> None:
        """Re-validate ``uniprots`` immediately before submission.

        The :attr:`uniprots` getter returns the live list, so an in-place
        edit (``job.uniprots.append(...)``) bypasses the setter's
        validation; this re-checks right before the payload is built,
        mirroring ``Admet._ensure_properties_for_run``.
        """
        if self._uniprots is None:
            return
        values = list(self._uniprots)
        allowed = getattr(self, "_allowed_uniprots", None)
        if allowed is not None:
            self._uniprots = _validate_uniprots(values, allowed=allowed)
            return
        if not values:
            raise ValueError("uniprots must be non-empty when provided.")
        if len(values) != len(set(values)):
            raise ValueError("uniprots must not contain duplicates.")

    def _make_inputs(self) -> dict[str, Any]:
        """Build tool ``inputs`` matching the secondary-pharma schema."""
        self._require_own_project()
        inputs: dict[str, Any] = {
            "methods": [self._method],
            "effort": self.effort,
            "self_test": self._self_test,
        }
        if self._ligands:
            if len(self._ligands) > INLINE_LIGAND_CAP:
                # Preflight requires ``id`` on every Ligand list file row.
                self._ensure_platform_inputs()
            if self._method == "docking":
                rows = [_docking_ligand_row(lig) for lig in self._ligands]
            else:
                rows = _ligand_ml_ligand_rows(self._ligands)
            inputs |= ligands_input(
                rows, client=self.client, prefix="secondary-pharma/ligand-lists/"
            )
        if self._uniprots:
            inputs["uniprots"] = list(self._uniprots)
        if self._recompute:
            inputs["recompute"] = True
        return inputs

    def _make_payload(
        self,
        *,
        approve_amount: int | None,
        sync: bool,
    ) -> dict[str, Any]:
        """Build the body dict for ``client.executions.create``.

        ``batchSize`` is a top-level field here, like ``deeporigin.docking``
        -- it controls docking-leaf packing on the platform side, not a
        schema-declared tool input, so it doesn't belong in ``inputs``.
        Always sent (including on the ligand-ml path, which never reaches
        the workflow that reads it) for a predictable round trip through
        :meth:`from_dto`.
        """
        payload: dict[str, Any] = {
            "inputs": self._make_inputs(),
            "outputs": {},
            "metadata": {},
            "sync": sync,
            "batchSize": self._batch_size,
        }
        if self.name is not None:
            payload["name"] = self.name
        if approve_amount is not None:
            payload["approveAmount"] = approve_amount
        return payload

    @beartype
    def run(
        self,
        *,
        quote: bool = False,
        approve_amount: int | None = None,
        recompute: bool = False,
    ) -> pd.DataFrame:
        """Execute the ligand-ml path synchronously and return predictions.

        Valid only when :attr:`method` is ``"ligand-ml"``; use :meth:`start`
        for the docking path.

        Only cells with no stored result are scored. A stored result of any
        ``model_version`` or ``panel_version`` counts, so a cell scored by an
        older model is not scored again; the returned table holds those reused
        cells too. Pass ``recompute=True`` to score every cell again.

        This tool is not billed, so there is nothing to quote: asking for one
        raises rather than running a panel the caller never approved.

        Args:
            quote: Rejected -- see above.
            approve_amount: Spend cap forwarded as ``approveAmount``. A
                non-positive value reads as a quote request and is rejected.
            recompute: Score every ligand and panel member, including cells with
                a stored result (reused by default).

        Returns:
            A :class:`pandas.DataFrame` of ligand-ml predictions: the cells this
            run scored and the stored cells it reused.

        Raises:
            ValueError: If :attr:`method` is not ``"ligand-ml"``, if a quote
                was requested, or if ``uniprots`` was mutated in place into an
                invalid selection.
            DeepOriginException: If ``effort`` is outside 1-5, or the
                execution did not complete successfully.
        """
        self._ensure_method("ligand-ml", alternative_call="start")
        self._validate_effort()
        self._ensure_uniprots_for_run()
        self._reject_quote(quote=quote, approve_amount=approve_amount, call="run")
        self._recompute = recompute

        # Rows published for an unregistered ligand carry no id, so the tool
        # never indexes them and fetch_results can never reach them.
        self._ensure_platform_inputs()
        dto = self._create_execution(
            # Echoed for the from_dto round trip; method decides the mode.
            data=self._make_payload(approve_amount=approve_amount, sync=True),
        )
        self.update_from_dto(dto)

        if not is_success_status(self.status):
            raise DeepOriginException(
                title="SecondaryPharmacology run did not succeed",
                message=(f"Execution {self.id!r} ended in {self.status!r} state."),
            )

        # Rows reach the index asynchronously, and fetch_results reads only the
        # index, so a caller who runs and then fetches needs this. Unconditional,
        # as in ``Docking.run``.
        self._wait_for_result_ingestion()
        return self.get_results(dto)

    def _reject_quote(
        self,
        *,
        quote: bool = False,
        approve_amount: int | None,
        call: str,
    ) -> None:
        """Refuse a quote request on either entry point.

        ``start`` has already folded its own ``quote=True`` into
        :data:`QUOTE_APPROVE_AMOUNT` by the time it reaches ``_start_impl``,
        so both arrive here as a non-positive amount.
        """
        if quote or (approve_amount is not None and approve_amount <= 0):
            raise ValueError(
                "SecondaryPharmacology is not billed, so it cannot be quoted. "
                "The platform runs the submission instead of pricing it, which "
                "would score the full panel without the caller approving it. "
                f"Call {call}() without quote, or with a positive approve_amount."
            )

    @beartype
    def start(
        self,
        *,
        quote: bool = False,
        approve_amount: int | None = None,
        recompute: bool = False,
    ) -> None:
        """Submit the docking path as a persisted async execution.

        Valid only when :attr:`method` is ``"docking"``; use :meth:`run` for
        ligand-ml. See :meth:`~deeporigin.drug_discovery.execution_mixins.AsyncExecutableMixin.start`
        for the lifecycle.

        Only cells with no stored result are docked, whatever ``effort`` or
        ``panel_version`` produced the stored one, and the result table holds the
        reused cells too. Pass ``recompute=True`` to dock every cell again.

        Args:
            quote: Rejected: this tool is not billed, so there is nothing to quote.
            approve_amount: Spend cap forwarded as ``approveAmount``. A
                non-positive value reads as a quote request and is rejected.
            recompute: Dock every ligand and panel member, including cells with a
                stored result (reused by default).
        """
        super().start(quote=quote, approve_amount=approve_amount, recompute=recompute)

    def _start_impl(
        self,
        *,
        approve_amount: int | None = None,
        recompute: bool = False,
    ) -> None:
        """Submit the docking path as a persisted async execution."""
        self._ensure_method("docking", alternative_call="run")
        self._reject_quote(approve_amount=approve_amount, call="start")
        self._validate_effort()
        self._ensure_uniprots_for_run()
        self._recompute = recompute
        self._ensure_platform_inputs()
        payload = self._make_payload(approve_amount=approve_amount, sync=False)
        execution_dto = self._create_execution(data=payload)
        self.update_from_dto(execution_dto)

    def wait(
        self,
        *,
        poll_interval: float = 5.0,
        timeout: float | None = None,
    ) -> dict[str, Any] | None:
        """Block until this execution finishes and, for docking, its results are indexed.

        A docking run's poses reach the result index after the workflow ends, so
        reading straight after it can find none. For a succeeded docking run this
        also waits until the platform has ingested them, so :meth:`get_results`,
        :meth:`get_poses` and a rerun that looks up stored cells all see them.

        Args:
            poll_interval: Seconds to sleep between polling cycles.
            timeout: Maximum total seconds to wait, for the execution to finish
                and then for its results to be ingested. If ``None``, waits
                indefinitely for the execution and up to five minutes for the
                results.

        Returns:
            The latest execution DTO, or ``None`` if the platform returned no DTO.
            If the results are not ingested within the time left, a warning is
            raised and the DTO is returned anyway.

        Raises:
            ValueError: If this instance has no execution id yet.
            TimeoutError: If ``timeout`` elapses before the execution terminates.
        """
        started = time.monotonic()
        dto = super().wait(poll_interval=poll_interval, timeout=timeout)
        if self._method == "docking" and is_success_status(self.status):
            left = (
                None
                if timeout is None
                else max(timeout - (time.monotonic() - started), 0.0)
            )
            self._wait_for_result_ingestion(timeout=left)
        return dto

    @beartype
    async def watch(
        self,
        *,
        interval: float = 5.0,
        blocking: bool = False,
    ) -> Task | None:
        """Live notebook updates for the docking path only.

        Valid only when :attr:`method` is ``"docking"`` -- the ligand-ml path
        is synchronous (:meth:`run` blocks until done), so there is never an
        in-flight async job to poll.

        See :meth:`~deeporigin.drug_discovery.notebook_watch_mixin.NotebookWatchMixin.watch`
        for the full parameter/return contract.

        Raises:
            ValueError: If :attr:`method` is not ``"docking"``.
        """
        self._ensure_method("docking", alternative_call="run")
        return await super().watch(interval=interval, blocking=blocking)

    @classmethod
    @beartype
    def fetch_results(
        cls,
        ligands: Ligand | list[Ligand] | LigandSet,
        *,
        method: Literal["ligand-ml", "docking"] | None = None,
        latest: bool = True,
        client: DeepOriginClient | None = None,
    ) -> pd.DataFrame:
        """Load indexed panel results for *ligands* from any past execution.

        Queries the data platform by platform ``ligand_id``, so a result another
        run produced is returned too. Does not start an execution. Ligands with
        no platform id contribute no filter keys, and rows that were never
        indexed are omitted, so a partial or empty table is a valid answer.

        Only rows carrying a platform ``ligand_id`` are indexed, so
        :meth:`run` and :meth:`start` sync their ligands before submitting. Rows
        published by an older client that did not are returned by
        :meth:`get_results`, which backfills the id from the echoed SMILES, but
        stay unreachable here.

        Results are kept rather than replaced, so a ligand run twice has two rows
        for each panel member. By default only the newest of each
        ``(method, ligand_id, uniprot_id)`` is returned, ranked on
        ``measured_at``; pass ``latest=False`` for the full history. Every row
        carries ``measured_at``, ``compute_job_id`` and ``tool_version``, so a
        caller can rank or group them another way.

        Args:
            ligands: A ligand, list, or :class:`LigandSet`.
            method: Restrict to one method. Both are returned when omitted.
            latest: Keep only the newest row per ligand and panel member.
            client: Optional API client. Uses the default if not provided.

        Returns:
            Both methods in one table, with a leading ``method`` column and the
            shared panel keys first. A column one method does not produce is
            ``NaN`` on the other's rows. The platform's unused ``p_affinity`` is
            dropped, as in :meth:`get_results`.
        """
        return cls._fetch_frame(ligands, method=method, latest=latest, client=client)

    @classmethod
    def _fetch_frame(
        cls,
        ligands: Ligand | list[Ligand] | LigandSet,
        *,
        method: Literal["ligand-ml", "docking"] | None,
        latest: bool,
        client: DeepOriginClient | None,
        keep_id: bool = False,
    ) -> pd.DataFrame:
        """:meth:`fetch_results`, optionally keeping each row's result-explorer ``id``."""
        ligand_list = normalize_ligands(ligands)
        resolved = resolve_client(client, ligand_list)
        ligand_ids = platform_ligand_ids(ligand_list)
        methods = [method] if method is not None else list(_RESULT_TYPE_BY_METHOD)

        frames: list[pd.DataFrame] = []
        for name in methods:
            records = fetch_result_records(
                resolved,
                ligand_ids=ligand_ids,
                tool_key=cls.tool_key,
                result_type=_RESULT_TYPE_BY_METHOD[name],
                page_size=SECONDARY_PHARMA_RESULT_EXPLORER_PAGE_SIZE,
                select=["id", "data", *_PROVENANCE_FIELDS],
            )
            rows = _rows_from_records({"data": records}, carry=_PROVENANCE_FIELDS)
            if not rows:
                continue
            frame = pd.DataFrame(rows)
            frame.insert(0, "method", name)
            frames.append(frame)

        if not frames:
            return pd.DataFrame(columns=list(_FETCH_COLUMNS))

        df = pd.concat(frames, ignore_index=True, sort=False)
        df = df.drop(
            columns=["p_affinity", *([] if keep_id else ["id"])], errors="ignore"
        )
        if latest and "measured_at" in df.columns:
            # A row with no timestamp loses to one that has it, rather than
            # sorting last and winning by accident.
            df = (
                df.sort_values("measured_at", na_position="first")
                .drop_duplicates(
                    subset=["method", "ligand_id", "uniprot_id"], keep="last"
                )
                .reset_index(drop=True)
            )
        # Reindex rather than intersect, so a one-method answer has the same
        # columns as a two-method one and the caller can read either.
        extra = [col for col in df.columns if col not in _FETCH_COLUMNS]
        return df.reindex(columns=list(_FETCH_COLUMNS) + extra)

    @beartype
    def get_results(self, dto: dict[str, Any] | None = None) -> pd.DataFrame:
        """Return this run's results as a :class:`pandas.DataFrame`.

        Docking reads result-explorer first and ligand-ml reads ``jobOutputs``
        first, each falling back to the other (see :func:`_load_execution_rows`).
        Docking rows include ``pose_score``, ``binding_energy`` and ``file_path``;
        every row has a ``method`` column.

        A run computes only the cells with no stored result, so its table is, for
        each of its ligands and panel members, the latest stored result: the cells it
        computed and the ones it reused. A cell that was computed again later reads as
        that newer result. With ``recompute`` the table is the run's own rows. Older
        results, and cells outside this run's ligands and members, are read with
        :meth:`fetch_results`.

        The ligand-ml path drops ``p_affinity``. Each row sets exactly one of
        ``p_active`` / ``p_affinity``, and every current panel member scores by
        classification, so a ``NaN`` ``p_active`` is that omission, not missing
        data.

        Args:
            dto: Optional execution payload. Ligand-ml reads it first; docking
                consults it only if result-explorer has no rows yet.

        Returns:
            A DataFrame of ``ligand_ml_predictions`` or ``panel_poses`` rows.

        Raises:
            ValueError: If :attr:`id` is unset and ``dto`` is omitted, or for a
                ``self_test`` docking run (only a legacy rehydrated run can be one).
            DeepOriginException: If no rows could be loaded.
        """
        if self._method == "ligand-ml":
            exec_id = getattr(self, "_id", None)
            if exec_id is None and dto is None:
                self._ensure_id()

            def own() -> list[dict[str, Any]]:
                rows = _load_ligand_ml_rows(exec_id, client=self.client, dto=dto)
                # ``id`` is the result row's own key, present only when the rows
                # came from the explorer fallback; dropping it keeps the columns
                # stable. Ids are filled first so a row is matched to its cell.
                frame = pd.DataFrame(rows).drop(
                    columns=["p_affinity", "id"], errors="ignore"
                )
                return self._backfill_ligand_ids(frame).to_dict("records")

            return self._table(self._run_rows(own, dto=dto))

        if self._self_test:
            raise ValueError(
                "get_results() is not available for self_test docking runs: "
                "the platform's baked test ligand has no ligand id, so no "
                "panel poses are published for it."
            )
        return self._table(self._load_rows(dto))

    def _backfill_ligand_ids(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fill missing ``ligand_id`` values in ligand-ml results.

        Syncs any unregistered ligands (a no-op if already synced), then fills
        ``ligand_id`` from the SMILES the platform echoed back. An id the platform
        supplied is never overwritten; a row whose SMILES matches no local ligand keeps
        what it has.
        """
        if not self._ligands or df.empty:
            return df
        LigandSet(ligands=self._ligands).sync(lazy=True, client=self.client)
        by_smiles = {lig.smiles: lig.id for lig in self._ligands}
        from_smiles = df["ligand_smiles"].map(by_smiles)
        if "ligand_id" in df.columns:
            df["ligand_id"] = df["ligand_id"].where(
                df["ligand_id"].notna(), from_smiles
            )
        else:
            df["ligand_id"] = from_smiles
        return df

    def _ligand_plot_labels(self) -> dict[str, str]:
        """Map each ligand's smiles to a short, unique plot label."""
        return _ligand_plot_labels(self._ligands)

    def plot(
        self,
        *,
        dto: dict[str, Any] | None = None,
        metric: Literal["binding_energy", "pose_score"] = "binding_energy",
        clim: tuple[float, float] | None = None,
    ) -> None:
        """Visualize this run's results -- method-aware.

        ``ligand-ml``: heatmap colored by ``p_active``.
        ``docking``: heatmap colored by ``metric``.

        Args:
            dto: Optional execution payload, forwarded to :meth:`get_results`.
            metric: Docking only. Which column to color the heatmap by.
            clim: Override the default color range. A value outside the
                chosen range still renders, clipped to the nearest edge
                color.
        """
        from deeporigin.plots import WHITE_RED_HAZARD_PALETTE, plot_grid_heatmap

        df = self.get_results(dto)
        if self._method == "ligand-ml":
            values = "p_active"
            title = "Secondary pharmacology: P(active)"
            value_label = "score"
            palette = WHITE_RED_HAZARD_PALETTE
            clim = clim if clim is not None else (0.0, 1.0)
        else:
            # Same white-to-red hazard palette as ligand-ml for both metrics;
            # auto-scales the color range unless clim= overrides it.
            values = metric
            value_label = metric
            if metric == "pose_score":
                palette, label = WHITE_RED_HAZARD_PALETTE, "pose score"
            else:
                palette, label = (
                    list(reversed(WHITE_RED_HAZARD_PALETTE)),
                    "binding energy (kcal/mol)",
                )
            title = f"Secondary pharmacology docking: {label}"

        labels = self._ligand_plot_labels()
        ligand_label = df["ligand_smiles"].map(lambda s: labels.get(s, s))
        pivot = df.assign(ligand_label=ligand_label).pivot_table(
            index="ligand_label", columns="gene_name", values=values
        )
        plot_grid_heatmap(
            pivot.to_numpy(),
            row_labels=list(pivot.index),
            col_labels=list(pivot.columns),
            title=title,
            value_label=value_label,
            palette=palette,
            clim=clim,
        )

    def get_poses(
        self,
        *,
        verify_receptor_digest: bool = True,
        dto: dict[str, Any] | None = None,
    ) -> PoseSet:
        """Download this docking run's poses, each with its panel receptor.

        Docking only. Loads the run's ``panel_poses`` rows (as :meth:`get_results`
        does), builds a :class:`PoseSet` and downloads the pose files, like
        :meth:`Docking.get_poses <deeporigin.drug_discovery.docking.Docking.get_poses>`.
        Each pose whose row names a ``receptor_file_path`` also gets the receptor it was
        docked into, downloaded once per distinct receptor (cached) and checked against
        the row's ``structure_sha256``; its local path is in
        ``pose.props["receptor_local_path"]``. Rows without a receptor path (runs from
        before receptors were recorded) still yield a pose, just without that key.

        These are panel poses, not registered poses, so they have no pose result id and
        can't be passed to tools that take a registered ``Pose`` (e.g. ABFE, RBFE). Not
        available for ``self_test`` runs, which publish no panel poses. To view one pose
        in its pocket, use :meth:`show_panel_pose`.

        Covers the cells the run reused as well as the ones it docked: a reused pose
        is the latest stored one for that ligand and target.

        Args:
            verify_receptor_digest: Reject a receptor whose bytes don't match the row's
                ``structure_sha256`` (default ``True``).
            dto: Optional execution payload, forwarded to :func:`_load_panel_pose_rows`.

        Returns:
            A :class:`PoseSet` of the downloaded panel poses.

        Raises:
            ValueError: If :attr:`method` is not ``"docking"``, or this is a
                ``self_test`` run.
            DeepOriginException: If a row's ``receptor_file_path`` is outside
                ``protected/`` or contains ``..``, or a receptor fails digest
                verification.
        """
        self._ensure_method("docking", alternative_call="get_results")
        if self._self_test:
            raise ValueError(
                "get_poses() is not available for self_test runs: the "
                "platform's baked test ligand has no ligand id, so no panel "
                "poses are published for it (get_results() has nothing to "
                "return either, for the same reason)."
            )
        return self._poses_with_receptors(
            self._load_rows(dto), verify=verify_receptor_digest
        )

    def _poses_with_receptors(
        self, rows: list[dict[str, Any]], *, verify: bool
    ) -> PoseSet:
        """Download the poses in ``rows``, each with its panel receptor.

        Args:
            rows: Panel-pose rows.
            verify: Check each receptor against its row's ``structure_sha256``.

        Returns:
            One pose per row, in row order.

        Raises:
            DeepOriginException: If a ``receptor_file_path`` is unsafe, or a
                receptor fails digest verification.
        """
        # Refuse an unsafe receptor path before downloading anything.
        receptor_remotes: list[str | None] = []
        for row in rows:
            raw = row.get("receptor_file_path")
            has_receptor = isinstance(raw, str) and raw.strip()
            receptor_remotes.append(
                _validate_panel_file_path(raw) if has_receptor else None
            )
        poses = PoseSet.from_json(rows, client=self.client)
        poses.download(client=self.client, lazy=True)

        # Pose.from_json returns one pose per row, in row order.
        receptors: dict[tuple[str, str | None], str] = {}
        for pose, row, receptor_remote in zip(
            poses, rows, receptor_remotes, strict=True
        ):
            if receptor_remote is None:
                continue
            digest = row.get("structure_sha256")
            key = (receptor_remote, digest if isinstance(digest, str) else None)
            if key not in receptors:
                receptors[key] = _fetch_verified_receptor(
                    self.client,
                    receptor_remote,
                    row,
                    verify=verify,
                )
            pose.props["receptor_local_path"] = receptors[key]
        return poses

    @_stamps_run_project
    @beartype
    def pose(
        self,
        ligand: Ligand | str,
        protein: str,
        *,
        dto: dict[str, Any] | None = None,
    ) -> PoseSet:
        """Return the docked poses for one ligand and panel target.

        Docking only. Each pose is downloaded, and so is the receptor it was docked
        into when the row records one (``receptor_file_path``). A receptor is checked
        against the row's ``structure_sha256`` when it has one, and its local path is
        in ``pose.props["receptor_local_path"]``. ``pose.best_pose`` is the run's flag
        for the best pose, so ``[p for p in poses if p.best_pose]`` picks it.

        Every result row of the run is read, but only the pair's files are
        downloaded. Once the run has finished, the rows are read on the first call
        and reused by later ones; a pair missing from reused rows triggers one fresh
        read.

        Like the poses from :meth:`get_poses`, these are panel poses with no pose
        result id, so they can't be passed to absolute binding free energy (ABFE)
        or relative binding free energy (RBFE) calculations.

        Args:
            ligand: A ligand, or its platform ligand id. A ligand without an id is
                matched on its SMILES.
            protein: UniProt accession or gene name, matched against this run's
                results.
            dto: Optional execution payload for loading pose rows.

        Returns:
            A :class:`PoseSet` with every pose the run published for the pair.

        Raises:
            ValueError: If :attr:`method` is not ``"docking"``, this is a
                ``self_test`` run, the pair has no pose, or the match is ambiguous
                (several ligands share a SMILES, or ``protein`` names several
                targets).
            DeepOriginException: If a ``receptor_file_path`` is unsafe or digest
                verification fails.
            RuntimeError: If a download fails.
        """
        self._ensure_method("docking", alternative_call="get_results")
        if self._self_test:
            raise ValueError(
                "pose() is not available for self_test runs: no panel poses are "
                "published for the baked test ligand."
            )
        who_key, who = (
            ("ligand_id", ligand)
            if isinstance(ligand, str)
            else _ligand_match_key(ligand_id=None, ligand=ligand)
        )

        def pair_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
            return [
                row
                for row in rows
                if row.get(who_key) == who
                and protein in (row.get("uniprot_id"), row.get("gene_name"))
            ]

        rows, reused = self._rows_for_lookup(dto)
        matches = pair_rows(rows)
        if not matches and reused:
            # Reused rows can predate the run's results reaching the index.
            matches = pair_rows(self._rows_for_lookup(dto, refresh=True)[0])
        pair = f"{who_key}={who!r} and protein={protein!r}"
        if not matches:
            hint = "Inspect get_results() for available pairs."
            if who_key == "ligand_smiles":
                hint += " Pass a ligand id from get_results() as ligand."
            raise ValueError(f"No panel poses for {pair}. {hint}")
        if len({row.get("ligand_id") for row in matches}) > 1:
            raise ValueError(
                f"{len(matches)} panel poses for {pair}: several ligands share this "
                "SMILES. Pass a ligand id from get_results() as ligand."
            )
        targets = sorted({str(row.get("uniprot_id")) for row in matches})
        if len(targets) > 1:
            raise ValueError(
                f"protein={protein!r} matches several targets "
                f"({', '.join(targets)}). Pass the UniProt accession as protein."
            )
        return self._poses_with_receptors(matches, verify=True)

    def _rows_for_lookup(
        self, dto: dict[str, Any] | None, *, refresh: bool = False
    ) -> tuple[list[dict[str, Any]], bool]:
        """Return result rows, reusing them once the run has finished.

        A run still in progress is read every time, as is an explicit ``dto``. A
        local status that isn't terminal is refreshed once first, so a run that has
        finished is recognised without a separate ``sync()``. ``refresh`` skips the
        reused rows and reads again.

        Returns:
            The rows, and whether they were reused rather than read just now.
        """
        exec_id = self._ensure_id()
        if dto is None and not refresh and self._lookup_rows is not None:
            cached_id, rows = self._lookup_rows
            if cached_id == exec_id:
                return rows, True
        if dto is None and self.status not in TERMINAL_STATES:
            self.sync()
        # Read before loading: a run that finishes mid-load must not cache rows
        # that were read while it was still running.
        finished = dto is None and self.status in TERMINAL_STATES
        rows = self._load_rows(dto)
        if finished:
            self._lookup_rows = (exec_id, rows)
        return rows, False

    def _panel_pose_row(
        self,
        *,
        ligand_id: str | None = None,
        ligand: Ligand | None = None,
        uniprot_id: str | None = None,
        gene_name: str | None = None,
        dto: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return the single ``panel_poses`` row for a ligand and panel target.

        The target is matched against this run's own rows, so a gene name works whether
        or not the tool definition lists display names. The ligand is matched by id,
        or by SMILES when only an unsynced ``ligand`` is given.

        Args:
            ligand_id: Platform ligand id from this execution's results.
            ligand: A ligand, instead of ``ligand_id``.
            uniprot_id: Panel member accession.
            gene_name: Panel gene symbol (instead of ``uniprot_id``).
            dto: Optional execution payload for :func:`_load_panel_pose_rows`.

        Returns:
            One flattened panel-pose row dict.

        Raises:
            ValueError: If the ligand or target isn't given exactly once, ``ligand_id``
                and ``ligand.id`` disagree, or zero or several rows match.
        """
        if (uniprot_id is None) == (gene_name is None):
            raise ValueError("Provide exactly one of uniprot_id or gene_name.")
        if (
            ligand is not None
            and ligand_id is not None
            and ligand.id
            not in (
                None,
                ligand_id,
            )
        ):
            raise ValueError("ligand_id does not match ligand.id.")
        who_key, who = _ligand_match_key(ligand_id=ligand_id, ligand=ligand)
        column, wanted = (
            ("uniprot_id", uniprot_id)
            if uniprot_id is not None
            else ("gene_name", gene_name)
        )
        matches = [
            row
            for row in self._load_rows(dto)
            if row.get(who_key) == who and row.get(column) == wanted
        ]
        if len(matches) == 1:
            return matches[0]
        hint = _panel_pose_lookup_hint(match_count=len(matches), who_key=who_key)
        raise ValueError(
            f"{len(matches) or 'No'} panel poses for {who_key}={who!r} and "
            f"{column}={wanted!r}. {hint}"
        )

    def show_panel_pose(
        self,
        *,
        ligand_id: str | None = None,
        ligand: Ligand | None = None,
        uniprot_id: str | None = None,
        gene_name: str | None = None,
        verify_receptor_digest: bool = True,
        height: int = 620,
        dto: dict[str, Any] | None = None,
    ):
        """Show one docked pose in its target's pocket, in a Jupyter notebook.

        Downloads the pose's panel receptor (checked against its recorded checksum) and
        overlays the docked ligand on it in an interactive Mol* viewer. Choose the pose
        by ligand and by target. Needs a completed docking run whose results record
        their receptor; use :meth:`get_poses` to work with poses in code.

        Args:
            ligand_id: Platform ligand id (from ``get_results()``).
            ligand: A ligand, instead of ``ligand_id``. One without an id (for
                example rebuilt from SMILES after reloading a run) is matched on
                its SMILES.
            uniprot_id: Panel target accession.
            gene_name: Panel target gene symbol, matched against this run's results
                (instead of ``uniprot_id``).
            verify_receptor_digest: Verify the downloaded receptor against the row's
                ``structure_sha256`` when it has one.
            height: Iframe height in pixels.
            dto: Optional execution payload for loading pose rows.

        Returns:
            The :func:`~deeporigin.utils.notebook.render_html` result for the viewer.

        Raises:
            ValueError: If :attr:`method` is not ``"docking"``, the target isn't named
                exactly once, no single pose matches, or this is a ``self_test`` run.
            DeepOriginException: If the row has no ``receptor_file_path``, digest
                verification fails, or a download fails.
        """
        self._ensure_method("docking", alternative_call="get_results")
        if self._self_test:
            raise ValueError(
                "show_panel_pose() is not available for self_test runs: no "
                "panel poses are published for the baked test ligand."
            )

        row = self._panel_pose_row(
            ligand_id=ligand_id,
            ligand=ligand,
            uniprot_id=uniprot_id,
            gene_name=gene_name,
            dto=dto,
        )
        receptor_remote = row.get("receptor_file_path")
        if not isinstance(receptor_remote, str) or not receptor_remote.strip():
            raise DeepOriginException(
                title="Panel receptor path missing",
                message=(
                    "This pose row has no receptor_file_path, so its receptor can't "
                    "be shown. It was probably produced before receptors were "
                    "recorded; re-run docking with a current tool version."
                ),
            )

        pose = Pose.from_json([row], client=self.client)[0]
        pose.download(client=self.client, lazy=False)

        receptor_local = _fetch_verified_receptor(
            self.client,
            receptor_remote,
            row,
            verify=verify_receptor_digest,
        )
        _apply_panel_pose_display_name(pose, row)
        return _render_panel_pose_molstar_html(
            receptor_local=receptor_local,
            pose=pose,
            height=height,
        )

    def _expected_panel_pairs(self) -> set[tuple[str, str]]:
        """Every (ligand id, uniprot) pair this run should have docked.

        Targets come from :meth:`_members`.

        Raises:
            DeepOriginException: If a named panel version's catalog can't be loaded.
        """
        members = self._members()
        return {
            (lig.id, uniprot)
            for lig in self._ligands
            for uniprot in members
            if lig.id is not None
        }

    def get_undocked_ligands(self) -> LigandSet | None:
        """Ligands with zero docked poses, or ``None`` if none. Docking only.

        A ligand with at least one docked pose won't appear here, even if
        it's missing poses for other targets -- use :meth:`get_missing_pairs`
        for that. A pose stored by an earlier run counts as docked.
        """
        self._ensure_method("docking", alternative_call="get_results")
        rows = self._load_rows()
        docked_ids = {row.get("ligand_id") for row in rows}
        missing = [lig for lig in self._ligands if lig.id not in docked_ids]
        return LigandSet(ligands=missing) if missing else None

    def get_missing_pairs(self) -> list[tuple[Ligand, str]] | None:
        """(ligand, uniprot) pairs with no docked pose, or ``None`` if complete.

        Valid only when :attr:`method` is ``"docking"``. A pose stored by an
        earlier run counts as docked.
        """
        self._ensure_method("docking", alternative_call="get_results")
        rows = self._load_rows()
        docked_pairs = {(row.get("ligand_id"), row.get("uniprot_id")) for row in rows}
        missing_keys = self._expected_panel_pairs() - docked_pairs
        by_id = {lig.id: lig for lig in self._ligands}
        missing = [
            (by_id[lig_id], uniprot)
            for lig_id, uniprot in missing_keys
            if lig_id in by_id
        ]
        return missing or None

    @classmethod
    def from_dto(
        cls,
        dto: dict[str, Any],
        *,
        client: DeepOriginClient | None = None,
    ) -> Self:
        """Construct a ``SecondaryPharmacology`` from a tools execution DTO.

        Restores ligands, method, uniprots, effort, and self_test from
        ``userInputs``, and batch_size from the execution's top-level
        ``batchSize`` field (or its ``metadata``, for an older execution
        record) -- like ``batch_size``, ``batchSize`` is not a schema input,
        so it doesn't live in ``userInputs``. Does not fetch the live tool
        definition, so a rehydrated instance's ``uniprots`` is read-only
        until :meth:`duplicate` is called.

        Args:
            dto: Execution payload (same shape as ``client.executions.get``).
            client: Optional API client. Uses the default if not provided.

        Returns:
            A ``SecondaryPharmacology`` with ``id``, lifecycle fields, and
            domain inputs set.
        """
        instance = super().from_dto(dto, client=client)
        execution = instance._dto
        inputs: dict[str, Any] = (
            execution.get("userInputs") or execution.get("inputs") or {}
        )
        instance._ligands = _ligands_from_inputs(inputs, client=instance.client)
        methods = inputs.get("methods")
        instance._method = (
            methods[0] if isinstance(methods, list) and methods else "ligand-ml"
        )
        instance._self_test = bool(inputs.get("self_test", False))
        instance._recompute = _recompute_input(inputs.get("recompute"))
        raw_effort = inputs.get("effort")
        instance.effort = int(raw_effort) if raw_effort is not None else cls.effort
        raw_uniprots = inputs.get("uniprots")
        instance._uniprots = (
            tuple(raw_uniprots)
            if isinstance(raw_uniprots, list) and raw_uniprots
            else None
        )
        instance._allowed_uniprots = None
        instance._panel_version = None
        instance._lookup_rows = None

        meta = execution.get("metadata") or {}
        raw_batch = execution.get("batchSize")
        if raw_batch is None:
            raw_batch = meta.get("batchSize")
        try:
            batch_size = int(raw_batch) if raw_batch is not None else 30
        except (TypeError, ValueError):
            batch_size = 30
        instance._batch_size = batch_size if batch_size > 0 else 30

        return instance

    def duplicate(self, *, client: DeepOriginClient | None = None) -> Self:
        """Copy configuration into a new draft with a writable ``uniprots``.

        ``from_dto`` does not fetch the tool definition, so a rehydrated
        instance has no allowlist. Fetch it here so the draft can assign
        ``uniprots`` like a constructor-built instance.
        """
        new = super().duplicate(client=client)
        new._panel_version = None
        new._lookup_rows = None
        if isinstance(getattr(new, "_uniprots", None), tuple):
            new._uniprots = list(new._uniprots)
        if getattr(new, "_allowed_uniprots", None) is None:
            allowed = new._fetch_definition_uniprots()
            new._allowed_uniprots = frozenset(allowed)
            new._definition_order = list(allowed)
        return new
