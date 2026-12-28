"""Shared helpers for docking-family tool execution classes."""

from __future__ import annotations

import math
import os
from typing import Any, Callable

import numpy as np

from deeporigin.drug_discovery.structures.ligand import (
    Ligand,
    LigandSet,
    _is_scored_docking_pose_data,
    _ligand_smiles_map_from_tool_payload,
)
from deeporigin.drug_discovery.structures.pocket import Pocket
from deeporigin.drug_discovery.structures.pose import Pose, PoseSet
from deeporigin.drug_discovery.structures.protein import Protein
from deeporigin.exceptions import DeepOriginException
from deeporigin.platform.client import DeepOriginClient


def _pose_label_for_viewer(item: Ligand | Pose, index: int) -> str:
    """Pick a LigandManager label: name → SMILES → ligand-{i}."""
    name = getattr(item, "name", None)
    if name and name not in ("", "Unknown_Ligand"):
        return str(name)
    smiles = getattr(item, "smiles", None) or getattr(item, "canonical_smiles", None)
    if smiles:
        return str(smiles)
    return f"ligand-{index}"


def normalize_pose_ligands(
    poses: Ligand | LigandSet | Pose | PoseSet | list[Ligand] | list[Pose],
) -> list[Ligand]:
    """Normalize a poses argument into a flat list of ``Ligand`` objects.

    :class:`Pose` / :class:`PoseSet` values are converted via
    :meth:`Pose.to_ligand` for molstar overlays.

    Args:
        poses: A single ligand/pose, set, or list.

    Returns:
        Flat list of ligands.

    Raises:
        ValueError: If ``poses`` is empty after normalization.
    """
    if isinstance(poses, Pose):
        pose_ligands = [poses.to_ligand()]
    elif isinstance(poses, PoseSet):
        pose_ligands = list(poses.to_ligand_set().ligands)
    elif isinstance(poses, Ligand):
        pose_ligands = [poses]
    elif isinstance(poses, LigandSet):
        pose_ligands = list(poses.ligands)
    else:
        pose_ligands = []
        for item in poses:
            if isinstance(item, Pose):
                pose_ligands.append(item.to_ligand())
            else:
                pose_ligands.append(item)
    if not pose_ligands:
        raise ValueError("poses must be non-empty")
    return pose_ligands


def ligand_payloads_for_viewer(
    poses: Ligand | LigandSet | Pose | PoseSet | list[Ligand] | list[Pose],
) -> list[dict[str, object]]:
    """Build per-ligand molstarLib payloads for docking visualizations.

    Args:
        poses: A single ligand/pose, set, or list.

    Returns:
        List of dicts suitable for ``render_protein_with_poses_html`` and
        ``render_protein_with_box_and_poses_html``.
    """
    from deeporigin.viz.molstar_html import ligand_data_for_js

    pose_ligands = normalize_pose_ligands(poses)
    return [
        ligand_data_for_js(
            path=item.to_sdf(),
            label=_pose_label_for_viewer(item, index),
        )
        for index, item in enumerate(pose_ligands)
    ]


def normalize_rotation_deg(value: object) -> list[float] | None:
    """Normalize a rotation payload to ``[rx, ry, rz]`` or ``None`` for identity.

    Args:
        value: ``None``, a length-3 sequence of numbers, or a dict with ``x``/``y``/``z``.

    Returns:
        A length-3 list of finite floats, or ``None`` when absent or all zeros.

    Raises:
        ValueError: If ``value`` is present but not a valid rotation triple.
    """
    if value is None:
        return None
    try:
        if isinstance(value, dict):
            rotation = [
                float(value.get("x", value.get("0", 0))),
                float(value.get("y", value.get("1", 0))),
                float(value.get("z", value.get("2", 0))),
            ]
        else:
            rotation = [float(component) for component in value]  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"rotation_deg must be a length-3 sequence of numbers, got {value!r}"
        ) from exc
    if len(rotation) != 3:
        raise ValueError(
            f"rotation_deg must have length 3, got {len(rotation)} value(s)"
        )
    if not all(math.isfinite(angle) for angle in rotation):
        raise ValueError(
            f"rotation_deg values must be finite numbers, got {rotation!r}"
        )
    if all(abs(angle) < 1e-9 for angle in rotation):
        return None
    return rotation


def _euler_rotation_matrix_deg(rotation_deg: list[float]) -> np.ndarray:
    """Build lab→working rotation matrix ``R = Rz·Ry·Rx`` from Euler degrees.

    Same composition as toolbox docking / pocket-finder ``rotation_deg``.
    Docking applies ``R`` to the protein about the pocket center. Molstar
    ``DockingBoxManager.setRotation`` applies the same ``R`` to the AABB
    **mesh** (local→lab), so the drawn axes are columns of ``R``. True OBB
    axes in the protein-file frame are columns of ``Rᵀ`` — use
    :func:`transpose_rotation_deg` on the viz path (DDOS-7441).
    """
    rx, ry, rz = (math.radians(value) for value in rotation_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    rot_x = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    rot_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    rot_z = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    return rot_z @ rot_y @ rot_x


def _zyx_euler_deg_from_matrix(rotation: np.ndarray) -> list[float]:
    """Extract ZYX Euler degrees from ``R = Rz·Ry·Rx``.

    Args:
        rotation: 3×3 rotation matrix.

    Returns:
        ``[rx, ry, rz]`` in degrees matching :func:`_euler_rotation_matrix_deg`.
    """
    r00 = float(rotation[0, 0])
    r01 = float(rotation[0, 1])
    r10 = float(rotation[1, 0])
    r11 = float(rotation[1, 1])
    r20 = float(rotation[2, 0])
    r21 = float(rotation[2, 1])
    r22 = float(rotation[2, 2])
    cosine_y = math.hypot(r00, r10)
    if cosine_y > 1e-8:
        rx = math.atan2(r21, r22)
        ry = math.atan2(-r20, cosine_y)
        rz = math.atan2(r10, r00)
    else:
        rx = 0.0
        ry = math.atan2(-r20, cosine_y)
        rz = math.atan2(-r01, r11)
    return [math.degrees(rx), math.degrees(ry), math.degrees(rz)]


def transpose_rotation_deg(rotation_deg: list[float]) -> list[float]:
    """Return ZYX Euler degrees for ``Rᵀ`` given ZYX Euler for ``R``.

    Converts lab→working ``rotation_deg`` (docking / pocket-finder) to molstar
    mesh Euler and back. Involutive on the rotation (Euler triples may differ
    at gimbal singularities).

    Args:
        rotation_deg: ``[rx, ry, rz]`` in degrees for ``R = Rz·Ry·Rx``.

    Returns:
        ``[rx, ry, rz]`` in degrees for ``Rᵀ`` under the same convention.
    """
    rotation = _euler_rotation_matrix_deg(rotation_deg)
    return _zyx_euler_deg_from_matrix(rotation.T)


def lab_frame_aabb_extents_from_obb(
    obb_extents: list[float],
    rotation_deg: list[float],
) -> list[float]:
    """Derive lab-frame AABB extents from local OBB extents and rotation.

    Committed viewer ``box_size`` values are local (OBB) extents. Parent
    ``box_size_*`` fields store lab-frame AABB extents for tools that omit
    ``rotation_deg`` (e.g. constrained docking v1).

    ``rotation_deg`` is lab→working (``R`` applied to the protein). OBB axes
    in the protein-file frame are columns of ``Rᵀ``, so extents are
    ``|Rᵀ| @ obb``.

    Args:
        obb_extents: Local box dimensions ``[sx, sy, sz]`` in Angstroms.
        rotation_deg: Euler rotation ``[rx, ry, rz]`` in degrees (Rz·Ry·Rx).

    Returns:
        Lab-frame axis-aligned box dimensions along X/Y/Z.
    """
    if all(abs(angle) < 1e-9 for angle in rotation_deg):
        return [float(value) for value in obb_extents]
    rotation = _euler_rotation_matrix_deg(rotation_deg)
    obb = np.asarray(obb_extents, dtype=float)
    return (np.abs(rotation.T) @ obb).tolist()


def apply_committed_docking_box_geometry(
    pocket: Pocket,
    center: list[float],
    box_size: list[float],
    rotation_deg: list[float],
) -> None:
    """Write committed interactive box geometry onto pocket fields.

    Updates parent ``box_size_*`` and, when present, nested ``pocket.box`` so
    subsequent resolution sees the committed extents and rotation.

    Args:
        pocket: Binding pocket to update.
        center: Committed box center in Angstroms.
        box_size: Committed half-extents per axis in Angstroms.
        rotation_deg: Committed rotation triple (identity ``[0, 0, 0]`` allowed).
    """
    pocket.center = center
    obb_extents = [float(value) for value in box_size]
    if pocket.box is not None:
        pocket.box.box_size_x = obb_extents[0]
        pocket.box.box_size_y = obb_extents[1]
        pocket.box.box_size_z = obb_extents[2]
        pocket.box.rotation_deg = list(rotation_deg)
        lab_extents = lab_frame_aabb_extents_from_obb(obb_extents, rotation_deg)
        pocket.box_size_x = lab_extents[0]
        pocket.box_size_y = lab_extents[1]
        pocket.box_size_z = lab_extents[2]
    else:
        pocket.box_size_x = obb_extents[0]
        pocket.box_size_y = obb_extents[1]
        pocket.box_size_z = obb_extents[2]


def resolve_pocket_docking_box(
    pocket: Pocket,
    *,
    use_inferred_obb: bool = True,
) -> tuple[list[float], list[float], list[float] | None]:
    """Resolve pocket center, box extents, and inferred rotation for docking.

    When ``pocket.box`` is present (pocket-finder PCA OBB output) and
    ``use_inferred_obb`` is true, sizes and inferred rotation come from that
    nested object. Otherwise parent ``box_size_*`` are used (lab-frame AABB).

    Box sizes default to ``2 * cbrt(volume)`` per axis when not set on the pocket.

    Args:
        pocket: Binding pocket defining the search box.
        use_inferred_obb: When false, always use parent ``box_size_*`` even if
            ``pocket.box`` is present. Use for tools that omit ``rotation_deg``.

    Returns:
        A tuple of (pocket_center, box_size, inferred_rotation_deg) where
        ``inferred_rotation_deg`` is a length-3 list or ``None`` when absent or
        identity.
    """
    default_box = (
        float(2 * np.cbrt(pocket.volume))
        if pocket.volume is not None and pocket.volume > 0
        else math.nan
    )
    pocket_center = pocket.get_center().tolist()

    if pocket.box is not None and use_inferred_obb:
        box = pocket.box
        box_size = [
            float(box.box_size_x),
            float(box.box_size_y),
            float(box.box_size_z),
        ]
        _validate_box_size(box_size)
        inferred_rotation = normalize_rotation_deg(box.rotation_deg)
        return pocket_center, box_size, inferred_rotation

    box_size = [
        float(size) if size is not None else default_box
        for size in (pocket.box_size_x, pocket.box_size_y, pocket.box_size_z)
    ]
    _validate_box_size(box_size)
    inferred = None
    if pocket.box is not None:
        inferred = normalize_rotation_deg(pocket.box.rotation_deg)
    return pocket_center, box_size, inferred


def _validate_box_size(box_size: list[float]) -> None:
    """Raise ``ValueError`` unless every box extent is a finite positive number."""
    if len(box_size) != 3 or not all(
        math.isfinite(size) and size > 0 for size in box_size
    ):
        raise ValueError(
            "Docking box sizes must be three finite positive numbers (Angstroms), "
            f"got {box_size!r}. The pocket has no usable box_size_x/y/z or volume."
        )


def restore_pocket_from_inputs(
    inputs: dict[str, Any],
    *,
    client: DeepOriginClient,
) -> tuple[Pocket, list[float] | None]:
    """Rebuild a docking pocket and box rotation from execution ``userInputs``.

    ``userInputs.pocket`` is the geometry snapshot submitted with the execution
    (center, ``box_size_*``, optional ``rotation_deg``) and is the source of
    truth; ``pocket.id`` is kept only as provenance, so the referenced result
    row need not still exist. Only when the snapshot holds no geometry at all
    (legacy executions) is the pocket fetched by ID.

    Args:
        inputs: The execution's ``userInputs``.
        client: API client used for the legacy by-ID fallback.

    Returns:
        ``(pocket, rotation_deg)``; ``rotation_deg`` is ``None`` when none was
        stored and an explicit ``[0.0, 0.0, 0.0]`` when identity was stored.

    Raises:
        ValueError: If the snapshot is partial or has invalid geometry, or no
            snapshot exists and the pocket cannot be fetched by ID.
    """
    pocket_input = inputs.get("pocket") or {}
    pocket_id = pocket_input.get("id") or inputs.get("pocket_id")
    geometry_keys = (
        "center",
        "box_size_x",
        "box_size_y",
        "box_size_z",
        "rotation_deg",
    )

    if not any(key in pocket_input for key in geometry_keys):
        if pocket_id is None:
            raise ValueError(
                "Missing 'pocket' geometry in execution userInputs; "
                "cannot restore the docking box."
            )
        try:
            return Pocket.from_id(pocket_id, client=client), None
        except ValueError as exc:
            raise ValueError(
                f"Execution has no pocket geometry snapshot and pocket {pocket_id!r} "
                f"could not be fetched ({exc}); cannot restore the docking box."
            ) from exc

    center = pocket_input.get("center")
    try:
        center_xyz = [float(value) for value in center]  # type: ignore[union-attr]
        if len(center_xyz) != 3 or not all(math.isfinite(v) for v in center_xyz):
            raise ValueError
    except (TypeError, ValueError):
        raise ValueError(
            f"Execution pocket center must be three finite numbers, got {center!r}."
        ) from None
    try:
        box_size = [
            float(pocket_input[key])
            for key in ("box_size_x", "box_size_y", "box_size_z")
        ]
    except (KeyError, TypeError, ValueError):
        box_size = [math.nan] * 3
    _validate_box_size(box_size)

    raw_rotation = pocket_input.get("rotation_deg")
    rotation = None
    if raw_rotation is not None:
        rotation = normalize_rotation_deg(raw_rotation) or [0.0, 0.0, 0.0]

    pocket = Pocket(
        id=pocket_id,
        center=center_xyz,
        box_size_x=box_size[0],
        box_size_y=box_size[1],
        box_size_z=box_size[2],
    )
    return pocket, rotation


def effective_docking_rotation_deg(
    *,
    session: list[float] | None,
    inferred: list[float] | None,
) -> list[float] | None:
    """Pick rotation for docking viz and tool inputs.

    Session rotation from interactive ``show_box`` overrides pocket-finder
    inferred orientation when set.

    Args:
        session: Ephemeral rotation on ``Docking`` / ``ConstrainedDocking``.
        inferred: Rotation from ``pocket.box.rotation_deg`` when present.

    Returns:
        Effective rotation triple, or ``None`` when neither source applies.
    """
    if session is not None:
        return list(session)
    if inferred is not None:
        return list(inferred)
    return None


def resolve_docking_box_geometry(
    pocket: Pocket,
    *,
    use_inferred_obb: bool = True,
) -> tuple[list[float], list[float]]:
    """Resolve pocket center and box extents for docking tool inputs.

    Box sizes default to ``2 * cbrt(volume)`` per axis when not set on the pocket.
    When ``pocket.box`` is present and ``use_inferred_obb`` is true, OBB sizes
    from that object are preferred.

    Args:
        pocket: Binding pocket defining the search box.
        use_inferred_obb: When false, use parent lab-frame ``box_size_*`` even if
            ``pocket.box`` is present. Required when ``rotation_deg`` is omitted.

    Returns:
        A tuple of (pocket_center, box_size) where each is a length-3 list of
        floats in Angstroms.
    """
    pocket_center, box_size, _ = resolve_pocket_docking_box(
        pocket,
        use_inferred_obb=use_inferred_obb,
    )
    return pocket_center, box_size


def parse_docking_box_commit(
    payload: dict[str, Any],
) -> tuple[list[float], list[float], list[float]]:
    """Parse a docking-box commit payload from the interactive viewer.

    Args:
        payload: Dict with ``center``, ``box_size``, and ``rotation_deg`` keys.
            ``rotation_deg`` is molstar mesh Euler (local→lab); it is
            converted to lab→working for docking.

    Returns:
        Tuple of (center, box_size, rotation_deg) where ``rotation_deg`` is
        lab→working Euler (transpose of the viewer's mesh Euler). Always a
        length-3 list (zeros when no rotation was applied).

    Raises:
        ValueError: If required geometry fields are missing or invalid.
    """
    center = payload.get("center")
    box_size = payload.get("box_size")
    if not isinstance(center, list) or len(center) != 3:
        raise ValueError(f"commit payload center must be length 3, got {center!r}")
    if not isinstance(box_size, list) or len(box_size) != 3:
        raise ValueError(f"commit payload box_size must be length 3, got {box_size!r}")
    if not all(math.isfinite(float(value)) for value in (*center, *box_size)):
        raise ValueError(
            f"commit payload center and box_size must be finite numbers, got {payload!r}"
        )
    if any(float(size) <= 0 for size in box_size):
        raise ValueError(
            f"commit payload box_size extents must be positive, got {box_size!r}"
        )

    normalized = normalize_rotation_deg(payload.get("rotation_deg"))
    mesh_rotation = normalized if normalized is not None else [0.0, 0.0, 0.0]
    # Viewer posts molstar mesh Euler (local→lab). Convert to lab→working.
    rotation_deg = transpose_rotation_deg(mesh_rotation)
    if all(abs(angle) < 1e-9 for angle in rotation_deg):
        rotation_deg = [0.0, 0.0, 0.0]
    return (
        [float(value) for value in center],
        [float(value) for value in box_size],
        rotation_deg,
    )


def build_pocket_tool_params(
    pocket: Pocket,
    pocket_center: list[float],
    box_size: list[float],
    *,
    rotation_deg: list[float] | None = None,
) -> dict[str, Any]:
    """Build pocket dict for docking tool ``inputs``."""
    pocket_params: dict[str, Any] = {
        "box_size_x": box_size[0],
        "box_size_y": box_size[1],
        "box_size_z": box_size[2],
        "center": pocket_center,
    }
    normalized_rotation = normalize_rotation_deg(rotation_deg)
    if normalized_rotation is not None:
        pocket_params["rotation_deg"] = normalized_rotation
    if pocket.id is not None:
        pocket_params["id"] = pocket.id
    return pocket_params


def show_docking_box_in_notebook(
    *,
    protein: Protein,
    pocket: Pocket,
    client: DeepOriginClient | None,
    interactive: bool,
    on_commit: Callable[[dict[str, Any]], None] | None,
    rotation_deg: list[float] | None = None,
    rotation_used_by_run: bool = True,
    poses: Ligand | LigandSet | list[Ligand] | None = None,
    height: int = 620,
):
    """Render a protein + docking search box in a Jupyter or marimo notebook.

    Args:
        protein: Target protein (structure downloaded locally when needed).
        pocket: Binding pocket defining the search box geometry.
        client: Optional API client for protein download.
        interactive: When ``True``, show molstar box controls. Gesture-end
            commits box geometry and rotation back to Python via AnyWidget.
        on_commit: Called with the committed payload when ``interactive=True``.
        rotation_deg: Optional session rotation to hydrate (interactive) or
            apply (static).
        rotation_used_by_run: When ``False``, interactive overlay warns that
            ``run()`` ignores rotation.
        poses: Optional docked pose(s) to overlay with the search box.
        height: Viewer iframe height in pixels.

    Returns:
        Static mode: result of :func:`~deeporigin.utils.notebook.render_html`.
        Interactive mode: :class:`~deeporigin.utils.iframe_comm_bridge.IframeCommHandle`.

    Raises:
        DeepOriginException: If the protein structure cannot be loaded locally.
        RuntimeError: If ``interactive=True`` outside Jupyter.
        ValueError: If ``poses`` is empty or interactive mode lacks ``on_commit``.
    """
    if protein.structure is None:
        protein.download(client=client)
    if protein.structure is None:
        raise DeepOriginException(
            title="Cannot visualize docking box",
            message=(
                "Protein structure is not available locally. Download the "
                "protein or call protein.load_structure_from_local() first."
            ),
        ) from None

    from deeporigin.utils.notebook import get_notebook_environment, render_html
    from deeporigin.viz.molstar_html import (
        render_docking_box_html,
        render_interactive_docking_box_html,
        render_protein_with_box_and_poses_html,
    )

    protein_file = protein._dump_state()
    pocket_center, box_size, _ = resolve_pocket_docking_box(pocket)

    if interactive:
        if get_notebook_environment() != "jupyter":
            raise RuntimeError(
                "Interactive box adjustment requires Jupyter "
                "(JupyterLab or VS Code notebook)."
            )
        if on_commit is None:
            raise ValueError("on_commit is required when interactive=True")

        from deeporigin.utils.iframe_comm_bridge import (
            render_interactive_html_with_comm,
        )

        return render_interactive_html_with_comm(
            lambda bridge_id: render_interactive_docking_box_html(
                pdb_path=protein_file,
                box_center=list(pocket_center),
                box_size=list(box_size),
                bridge_id=bridge_id,
                rotation_deg=rotation_deg,
                rotation_used_by_run=rotation_used_by_run,
            ),
            on_commit=on_commit,
            height=height,
        )

    if poses is None:
        return render_html(
            render_docking_box_html(
                pdb_path=protein_file,
                box_center=list(pocket_center),
                box_size=list(box_size),
                rotation_deg=rotation_deg,
            ),
            height=height,
        )

    return render_html(
        render_protein_with_box_and_poses_html(
            pdb_path=protein_file,
            box_center=list(pocket_center),
            box_size=list(box_size),
            ligand_payloads=ligand_payloads_for_viewer(poses),
            rotation_deg=rotation_deg,
        ),
        height=height,
    )


def build_docking_metadata(protein: Protein) -> dict[str, str]:
    """Build execution metadata for docking-family tools."""
    protein_ref = protein.local_path or protein.remote_path
    protein_hash = ""
    if protein.structure is not None:
        protein_hash = protein.to_hash()
    return {
        "protein_file": os.path.basename(str(protein_ref)) if protein_ref else "",
        "protein_hash": protein_hash,
    }


def _normalize_pose_row_smiles(row: dict[str, Any]) -> None:
    """Copy ``ligand_smiles`` onto ``smiles`` when the latter is absent."""
    if isinstance(row.get("smiles"), str) and row["smiles"].strip():
        return
    ligand_smiles = row.get("ligand_smiles")
    if isinstance(ligand_smiles, str) and ligand_smiles.strip():
        row["smiles"] = ligand_smiles.strip()


def _collect_pose_job_ids(
    records: list[dict[str, Any]],
    execution_id: str | None,
) -> set[str]:
    """Collect compute job ids referenced by result-explorer pose records."""
    job_ids: set[str] = set()
    if execution_id:
        job_ids.add(str(execution_id))
    for rec in records:
        jid = rec.get("compute_job_id")
        if jid:
            job_ids.add(str(jid))
    return job_ids


def _load_smiles_by_job(
    client: DeepOriginClient,
    job_ids: set[str],
) -> dict[str, dict[str, str]]:
    """Load ligand-id to SMILES maps for each compute job id."""
    smiles_by_job: dict[str, dict[str, str]] = {}
    for jid in job_ids:
        try:
            dto = client.executions.get(jid)  # ty:ignore[unresolved-attribute]
        except Exception:
            smiles_by_job[jid] = {}
        else:
            smiles_by_job[jid] = _ligand_smiles_map_from_tool_payload(dto)
    return smiles_by_job


def _row_has_smiles(row: dict[str, Any]) -> bool:
    """Return True when the row already has a usable SMILES field."""
    smiles = row.get("smiles")
    if isinstance(smiles, str) and smiles.strip():
        return True
    canonical = row.get("canonical_smiles")
    return isinstance(canonical, str) and bool(canonical.strip())


def _apply_execution_smiles_fallback(
    row: dict[str, Any],
    *,
    smiles_by_job: dict[str, dict[str, str]],
    job_id: str,
) -> None:
    """Backfill ``row['smiles']`` from execution userInputs when missing."""
    if _row_has_smiles(row):
        return
    ligand_id = row.get("ligand_id")
    if ligand_id is None:
        return
    smi = smiles_by_job.get(job_id, {}).get(str(ligand_id))
    if smi:
        row["smiles"] = smi


def _pose_record_to_row(
    rec: dict[str, Any],
    *,
    smiles_by_job: dict[str, dict[str, str]],
    execution_id: str | None,
) -> dict[str, Any]:
    """Convert one result-explorer pose record to a PoseSet.from_json row."""
    data = rec.get("data")
    if not isinstance(data, dict):
        data = {}
    row = dict(data)
    if rec.get("project_id"):
        row.setdefault("project_id", rec["project_id"])
    _normalize_pose_row_smiles(row)
    job_id = str(rec.get("compute_job_id") or execution_id or "")
    _apply_execution_smiles_fallback(
        row,
        smiles_by_job=smiles_by_job,
        job_id=job_id,
    )
    result_id = rec.get("id")
    if result_id is not None:
        row["id"] = str(result_id)
    return row


def _pose_result_records_to_rows(
    records: list[dict[str, Any]],
    *,
    client: DeepOriginClient,
    execution_id: str | None,
) -> list[dict[str, Any]]:
    """Convert result-explorer pose records to PoseSet.from_json rows."""
    job_ids = _collect_pose_job_ids(records, execution_id)
    smiles_by_job = _load_smiles_by_job(client, job_ids)
    rows: list[dict[str, Any]] = []
    for rec in records:
        if not isinstance(rec, dict):
            continue
        rows.append(
            _pose_record_to_row(
                rec,
                smiles_by_job=smiles_by_job,
                execution_id=execution_id,
            )
        )
    return rows


def load_poses_from_result_explorer(
    execution_id: str | None,
    *,
    client: DeepOriginClient,
    protein_id: str | None = None,
    ligand_id: str | list[str] | None = None,
    best_pose: bool | None = None,
    scored_only: bool = False,
) -> PoseSet:
    """Load pose rows from result-explorer into a :class:`PoseSet`.

    Args:
        execution_id: Platform execution / compute job id filter.
        client: API client.
        protein_id: Optional protein id filter.
        ligand_id: Optional ligand id filter (single id or list).
        best_pose: When set, restrict to rows whose ``data.best_pose`` matches.
        scored_only: When ``True``, skip reference/metadata rows that lack
            ``pose_score`` / ``best_pose`` (constrained-docking reference rows).

    Returns:
        A :class:`PoseSet` of matching poses.

    Raises:
        ValueError: If no pose rows match.
    """
    get_poses_kwargs: dict[str, Any] = {
        "protein_id": protein_id,
        "ligand_id": ligand_id,
        "compute_job_id": execution_id,
        "limit": None,
    }
    if best_pose is not None:
        get_poses_kwargs["best_pose"] = best_pose

    response = client.results.get_poses(**get_poses_kwargs)
    raw_records = [rec for rec in response.get("data", []) if isinstance(rec, dict)]
    records = raw_records
    if scored_only:
        records = [
            rec for rec in raw_records if _is_scored_docking_pose_data(rec.get("data"))
        ]

    if not records:
        detail = (
            f"({len(raw_records)} raw result-explorer row(s); "
            f"{len(raw_records) - len(records)} excluded by scored_only filter)."
            if scored_only
            else f"({len(raw_records)} raw result-explorer row(s))."
        )
        raise ValueError(
            "No pose results found for "
            f"protein_id={protein_id!r} execution_id={execution_id!r} "
            f"ligand_id={ligand_id!r} {detail}"
        )

    rows = _pose_result_records_to_rows(
        records,
        client=client,
        execution_id=execution_id,
    )
    return PoseSet.from_json(rows, client=client)


def load_scored_poses_from_result_explorer(
    execution_id: str | None,
    *,
    client: DeepOriginClient,
    protein_id: str | None = None,
    best_pose: bool | None = None,
) -> PoseSet:
    """Load scored docking poses from result-explorer rows for one execution.

    Skips constrained-docking ``reference_pose`` metadata rows, which share the
    Pose catalog but lack ``pose_score`` / ``best_pose`` fields.

    Args:
        execution_id: Platform execution / compute job id.
        client: API client.
        protein_id: Optional protein id filter.
        best_pose: When set, restrict to rows whose ``data.best_pose`` matches.

    Returns:
        A :class:`PoseSet` of docked poses.

    Raises:
        ValueError: If no scored pose rows match.
    """
    return load_poses_from_result_explorer(
        execution_id,
        client=client,
        protein_id=protein_id,
        best_pose=best_pose,
        scored_only=True,
    )


def load_docking_poses_from_execution(
    exec_id: str,
    *,
    client: DeepOriginClient,
    dto: dict[str, Any] | None = None,
    all_poses: bool = False,
) -> PoseSet:
    """Load docked poses from the data platform or execution ``jobOutputs``.

    Async workflow executions usually persist poses only in result-explorer, not
    in ``jobOutputs.poses``.

    Args:
        exec_id: Platform execution ID.
        client: API client.
        dto: Optional execution payload to avoid an extra GET.
        all_poses: When ``True``, include every pose instead of only the best
            pose per ligand.

    Returns:
        A :class:`PoseSet` of docked poses.

    Raises:
        DeepOriginException: If no poses could be loaded.
    """
    best_pose: bool | None = None if all_poses else True
    errors: list[str] = []

    try:
        poses = load_scored_poses_from_result_explorer(
            exec_id,
            client=client,
            best_pose=best_pose,
        )
        if len(poses) > 0:
            return poses
        errors.append("result-explorer returned zero scored pose rows")
    except Exception as exc:
        errors.append(f"result-explorer: {exc}")

    try:
        if dto is None:
            dto = client.executions.get(exec_id)  # ty:ignore[unresolved-attribute]
        jo = dto.get("jobOutputs")
        raw = jo.get("poses", []) if isinstance(jo, dict) else []
        if not raw:
            errors.append("jobOutputs.poses is empty")
            raise ValueError("jobOutputs.poses is empty")
        rows = [dict(item) for item in raw if isinstance(item, dict)]
        for row in rows:
            _normalize_pose_row_smiles(row)
        poses = PoseSet.from_json(rows, client=client)
        if len(poses) == 0:
            errors.append("jobOutputs.poses parsed to an empty PoseSet")
            raise ValueError("jobOutputs.poses parsed to an empty PoseSet")
        return poses
    except Exception as exc:
        if str(exc) not in errors:
            errors.append(f"jobOutputs: {exc}")

    detail = "; ".join(errors)
    raise DeepOriginException(
        title="Could not load docking poses",
        message=(
            f"No poses could be loaded for execution {exec_id!r}. {detail}. "
            "Async executions often store poses in result-explorer only; "
            "confirm this id matches compute_job_id on the platform debug page."
        ),
    ) from None


def _enrich_reference_pose_row(
    row: dict[str, Any],
    *,
    dto: dict[str, Any],
) -> dict[str, Any]:
    """Ensure ``reference_pose`` jobOutputs rows include SMILES for remote loading."""
    enriched = dict(row)
    _normalize_pose_row_smiles(enriched)
    if isinstance(enriched.get("smiles"), str) and enriched["smiles"].strip():
        return enriched
    canonical = enriched.get("canonical_smiles")
    if isinstance(canonical, str) and canonical.strip():
        return enriched

    params = dto.get("userInputs") or dto.get("inputs") or {}
    reference = params.get("reference") if isinstance(params, dict) else {}
    ref_ligand = reference.get("ligand") if isinstance(reference, dict) else {}
    ref_smiles = ref_ligand.get("smiles") if isinstance(ref_ligand, dict) else None
    if isinstance(ref_smiles, str) and ref_smiles.strip():
        enriched["smiles"] = ref_smiles.strip()
        return enriched

    ligand_id = enriched.get("ligand_id")
    if ligand_id is not None:
        smi = _ligand_smiles_map_from_tool_payload(dto).get(str(ligand_id))
        if smi:
            enriched["smiles"] = smi
    return enriched


def load_reference_pose_from_execution(
    exec_id: str,
    *,
    client: DeepOriginClient,
    dto: dict[str, Any] | None = None,
) -> Pose:
    """Load the reference pose from a constrained docking execution.

    Args:
        exec_id: Platform execution ID.
        client: API client.
        dto: Optional execution payload to avoid an extra GET.

    Returns:
        The reference pose as a :class:`Pose`.

    Raises:
        DeepOriginException: If no reference pose could be loaded.
    """
    if dto is None:
        dto = client.executions.get(exec_id)  # ty:ignore[unresolved-attribute]
    jo = dto.get("jobOutputs")
    if isinstance(jo, dict):
        raw = jo.get("reference_pose")
        if isinstance(raw, dict):
            row = _enrich_reference_pose_row(raw, dto=dto)
            return Pose.from_json([row], client=client)[0]

    raise DeepOriginException(
        title="Could not load reference pose",
        message=(
            "No reference_pose could be parsed from jobOutputs for this execution."
        ),
    )
