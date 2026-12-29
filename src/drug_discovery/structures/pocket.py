"""
A simplified class representing a binding pocket in a protein structure.

The Pocket class stores only the essential coordinate information needed for
pocket analysis and visualization, removing the complexity of maintaining
full biotite structure objects.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import re
import tempfile
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Optional, Self

import numpy as np

from deeporigin.drug_discovery.constants import POCKETS_BASE_DIR
from deeporigin.drug_discovery.structures.entity import Entity, keeps_client
from deeporigin.drug_discovery.structures.ligand import Ligand
from deeporigin.exceptions import DeepOriginException
from deeporigin.platform.client import DeepOriginClient
from deeporigin.platform.project_scope import require_same_project

PocketOrigin = Literal["novel", "define-by-selection", "from-crystal-ligand"]

if TYPE_CHECKING:
    from deeporigin.drug_discovery.structures.protein import Protein


@dataclass
class PocketBox:
    """PCA-aligned docking box fragment from pocket-finder ``box`` output."""

    box_size_x: float
    box_size_y: float
    box_size_z: float
    rotation_deg: list[float]


@dataclass
class Pocket(Entity):
    """Binding pocket in a protein structure.

    PocketFinder results attach a parent :class:`Protein` on :attr:`protein`
    (and :attr:`protein_id` when known). :meth:`show` overlays this pocket on
    that protein.

    See :attr:`pocket_score` for the pocket score (stored as
    :attr:`drugability_score`).
    """

    _remote_path_base = "entities/pockets/"
    _preferred_ext = ".pdb"

    color: str = "red"
    name: Optional[str] = None
    pdb_id: Optional[str] = None
    protein_id: Optional[str] = None
    origin: PocketOrigin | str | None = None
    ligand_id: Optional[str] = None
    ligand_name: Optional[str] = None
    selection_names: Optional[list[str]] = None
    component_id: Optional[str] = None
    index: Optional[int] = 0
    coordinates: Optional[np.ndarray] = None

    volume: Optional[float] = None
    total_sasa: Optional[float] = None
    polar_sasa: Optional[float] = None
    apolar_sasa: Optional[float] = None
    polar_apolar_sasa_ratio: Optional[float] = None
    hydrophobicity: Optional[float] = None
    drugability_score: Optional[float] = None
    polarity: Optional[float] = None
    center: Optional[list[float]] = None
    box_size_x: Optional[float] = None
    box_size_y: Optional[float] = None
    box_size_z: Optional[float] = None
    box: Optional[PocketBox] = None

    pocket_count: Optional[int] = None
    pocket_min_size: Optional[int] = None

    props: Optional[dict[str, Any]] = field(default_factory=dict)
    protein: Protein | None = field(default=None, repr=False, compare=False)
    _client: Optional[DeepOriginClient] = field(default=None, repr=False)

    def __post_init__(self):
        if self.local_path is not None and self.coordinates is None:
            self._load_coordinates_from_file(self.local_path)

        if self.name is None:
            self.name = self._default_display_name(
                explicit_name=None,
                local_path=self.local_path,
                remote_path=self.remote_path,
                origin=self.origin,
                ligand_name=self.ligand_name,
            )

        self._sync_protein_id_from_parent()

    @property
    def pocket_score(self) -> Optional[float]:
        """The pocket score, between 0 and 1; higher is more promising.

        ``None`` when Pocket Finder didn't score the pocket, for example pockets
        defined by selection or from a crystal ligand, pockets you build
        yourself, and the pocket a docking run restores. Scores from pockets
        found before Pocket Finder 3.5.0 are not comparable with newer ones.
        """
        return self.drugability_score

    def __setattr__(self, name: str, value: object) -> None:
        """Assign attributes; attaching ``protein`` fills ``protein_id`` when missing."""
        super().__setattr__(name, value)
        if name == "protein":
            self._sync_protein_id_from_parent()

    def _sync_protein_id_from_parent(self) -> None:
        """Copy ``protein.id`` onto ``protein_id`` when the id is missing.

        Does not overwrite an existing ``protein_id``. Does not clear
        ``protein_id`` when the attached protein has no id.
        """
        parent = getattr(self, "protein", None)
        if parent is None:
            return
        if getattr(self, "protein_id", None) is not None:
            return
        parent_id = getattr(parent, "id", None)
        if parent_id:
            super().__setattr__("protein_id", parent_id)

    def _load_coordinates_from_file(self, path: str) -> None:
        """Read a PDB file and populate ``self.coordinates``.

        Args:
            path: Local filesystem path to the PDB file.
        """
        from biotite.structure.io.pdb import PDBFile

        structure_file = PDBFile.read(path)
        structure = structure_file.get_structure()

        if (
            hasattr(structure, "__len__")
            and len(structure) > 0
            and hasattr(structure[0], "coord")
        ):
            self.coordinates = structure[0].coord
        elif hasattr(structure, "coord"):
            self.coordinates = structure.coord
        else:
            raise ValueError("Could not extract coordinates from structure")

    def _ensure_coordinates(self) -> np.ndarray:
        """Load coordinates from file if needed, downloading first if necessary.

        Returns:
            The coordinate array.

        Raises:
            ValueError: If no coordinates and no file path available.
        """
        if self.coordinates is None:
            local = self.download(client=self._client)
            self._load_coordinates_from_file(local)
        coords = self.coordinates
        if coords is None:
            raise ValueError(
                "Pocket coordinates are not available and could not be loaded."
            )
        self._backfill_geometry_from_coordinates()
        return coords

    def _backfill_geometry_from_coordinates(self) -> None:
        """Populate ``center`` / box sizes from loaded coordinates when the API omits them.

        Result-explorer rows may not repeat ``pocket_center`` or box extents; once
        coordinates are available we derive the same fields used by docking tools.
        """
        coords = self.coordinates
        if coords is None or len(coords) == 0:
            return
        if self.center is None:
            mean = coords.mean(axis=0)
            self.center = [float(mean[0]), float(mean[1]), float(mean[2])]
        if (
            self.box_size_x is None
            and self.box_size_y is None
            and self.box_size_z is None
        ):
            span = coords.max(axis=0) - coords.min(axis=0)
            self.box_size_x = float(max(span[0], 1.0))
            self.box_size_y = float(max(span[1], 1.0))
            self.box_size_z = float(max(span[2], 1.0))

    def _to_pdb_string(self) -> str:
        """Generate PDB format string from coordinates.

        Returns:
            PDB file content as a string.
        """
        coords = self._ensure_coordinates()
        lines = ["HEADER    POCKET COORDINATES"]
        for i, coord in enumerate(coords):
            x, y, z = coord
            lines.append(
                f"ATOM  {i + 1:5d}  CA  UNK A{i + 1:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C"
            )
        lines.append("END")
        return "\n".join(lines) + "\n"

    def to_hash(self) -> str:
        """Compute a hash of the pocket PDB content.

        Returns:
            SHA-256 hex digest of the generated PDB string.
        """
        return hashlib.sha256(self._to_pdb_string().encode()).hexdigest()

    def to_file(self, file_path: str | Path | None = None) -> str:
        """Write pocket coordinates to a PDB file.

        Args:
            file_path: Destination path. When ``None`` a temporary file is
                created; the caller is responsible for deleting it when done.

        Returns:
            The path the file was written to.
        """
        if file_path is None:
            fd = tempfile.NamedTemporaryFile(
                mode="w",
                delete=False,
                suffix=".pdb",
                prefix=f"{self.name or 'pocket'}_",
            )
            path = Path(fd.name)
            fd.write(self._to_pdb_string())
            fd.close()
            return str(path)
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self._to_pdb_string())
        return str(path)

    def sync(
        self,
        *,
        lazy: bool = False,
        client: Optional[DeepOriginClient] = None,
        remote_path: Optional[str] = None,
    ) -> None:
        """Upload pocket coordinates to remote storage.

        Unlike :class:`Protein` and :class:`Ligand`, pockets are not looked up
        in the entities API; this only uploads the generated PDB so
        :attr:`remote_path` is set for tools that need a file reference.

        Args:
            lazy: If True, skip when the pocket already has a platform ``id``.
            client: DeepOrigin client. If None, uses ``DeepOriginClient()``.
            remote_path: Optional explicit destination path on the file server.

        Raises:
            DeepOriginException: If the pocket belongs to another project than the
                client's.
        """
        if lazy and self.id is not None:
            return
        if client is None:
            client = DeepOriginClient()
        require_same_project(client, self)
        self.upload(client=client, remote_path=remote_path)

    @classmethod
    def from_pdb_file(
        cls,
        pdb_file_path: str | Path,
        name: Optional[str] = None,
        **kwargs: Any,
    ) -> Self:
        """
        Create a Pocket instance from a PDB file.

        Args:
            pdb_file_path (str | Path): Path to the PDB file.
            name (Optional[str]): Name for the pocket.
            **kwargs: Additional arguments to pass to the Pocket constructor.

        Returns:
            Pocket: A new Pocket instance.
        """
        pdb_file_path = Path(pdb_file_path)
        if not pdb_file_path.exists():  # NOSONAR sonar is incorrectly flagging this
            raise FileNotFoundError(f"The file {pdb_file_path} does not exist.")

        # Load coordinates directly from PDB file
        from biotite.structure.io.pdb import PDBFile

        structure_file = PDBFile.read(str(pdb_file_path))
        structure = structure_file.get_structure()

        # Handle AtomArrayStack by taking the first structure
        if (
            hasattr(structure, "__len__")
            and len(structure) > 0
            and hasattr(structure[0], "coord")
        ):
            coordinates = structure[0].coord
        elif hasattr(structure, "coord"):
            coordinates = structure.coord
        else:
            raise ValueError("Could not extract coordinates from structure")

        if name is None:
            name = pdb_file_path.stem

        pocket = cls(
            local_path=str(pdb_file_path),
            name=name,
            coordinates=coordinates,
            **kwargs,
        )
        return pocket

    @classmethod
    @keeps_client
    def from_remote_file(
        cls,
        remote_path: str,
        *,
        client: DeepOriginClient | None = None,
        lazy: bool = True,
        name: Optional[str] = None,
        **kwargs: Any,
    ) -> Self:
        """Create a Pocket from a PDB file stored on the platform.

        Downloads the file via :meth:`deeporigin.platform.files.FilesClient.download`,
        then loads it with :meth:`from_pdb_file`.

        Args:
            remote_path: Platform file path (e.g. org storage path) to the PDB file.
            client: DeepOrigin client used for download. If ``None``, uses
                ``DeepOriginClient()``.
            lazy: Passed to ``files.download``; if ``True``, skip download when the
                file already exists locally at the default cache location.
            name: Optional pocket name; defaults to the downloaded file stem (see
                :meth:`from_pdb_file`).
            **kwargs: Additional arguments passed to :meth:`from_pdb_file`.

        Returns:
            Pocket: A pocket with :attr:`~deeporigin.drug_discovery.structures.entity.Entity.remote_path`
            set to ``remote_path`` and :attr:`~deeporigin.drug_discovery.structures.entity.Entity.local_path`
            set to the downloaded file path.
        """
        if client is None:
            client = DeepOriginClient()

        local_file_path = client.files.download(remote_path=remote_path, lazy=lazy)
        pocket = cls.from_pdb_file(local_file_path, name=name, **kwargs)
        pocket.remote_path = remote_path
        pocket.project_id = client.project_id
        return pocket

    def _fmt(self, value: float | int | None, unit: str = "") -> str:
        """Format a numeric value for display, returning 'N/A' when None."""
        if value is None:
            return "N/A"
        return f"{value}{unit}"

    def __repr__(self):
        """Rich table representation of the pocket."""
        from tabulate import tabulate

        table_data = [["Name", self.name]]
        if self.id:
            table_data.append(["ID", self.id])
        if self.pdb_id:
            table_data.append(["PDB ID", self.pdb_id])
        if self.protein_id:
            table_data.append(["Protein ID", self.protein_id])
        if self.origin:
            table_data.append(["Origin", self.origin])
        if self.ligand_id:
            table_data.append(["Ligand ID", self.ligand_id])
        if self.ligand_name:
            table_data.append(["Ligand name", self.ligand_name])
        if self.component_id:
            table_data.append(["Component ID", self.component_id])
        if self.selection_names:
            table_data.append(["Selection names", ", ".join(self.selection_names)])
        table_data.append(["Color", self.color])

        if self.center is not None:
            cx, cy, cz = self.center
            table_data.append(["Center", f"({cx:.2f}, {cy:.2f}, {cz:.2f})"])

        if all(
            v is not None for v in (self.box_size_x, self.box_size_y, self.box_size_z)
        ):
            box_label = "Box size" if self.box is None else "Box size (lab frame)"
            table_data.append(
                [
                    box_label,
                    f"{self.box_size_x:.2f} \u00d7 {self.box_size_y:.2f} \u00d7 {self.box_size_z:.2f} \u00c5",
                ]
            )

        if self.box is not None:
            box = self.box
            table_data.append(
                [
                    "Docking box size",
                    f"{box.box_size_x:.2f} \u00d7 {box.box_size_y:.2f} \u00d7 {box.box_size_z:.2f} \u00c5",
                ]
            )
            rx, ry, rz = box.rotation_deg
            table_data.append(["rotation_deg", f"({rx:.2f}, {ry:.2f}, {rz:.2f})"])

        property_rows = [
            ("Volume", self.volume, " \u00c5\u00b3"),
            ("Total SASA", self.total_sasa, " \u00c5\u00b2"),
            ("Polar SASA", self.polar_sasa, " \u00c5\u00b2"),
            ("Polar/Apolar SASA ratio", self.polar_apolar_sasa_ratio, ""),
            ("Hydrophobicity", self.hydrophobicity, ""),
            ("Polarity", self.polarity, ""),
            ("Pocket score", self.drugability_score, ""),
            ("Pocket count", self.pocket_count, ""),
            ("Pocket min size", self.pocket_min_size, " \u00c5\u00b3"),
        ]
        for label, val, unit in property_rows:
            if val is not None:
                table_data.append([label, self._fmt(val, unit)])

        return f"Pocket:\n{tabulate(table_data, tablefmt='rounded_grid')}"

    __str__ = __repr__

    def get_center(self) -> np.ndarray:
        """Get the center of the pocket.

        Returns the pre-computed ``center`` when available, otherwise
        falls back to computing the mean of the loaded coordinates.

        Returns:
            np.ndarray: A numpy array of shape (3,) with the pocket center.
        """
        if self.center is not None:
            return np.asarray(self.center, dtype=float)
        self._ensure_coordinates()
        if self.center is None:
            raise ValueError(
                "Pocket has no center and coordinates could not be loaded."
            )
        return np.asarray(self.center, dtype=float)

    def show(self) -> Any:
        """Visualize this pocket overlaid on its parent protein.

        Sugar for ``protein.show(pockets=[self])``. Uses :attr:`protein` when
        attached; otherwise loads the parent with
        :meth:`~deeporigin.drug_discovery.structures.protein.Protein.from_id`
        from :attr:`protein_id`. The parent structure is downloaded with this
        pocket's client when only metadata is attached, and this pocket is
        written to (or downloaded to) a local file when it has none.

        Returns:
            Result of :meth:`~deeporigin.drug_discovery.structures.protein.Protein.show`.

        Raises:
            DeepOriginException: If no parent protein can be resolved, or if
                loading the protein by id fails.
        """
        parent = self._resolve_parent_protein()
        self._ensure_local_file()
        return parent.show(pockets=[self])

    def show_box(self) -> Any:
        """Visualize the docking search box for this pocket on its parent protein.

        Static preview of the same wireframe geometry docking submits (center,
        box sizes, and inferred orientation from :attr:`box` when present).
        Does not support interactive editing or pose overlays — use
        :meth:`~deeporigin.drug_discovery.docking.Docking.show_box` for those.

        Parent resolution matches :meth:`show`: attached :attr:`protein`, else
        :meth:`~deeporigin.drug_discovery.structures.protein.Protein.from_id`
        via :attr:`protein_id`. Unlike :meth:`show`, this does not require a
        local pocket structure file (the box uses center and extents only).

        Returns:
            Result of the notebook HTML renderer for the protein + box.

        Raises:
            DeepOriginException: If no parent protein can be resolved, or if
                loading the protein fails.
        """
        parent = self._resolve_parent_protein()

        from deeporigin.drug_discovery.docking_common import (
            effective_docking_rotation_deg,
            resolve_pocket_docking_box,
            show_docking_box_in_notebook,
        )

        _, _, inferred = resolve_pocket_docking_box(self)
        return show_docking_box_in_notebook(
            protein=parent,
            pocket=self,
            client=self._client,
            interactive=False,
            on_commit=None,
            rotation_deg=effective_docking_rotation_deg(
                session=None,
                inferred=inferred,
            ),
        )

    def _ensure_local_file(self) -> None:
        """Make sure this pocket has a local file for the viewer to load.

        :meth:`Protein.show` reads ``pocket.local_path``. Coordinate-only
        pockets (:meth:`from_residue_number`) are materialized with
        :meth:`to_file`; remote pockets are downloaded with this pocket's
        client so the parent's clientless download is a no-op.
        """
        if self.local_path is not None:
            return
        if self.coordinates is not None:
            self.local_path = self.to_file()
            return
        if self.remote_path is not None:
            self.download(client=self._client)

    def _resolve_parent_protein(self) -> Protein:
        """Return the parent protein, loading it by id when not attached.

        Returns:
            The in-process parent protein.

        Raises:
            DeepOriginException: If the parent cannot be resolved.
        """
        if self.protein is not None:
            return self._ensure_parent_structure(self.protein)
        if not self.protein_id:
            raise DeepOriginException(
                title="Cannot visualize pocket",
                message=(
                    "This pocket has no parent protein. Pocket.show() and "
                    "Pocket.show_box() need a parent to overlay on."
                ),
                fix=(
                    "Attach pocket.protein or pocket.protein_id, call "
                    "protein.show(pockets=[pocket]) for the cavity surface, "
                    "or run PocketFinder so the pocket keeps a parent."
                ),
            )

        from deeporigin.drug_discovery.structures.protein import Protein

        try:
            parent = Protein.from_id(self.protein_id, client=self._client)
        except Exception as exc:
            raise self._cannot_load_parent(
                f"Could not load parent protein {self.protein_id!r}.", exc
            ) from exc
        self.protein = parent
        return self._ensure_parent_structure(parent)

    def _ensure_parent_structure(self, parent: Protein) -> Protein:
        """Download the parent structure when only metadata is attached.

        Rehydrated parents (``Protein.from_id(..., download=False)``, as used by
        :meth:`PocketFinder.from_dto`) carry no ``structure``, and
        :meth:`Protein.show` serializes the structure. Download it with this
        pocket's client before delegating.

        Args:
            parent: The parent protein attached to this pocket.

        Returns:
            The same protein, with :attr:`Protein.structure` loaded.

        Raises:
            DeepOriginException: If the structure cannot be downloaded.
        """
        if parent.structure is not None:
            return parent

        identifier = parent.id or self.protein_id
        try:
            parent.download(client=self._client)
        except Exception as exc:
            raise self._cannot_load_parent(
                f"Could not load the structure of parent protein {identifier!r}.",
                exc,
            ) from exc
        return parent

    @staticmethod
    def _cannot_load_parent(message: str, exc: Exception) -> DeepOriginException:
        """Build the error raised when the parent protein cannot be visualized.

        Keeps the underlying platform detail in the message so callers still see
        why the load failed.

        Args:
            message: Context describing which parent protein could not be loaded.
            exc: The underlying failure.

        Returns:
            The ``DeepOriginException`` to raise.
        """
        detail = exc.body if isinstance(exc, DeepOriginException) else str(exc)
        return DeepOriginException(
            title="Cannot visualize pocket",
            message=f"{message}\n{detail}" if detail else message,
            fix="Call protein.show(pockets=[pocket]) with a loaded Protein.",
        )

    @classmethod
    def from_residue_number(
        cls,
        protein,
        residue_number: int,
        chain_id: str | None = None,
        cutoff: float = 5.0,
    ) -> Self:
        """
        Creates a pocket centered on a given residue (by number)

        Args:
            protein (Protein): A DeepOrigin Protein Object
            residue_number (int): Residue number of the target residue
            chain_id (str): Chain ID that the residue is in
            cutoff (float): Minimum distance cutoff (Angstroms) from target residue to be included in pocket

        Returns:
            A Pocket object matching the above design.
        """
        if protein.structure is None:
            raise ValueError(
                "Protein has no loaded structure; call protein.download() or "
                "protein.load_structure_from_local() first."
            )

        structure = protein.structure

        if residue_number not in structure.res_id:
            raise ValueError(f"Residue number {residue_number} not found in structure.")

        target_mask = structure.res_id == residue_number

        # Filter by chain if specified
        if chain_id is not None:
            if chain_id not in structure.chain_id:
                raise ValueError(f"Chain {chain_id} not found in structure.")
            target_mask &= structure.chain_id == chain_id

        # Select the targeted residue
        target_atoms = structure[target_mask]
        target_coords = target_atoms.coord

        # Get all unique residues in the structure to compare against
        all_residue_ids = np.unique(structure.res_id)

        selected_residues = []

        for res_id in all_residue_ids:
            # Get atoms for current residue
            res_mask = structure.res_id == res_id

            current_res_atoms = structure[res_mask]
            current_coords = current_res_atoms.coord

            # Get the actual distances
            diff = target_coords[:, np.newaxis, :] - current_coords[np.newaxis, :, :]
            distances = np.sqrt(np.sum(diff**2, axis=2))
            min_distance = np.min(distances)

            if min_distance <= cutoff:
                selected_residues.append(int(res_id))

        # Mask the pocket itself
        pocket_mask = np.isin(structure.res_id, selected_residues)
        pocket_atoms = structure[pocket_mask]

        pocket = cls()
        pocket.coordinates = pocket_atoms.coord
        pocket.name = f"Pocket_{residue_number}"

        return pocket

    _PROPERTY_ATTRS = frozenset(
        {
            "volume",
            "total_sasa",
            "polar_sasa",
            "apolar_sasa",
            "polar_apolar_sasa_ratio",
            "hydrophobicity",
            "drugability_score",
            "polarity",
            "center",
            "box_size_x",
            "box_size_y",
            "box_size_z",
            "pocket_count",
            "pocket_min_size",
        }
    )

    _JSON_KEY_MAP: ClassVar[dict[str, str]] = {
        "total_SASA": "total_sasa",
        "polar_SASA": "polar_sasa",
        "apolar_SASA": "apolar_sasa",
        "polar_apolar_SASA_ratio": "polar_apolar_sasa_ratio",
        "pocket_center": "center",
    }

    _METADATA_ATTRS: ClassVar[frozenset[str]] = frozenset(
        {
            "origin",
            "ligand_id",
            "ligand_name",
            "component_id",
        }
    )

    @classmethod
    def _parse_box(cls, entry: dict[str, Any]) -> PocketBox | None:
        """Parse nested pocket-finder ``box`` output when present.

        Args:
            entry: Single pocket dict from pocket-finder jobOutputs or result-explorer.

        Returns:
            A :class:`PocketBox` when ``entry`` contains a valid ``box`` object,
            otherwise ``None``.

        Raises:
            ValueError: If ``box`` is present but missing required fields or has
                invalid types.
        """
        raw = entry.get("box")
        if raw is None:
            return None
        if not isinstance(raw, dict):
            raise ValueError(f"pocket box must be an object, got {raw!r}")

        missing = [
            key
            for key in ("box_size_x", "box_size_y", "box_size_z", "rotation_deg")
            if key not in raw
        ]
        if missing:
            raise ValueError(
                f"pocket box missing required field(s): {', '.join(missing)}"
            )

        try:
            box_size_x = float(raw["box_size_x"])
            box_size_y = float(raw["box_size_y"])
            box_size_z = float(raw["box_size_z"])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"pocket box box_size_* must be numbers, got {raw!r}"
            ) from exc

        rotation_raw = raw["rotation_deg"]
        if not isinstance(rotation_raw, list) or len(rotation_raw) != 3:
            raise ValueError(
                f"pocket box rotation_deg must be a length-3 list, got {rotation_raw!r}"
            )
        try:
            rotation_deg = [float(value) for value in rotation_raw]
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"pocket box rotation_deg must contain numbers, got {rotation_raw!r}"
            ) from exc

        sizes = (box_size_x, box_size_y, box_size_z)
        if not all(np.isfinite(size) and size > 0 for size in sizes):
            raise ValueError(
                f"pocket box box_size_* must be positive finite numbers, got {raw!r}"
            )
        if not all(np.isfinite(angle) for angle in rotation_deg):
            raise ValueError(
                f"pocket box rotation_deg must be finite numbers, got {rotation_raw!r}"
            )

        return PocketBox(
            box_size_x=box_size_x,
            box_size_y=box_size_y,
            box_size_z=box_size_z,
            rotation_deg=rotation_deg,
        )

    @staticmethod
    def _path_points_to_existing_local_file(path: str) -> bool:
        """Return True if ``path`` refers to an existing regular file on disk.

        Args:
            path: Filesystem path to check.

        Returns:
            Whether the path can be read as a local file (not a platform key).
        """
        try:
            return Path(path).expanduser().is_file()
        except (OSError, ValueError):
            return False

    @staticmethod
    def _strip_nonempty_str(value: Any) -> str | None:
        """Return stripped string if ``value`` is a non-empty str, else None."""
        if isinstance(value, str):
            stripped = value.strip()
            if stripped:
                return stripped
        return None

    @staticmethod
    def _short_ligand_label(ligand_name: str) -> str:
        """Derive a short ligand code from a pocket ``ligand_name`` value."""
        text = ligand_name.strip()
        if text.startswith("ligand:"):
            parts = text.split(":")
            if len(parts) >= 4 and parts[2]:
                return parts[2]
        segments = [segment for segment in text.split(":") if segment]
        if len(segments) == 3:
            chain, middle, tail = segments
            if len(chain) <= 2 and tail.isdigit():
                return middle
            if len(middle) <= 2 and tail.isdigit():
                return chain
        if len(segments) == 2:
            residue_label = segments[1]
            match = re.match(r"^([A-Z0-9]{1,3})", residue_label)
            if match:
                return match.group(1)
        if "/" in text or text.endswith((".pdb", ".sdf", ".cif", ".mmcif")):
            return Path(text).stem
        return text

    @classmethod
    def _default_display_name(
        cls,
        *,
        explicit_name: str | None,
        local_path: str | None,
        remote_path: str | None,
        origin: str | PocketOrigin | None,
        ligand_name: str | None,
    ) -> str:
        """Resolve a human-readable pocket name when the caller did not set one."""
        if explicit_name is not None and str(explicit_name).strip():
            return str(explicit_name).strip()

        origin_text = cls._strip_nonempty_str(origin)
        ligand_label = cls._strip_nonempty_str(ligand_name)
        if origin_text == "from-crystal-ligand" and ligand_label:
            short = cls._short_ligand_label(ligand_label)
            return f"Pocket from crystal ligand {short}"

        if local_path:
            return Path(local_path).stem
        if remote_path:
            return Path(remote_path).stem

        base = "Unknown_Pocket"
        directory = Path(POCKETS_BASE_DIR)
        directory.mkdir(parents=True, exist_ok=True)
        num = len(list(directory.glob(f"{base}*")))
        return f"{base}_{num + 1}"

    @staticmethod
    def _apply_file_path_to_paths(
        *,
        remote_path: str | None,
        file_path: str,
    ) -> tuple[str | None, str | None]:
        """Set local and/or remote path from a ``file_path`` field.

        Args:
            remote_path: Existing explicit ``remote_path`` from the entry, if any.
            file_path: Non-empty ``file_path`` string from the entry.

        Returns:
            ``(local_path, remote_path)`` after applying ``file_path`` (remote
            is set when the path is not an existing local file).
        """
        local_path: str | None = None
        out_remote = remote_path
        is_local_file = Pocket._path_points_to_existing_local_file(file_path)
        if out_remote is None:
            if is_local_file:
                local_path = file_path
            else:
                out_remote = file_path
        elif is_local_file:
            local_path = file_path
        return local_path, out_remote

    @staticmethod
    def _parse_selection_names(value: Any) -> list[str] | None:
        """Return a non-empty list of selection labels from a pocket row."""
        if not isinstance(value, list):
            return None
        names = [str(item).strip() for item in value if str(item).strip()]
        return names or None

    @staticmethod
    def _resolve_paths(
        entry: dict[str, Any],
        idx: int,
    ) -> tuple[str | None, str | None]:
        """Extract and validate local/remote paths from a pocket dict.

        ``file_path`` is used the same way as the pocket-finder API: when it
        does not point to an existing local file, it is stored as
        ``remote_path`` so coordinates load lazily via :meth:`download`.
        If it points to a real file, it becomes ``local_path``.

        When ``file_path`` is present it takes precedence over ``local_path``
        (matching ``file_path or local_path``). ``local_path`` is only read if
        ``file_path`` is missing or blank.

        Args:
            entry: Single pocket dict.
            idx: Position in the list (for error messages).

        Returns:
            ``(local_path, remote_path)`` — at least one is non-None.

        Raises:
            ValueError: If neither a valid local nor remote path is present.
        """
        remote_path = Pocket._strip_nonempty_str(entry.get("remote_path"))
        file_path = Pocket._strip_nonempty_str(entry.get("file_path"))
        explicit_local = Pocket._strip_nonempty_str(entry.get("local_path"))

        local_path: str | None = None

        if file_path is not None:
            local_path, remote_path = Pocket._apply_file_path_to_paths(
                remote_path=remote_path,
                file_path=file_path,
            )
        elif explicit_local is not None:
            local_path = explicit_local

        if local_path is None and remote_path is None:
            raise ValueError(
                f"Entry at index {idx} needs a valid 'file_path', "
                f"'local_path', or 'remote_path' "
                f"(got file_path={entry.get('file_path')!r}, "
                f"remote_path={entry.get('remote_path')!r}): {entry}"
            )

        return local_path, remote_path

    @classmethod
    def from_json(
        cls,
        data: list[dict[str, Any]],
        *,
        client: Optional["DeepOriginClient"] = None,
    ) -> list[Self]:
        """Create a list of Pocket objects from a JSON pocket list.

        Each entry should contain at least one of ``file_path`` /
        ``local_path`` or ``remote_path``. A ``file_path`` that does not
        resolve to an existing local file is treated as a platform remote path
        (for example ``tool-runs/.../pocket_1.pdb``); coordinates load lazily
        on first access via :meth:`_ensure_coordinates` / :meth:`download`.
        When ``file_path`` points to a real file on disk it is used as
        ``local_path`` and coordinates load in :meth:`__post_init__`.

        Known property keys (``volume``, ``total_SASA``, etc.) are mapped
        to dedicated attributes.  The ``protein_id`` key is mapped to its
        own attribute.  Any remaining unknown keys go into ``props``.

        Args:
            data: List of pocket dicts, e.g. the value of the ``"pockets"``
                key returned by the pocket-finder tool.
            client: Optional client to use for lazy downloads. When provided,
                stored on each Pocket and used by :meth:`download` when
                coordinates are first accessed. When an entry omits
                ``project_id``, each Pocket uses ``getattr(client, "project_id", None)``
                when a client is given.

        Returns:
            List of Pocket objects with properties populated from the dicts.
        """
        colors = [
            "red",
            "green",
            "blue",
            "yellow",
            "orange",
            "gray",
            "purple",
            "cyan",
            "magenta",
            "lime",
        ]

        json_mapped_keys = set(cls._JSON_KEY_MAP.keys())
        reserved_keys = (
            {
                "id",
                "file_path",
                "local_path",
                "remote_path",
                "protein_id",
                "project_id",
                "box",
                "selection_names",
            }
            | cls._PROPERTY_ATTRS
            | cls._METADATA_ATTRS
            | json_mapped_keys
        )

        pockets = []
        for idx, entry in enumerate(data):
            local_path, remote_path = cls._resolve_paths(entry, idx)

            attr_kwargs: dict[str, Any] = {}
            for k in cls._PROPERTY_ATTRS:
                if k in entry:
                    attr_kwargs[k] = entry[k]
            for json_key, attr_name in cls._JSON_KEY_MAP.items():
                if json_key in entry and attr_name not in attr_kwargs:
                    attr_kwargs[attr_name] = entry[json_key]
            for meta_key in cls._METADATA_ATTRS:
                if meta_key in entry:
                    attr_kwargs[meta_key] = cls._strip_nonempty_str(entry.get(meta_key))
            if "selection_names" in entry:
                attr_kwargs["selection_names"] = cls._parse_selection_names(
                    entry.get("selection_names")
                )

            display_name = cls._default_display_name(
                explicit_name=None,
                local_path=local_path,
                remote_path=remote_path,
                origin=attr_kwargs.get("origin"),
                ligand_name=attr_kwargs.get("ligand_name"),
            )

            parsed_box = cls._parse_box(entry)

            props = {k: v for k, v in entry.items() if k not in reserved_keys}

            project_id: str | None = entry.get("project_id")
            if project_id is None and client is not None:
                project_id = getattr(client, "project_id", None)

            pocket = cls(
                id=entry.get("id"),
                local_path=local_path,
                remote_path=remote_path,
                project_id=project_id,
                name=display_name,
                protein_id=entry.get("protein_id"),
                props=props,
                color=colors[idx % len(colors)],
                _client=client,
                box=parsed_box,
                **attr_kwargs,
            )
            pockets.append(pocket)

        return pockets

    @classmethod
    def from_id(
        cls,
        id: str,
        *,
        client: Optional["DeepOriginClient"] = None,
    ) -> Self:
        """Create a Pocket from a result-explorer record ID.

        Fetches the single record and stores the remote path without
        downloading.  The PDB file is fetched lazily when coordinates
        are first accessed.

        Args:
            id: Result-explorer record ID of the pocket.
            client: Optional DeepOriginClient instance. If not provided,
                uses the default client.

        Returns:
            A Pocket with properties populated from the record.

        Raises:
            ValueError: If no record is found for the given ID.
        """
        from deeporigin.platform.client import DeepOriginClient

        if client is None:
            client = DeepOriginClient()

        response = client.results.get_pockets(id=id)
        records = response.get("data", [])

        if not records:
            raise ValueError(f"No pocket record found for id={id!r}.")

        record = records[0]
        pocket_data = dict(record["data"])
        pocket_data["id"] = record["id"]
        pocket_data["remote_path"] = pocket_data.pop("file_path")
        if record.get("project_id"):
            pocket_data.setdefault("project_id", record["project_id"])

        return cls.from_json([pocket_data], client=client)[0]

    @classmethod
    def from_result(
        cls,
        *,
        protein_id: str | None = None,
        execution_id: str | None = None,
        pocket_count: int | None = None,
        pocket_min_size: int | None = None,
        client: Optional["DeepOriginClient"] = None,
    ) -> list[Self]:
        """Create Pocket objects from pocketfinder results in the data platform.

        Fetches pocketfinder results for the given protein and stores the
        remote paths without downloading.  PDB files are fetched lazily
        when coordinates are first accessed.

        Args:
            protein_id: Protein ID to fetch pocket results for.
            execution_id: Optional compute job ID to filter by.
            pocket_count: Optional maximum number of pockets to filter by.
            pocket_min_size: Optional minimum pocket volume in cubic Angstroms
                to filter by.
            client: Optional DeepOriginClient instance. If not provided,
                uses the default client.

        Returns:
            List of Pocket objects with properties populated from the results.

        Raises:
            ValueError: If no pocket results are found for the protein.
        """
        from deeporigin.platform.client import DeepOriginClient

        if client is None:
            client = DeepOriginClient()

        response = client.results.get_pockets(
            protein_id=protein_id,
            compute_job_id=execution_id,
            pocket_count=pocket_count,
            pocket_min_size=pocket_min_size,
        )
        records = response.get("data", [])

        if not records:
            raise ValueError(
                f"No pocketfinder results found for protein_id={protein_id!r}. Run the pocketfinder tool on that protein to get pockets."
            )

        pockets_data: list[dict[str, Any]] = []
        for record in records:
            pocket_data = dict(record["data"])
            pocket_data["id"] = record["id"]
            pocket_data["remote_path"] = pocket_data.pop("file_path")
            if record.get("project_id"):
                pocket_data.setdefault("project_id", record["project_id"])
            pockets_data.append(pocket_data)

        return cls.from_json(pockets_data, client=client)

    @classmethod
    def from_ligand(
        cls,
        ligand: "Ligand",
        name: Optional[str] = None,
    ) -> Self:
        """
        Create a Pocket instance from a Ligand instance.
        """
        return cls.from_pdb_file(str(ligand.to_pdb()), name=name)

    def to_pdb_file(self, output_path: str):
        """Write coordinates to a PDB file.

        Args:
            output_path: Destination file path.
        """
        self.to_file(output_path)

    def update_coordinates(self, coords: np.ndarray):
        """update coordinates of the pocket"""

        self.coordinates = coords
