"""Screen candidates locally for what the docking tool's input checks would reject.

The constrained docking tool checks every ligand when a request is created, and
it rejects the whole request, before it is quoted, if any single ligand fails
one of the checks that cannot be skipped: a structure it cannot read, an element
it has no atom type for, an ion, or a molecule that cannot be given 3D
coordinates. One such ligand among hundreds would otherwise cost a whole batch.

:func:`screen_for_docking` repeats those checks on the structure text alone, with
RDKit, so that the ligands that would be rejected are removed (and counted, never
dropped silently) before they are registered and docked. It is an optimisation
and not the authority: the tool's own check decides, its element list can change,
and a ligand that this screen lets through but the tool rejects is isolated when
the batch is created (see :mod:`deeporigin.drug_discovery.sharded_docking`).

Nothing here touches the platform, so it can be used on its own in a notebook.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection
from dataclasses import dataclass
import logging
import time
from typing import Any

import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem

from deeporigin.drug_discovery.candidate_pool import StageCount
from deeporigin.utils.constants import (
    CANDIDATE_REASON_DOCK_PREFLIGHT_REJECTED,
    CANDIDATE_STRUCTURE_KEY_COLUMN,
    DOCKING_METAL_ELEMENTS,
    DOCKING_SUPPORTED_ELEMENTS,
)

__all__ = [
    "SCREEN_CHECKS",
    "ScreenResult",
    "screen_for_docking",
]

logger = logging.getLogger(__name__)

SCREEN_CHECKS: tuple[str, ...] = (
    "ascii_parse",
    "unsupported_element",
    "metal_only",
    "multiple_fragments",
    "kekulize",
    "embed",
)
"""The checks of :func:`screen_for_docking`, in the order they are made.

A structure is reported with the first check it fails, and that name is the
``detail`` of its row in the dropped table:

- ``ascii_parse``: the structure, once the spaces around it are stripped as the
  tool strips them, is not a non-empty ASCII string that RDKit can read
  (sanitisation without the kekulisation step).
- ``unsupported_element``: an atom is of an element that is not allowed.
- ``metal_only``: every heavy atom is a metal, so the ligand is an ion.
- ``multiple_fragments``: the structure has more than one fragment.
- ``kekulize``: RDKit cannot kekulise it.
- ``embed``: RDKit cannot give it 3D coordinates (made only with ``embedding``).
"""

(
    _ASCII_PARSE,
    _UNSUPPORTED_ELEMENT,
    _METAL_ONLY,
    _MULTIPLE_FRAGMENTS,
    _KEKULIZE,
    _EMBED,
) = SCREEN_CHECKS

_STAGE = "prescreen"
_SMILES = "smiles"
_SOURCE = "source"
_DETAIL = "detail"
_DROPPED_COLUMNS = (_SMILES, _SOURCE, "stage", "reason", _DETAIL)
_ERROR_NOTE = "prescreen_error"
_EMBED_SEED = 42
"""Seed of the embedding, the same the docking tool uses."""
_SANITIZE_WITHOUT_KEKULIZE = (
    Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE
)
_HYDROGEN = 1


@dataclass(frozen=True, eq=False)
class ScreenResult:
    """What :func:`screen_for_docking` kept and removed.

    Two results are equal only when they are one object: a result holds
    tables, which cannot be compared with ``==``, so neither comparing nor
    hashing a result looks inside them.

    Attributes:
        candidates: The candidates that passed, with the columns and the order of
            the input and a fresh index.
        dropped: The candidates that were removed, with the columns ``smiles``
            (the screened structure), ``source``, ``stage`` (``prescreen``),
            ``reason`` (``dock_preflight_rejected``) and ``detail`` (the first
            check the structure failed, one of :data:`SCREEN_CHECKS`), all of
            ``object`` dtype.
        stages: One :class:`~deeporigin.drug_discovery.candidate_pool.StageCount`
            for the screen. Its notes give the number of rows removed by each
            check (``check:<name>=<n>``) and, when RDKit failed on a row that was
            then let through, ``prescreen_error:<n>``.
    """

    candidates: pd.DataFrame
    dropped: pd.DataFrame
    stages: tuple[StageCount, ...]


def _parse(structure: str) -> Chem.Mol | None:
    """Read a structure the way the docking tool does: sanitised, not kekulised.

    Args:
        structure: A non-empty ASCII string.

    Returns:
        The molecule, or ``None`` when RDKit cannot read or sanitise it.
    """
    mol = Chem.MolFromSmiles(structure, sanitize=False)
    if mol is None:
        return None
    try:
        Chem.SanitizeMol(mol, sanitizeOps=_SANITIZE_WITHOUT_KEKULIZE)
    except ValueError:
        return None
    return mol


def _is_metal_only(mol: Chem.Mol) -> bool:
    """Return whether every heavy atom of a molecule is a metal.

    Args:
        mol: A molecule.

    Returns:
        ``True`` when it has heavy atoms and all of them are of an element of
        :data:`~deeporigin.utils.constants.DOCKING_METAL_ELEMENTS`.
    """
    heavy = [atom for atom in mol.GetAtoms() if atom.GetAtomicNum() != _HYDROGEN]
    return bool(heavy) and all(
        atom.GetSymbol() in DOCKING_METAL_ELEMENTS for atom in heavy
    )


def _embeds(mol: Chem.Mol) -> bool:
    """Return whether a molecule can be given 3D coordinates, as the tool tries it.

    Args:
        mol: A molecule, already kekulised.

    Returns:
        ``True`` when hydrogens are added and the embedding with the tool's seed
        succeeds.
    """
    params = AllChem.ETKDG()
    params.randomSeed = _EMBED_SEED
    return AllChem.EmbedMolecule(Chem.AddHs(mol), params) == 0


def _molecule_failure(
    mol: Chem.Mol, allowed: frozenset[str], embedding: bool
) -> str | None:
    """Find the first check, after reading, that a molecule fails.

    Args:
        mol: A sanitised molecule.
        allowed: The elements that are allowed.
        embedding: Whether to try the embedding.

    Returns:
        The name of the first failed check, or ``None``.
    """
    if any(atom.GetSymbol() not in allowed for atom in mol.GetAtoms()):
        return _UNSUPPORTED_ELEMENT
    if _is_metal_only(mol):
        return _METAL_ONLY
    if len(Chem.GetMolFrags(mol)) > 1:
        return _MULTIPLE_FRAGMENTS
    try:
        Chem.Kekulize(mol)
    except ValueError:
        return _KEKULIZE
    if embedding and not _embeds(mol):
        return _EMBED
    return None


def _first_failure(
    structure: Any, allowed: frozenset[str], embedding: bool
) -> str | None:
    """Find the first check that one structure fails.

    The tool strips the text before it reads it, and a space of any width is
    stripped, so the padding is removed here as well: a structure the tool would
    read is not removed for a space around it.

    Args:
        structure: The value of the structure cell: expected to be text.
        allowed: The elements that are allowed.
        embedding: Whether to try the embedding.

    Returns:
        The name of the first failed check, or ``None`` when it passes.
    """
    text = structure.strip() if isinstance(structure, str) else ""
    if not text or not text.isascii():
        return _ASCII_PARSE
    mol = _parse(text)
    if mol is None:
        return _ASCII_PARSE
    return _molecule_failure(mol, allowed, embedding)


def _screen_rows(
    structures: list[Any], allowed: frozenset[str], embedding: bool
) -> tuple[list[str | None], int]:
    """Check every structure, never raising for one of them.

    An exception from RDKit on a row counts as a pass: the tool's own check is the
    authority and the docking step isolates what slips through.

    Args:
        structures: The values of the structure column.
        allowed: The elements that are allowed.
        embedding: Whether to try the embedding.

    Returns:
        The failed check of each row (``None`` for a pass) and the number of rows
        on which RDKit raised.
    """
    failures: list[str | None] = []
    errors = 0
    with rdBase.BlockLogs():
        for structure in structures:
            try:
                failures.append(_first_failure(structure, allowed, embedding))
            except Exception as error:
                errors += 1
                failures.append(None)
                logger.debug("prescreen: RDKit failed on a row: %s", error)
    return failures, errors


def _column_values(frame: pd.DataFrame, name: str) -> list[Any]:
    """Return a column of a frame as a list, or ``None`` for every row when it has none.

    Args:
        frame: Any frame.
        name: A column name.

    Returns:
        The column's values.
    """
    return frame[name].tolist() if name in frame else [None] * len(frame)


def _dropped_frame(
    removed: pd.DataFrame, structure_column: str, failures: list[str]
) -> pd.DataFrame:
    """List the rows that were removed.

    Args:
        removed: The removed rows of the input.
        structure_column: The column that was screened.
        failures: The failed check of each removed row.

    Returns:
        The dropped table, of ``object`` dtype.
    """
    return pd.DataFrame(
        {
            _SMILES: removed[structure_column].tolist(),
            _SOURCE: _column_values(removed, _SOURCE),
            "stage": [_STAGE] * len(removed),
            "reason": [CANDIDATE_REASON_DOCK_PREFLIGHT_REJECTED] * len(removed),
            _DETAIL: failures,
        },
        columns=list(_DROPPED_COLUMNS),
    ).astype(object)


def _stage_count(n_in: int, failures: list[str], errors: int) -> StageCount:
    """Count what the screen did.

    Args:
        n_in: The number of candidates screened.
        failures: The failed check of each removed row.
        errors: The number of rows on which RDKit raised.

    Returns:
        The stage count: the removed rows are ``dropped`` under the reason
        ``dock_preflight_rejected``, with the notes described at
        :class:`ScreenResult`.
    """
    rejected = len(failures)
    counts = Counter(failures)
    notes = [f"check:{name}={counts[name]}" for name in SCREEN_CHECKS if counts[name]]
    if errors:
        notes.append(f"{_ERROR_NOTE}:{errors}")
    return StageCount(
        _STAGE,
        n_in=n_in,
        n_out=n_in - rejected,
        n_dropped=rejected,
        n_failed=0,
        n_skipped=0,
        reasons={CANDIDATE_REASON_DOCK_PREFLIGHT_REJECTED: rejected}
        if rejected
        else {},
        notes=tuple(notes),
    )


def checked_elements(value: Any) -> tuple[str, ...] | None:
    """Check an element list and return its distinct symbols, sorted.

    This is the one rule for both entry points that take an element list, the
    settings of a docking run and :func:`screen_for_docking`, so that the same
    argument is a configuration error on both instead of removing every
    structure on one of them. It is not exported.

    Args:
        value: ``None``, or a collection of element symbols.

    Returns:
        ``None``, or the distinct symbols, sorted.

    Raises:
        ValueError: If a single string is given (it would be read as its
            characters), or a symbol is not a non-empty string.
    """
    if value is None:
        return None
    if isinstance(value, str) or not isinstance(value, Collection):
        raise ValueError(
            f"allowed_elements must be None or a collection of element symbols, "
            f"got {value!r}"
        )
    if not all(isinstance(symbol, str) and symbol for symbol in value):
        raise ValueError(
            f"allowed_elements must hold non-empty element symbols, got {value!r}"
        )
    return tuple(sorted(set(value)))


def _allowed_elements(allowed_elements: Collection[str] | None) -> frozenset[str]:
    """Check the allowed elements and return them as a set.

    Args:
        allowed_elements: The caller's elements, or ``None`` for the default.

    Returns:
        The set of allowed element symbols.

    Raises:
        ValueError: If the elements are not a collection of non-empty symbols.
    """
    symbols = checked_elements(allowed_elements)
    return DOCKING_SUPPORTED_ELEMENTS if symbols is None else frozenset(symbols)


def screen_for_docking(
    candidates: pd.DataFrame,
    *,
    structure_column: str = CANDIDATE_STRUCTURE_KEY_COLUMN,
    embedding: bool = True,
    allowed_elements: Collection[str] | None = None,
) -> ScreenResult:
    """Remove the candidates that the docking tool's input checks would reject.

    Each structure is checked in a fixed order (see :data:`SCREEN_CHECKS`) and
    the first check it fails is recorded. Every removed candidate is counted
    under the reason ``dock_preflight_rejected`` and listed with its check, so
    nothing disappears unseen. An error from RDKit on one structure never raises
    and never removes it: the structure is let through and counted in the notes,
    because the platform's check is the authority and docking isolates what this
    screen misses.

    The embedding costs about a hundred times more than the other checks (a few
    milliseconds against a few hundredths of a millisecond per drug-like
    structure), so call this after the pool has been cut to the size that will be
    docked, not on a whole search result.

    Args:
        candidates: The candidates. The frame is not modified.
        structure_column: The column that holds the structure to dock.
        embedding: Whether to try the 3D embedding, the slowest check.
        allowed_elements: The element symbols the docking tool accepts, checked
            by the rule the docking settings use. Defaults to
            :data:`~deeporigin.utils.constants.DOCKING_SUPPORTED_ELEMENTS`; pass
            your own when the tool's list changes. An empty collection rejects
            every structure. Atomic numbers, an empty symbol and anything that
            is not a collection of strings are refused.

    Returns:
        The candidates that passed, the ones removed and the stage count.

    Raises:
        ValueError: If ``candidates`` is not a table with the structure column,
            or ``allowed_elements`` is not ``None`` or a collection of non-empty
            element symbols.
    """
    if not isinstance(candidates, pd.DataFrame) or structure_column not in candidates:
        raise ValueError(
            f"candidates must be a DataFrame with a {structure_column!r} column"
        )
    allowed = _allowed_elements(allowed_elements)
    started = time.perf_counter()
    failures, errors = _screen_rows(
        candidates[structure_column].tolist(), allowed, embedding
    )
    rejected = pd.Series(
        [failure is not None for failure in failures],
        index=candidates.index,
        dtype=bool,
    )
    removed = candidates[rejected]
    kept = candidates[~rejected].reset_index(drop=True)
    checks = [failure for failure in failures if failure is not None]
    stage = _stage_count(len(candidates), checks, errors)
    logger.info(
        "prescreen: %d of %d candidates rejected and %d kept in %.1f s (embedding %s)",
        stage.n_dropped,
        stage.n_in,
        stage.n_out,
        time.perf_counter() - started,
        "on" if embedding else "off",
    )
    return ScreenResult(
        candidates=kept,
        dropped=_dropped_frame(removed, structure_column, checks),
        stages=(stage,),
    )
