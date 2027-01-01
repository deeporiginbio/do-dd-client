"""One candidate table for pools gathered from several sources.

Library searches and enumerations return different column names and no common
score, and their row ids restart in every execution. This module gives them one
shape and one assembly step, using only pandas and RDKit: nothing here touches
the platform, so every function can be tested offline and called from a notebook
on its own.

- :func:`attachment_sites` finds, in the atom numbering of the very string that
  will be sent to an enumeration, the groups of the hit that hang off a core.
- :func:`search_hits_to_candidates` and :func:`enumeration_to_candidates` turn
  the two kinds of result into the common table.
- :func:`assemble_candidates` merges the tables, removes what must not be
  proposed, cuts the pool to a budget and numbers what is left, and counts every
  row that leaves in a :class:`StageCount` so that nothing disappears unseen.

The columns and dtypes of the table are listed in
:data:`~deeporigin.utils.constants.CANDIDATE_TABLE_DTYPES`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
import logging
import re
import reprlib
import threading
import time
from typing import Any
import warnings

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import (
    Crippen,
    Descriptors,
    Lipinski,
    rdFingerprintGenerator,
    rdMolDescriptors,
)

from deeporigin.drug_discovery.candidate_selection import (
    PropertyFilter,
    allocate_budget,
    deduplicate,
    filter_by_properties,
    merge_candidates,
    normalize_structure,
    select_batch,
)
from deeporigin.drug_discovery.rgroup_decomposition import (
    REASON_COLUMN,
    STATUS_COLUMN,
    _checked_core,
    _core_without_attachments,
    decompose_rgroups,
)
from deeporigin.exceptions import StageError
from deeporigin.utils.constants import (
    CANDIDATE_DUPLICATE_COUNT_COLUMN,
    CANDIDATE_MAX_SEED,
    CANDIDATE_MORGAN_BITS,
    CANDIDATE_MORGAN_RADIUS,
    CANDIDATE_NOTATION_MARKER,
    CANDIDATE_PROPERTY_REASON_PREFIX,
    CANDIDATE_REASON_BELOW_BUDGET,
    CANDIDATE_REASON_DUPLICATE,
    CANDIDATE_REASON_EXCLUDED_KNOWN,
    CANDIDATE_REASON_FIXED_CORE_LOST,
    CANDIDATE_REASON_MISSING_PROPERTY,
    CANDIDATE_REASON_UNPARSABLE_STRUCTURE,
    CANDIDATE_REASON_UNSUPPORTED_NOTATION,
    CANDIDATE_REASONS,
    CANDIDATE_SELECTED_BY_COLUMN,
    CANDIDATE_SELECTION_STRATEGIES,
    CANDIDATE_SITE_SEARCH_LABEL,
    CANDIDATE_SOURCES_COLUMN,
    CANDIDATE_STAGES,
    CANDIDATE_STRUCTURE_KEY_COLUMN,
    CANDIDATE_TABLE_DTYPES,
    RUN_ID_PATTERN,
)

__all__ = [
    "DEFAULT_PROPERTY_FILTERS",
    "AssemblyResult",
    "StageCount",
    "assemble_candidates",
    "attachment_sites",
    "checked_core",
    "checked_exclude",
    "checked_filters",
    "checked_shares",
    "enumeration_to_candidates",
    "search_hits_to_candidates",
]

_GOT = ", got "
logger = logging.getLogger(__name__)

# Column names used more than once in this module.
_MOLECULAR_WEIGHT = "molecular_weight"
_LOGP = "logp"
_TPSA = "tpsa"
_DONORS = "hbond_donor_count"
_ACCEPTORS = "hbond_acceptor_count"
_ROTATABLE = "rotatable_bond_count"
_FLOAT64 = "float64"
_SMILES = "smiles"
_SOURCE = "source"
_ORIGIN = "origin"
_SITE = "site"
_SIMILARITY = "similarity"
_SOURCE_SCORE = "source_score"
_SOURCE_ROW_ID = "source_row_id"
_PARENT_SMILES = "parent_smiles"
_PARENT_LIGAND_ID = "parent_ligand_id"
_REPLACE_IX = "replace_ix"
_LIBRARY = "library"
_SEARCH_MODE = "search_mode"
_HEAVY_ATOMS = "heavy_atoms"
_LOWER_BOUND = "score_is_lower_bound"
_CANDIDATE_ID = "candidate_id"
_DOCK_ORDER = "dock_order"
_SIMILARITY_SORT = "_negative_similarity"
_RANK_SORT = "_selected_by_rank"
_FILTER_REASON = "filter_reason"
_MOL = "_mol"

DEFAULT_PROPERTY_FILTERS: tuple[PropertyFilter, ...] = (
    PropertyFilter(_MOLECULAR_WEIGHT, maximum=500),
    PropertyFilter(_LOGP, maximum=5),
    PropertyFilter(_DONORS, maximum=5),
    PropertyFilter(_ACCEPTORS, maximum=10),
    PropertyFilter(_ROTATABLE, maximum=10),
    PropertyFilter(_TPSA, maximum=140),
)
"""Property windows applied to candidates unless the caller chooses others.

Molecular weight up to 500, logP up to 5, at most 5 hydrogen-bond donors and 10
acceptors, at most 10 rotatable bonds and a polar surface area up to 140. These
are common rules of thumb, not a statement about any target: pass your own
windows, or an empty tuple, to change them."""

# Dropped-row columns and values.
_DROPPED_COLUMNS = (_SMILES, _SOURCE, "stage", "reason", "detail")
_STAGE_ASSEMBLE = "assemble"
_NOTATION_DETAIL = "SMILES extension block"
_HIT_DETAIL = "the hit"
_KEY_UNREADABLE_DETAIL = "normalized structure could not be read back"

# Origins and labels.
_ORIGIN_SEARCH = "search"
_ORIGIN_ENUMERATION = "enumeration"
_SEARCH_PREFIX = "search:"
_ENUMERATION_PREFIX = "enum:"
_ENUMERATOR_LIBRARY = "enumerator"

# Arguments.
_FORMAT_SMARTS = "smarts"
_FORMAT_SMILES = "smiles"
_CORE_FORMATS = (_FORMAT_SMARTS, _FORMAT_SMILES)
_NO_CORE_MATCH = (
    "the core does not match the hit, as written or in the standardised form the "
    "candidates are kept in (a sulfoxide S=O reads [S+][O-], a charged group is "
    "neutralised); write the hit and the core the same way"
)
_SCOPE_ENUMERATION = "enumeration"
_SCOPE_ALL = "all"
_RUN_ID = re.compile(RUN_ID_PATTERN)
_RUN_PREFIX_LENGTH = 8

# Property windows read from the text `filter_by_properties` writes.
_FAILED_WINDOW_PREFIX = "failed "
_MISSING_VALUE_PREFIX = "missing "
_REASON_SEPARATOR = "; "

#: Order of docking: where a candidate was selected from comes first.
_SELECTED_BY_RANK = {"score": 0, "all": 0, "diversity": 1, "coverage": 2, "fill": 3}

# Columns the adapters write, in table order. Everything else the table has is
# derived while assembling.
_DERIVED_COLUMNS = frozenset(
    {
        _CANDIDATE_ID,
        CANDIDATE_STRUCTURE_KEY_COLUMN,
        CANDIDATE_SOURCES_COLUMN,
        CANDIDATE_DUPLICATE_COUNT_COLUMN,
        _SIMILARITY,
        CANDIDATE_SELECTED_BY_COLUMN,
        _DOCK_ORDER,
    }
)
_ADAPTER_COLUMNS = tuple(c for c in CANDIDATE_TABLE_DTYPES if c not in _DERIVED_COLUMNS)

# Search result column -> candidate column. Columns of the search results that
# are not named here (the InChIKey, vendor and price columns, ...) are not carried.
_SEARCH_COLUMNS = {
    "vendor_molecular_weight": _MOLECULAR_WEIGHT,
    "vendor_logp": _LOGP,
    "vendor_tpsa": _TPSA,
    "hbd": _DONORS,
    "hba": _ACCEPTORS,
    "rotatable_bonds": _ROTATABLE,
    _HEAVY_ATOMS: _HEAVY_ATOMS,
    _LIBRARY: _LIBRARY,
    _LOWER_BOUND: _LOWER_BOUND,
    "score": _SOURCE_SCORE,
    "row_id": _SOURCE_ROW_ID,
}

# Enumeration result column -> candidate column. `formal_charge` and every other
# column the enumerator writes are not carried.
_ENUMERATION_COLUMNS = {
    _PARENT_SMILES: _PARENT_SMILES,
    _PARENT_LIGAND_ID: _PARENT_LIGAND_ID,
    _REPLACE_IX: _REPLACE_IX,
    _MOLECULAR_WEIGHT: _MOLECULAR_WEIGHT,
    _DONORS: _DONORS,
    _ACCEPTORS: _ACCEPTORS,
    _LOGP: _LOGP,
    _TPSA: _TPSA,
    _ROTATABLE: _ROTATABLE,
    "row_id": _SOURCE_ROW_ID,
}

_TRUE_TEXT = frozenset({"true", "1", "1.0"})
_FALSE_TEXT = frozenset({"false", "0", "0.0"})

# Table columns a property window may be put on: the numeric ones that exist
# when the windows are applied (the docking order is only set at the end).
_NUMERIC_DTYPES = frozenset({_FLOAT64, "Int64", "int64"})
_FILTERABLE_COLUMNS = tuple(
    column
    for column, dtype in CANDIDATE_TABLE_DTYPES.items()
    if dtype in _NUMERIC_DTYPES and column != _DOCK_ORDER
)


def _heavy_atom_count(mol: Chem.Mol) -> int:
    """Return the number of heavy atoms of a molecule."""
    return mol.GetNumHeavyAtoms()


# Descriptors completed with RDKit where a source did not supply them, and
# recomputed for a row whose key differs from RDKit's canonical SMILES of the
# structure the source sent (a component removed, a charge neutralised, atom
# maps dropped).
_DESCRIPTORS: dict[str, Callable[[Chem.Mol], float | int]] = {
    _MOLECULAR_WEIGHT: Descriptors.MolWt,
    _LOGP: Crippen.MolLogP,
    _TPSA: rdMolDescriptors.CalcTPSA,
    _DONORS: Lipinski.NumHDonors,
    _ACCEPTORS: Lipinski.NumHAcceptors,
    _ROTATABLE: Lipinski.NumRotatableBonds,
    _HEAVY_ATOMS: _heavy_atom_count,
}


class _ReasonCounts(dict[str, int]):
    """Reason counts that refuse a write but behave like a plain dictionary.

    :class:`StageCount` checks its counts once, when it is created, so the
    mapping it holds must not change afterwards. A mapping proxy refuses the
    write as well, but it cannot be copied, pickled or walked by
    :func:`dataclasses.asdict`, so a result holding one could not be sent
    between processes, cached or turned into JSON. This mapping refuses every
    write and keeps all of those.
    """

    __slots__ = ()

    def _refuse(self, *args: object, **kwargs: object) -> None:
        """Refuse a write.

        Raises:
            TypeError: Always, because the counts are read-only.
        """
        raise TypeError("the reasons of a stage count are read-only.")

    __setitem__ = _refuse
    __delitem__ = _refuse
    __ior__ = _refuse
    clear = _refuse
    pop = _refuse
    popitem = _refuse
    setdefault = _refuse
    update = _refuse

    def __reduce__(self) -> tuple[type[_ReasonCounts], tuple[dict[str, int]]]:
        """Return how to rebuild the mapping, so copying and pickling work."""
        return (type(self), (dict(self),))


@dataclass(frozen=True)
class StageCount:
    """What one stage of a candidate run took in, kept, removed and why.

    Every row that enters a stage is accounted for: it is kept, removed by a
    rule (dropped), tried and could not be done (failed) or deliberately not
    attempted (skipped). The counts must add up, and the per-reason counts must
    add up to the rows that were not kept; both are checked when the object is
    created.

    The stage and the reason codes come from the fixed vocabularies
    :data:`~deeporigin.utils.constants.CANDIDATE_STAGES` and
    :data:`~deeporigin.utils.constants.CANDIDATE_REASONS` (a property window
    adds its own code, written with the
    :data:`~deeporigin.utils.constants.CANDIDATE_PROPERTY_REASON_PREFIX`
    prefix), and a word outside them is refused: a reader of the counts can
    only add up the codes it knows.

    Attributes:
        stage: Name of the stage, one of ``CANDIDATE_STAGES``.
        n_in: Rows (or units of work) that entered the stage.
        n_out: Rows that left it.
        n_dropped: Rows removed by a rule, each with a reason.
        n_failed: Rows that were tried and could not be done.
        n_skipped: Rows that were deliberately not attempted.
        reasons: Reason code to number of rows, read-only once checked. Sums to
            ``n_dropped + n_failed + n_skipped``.
        notes: Free-text remarks that are not row counts.
    """

    stage: str
    n_in: int
    n_out: int
    n_dropped: int
    n_failed: int
    n_skipped: int
    reasons: Mapping[str, int]
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Convert the counts to ``int`` and check the words and the sums.

        Raises:
            ValueError: If the stage or a reason code is not one of the
                documented words, a count is not a whole number of at least 0,
                the rows in do not equal the rows out plus the rows removed, or
                the reasons do not add up to the rows removed.
        """
        if self.stage not in CANDIDATE_STAGES:
            raise ValueError(
                f"stage must be one of {list(CANDIDATE_STAGES)}{_GOT}{self.stage!r}."
            )
        for name in ("n_in", "n_out", "n_dropped", "n_failed", "n_skipped"):
            object.__setattr__(self, name, _as_count(getattr(self, name), name))
        reasons = {
            _checked_reason(reason): _as_count(number, f"reasons[{reason!r}]")
            for reason, number in self.reasons.items()
        }
        object.__setattr__(self, "reasons", _ReasonCounts(reasons))
        object.__setattr__(self, "notes", tuple(self.notes))

        removed = self.n_dropped + self.n_failed + self.n_skipped
        if self.n_in != self.n_out + removed:
            raise ValueError(
                f"stage {self.stage!r}: {self.n_in} rows in but {self.n_out} out, "
                f"{self.n_dropped} dropped, {self.n_failed} failed and "
                f"{self.n_skipped} skipped."
            )
        if sum(reasons.values()) != removed:
            raise ValueError(
                f"stage {self.stage!r}: the reasons {reasons} add up to "
                f"{sum(reasons.values())}, but {removed} rows were removed."
            )


def _checked_reason(reason: object) -> str:
    """Return a reason code of the vocabulary, or raise.

    Raises:
        ValueError: If it is neither one of the documented codes nor a property
            window, which is written with the property prefix.
    """
    code = str(reason)
    if code in CANDIDATE_REASONS or code.startswith(CANDIDATE_PROPERTY_REASON_PREFIX):
        return code
    raise ValueError(
        f"reason must be one of {list(CANDIDATE_REASONS)} or start with "
        f"{CANDIDATE_PROPERTY_REASON_PREFIX!r}{_GOT}{code!r}."
    )


def _as_count(value: object, name: str) -> int:
    """Return ``value`` as an ``int``, or raise if it is not a count.

    Raises:
        ValueError: If ``value`` is a boolean, not a whole number, or negative.
    """
    if isinstance(value, bool) or not isinstance(value, int | np.integer):
        raise ValueError(f"{name} must be a whole number, got {value!r}.")
    if value < 0:
        raise ValueError(f"{name} must not be negative, got {value}.")
    return int(value)


@dataclass(frozen=True, eq=False)
class AssemblyResult:
    """The outcome of assembling candidates.

    Attributes:
        candidates: The chosen candidates, one row per distinct structure, with
            the columns of
            :data:`~deeporigin.utils.constants.CANDIDATE_TABLE_DTYPES`, sorted
            by ``dock_order``.
        dropped: Every row that was removed and listed, with the columns
            ``smiles``, ``source``, ``stage``, ``reason`` and ``detail`` (all of
            ``object`` dtype; ``detail`` is free text and empty when the reason
            says it all). Rows merged into a surviving row of the same
            structure are counted in the stage but not listed here: their
            origin stays visible in ``duplicate_count`` and ``sources``.
        stages: The stage counts, one per stage that ran.
    """

    candidates: pd.DataFrame
    dropped: pd.DataFrame
    stages: tuple[StageCount, ...]


# -- empty frames and column conversion ---------------------------------------


def _empty_frame(columns: Iterable[str]) -> pd.DataFrame:
    """Return a frame with no rows and the table dtype of every column."""
    return pd.DataFrame(
        {column: pd.Series(dtype=CANDIDATE_TABLE_DTYPES[column]) for column in columns}
    )


def _empty_dropped() -> pd.DataFrame:
    """Return the dropped-rows frame with no rows."""
    return pd.DataFrame({c: pd.Series(dtype=object) for c in _DROPPED_COLUMNS})


def _missing_column(size: int, dtype: str) -> pd.Series:
    """Return a column of ``size`` missing values of a table dtype."""
    if dtype == "object":
        return pd.Series([None] * size, dtype=object)
    if dtype == _FLOAT64:
        return pd.Series(np.full(size, np.nan), dtype=_FLOAT64)
    return pd.Series([pd.NA] * size, dtype=dtype)


def _column(frame: pd.DataFrame, name: str) -> pd.Series:
    """Return one column of ``frame`` with a fresh index.

    Raises:
        ValueError: If the label is repeated, so there is no single column.
    """
    column = frame[name]
    if isinstance(column, pd.DataFrame):
        raise _column_error(name, "appears more than once.")
    return column.reset_index(drop=True)


def _column_error(name: str, problem: str) -> ValueError:
    """Build the error for a column that cannot be used.

    Args:
        name: The column's label.
        problem: What is wrong with it.

    Returns:
        The error to raise.
    """
    return ValueError(f"column {name!r} {problem}")


def _hit_error(hit_smiles: str, problem: str) -> ValueError:
    """Build the error for a hit structure that cannot be used.

    Args:
        hit_smiles: The hit as it was given.
        problem: What is wrong with it.

    Returns:
        The error to raise.
    """
    return ValueError(f"the hit {hit_smiles!r} {problem}")


def _parse_flag(value: object, name: str) -> object:
    """Read one cell of a true/false column; a blank cell is missing.

    Raises:
        ValueError: If the cell is neither true, false nor blank.
    """
    if pd.api.types.is_scalar(value) and pd.isna(value):
        return pd.NA
    if isinstance(value, bool | np.bool_):
        return bool(value)
    text = str(value).strip().lower()
    if not text:
        return pd.NA
    if text in _TRUE_TEXT:
        return True
    if text in _FALSE_TEXT:
        return False
    raise _column_error(name, f"holds {value!r}, which is not true or false.")


def _convert(series: pd.Series, dtype: str, name: str) -> pd.Series:
    """Convert a column to a table dtype.

    A text column takes what the source wrote as text, because the table says
    its text columns hold text and callers read them that way.

    Raises:
        ValueError: If a value cannot be represented in that dtype.
    """
    if dtype == "object":
        return series.map(_text_or_missing).astype(object)
    if dtype == "boolean":
        values = [_parse_flag(value, name) for value in series]
        return pd.Series(pd.array(values, dtype="boolean"))
    try:
        return pd.to_numeric(series, errors="raise").astype(dtype)
    except (ValueError, TypeError, OverflowError) as error:
        raise _column_error(
            name, f"must hold numbers that fit {dtype}: {error}"
        ) from error


def _text_or_missing(value: object) -> object:
    """Return ``value`` as text, or keep it missing."""
    if pd.api.types.is_scalar(value) and pd.isna(value):
        return value
    return str(value)


def _require_text(value: object, name: str) -> str:
    """Return ``value`` if it is a non-empty string.

    Raises:
        ValueError: If it is not.
    """
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}.")
    return value


def _require_frame(frame: object, name: str) -> pd.DataFrame:
    """Return ``frame`` if it is a DataFrame.

    Raises:
        TypeError: If it is not.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame, got {type(frame)}.")
    return frame


def _require_smiles_column(frame: pd.DataFrame) -> None:
    """Raise if a frame with rows has no structure column.

    Raises:
        KeyError: Naming the columns the frame does have.
    """
    if _SMILES not in frame.columns:
        present = list(frame.columns) or "no columns"
        raise KeyError(
            f"The results have no column {_SMILES!r}. Present: {present}. "
            f"Their structure column must be named {_SMILES!r}."
        )


def _adapt(
    frame: pd.DataFrame,
    columns: Mapping[str, str],
    constants: Mapping[str, object],
) -> pd.DataFrame:
    """Build the adapter columns from a result frame.

    Args:
        frame: The tool's results, with rows.
        columns: Result column name to candidate column name; a result column
            that is absent gives a missing column.
        constants: Candidate column to the one value every row gets.

    Returns:
        A frame with every adapter column, in table order and table dtypes.
    """
    size = len(frame)
    by_target = {target: source for source, target in columns.items()}
    built: dict[str, pd.Series] = {}
    for name in _ADAPTER_COLUMNS:
        dtype = CANDIDATE_TABLE_DTYPES[name]
        if name in constants:
            built[name] = pd.Series([constants[name]] * size, dtype=object).astype(
                dtype
            )
        elif by_target.get(name) in frame.columns:
            built[name] = _convert(_column(frame, by_target[name]), dtype, name)
        else:
            built[name] = _missing_column(size, dtype)
    return pd.DataFrame(built)


def search_hits_to_candidates(
    hits: pd.DataFrame, *, mode: str, parent_smiles: str
) -> pd.DataFrame:
    """Turn ligand search results into rows of the common candidate table.

    Vendor property columns are renamed to the common names
    (``vendor_molecular_weight`` becomes ``molecular_weight``, ``vendor_logp``
    ``logp``, ``vendor_tpsa`` ``tpsa``, ``hbd`` ``hbond_donor_count``, ``hba``
    ``hbond_acceptor_count``, ``rotatable_bonds`` ``rotatable_bond_count``),
    ``score`` becomes ``source_score`` and ``row_id`` becomes ``source_row_id``.
    ``heavy_atoms``, ``library`` and ``score_is_lower_bound`` are kept. Columns
    of the search results that are not part of the table (the InChIKey, vendor
    names, catalogue identifiers, prices, result types, ...) are not carried.

    The rows are marked ``source`` ``search:<mode>`` (lower case), ``origin``
    ``search``, ``search_mode`` ``mode`` and ``site`` ``search``, and carry the
    ``parent_smiles`` given. Properties are ``float64``, ``heavy_atoms`` and
    ``source_row_id`` are ``Int64`` and ``score_is_lower_bound`` is the nullable
    ``boolean`` type (the text ``True`` and ``False`` is accepted; a blank cell is
    missing). Row order is kept and no row is removed, whatever its structure;
    assembling decides what is usable.

    Args:
        hits: Results of one search, as read from its results file.
        mode: The search mode that produced them, for example ``"ECFP4"``.
        parent_smiles: The structure that was searched for.

    Returns:
        A frame with the adapter columns of the candidate table. A frame with no
        rows, even one without columns, gives an empty frame with the same
        columns and dtypes.

    Raises:
        TypeError: If ``hits`` is not a DataFrame.
        ValueError: If ``mode`` or ``parent_smiles`` is empty, a column holds
            values that do not fit its type, or a column label is repeated.
        KeyError: If there are rows but no ``smiles`` column; the message names
            the columns that are present.
    """
    _require_text(mode, "mode")
    _require_text(parent_smiles, _PARENT_SMILES)
    hits = _require_frame(hits, "hits")
    if hits.empty:
        return _empty_frame(_ADAPTER_COLUMNS)
    _require_smiles_column(hits)
    constants = {
        _SOURCE: f"{_SEARCH_PREFIX}{mode.lower()}",
        _ORIGIN: _ORIGIN_SEARCH,
        _SEARCH_MODE: mode,
        _SITE: CANDIDATE_SITE_SEARCH_LABEL,
        _PARENT_SMILES: parent_smiles,
    }
    return _adapt(hits, {_SMILES: _SMILES, **_SEARCH_COLUMNS}, constants)


def enumeration_to_candidates(
    rows: pd.DataFrame, *, site: str, parent_smiles: str
) -> pd.DataFrame:
    """Turn the results of one enumeration into rows of the common candidate table.

    Keeps ``smiles``, ``parent_smiles`` (a missing cell takes the argument),
    ``parent_ligand_id``, ``replace_ix`` (as text), the six descriptor columns
    and ``row_id``, which becomes ``source_row_id``. The rows are marked
    ``source`` ``enum:<site>``, ``origin`` ``enumeration``, ``library``
    ``enumerator`` and ``site`` ``site``; ``search_mode``, ``source_score``,
    ``score_is_lower_bound`` and ``heavy_atoms`` are missing. ``formal_charge``
    and every other column are ignored. An empty cell is NaN.

    ``row_id`` restarts in every enumeration, so two sites both have a row 1:
    it is kept for tracing a row back to its execution and is never used to tell
    rows apart. Row order is kept and no row is removed.

    Args:
        rows: Results of one enumeration, as read from its results file.
        site: Label of the position that was enumerated, for example ``"s1"``.
        parent_smiles: The structure that was enumerated, used where the results
            do not name it.

    Returns:
        A frame with the adapter columns of the candidate table. A frame with no
        rows, even one without columns, gives an empty frame with the same
        columns and dtypes.

    Raises:
        TypeError: If ``rows`` is not a DataFrame.
        ValueError: If ``site`` or ``parent_smiles`` is empty, a column holds
            values that do not fit its type, or a column label is repeated.
        KeyError: If there are rows but no ``smiles`` column; the message names
            the columns that are present.
    """
    _require_text(site, "site")
    _require_text(parent_smiles, _PARENT_SMILES)
    rows = _require_frame(rows, "rows")
    if rows.empty:
        return _empty_frame(_ADAPTER_COLUMNS)
    _require_smiles_column(rows)
    constants = {
        _SOURCE: f"{_ENUMERATION_PREFIX}{site}",
        _ORIGIN: _ORIGIN_ENUMERATION,
        _LIBRARY: _ENUMERATOR_LIBRARY,
        _SITE: site,
    }
    adapted = _adapt(rows, {_SMILES: _SMILES, **_ENUMERATION_COLUMNS}, constants)
    adapted[_PARENT_SMILES] = _fill_parent(adapted[_PARENT_SMILES], parent_smiles)
    return adapted


def _fill_parent(column: pd.Series, parent_smiles: str) -> pd.Series:
    """Replace missing or blank parent structures with the one given."""
    return column.map(
        lambda value: (
            value if isinstance(value, str) and value.strip() else parent_smiles
        )
    ).astype(object)


# -- attachment sites ----------------------------------------------------------


def attachment_sites(
    hit_smiles: str,
    core: str,
    *,
    core_format: str = _FORMAT_SMARTS,
    allow_multiple_matches: bool = False,
) -> dict[str, tuple[int, ...]]:
    """Find the substituents of a hit outside a core, as atom index groups.

    An enumeration addresses atoms by their RDKit index in the exact string it
    is sent, so the hit is parsed as written, without normalising or
    canonicalising it, and the indices returned are in that numbering. Send the
    same string to the enumeration.

    The core is first checked by decomposing the hit against it, so the same
    rules apply as for :func:`~deeporigin.drug_discovery.rgroup_decomposition.decompose_rgroups`
    (attachment labels, a core that must be found). That check is made on the
    standardised structure the candidates are kept in, in which a sulfoxide
    written ``S=O`` reads ``[S+][O-]`` and a charged group is neutralised. A
    SMILES core is tried there as written and in its own standardised spelling;
    a SMARTS core is tried as written only, so it uses ``~`` for the bond of such
    a group. The core must also match the hit as written, so a sulfoxide is
    written the same way in the hit and in the core. The core is then matched
    against the hit with its attachment points removed: they mark open
    positions, so they must not have to match an atom, and a wildcard would
    otherwise match atoms of a neighbouring group. Atoms of the hit that are not
    in the matched core and are connected to each other form a substituent, and
    a substituent that touches the core is one site. Sites are labelled ``s1``,
    ``s2``, ... in order of the lowest atom index in them. A position where the
    core carries only a hydrogen is not a site, and neither is a group of
    hydrogen atoms.

    A group bonded to the core at more than one atom, such as a fused ring or a
    bridge, is one site like any other and its atoms are returned together; the
    decomposition reports such a group in the same way. Replacing it opens the
    ring it closes, so an enumeration grown at that site answers with a
    different kind of product than at a site held by a single bond. Leave the
    site out of the enumeration if that is not wanted.

    Args:
        hit_smiles: The hit, a single component, as it will be sent.
        core: The part of the hit to keep, as SMARTS or SMILES, with attachment
            points written ``[*:1]``, ``[*:2]``, ... or no attachment points.
        core_format: ``"smarts"`` or ``"smiles"``.
        allow_multiple_matches: Accept a core that matches the hit in several
            different places, and use the first match RDKit returns.

    Returns:
        Site label to the sorted atom indices of the substituent.

    Raises:
        ValueError: If the hit cannot be parsed or has more than one component,
            the core is not valid or does not match the hit, the match is
            ambiguous and ``allow_multiple_matches`` is not set, or the hit has no
            substituent outside the core.
    """
    mol = _parse_single_component(hit_smiles)
    query = _checked_core_query(hit_smiles, core, core_format, allow_multiple_matches)
    matched = _choose_match(mol, query, allow_multiple_matches)
    sites = _substituent_sites(mol, matched)
    if not sites:
        raise ValueError("the hit has no substituents outside the core")
    return sites


def _parse_single_component(hit_smiles: str) -> Chem.Mol:
    """Parse the hit exactly as written.

    Raises:
        ValueError: If it cannot be parsed or has more than one component.
    """
    _require_text(hit_smiles, "hit_smiles")
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(hit_smiles)
    if mol is None:
        raise _hit_error(hit_smiles, "could not be parsed")
    if "." in hit_smiles or len(Chem.GetMolFrags(mol)) > 1:
        raise ValueError("the hit must be a single component")
    return mol


def _checked_core_format(core_format: str) -> None:
    """Raise unless the core is written in one of the formats that can be read.

    Raises:
        ValueError: If the format is not one of them.
    """
    if core_format not in _CORE_FORMATS:
        raise ValueError(
            f"core_format must be one of {_CORE_FORMATS}{_GOT}{core_format!r}."
        )


def _core_query(core: str, core_format: str) -> Chem.Mol:
    """Check a core and remove its attachment points, leaving the atoms to match.

    The core goes through the same checks as a decomposition applies to it, so
    that a core which cannot be decomposed with is refused here too instead of
    being reduced to something that matches more than it says.

    Raises:
        ValueError: If the format is unknown, the core cannot be parsed or
            used, or nothing is left once the attachment points are removed.
    """
    _checked_core_format(core_format)
    _require_text(core, "core")
    reduced = _core_without_attachments(_checked_core(core, core_format))
    if reduced is None:
        raise ValueError(
            f"the core {core!r} has no atoms besides its attachment points"
        )
    return reduced[0]


def _checked_core_query(
    hit_smiles: str, core: str, core_format: str, allow_multiple_matches: bool
) -> Chem.Mol:
    """Check the core against the hit with the decomposition rules, then parse it.

    Raises:
        ValueError: If the core is not valid or the decomposition of the hit
            does not succeed.
    """
    query = _core_query(core, core_format)
    key = normalize_structure(hit_smiles)
    if key is None:
        raise _hit_error(hit_smiles, "cannot be normalized to check the core")
    # Whatever follows a space is an extension block, which the decomposition refuses.
    frame = pd.DataFrame({_SMILES: [key.split(" ", 1)[0]]})
    standard = _standard_core(core, core_format, query)
    spellings = [core] if standard is None else [core, standard[0]]
    for spelling in spellings:
        result = decompose_rgroups(
            frame,
            core=spelling,
            core_format=core_format,
            allow_multiple_matches=allow_multiple_matches,
        )
        status = result[STATUS_COLUMN].iloc[0]
        if status != "no_core_match":
            break
    if status != "ok":
        problem = _core_problem(status, result[REASON_COLUMN].iloc[0])
        raise (_AmbiguousCore if status == "ambiguous" else ValueError)(problem)
    return query


class _AmbiguousCore(ValueError):
    """The core matches the hit in more than one place, so its position is ambiguous.

    A caller that has no ``allow_multiple_matches`` argument of its own catches it
    to word the advice its own way.
    """


def _core_problem(status: str, reason: object) -> str:
    """Explain why the decomposition of the hit against the core failed."""
    if status == "no_core_match":
        return _NO_CORE_MATCH
    if status == "ambiguous":
        return (
            "the core matches the hit in more than one place, so its position is "
            "ambiguous; make the core more specific, or pass "
            "allow_multiple_matches=True to use the first match"
        )
    return f"the core cannot be used with the hit ({status}): {reason}"


def _choose_match(
    mol: Chem.Mol, query: Chem.Mol, allow_multiple_matches: bool
) -> tuple[int, ...]:
    """Return the atoms of the core in the hit.

    Raises:
        ValueError: If the core does not match, or matches in several places
            and that is not allowed.
    """
    matches = mol.GetSubstructMatches(query, uniquify=True)
    if not matches:
        raise ValueError(_NO_CORE_MATCH)
    if len(matches) > 1 and not allow_multiple_matches:
        raise _AmbiguousCore(
            f"the core matches the hit in {len(matches)} different places, so its "
            "position is ambiguous; make the core more specific, or pass "
            "allow_multiple_matches=True to use the first match"
        )
    return matches[0]


def _grow_component(mol: Chem.Mol, start: int, seen: set[int]) -> list[int]:
    """Return the atoms connected to ``start`` that are not in ``seen``, and mark them seen."""
    seen.add(start)
    component = [start]
    position = 0
    while position < len(component):
        for neighbour in mol.GetAtomWithIdx(component[position]).GetNeighbors():
            index = neighbour.GetIdx()
            if index not in seen:
                seen.add(index)
                component.append(index)
        position += 1
    return component


def _is_substituent(mol: Chem.Mol, component: list[int], core: set[int]) -> bool:
    """Tell whether a group of atoms touches the core and is not only hydrogen."""
    atoms = [mol.GetAtomWithIdx(index) for index in component]
    if all(atom.GetAtomicNum() == 1 for atom in atoms):
        return False
    return any(
        neighbour.GetIdx() in core
        for atom in atoms
        for neighbour in atom.GetNeighbors()
    )


def _substituent_sites(
    mol: Chem.Mol, core_atoms: Iterable[int]
) -> dict[str, tuple[int, ...]]:
    """Group the atoms outside the core into sites, labelled by lowest atom index."""
    core = set(core_atoms)
    seen = set(core)
    components = []
    for start in range(mol.GetNumAtoms()):
        if start in seen:
            continue
        component = _grow_component(mol, start, seen)
        if _is_substituent(mol, component, core):
            components.append(sorted(component))
    components.sort(key=lambda atoms: atoms[0])
    return {f"s{number}": tuple(atoms) for number, atoms in enumerate(components, 1)}


# -- assembling ----------------------------------------------------------------


@dataclass(frozen=True)
class _Request:
    """The arguments of one assembly, once validated."""

    sources: Mapping[str, pd.DataFrame]
    hit_key: str
    budget: int
    run_prefix: str
    seed: int
    shares: Mapping[str, float] | None
    filters: tuple[PropertyFilter, ...]
    core_queries: tuple[Chem.Mol, ...]
    core_scope: str
    exclude: tuple[str, ...]


@dataclass
class _Ledger:
    """Counts, lists and notes of the rows removed while assembling."""

    counts: dict[str, int] = field(default_factory=dict)
    listed: list[pd.DataFrame] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def count(self, reason: str, number: int) -> None:
        """Count ``number`` rows removed for ``reason``, without listing them."""
        if number > 0:
            self.counts[reason] = self.counts.get(reason, 0) + int(number)

    def drop(
        self,
        frame: pd.DataFrame,
        mask: Sequence[bool],
        reason: str | Sequence[str],
        detail: str | Sequence[str] = "",
    ) -> pd.DataFrame:
        """Remove the rows flagged in ``mask``, list them and count them.

        Args:
            frame: Rows with a ``smiles`` and a ``source`` column.
            mask: True for each row to remove.
            reason: The reason code, or one code per removed row.
            detail: Free text, or one text per removed row.

        Returns:
            The rows that were not removed, with a fresh index.
        """
        flags = np.asarray(mask, dtype=bool)
        removed = int(flags.sum())
        if not removed:
            return frame
        reasons = _per_row(reason, removed)
        details = _per_row(detail, removed)
        gone = frame.loc[flags]
        self.listed.append(
            pd.DataFrame(
                {
                    _SMILES: gone[_SMILES].to_numpy(dtype=object),
                    _SOURCE: gone[_SOURCE].to_numpy(dtype=object),
                    "stage": [_STAGE_ASSEMBLE] * removed,
                    "reason": reasons,
                    "detail": details,
                },
                dtype=object,
            )
        )
        for item in reasons:
            self.count(item, 1)
        return frame.loc[~flags].reset_index(drop=True)

    def dropped(self) -> pd.DataFrame:
        """Return every listed row as one frame."""
        if not self.listed:
            return _empty_dropped()
        return pd.concat(self.listed, ignore_index=True).astype(object)


def _per_row(value: str | Sequence[str], size: int) -> list[str]:
    """Return one value per row, repeating a single text."""
    if isinstance(value, str):
        return [value] * size
    values = list(value)
    if len(values) != size:
        raise ValueError(f"expected {size} values, got {len(values)}.")
    return values


def assemble_candidates(
    sources: Mapping[str, pd.DataFrame],
    *,
    hit_smiles: str,
    budget: int,
    run_id: str,
    seed: int = 0,
    shares: Mapping[str, float] | None = None,
    property_filters: Sequence[PropertyFilter] | None = None,
    fixed_core: str | None = None,
    fixed_core_format: str = _FORMAT_SMARTS,
    fixed_core_scope: str = _SCOPE_ENUMERATION,
    exclude: Iterable[str] | None = None,
) -> AssemblyResult:
    """Merge candidate tables and cut them to a budget, counting every row removed.

    The steps, in order, each logged at INFO level with its row counts and time
    (collapsing duplicates dominates: about 3 ms per row, because every
    structure is normalised):

    1. The tables are merged in sorted label order and sorted again by
       ``source``, ``smiles`` and ``source_row_id`` (missing ids last), then by
       the remaining columns of the table as text, so the row that survives a
       tie, and with it the selection, does not depend on the order of the
       mapping or of the rows. The label of each entry of
       ``sources`` is written to the ``source`` column, replacing any value
       there; columns that are not part of the table are not carried.
    2. Rows are keyed on their normalised structure (``structure_key``). Rows
       whose structure is missing, cannot be parsed, is too large or has no
       carbon atom are removed (``unparsable_structure``); rows of the same
       structure are collapsed into one (``duplicate``: counted, not listed),
       keeping the best native score and,
       on a tie, the first row. ``duplicate_count`` and ``sources`` record what
       collapsed. Native scores are compared as the sources wrote them, so a
       structure two libraries or two search modes returned keeps the row with
       the larger number even though the two scales are not the same, and the
       property values of that row are the ones the windows below see, unless
       step 7 recomputes them.
    3. A structure whose key still carries a SMILES extension block is removed
       (``unsupported_notation``): stripping the block would change what the
       structure means. Keying a row already drops the blocks that say nothing
       about the compound (coordinates, atom labels and values, absolute stereo
       and double-bond configurations), so in practice this removes the rows
       that carry enhanced stereo, a racemate or a relative configuration,
       which no tool downstream reads.
    4. ``origin`` and ``site`` are recomputed from ``sources``: ``origin`` is
       ``search`` if any source label starts with ``search:`` and ``enumeration``
       otherwise; ``site`` is the lexicographically first label of the form
       ``enum:<site>`` (so ``s10`` comes before ``s2``), or ``search`` if there
       is none. ``source`` stays the label of the surviving row.
    5. ``similarity`` is the Tanimoto similarity of each ``structure_key`` to the
       hit's normalised structure (Morgan fingerprints), computed for every row.
    6. The hit and the structures in ``exclude`` are removed
       (``excluded_known``), each matched on its normalised structure.
    7. Descriptors that a row lacks are computed with RDKit from its
       ``structure_key``. A value the source supplied is kept, unless the key
       differs from RDKit's canonical SMILES of the structure the source sent
       (a salt or solvent component removed, a charge neutralised, atom maps
       dropped): the supplied value is then taken to be about a structure that
       is not the one proposed, so every descriptor of that row is computed
       from the key instead.
    8. Property windows are applied. A row that fails one is removed under the
       first window it fails, in the order of the windows
       (``property:<window>``), and ``detail`` lists every window it fails; a
       missing value is ``missing_property``. The stage notes give the number of
       rows that fail each window when rows fail several.
    9. With ``fixed_core``, the rows in scope must contain it
       (``fixed_core_lost``). The core is matched without its attachment points,
       so a position the core writes as an attachment point may carry anything,
       a hydrogen included. The rows hold their standardised structure, in which
       a sulfoxide written ``S=O`` reads ``[S+][O-]`` and a charged group is
       neutralised, so a SMILES core is matched as written and in its own
       standardised spelling, and a row that contains it in either is kept. A
       SMARTS core is matched as written: use ``~`` for the bond of such a group.
    10. ``select_batch`` cuts the rows to ``budget`` on ``similarity``
        (``below_budget`` for the rest) and records in ``selected_by`` which
        share took each row: ``score`` takes the most similar rows,
        ``diversity`` spreads its picks over the structures already chosen, and
        ``coverage`` takes rows from each value of ``site`` in turn so that
        every enumeration site is represented. Coverage groups on that label
        and not on a decomposition of the pool, and every row that no
        enumeration produced carries the one label ``search``, so in a pool of
        library hits alone the coverage share is filled from a single group and
        comes down to the next most similar rows, still labelled ``coverage``.
    11. ``candidate_id`` is ``<first 8 characters of run_id>-<ordinal>``, the
        ordinal being the 1-based position of the ``structure_key`` among the
        selected ones in sorted order, and ``dock_order`` is the priority in
        which to dock: ``selected_by`` ``score`` or ``all`` first, then
        ``diversity``, ``coverage`` and ``fill``, then higher ``similarity``,
        then ``candidate_id``. An id is a readable name for a row of the table
        it comes with, and nothing more: because the ordinal is a position
        among the chosen structures, a pool that differs by one row renumbers
        the rows after it, and two run ids that begin with the same 8
        characters give the same ids. What identifies a candidate between two
        assemblies, or against anything built from an earlier one, is its
        ``structure_key``.

    The result is the same for the same sources, hit, budget and shares,
    whatever the order of the rows and of the entries of ``sources``, and
    whatever the seed. The single
    :class:`StageCount` has ``n_in`` equal to the total number of source rows.

    Args:
        sources: Candidate tables by source label, such as ``"search:ecfp4"`` or
            ``"enum:s1"`` (see :func:`search_hits_to_candidates` and
            :func:`enumeration_to_candidates`). Every table with rows needs a
            ``smiles`` column. Only the two prefixes mark a search or a site: a
            label that starts with neither is treated as an enumeration source
            with the site ``search``, so ``fixed_core`` applies to its rows.
        hit_smiles: The hit the candidates are compared with.
        budget: Most candidates to return, at least 1.
        run_id: Identifier of the run, 8 to 64 characters of letters, digits and
            hyphens, the first 8 of them letters or digits. Only those first 8
            characters are carried into the candidate ids, so two runs whose
            ids differ only after them write the same ids; a uuid4, or any
            identifier that differs from the start, keeps them apart.
        seed: Seed of the selection, from 0 to ``CANDIDATE_MAX_SEED``. It is
            passed to the batch selection so that a resume repeats the same
            call, but it cannot change which candidates come back: the
            diversity pick starts from the most similar row and is then
            determined, and the other shares are ordered by similarity. Pass a
            different budget or different shares to get a different set.
        shares: Split of the budget between ``score``, ``diversity`` and
            ``coverage``; ``None`` gives 0.5, 0.3 and 0.2.
        property_filters: Property windows; ``None`` gives
            :data:`DEFAULT_PROPERTY_FILTERS` and an empty sequence applies none.
        fixed_core: A core every row in scope must contain, or ``None`` for no
            such filter. It is one connected substructure: a core written as
            several disconnected fragments is refused, so one call locks one
            part. It is checked exactly as a decomposition checks a core, and a
            SMILES core is matched as written and in its standardised spelling
            (see step 9).
        fixed_core_format: ``"smarts"`` or ``"smiles"``. It is checked even
            when there is no core, so a misspelling is reported.
        fixed_core_scope: ``"enumeration"``, the default, applies the core to
            rows whose ``origin`` is ``enumeration``, because a search hit is
            similar to the hit but is not built on the core; a library hit that
            does not contain the core is therefore still proposed, and docked.
            ``"all"`` applies the core to every row, so that nothing without it
            is proposed.
        exclude: Structures never to propose, besides the hit itself, as
            SMILES strings. An entry that cannot be read is refused, because
            ignoring it would leave the structure in the pool.

    Returns:
        The chosen candidates, the rows removed and listed, and the stage count.

    Raises:
        ValueError: If an argument is invalid. Nothing is computed before the
            arguments are checked.
        KeyError: If a source with rows has no ``smiles`` column.
        StageError: If no candidate is left. The message gives the number of
            rows removed for each reason.
    """
    budget = _checked_budget(budget)
    seed = _checked_seed(seed)
    checked_shares(budget, shares)
    hit_key = _checked_hit(hit_smiles)
    core_queries = _core_spellings(
        fixed_core,
        fixed_core_format,
        checked_core(fixed_core, fixed_core_format, fixed_core_scope),
    )
    run_prefix = _checked_run_id(run_id)
    request = _Request(
        sources=_checked_sources(sources),
        hit_key=hit_key,
        budget=budget,
        run_prefix=run_prefix,
        seed=seed,
        shares=None if shares is None else dict(shares),
        filters=checked_filters(property_filters),
        core_queries=core_queries,
        core_scope=fixed_core_scope,
        exclude=checked_exclude(exclude),
    )
    result = _assemble(request)
    if result.candidates.empty:
        raise _empty_pool_error(result.stages[0])
    return result


# -- validating ----------------------------------------------------------------


def checked_core(
    core: str | None, core_format: str, core_scope: str
) -> Chem.Mol | None:
    """Return the fixed core as a query without attachment points, or ``None``.

    Args:
        core: The fixed core as text, or ``None`` for no fixed core.
        core_format: How the core is written, ``"smarts"`` or ``"smiles"``.
        core_scope: Which candidates the core applies to.

    Returns:
        The core as a query molecule, or ``None`` when there is no core.

    Raises:
        ValueError: If the scope or the format is unknown, or the core cannot
            be used. The scope and the format are checked whether or not there
            is a core, so that a misspelled argument is reported rather than
            quietly left aside.
    """
    if core_scope not in (_SCOPE_ENUMERATION, _SCOPE_ALL):
        raise ValueError(
            f"fixed_core_scope must be {_SCOPE_ENUMERATION!r} or {_SCOPE_ALL!r}"
            f"{_GOT}{core_scope!r}."
        )
    _checked_core_format(core_format)
    return None if core is None else _core_query(core, core_format)


def _standard_core(
    core: str, core_format: str, query: Chem.Mol
) -> tuple[str, Chem.Mol] | None:
    """Return a SMILES core in the standardised spelling the candidates are kept in.

    The candidates hold a standardised structure, in which a sulfoxide written
    ``S=O`` reads ``[S+][O-]`` and a charged group is neutralised, so a core
    written the usual way would never match one. A core written as SMARTS is a
    query, which cannot be standardised, and has no such spelling.

    Args:
        core: The core as text.
        core_format: How the core is written, ``"smarts"`` or ``"smiles"``.
        query: The core as written, as a query without attachment points.

    Returns:
        The standardised text and its query without attachment points, or
        ``None`` for a SMARTS core, a core that cannot be standardised and one
        whose standardised spelling is the same pattern as the one written.
    """
    if core_format != _FORMAT_SMILES:
        return None
    standard = normalize_structure(core.strip(), require_carbon=False)
    if standard is None:
        return None
    text = standard.split(" ", 1)[0]
    try:
        standard_query = _core_query(text, core_format)
    except ValueError:
        return None
    if Chem.MolToSmarts(standard_query) == Chem.MolToSmarts(query):
        return None
    return text, standard_query


def _core_spellings(
    core: str | None, core_format: str, query: Chem.Mol | None
) -> tuple[Chem.Mol, ...]:
    """Return the queries, one of which a row has to match to contain the fixed core.

    Args:
        core: The fixed core as text, or ``None`` for no fixed core.
        core_format: How the core is written, ``"smarts"`` or ``"smiles"``.
        query: The core as written, as a query without attachment points, or
            ``None`` when there is no core.

    Returns:
        No query when there is no core; otherwise the one as written, followed by
        the standardised one when the core has a different one.
    """
    if query is None or core is None:
        return ()
    standard = _standard_core(core, core_format, query)
    return (query,) if standard is None else (query, standard[1])


def _checked_run_id(run_id: object) -> str:
    """Return the first characters of the run id, which prefix every candidate id.

    Raises:
        ValueError: If the run id does not have the required form.
    """
    if not isinstance(run_id, str) or not _RUN_ID.fullmatch(run_id):
        raise ValueError(
            "run_id must be 8 to 64 characters of letters, digits and hyphens, "
            f"the first 8 of them letters or digits, got {run_id!r}."
        )
    return run_id[:_RUN_PREFIX_LENGTH]


def _checked_budget(budget: object) -> int:
    """Return the budget as an ``int``.

    Raises:
        ValueError: If it is not a whole number of at least 1.
    """
    if isinstance(budget, bool) or not isinstance(budget, int | np.integer):
        raise ValueError(f"budget must be a whole number, got {budget!r}.")
    if budget < 1:
        raise ValueError(f"budget must be at least 1, got {budget}.")
    return int(budget)


def _checked_seed(seed: object) -> int:
    """Return the seed as an ``int``.

    Raises:
        ValueError: If it is not a whole number from 0 to ``CANDIDATE_MAX_SEED``.
    """
    if isinstance(seed, bool) or not isinstance(seed, int | np.integer):
        raise ValueError(f"seed must be a whole number, got {seed!r}.")
    if not 0 <= seed <= CANDIDATE_MAX_SEED:
        raise ValueError(f"seed must be from 0 to {CANDIDATE_MAX_SEED}{_GOT}{seed}.")
    return int(seed)


def checked_shares(budget: int, shares: Mapping[str, float] | None) -> None:
    """Check that the shares can split the budget.

    Args:
        budget: The number of candidates the pool is cut to.
        shares: The share of each selection strategy, or ``None`` for the default.

    Raises:
        ValueError: If they cannot.
    """
    if shares is None:
        return
    if not isinstance(shares, Mapping):
        raise ValueError(f"shares must be a mapping, got {type(shares)}.")
    unknown = sorted(
        str(name) for name in shares if name not in CANDIDATE_SELECTION_STRATEGIES
    )
    if unknown:
        raise ValueError(
            f"unknown strategies {unknown} in shares; allowed: "
            f"{list(CANDIDATE_SELECTION_STRATEGIES)}."
        )
    if any(
        isinstance(v, bool) or not isinstance(v, int | float | np.number)
        for v in shares.values()
    ):
        raise ValueError(f"shares must be numbers, got {dict(shares)}.")
    allocate_budget(budget, shares)


def _checked_hit(hit_smiles: object) -> str:
    """Return the normalised structure of the hit.

    Raises:
        ValueError: If the hit is not a structure that can be normalised.
    """
    if not isinstance(hit_smiles, str):
        raise ValueError(f"hit_smiles must be a SMILES string, got {hit_smiles!r}.")
    key = normalize_structure(hit_smiles)
    with rdBase.BlockLogs():
        readable = key is not None and Chem.MolFromSmiles(key) is not None
    if not readable:
        raise _hit_error(hit_smiles, "cannot be parsed")
    return key


def _checked_sources(sources: object) -> Mapping[str, pd.DataFrame]:
    """Return the sources if they are a non-empty mapping of label to DataFrame.

    Raises:
        ValueError: If they are not.
    """
    if not isinstance(sources, Mapping) or not sources:
        raise ValueError("sources must be a non-empty mapping of label to DataFrame.")
    for label, frame in sources.items():
        if not isinstance(label, str) or not label:
            raise ValueError(f"source labels must be non-empty strings, got {label!r}.")
        if not isinstance(frame, pd.DataFrame):
            raise ValueError(
                f"source {label!r} must be a DataFrame, got {type(frame)}."
            )
    return sources


def checked_filters(
    property_filters: Sequence[PropertyFilter] | None,
) -> tuple[PropertyFilter, ...]:
    """Return the windows to apply.

    Args:
        property_filters: The windows the caller gave, or ``None`` for the defaults.

    Returns:
        The windows, as a tuple.

    Raises:
        ValueError: If ``property_filters`` is a string, which would be read
            letter by letter (an empty one as no windows at all), or an entry is
            not a window on a numeric column of the table.
    """
    if property_filters is None:
        return DEFAULT_PROPERTY_FILTERS
    if isinstance(property_filters, (str, bytes)):
        raise ValueError(
            "property_filters must be an iterable of PropertyFilter, not one "
            f"string, got {_shown(property_filters)}."
        )
    filters = tuple(property_filters)
    for window in filters:
        if not isinstance(window, PropertyFilter):
            raise ValueError(
                f"property_filters must hold PropertyFilter, got {window!r}."
            )
        if window.column not in _FILTERABLE_COLUMNS:
            raise ValueError(
                f"a property window on {window.column!r} cannot be applied; "
                f"the columns that can be filtered are {list(_FILTERABLE_COLUMNS)}."
            )
    return filters


# How much of an unreadable entry the error shows: a structure is rarely longer,
# and a large string or object is cut instead of being echoed whole.
_ENTRY_SHOWN = 100
_ENTRY_REPR = reprlib.Repr()
_ENTRY_REPR.maxstring = _ENTRY_SHOWN
_ENTRY_REPR.maxother = _ENTRY_SHOWN


def _shown(entry: object) -> str:
    """Return how an entry is written in an error: its repr, cut to a short length."""
    text = _ENTRY_REPR.repr(entry)
    return text if len(text) <= _ENTRY_SHOWN else text[: _ENTRY_SHOWN - 3] + "..."


def checked_exclude(exclude: Iterable[str] | None) -> tuple[str, ...]:
    """Return the structures to exclude as a tuple, each one readable.

    An entry that cannot be read is refused rather than skipped: skipping it
    would leave the structure in the pool, so it would be registered and docked
    although the caller asked never to propose it.

    Args:
        exclude: The structures to leave out, or ``None``.

    Returns:
        The structures, as a tuple.

    Raises:
        ValueError: If ``exclude`` is a single string, which would be read
            letter by letter, or an entry is not a SMILES string that can be
            read; the message gives its position.
    """
    if exclude is None:
        return ()
    if isinstance(exclude, str):
        raise ValueError(
            "exclude must be an iterable of SMILES strings, not one string."
        )
    entries = tuple(exclude)
    for position, entry in enumerate(entries):
        if not isinstance(entry, str) or normalize_structure(entry) is None:
            raise ValueError(
                f"exclude[{position}] is not a structure that can be read, got "
                f"{_shown(entry)}. Every entry must be a SMILES string; pass the "
                "structure of an object such as a ligand, not the object."
            )
    return entries


# -- the steps -----------------------------------------------------------------


def _assemble(request: _Request) -> AssemblyResult:
    """Run every step and return the outcome, which has no candidates if none is left."""
    ledger = _Ledger()
    n_in = sum(len(frame) for frame in request.sources.values())
    frame = _merge_sorted(request.sources) if n_in else pd.DataFrame()
    pipeline: tuple[tuple[str, Callable[[pd.DataFrame], pd.DataFrame]], ...] = (
        ("collapse duplicates", partial(_collapse_duplicates, ledger=ledger)),
        ("drop extension notation", partial(_drop_notation, ledger=ledger)),
        ("recompute provenance", _recompute_provenance),
        (
            "similarity",
            partial(_add_similarity, hit_key=request.hit_key, ledger=ledger),
        ),
        ("exclusions", partial(_drop_excluded, request=request, ledger=ledger)),
        ("complete properties", _complete_properties),
        (
            "property filters",
            partial(_filter_properties, filters=request.filters, ledger=ledger),
        ),
        ("fixed core", partial(_filter_fixed_core, request=request, ledger=ledger)),
        ("cut to budget", partial(_cut_to_budget, request=request, ledger=ledger)),
    )
    for name, step in pipeline:
        if frame.empty:
            break
        frame = _timed(name, step, frame)
    candidates = _finalise(frame, request.run_prefix)
    stage = StageCount(
        stage=_STAGE_ASSEMBLE,
        n_in=n_in,
        n_out=len(candidates),
        n_dropped=sum(ledger.counts.values()),
        n_failed=0,
        n_skipped=0,
        reasons=dict(ledger.counts),
        notes=tuple(ledger.notes),
    )
    return AssemblyResult(candidates, ledger.dropped(), (stage,))


def _timed(
    name: str,
    step: Callable[[pd.DataFrame], pd.DataFrame],
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """Run one step and log how many rows went in and out and how long it took."""
    started = time.perf_counter()
    result = step(frame)
    logger.info(
        "assemble: %s: %d -> %d rows in %.2f s",
        name,
        len(frame),
        len(result),
        time.perf_counter() - started,
    )
    return result


def _merge_sorted(sources: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Merge the sources in sorted label order and sort the rows by a fixed key."""
    started = time.perf_counter()
    labelled = {}
    for label in sorted(sources):
        frame = sources[label].copy()
        frame[_SOURCE] = label
        labelled[label] = frame
    merged = merge_candidates(labelled, smiles_column=_SMILES)
    merged = _conform(merged)
    ordered = _fixed_order(merged)
    logger.info(
        "assemble: merge: %d rows from %d sources in %.2f s",
        len(ordered),
        len(labelled),
        time.perf_counter() - started,
    )
    return ordered


def _conform(merged: pd.DataFrame) -> pd.DataFrame:
    """Keep the adapter columns, adding missing ones and converting every dtype."""
    size = len(merged)
    columns: dict[str, pd.Series] = {}
    for name in _ADAPTER_COLUMNS:
        dtype = CANDIDATE_TABLE_DTYPES[name]
        if name in merged.columns:
            column = _convert(_column(merged, name), dtype, name)
        else:
            column = _missing_column(size, dtype)
        columns[name] = column
    return pd.DataFrame(columns)


def _fixed_order(frame: pd.DataFrame) -> pd.DataFrame:
    """Sort by source, structure text and source row id, missing ids last.

    Rows that tie on those three are then ordered by the rest of the columns
    the table carries, written as text, so that two rows of one source with the
    same structure and no row id are still put in the same order whatever order
    they arrived in. Only rows that are equal in every carried column fall back
    to the position they arrived in, and those are interchangeable.
    """
    rest = [
        name
        for name in _ADAPTER_COLUMNS
        if name not in (_SOURCE, _SMILES, _SOURCE_ROW_ID)
    ]
    keys = pd.DataFrame(
        {
            _SOURCE: frame[_SOURCE].astype(str),
            _SMILES: frame[_SMILES].map(lambda v: v if isinstance(v, str) else ""),
            "row": frame[_SOURCE_ROW_ID],
            **{name: frame[name].astype(str) for name in rest},
            "position": np.arange(len(frame)),
        }
    )
    order = keys.sort_values(
        [_SOURCE, _SMILES, "row", *rest, "position"], na_position="last"
    ).index
    return frame.loc[order].reset_index(drop=True)


# The filters of the warnings module belong to the whole process. A context
# manager that changes them puts back the filters that its own thread saw when it
# entered, so when the regions of two threads overlap without one lying inside the
# other (the thread that entered first also leaves first), the thread that leaves
# last puts back a list that still holds the ignore rule of the first, and the
# rule stays for good. One thread at a time enters the regions below.
_QUIET_HELPERS = threading.RLock()


def _collapse_duplicates(frame: pd.DataFrame, *, ledger: _Ledger) -> pd.DataFrame:
    """Key rows on their normalised structure, list the unusable ones and merge the rest."""
    with _QUIET_HELPERS, warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        keyed = deduplicate(
            frame,
            smiles_column=_SMILES,
            score_column=_SOURCE_SCORE,
            higher_is_better=True,
            drop_unparsable=False,
        )
    unusable = keyed[CANDIDATE_STRUCTURE_KEY_COLUMN].isna().to_numpy()
    usable_rows_in = len(frame) - int(unusable.sum())
    kept = ledger.drop(keyed, unusable, CANDIDATE_REASON_UNPARSABLE_STRUCTURE)
    ledger.count(CANDIDATE_REASON_DUPLICATE, usable_rows_in - len(kept))
    return kept


def _drop_notation(frame: pd.DataFrame, *, ledger: _Ledger) -> pd.DataFrame:
    """Remove structures whose key still has a SMILES extension block.

    Keying a row strips the blocks that do not change the compound, so what is
    left here is enhanced stereo: a racemate or a relative configuration.
    """
    flagged = frame[CANDIDATE_STRUCTURE_KEY_COLUMN].map(
        lambda key: CANDIDATE_NOTATION_MARKER in key
    )
    return ledger.drop(
        frame, flagged, CANDIDATE_REASON_UNSUPPORTED_NOTATION, _NOTATION_DETAIL
    )


def _origin_of(labels: Sequence[str]) -> str:
    """Return ``search`` if any source label is a search, else ``enumeration``."""
    if any(label.startswith(_SEARCH_PREFIX) for label in labels):
        return _ORIGIN_SEARCH
    return _ORIGIN_ENUMERATION


def _site_of(labels: Sequence[str]) -> str:
    """Return the lexicographically first enumeration site, or the search label."""
    sites = sorted(
        label[len(_ENUMERATION_PREFIX) :]
        for label in labels
        if label.startswith(_ENUMERATION_PREFIX)
    )
    return sites[0] if sites else CANDIDATE_SITE_SEARCH_LABEL


def _recompute_provenance(frame: pd.DataFrame) -> pd.DataFrame:
    """Set ``origin`` and ``site`` from every source a structure was seen in."""
    labels = frame[CANDIDATE_SOURCES_COLUMN]
    out = frame.copy()
    out[_ORIGIN] = pd.Series(
        [_origin_of(each) for each in labels], index=out.index, dtype=object
    )
    out[_SITE] = pd.Series(
        [_site_of(each) for each in labels], index=out.index, dtype=object
    )
    return out


def _fingerprinter() -> Any:
    """Return the Morgan fingerprint generator used for similarity."""
    return rdFingerprintGenerator.GetMorganGenerator(
        radius=CANDIDATE_MORGAN_RADIUS, fpSize=CANDIDATE_MORGAN_BITS
    )


def _hit_similarity(hit_key: str, mols: Sequence[Chem.Mol]) -> np.ndarray:
    """Return the Tanimoto similarity of each molecule to the hit's structure."""
    generator = _fingerprinter()
    with rdBase.BlockLogs():
        hit = Chem.MolFromSmiles(hit_key)
    fingerprints = [generator.GetFingerprint(mol) for mol in mols]
    scores = DataStructs.BulkTanimotoSimilarity(
        generator.GetFingerprint(hit), fingerprints
    )
    return np.asarray(scores, dtype=_FLOAT64)


def _add_similarity(
    frame: pd.DataFrame, *, hit_key: str, ledger: _Ledger
) -> pd.DataFrame:
    """Parse each key once and add its similarity to the hit.

    A key that RDKit cannot read back is removed as unparsable.
    """
    with rdBase.BlockLogs():
        mols = [
            Chem.MolFromSmiles(key) for key in frame[CANDIDATE_STRUCTURE_KEY_COLUMN]
        ]
    out = frame.copy()
    out[_MOL] = pd.Series(mols, index=out.index, dtype=object)
    unreadable = np.array([mol is None for mol in mols], dtype=bool)
    out = ledger.drop(
        out, unreadable, CANDIDATE_REASON_UNPARSABLE_STRUCTURE, _KEY_UNREADABLE_DETAIL
    )
    out[_SIMILARITY] = _hit_similarity(hit_key, out[_MOL].tolist())
    return out


def _excluded_keys(request: _Request) -> set[str]:
    """Return the normalised structures to exclude, the hit among them.

    Every entry was read once when the arguments were checked, so none of them
    can fail here.
    """
    keys = {request.hit_key}
    keys.update(normalize_structure(entry) for entry in request.exclude)
    return keys


def _drop_excluded(
    frame: pd.DataFrame, *, request: _Request, ledger: _Ledger
) -> pd.DataFrame:
    """Remove the hit and the structures the caller excluded."""
    keys = frame[CANDIDATE_STRUCTURE_KEY_COLUMN]
    flagged = keys.isin(_excluded_keys(request)).to_numpy()
    details = [_HIT_DETAIL if key == request.hit_key else "" for key in keys[flagged]]
    return ledger.drop(frame, flagged, CANDIDATE_REASON_EXCLUDED_KNOWN, details)


def _describe(compute: Callable[[Chem.Mol], float | int], mol: Chem.Mol) -> float | int:
    """Compute one descriptor; NaN if RDKit cannot."""
    try:
        return compute(mol)
    except (ValueError, RuntimeError, ArithmeticError):
        return float("nan")


def _canonical_form(structure: object) -> str | None:
    """Return the structure as RDKit writes it, or ``None`` if it cannot be read."""
    if not isinstance(structure, str):
        return None
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(structure)
        return None if mol is None else Chem.MolToSmiles(mol)


def _values_are_about_another_structure(frame: pd.DataFrame) -> np.ndarray:
    """Say, for each row, whether the values a source gave describe another structure.

    A source states its properties for the structure it sent. Keying the row
    normalises that structure, and where the key then differs from RDKit's
    canonical SMILES of what was sent - a salt or solvent component removed, a
    charge neutralised, atom maps dropped - the row is proposed, filtered and
    docked as the keyed structure, so the stated values are taken not to be
    about it.
    """
    keys = frame[CANDIDATE_STRUCTURE_KEY_COLUMN].tolist()
    given = frame[_SMILES].tolist()
    return np.array(
        [
            _canonical_form(structure) != key
            for structure, key in zip(given, keys, strict=True)
        ],
        dtype=bool,
    )


def _complete_properties(frame: pd.DataFrame) -> pd.DataFrame:
    """Compute the descriptors that are missing or that describe another structure."""
    out = frame.copy()
    mols = out[_MOL].to_numpy()
    stale = _values_are_about_another_structure(out)
    for column, compute in _DESCRIPTORS.items():
        recompute = out[column].isna().to_numpy() | stale
        if not recompute.any():
            continue
        positions = np.flatnonzero(recompute)
        completed = out[column].copy()
        completed.iloc[positions] = [_describe(compute, mols[p]) for p in positions]
        out[column] = completed
    return out


def _property_failures(text: str) -> list[str]:
    """Split the reasons `filter_by_properties` wrote for one row into its entries.

    An entry that two windows word the same way (a value missing for a column
    two windows are put on) is one failure of that row, so it is kept once, in
    the order the windows are applied.
    """
    seen: dict[str, None] = {}
    for entry in text.split(_REASON_SEPARATOR):
        if entry:
            seen.setdefault(entry, None)
    return list(seen)


def _reason_code(entry: str) -> str:
    """Return the reason code for one failure the filter reported."""
    if entry.startswith(_FAILED_WINDOW_PREFIX):
        return CANDIDATE_PROPERTY_REASON_PREFIX + entry[len(_FAILED_WINDOW_PREFIX) :]
    if entry.startswith(_MISSING_VALUE_PREFIX):
        return CANDIDATE_REASON_MISSING_PROPERTY
    return CANDIDATE_PROPERTY_REASON_PREFIX + entry


def _failure_detail(entries: list[str]) -> str:
    """Return the text for ``dropped.detail``: empty when one window says it all."""
    if len(entries) == 1 and entries[0].startswith(_FAILED_WINDOW_PREFIX):
        return ""
    return _REASON_SEPARATOR.join(entries)


def _overlap_note(failures: list[list[str]]) -> str | None:
    """Return a note with the failures per window if some rows fail several windows."""
    if all(len(entries) == 1 for entries in failures):
        return None
    tally: dict[str, int] = {}
    for entries in failures:
        for entry in entries:
            tally[entry] = tally.get(entry, 0) + 1
    listing = ", ".join(f"{entry}: {number}" for entry, number in tally.items())
    return (
        "rows that fail several property windows are counted under the first; "
        f"failures per window: {listing}"
    )


def _filter_properties(
    frame: pd.DataFrame, *, filters: Sequence[PropertyFilter], ledger: _Ledger
) -> pd.DataFrame:
    """Remove the rows outside a property window, or with a missing value."""
    if not filters:
        return frame
    flagged = filter_by_properties(
        frame, filters, on_missing="drop", reason_column=_FILTER_REASON
    )
    texts = flagged[_FILTER_REASON]
    failed = (texts != "").to_numpy()
    failures = [_property_failures(text) for text in texts[failed]]
    kept = ledger.drop(
        flagged,
        failed,
        [_reason_code(entries[0]) for entries in failures],
        [_failure_detail(entries) for entries in failures],
    )
    note = _overlap_note(failures)
    if note:
        ledger.notes.append(note)
    return kept.drop(columns=[_FILTER_REASON])


def _filter_fixed_core(
    frame: pd.DataFrame, *, request: _Request, ledger: _Ledger
) -> pd.DataFrame:
    """Remove rows in scope that do not contain the fixed core."""
    queries = request.core_queries
    if not queries:
        return frame
    if request.core_scope == _SCOPE_ALL:
        in_scope = np.ones(len(frame), dtype=bool)
    else:
        in_scope = (frame[_ORIGIN] == _ORIGIN_ENUMERATION).to_numpy()
    mols = frame[_MOL].to_numpy()
    lost = np.zeros(len(frame), dtype=bool)
    for position in np.flatnonzero(in_scope):
        mol = mols[position]
        lost[position] = not any(mol.HasSubstructMatch(query) for query in queries)
    return ledger.drop(frame, lost, CANDIDATE_REASON_FIXED_CORE_LOST)


def _cut_to_budget(
    frame: pd.DataFrame, *, request: _Request, ledger: _Ledger
) -> pd.DataFrame:
    """Choose the rows to keep within the budget; the rest are removed as below budget."""
    pool = frame.drop(columns=[_MOL])
    with _QUIET_HELPERS, warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        chosen = select_batch(
            pool,
            request.budget,
            score_column=_SIMILARITY,
            higher_is_better=True,
            group_column=_SITE,
            smiles_column=CANDIDATE_STRUCTURE_KEY_COLUMN,
            shares=request.shares,
            seed=request.seed,
            drop_unparsable=False,
        )
    ledger.drop(pool, ~pool.index.isin(chosen.index), CANDIDATE_REASON_BELOW_BUDGET)
    return chosen.reset_index(drop=True)


def _finalise(selected: pd.DataFrame, run_prefix: str) -> pd.DataFrame:
    """Number the selected rows, order them for docking and give them the table dtypes.

    The number of a row is its position among the selected structures in
    sorted order, so it names a row of this table and is not an identity that
    survives another assembly of a pool that is not the same one.
    """
    if selected.empty:
        return _empty_frame(CANDIDATE_TABLE_DTYPES)
    out = selected.copy()
    by_key = out.sort_values(CANDIDATE_STRUCTURE_KEY_COLUMN)[
        CANDIDATE_STRUCTURE_KEY_COLUMN
    ]
    identifiers = {
        key: f"{run_prefix}-{ordinal:06d}" for ordinal, key in enumerate(by_key, 1)
    }
    out[_CANDIDATE_ID] = out[CANDIDATE_STRUCTURE_KEY_COLUMN].map(identifiers)
    out[_RANK_SORT] = out[CANDIDATE_SELECTED_BY_COLUMN].map(
        lambda name: _SELECTED_BY_RANK.get(name, len(_SELECTED_BY_RANK))
    )
    out[_SIMILARITY_SORT] = -out[_SIMILARITY]
    out = out.sort_values([_RANK_SORT, _SIMILARITY_SORT, _CANDIDATE_ID]).reset_index(
        drop=True
    )
    out[_DOCK_ORDER] = np.arange(len(out))
    return pd.DataFrame(
        {
            column: out[column].astype(dtype)
            for column, dtype in CANDIDATE_TABLE_DTYPES.items()
        }
    )


def _empty_pool_error(stage: StageCount) -> StageError:
    """Build the error for an assembly that left no candidate."""
    if stage.n_in == 0:
        what = "the sources contain no rows"
    else:
        removed = ", ".join(
            f"{reason}: {number}" for reason, number in stage.reasons.items()
        )
        what = f"all {stage.n_in} rows were removed ({removed})"
    return StageError(
        f"No candidates are left after assembling: {what}.",
        stage=_STAGE_ASSEMBLE,
        fix="Check the sources, the property windows, the fixed core and the excluded structures.",
    )
