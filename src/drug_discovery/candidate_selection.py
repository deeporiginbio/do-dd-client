"""Merge, filter and select candidate compounds.

Pure cheminformatics helpers for narrowing a large pool of generated or
retrieved compounds down to a batch worth running expensive calculations on.
Nothing here touches the platform: every step that works on a pool takes and
returns a :class:`pandas.DataFrame`, so it can be unit-tested offline and
composed in whatever order a caller needs.

The steps are independent and usable alone:

- :func:`merge_candidates` and :func:`deduplicate` combine results from several
  sources into one pool, keyed on a normalized structure.
- :func:`filter_by_properties` applies numeric property windows, inclusive or
  strict, with an explicit rule for compounds whose property is missing.
- :func:`select_batch` cuts a pool down to a fixed budget, splitting that budget
  between the best-scoring compounds, a structurally diverse spread, and
  coverage of the distinct groups present.

Four deliberate design choices, each because the alternative hides information
from whoever reads the output:

**Missing properties are never dropped silently.** :func:`filter_by_properties`
requires ``on_missing``; there is no default. A compound with no value for a
filtered property has not failed that filter.

**Selection records why.** :func:`select_batch` returns a ``selected_by`` column
and hands on any share a strategy could not fill, so an unfillable share is
visible in the output rather than absorbed.

**Selection is repeatable.** The same pool and seed give the same batch, and the
batch does not depend on the order the rows arrive in, or on how a structure
happens to be spelled. Pools built from a dict, a set or an unordered query
therefore select identically. Rows holding the very same structure string are
indistinguishable to the picker and fall back to row position, so deduplicate
first if a pool can repeat a structure and the rows differ in other columns.

**Nothing is dropped without a trace.** Rows with no usable structure are left
out with a warning that counts them, and a deduplicated pool keeps how many rows
and which sources each compound stands for.

Usage::

    from deeporigin.drug_discovery.candidate_selection import (
        PropertyFilter, deduplicate, filter_by_properties, merge_candidates,
        select_batch,
    )

    # Every source must name a column the same way: a row from a source that
    # lacks "molecular_weight" has no value for it, and on_missing="drop" below
    # removes it. Rename a source's columns to match before merging.
    pool = merge_candidates({"search": search_hits, "enumeration": analogues})
    pool = deduplicate(pool, score_column="score")
    pool = filter_by_properties(
        pool,
        [PropertyFilter("molecular_weight", maximum=500),
         PropertyFilter("logp", minimum=-1, maximum=5)],
        on_missing="drop",
    )
    batch = select_batch(
        pool,
        budget=2000,
        score_column="score",
        smiles_column="structure_key",
        seed=0,
    )

Diversity is measured on the structure in ``smiles_column`` exactly as written.
:func:`deduplicate` keeps each compound's original spelling in its own column and
puts the normalized form in ``structure_key``, so after deduplicating pass
``smiles_column="structure_key"`` to :func:`select_batch` and :func:`pick_diverse`.
Otherwise a counter-ion or solvent contributes fingerprint bits: unrelated
hydrochloride salts look alike, and a free base looks far from them.

Every source must name its structure column the same way. The frame from
``LigandSet.to_dataframe()`` uses ``SMILES``, so rename it to ``smiles`` before
merging, and pass ``smiles_column="smiles"`` to :func:`merge_candidates` to have
a source that disagrees named rather than silently excluded later.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache
import math
import operator
import sys
import threading
from types import MappingProxyType
from typing import Any, Literal
import warnings

from beartype import beartype
import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.SaltRemover import SaltRemover
from rdkit.SimDivFilters import rdSimDivPickers

from deeporigin.utils.constants import (
    CANDIDATE_DEFAULT_BUDGET_SHARES,
    CANDIDATE_DEFAULT_SEED,
    CANDIDATE_DUPLICATE_COUNT_COLUMN,
    CANDIDATE_MAX_ATOMS,
    CANDIDATE_MAX_SEED,
    CANDIDATE_MAX_SMILES_CHARS,
    CANDIDATE_MORGAN_BITS,
    CANDIDATE_MORGAN_RADIUS,
    CANDIDATE_SELECTED_BY_COLUMN,
    CANDIDATE_SELECTION_STRATEGIES,
    CANDIDATE_SOURCES_COLUMN,
    CANDIDATE_STRUCTURE_KEY_COLUMN,
)

#: What to do with a compound whose filtered property has no value.
MissingValuePolicy = Literal["drop", "keep", "error"]

#: What makes a structure unusable, for the warning about excluded rows.
_UNUSABLE = "missing, unparsable, empty or too large"
_UNUSABLE_WITH_CARBON = "missing, unparsable, empty, too large or without carbon"

#: Any whole number, including the numpy integers pandas hands back.
_Int = int | np.integer

#: Any real number, including numpy scalars.
_Real = float | int | np.number


def _refuse_odd_number(name: str, value: Any) -> None:
    """Raise if ``value`` is a type a number annotation lets through but that is no plain number.

    A ``bool`` is an ``int``. A NumPy time span is a NumPy integer, and a
    complex number a NumPy number, so an annotation of ``int`` or of a NumPy
    number takes both.

    Args:
        name: What the value is, for the message.
        value: The value to check.

    Raises:
        TypeError: If ``value`` is a ``bool``, which would act as 0 or 1 without
            anyone having asked for that, a NumPy time span, which counts as a
            whole number of its own unit, so what it would mean depends on that
            unit, or a complex number, which has no order.
    """
    if isinstance(value, bool):
        raise TypeError(
            f"{name} must be a number, got bool: {value!r}. A bool is not "
            "accepted: it would act as 0 or 1 without anyone having asked for that."
        )
    if isinstance(value, np.timedelta64 | complex | np.complexfloating):
        raise TypeError(
            f"{name} must be a real number, got {type(value).__name__}: {value!r}. "
            "A NumPy time span and a complex number are not accepted: the first "
            "counts as a whole number of its own unit, so what it would mean "
            "depends on that unit, and the second has no order."
        )


#: Each bound a window can carry, lower ones first, with the comparison that
#: fails a value: ``minimum`` fails a value below it, ``exclusive_minimum`` one
#: below or equal to it, and so on for the upper bounds.
_BOUNDS: Mapping[str, str] = MappingProxyType(
    {
        "minimum": "lt",
        "exclusive_minimum": "le",
        "maximum": "gt",
        "exclusive_maximum": "ge",
    }
)


@dataclass(frozen=True)
class PropertyFilter:
    """A numeric window on one property column.

    At least one bound must be given. ``minimum`` and ``maximum`` are inclusive,
    so a window written from a published rule of thumb keeps the compounds that
    rule describes rather than narrowly excluding its endpoints, and the two
    together are a closed interval. Where a rule is written as a strict
    comparison, give ``exclusive_minimum`` or ``exclusive_maximum`` instead: the
    four fields cover ``>=``, ``>``, ``<=`` and ``<``, and one bound of each kind
    may be combined, so ``minimum=0, exclusive_maximum=5`` is ``0 <= x < 5``.
    One side cannot be given twice.

    A bound is compared in the precision of the column it is applied to: on a
    ``float32`` column a bound is rounded to the nearest value that column can
    hold, since a finer one is not a boundary any of its values could fall on,
    and a column of whole numbers is compared exactly however large they are.
    Two kinds of column fall back to ``float64``, where values above 2**53
    compare approximately: a column of whole numbers that also has a missing
    value, since no whole number stands for one, and a column that pandas
    leaves as objects, such as whole numbers beyond what 64 bits can hold.

    Attributes:
        column: Name of the DataFrame column to test.
        minimum: Lowest acceptable value, or ``None`` for no lower bound.
        maximum: Highest acceptable value, or ``None`` for no upper bound.
        exclusive_minimum: Value every compound must be strictly above, or
            ``None`` for no lower bound.
        exclusive_maximum: Value every compound must be strictly below, or
            ``None`` for no upper bound.

    A bound is an ``int``, a ``float`` or a real numpy number. Other number
    types (``decimal.Decimal``, ``fractions.Fraction``), a ``bool`` or numpy
    bool, a numpy time span, a complex number and an array of any size,
    including a zero-dimensional one, are refused.
    """

    column: str
    minimum: float | int | None = None
    maximum: float | int | None = None
    exclusive_minimum: float | int | None = None
    exclusive_maximum: float | int | None = None

    def __post_init__(self) -> None:
        """Reject a filter that would accept everything, nothing, or is undefined.

        Raises:
            TypeError: If ``column`` is not a string, or a bound is neither
                ``None`` nor an ``int``, ``float`` or real numpy number (a
                string, a ``bool``, a numpy time span, a complex number, a
                ``Decimal``, a ``Fraction``, an array and a missing-value marker
                such as ``pd.NA`` are all refused).
            ValueError: If every bound is ``None``, one side is given both
                inclusive and exclusive, a bound is NaN or a whole number too
                large to compare as a float, or the window accepts nothing.
        """
        if not isinstance(self.column, str):
            raise TypeError(
                "PropertyFilter.column must be a column name (a string), got "
                f"{type(self.column).__name__}: {self.column!r}."
            )
        bounds = self._given_bounds()
        if not bounds:
            raise ValueError(
                f"PropertyFilter on {self.column!r} needs a minimum, a maximum, or both."
            )
        for name, bound in bounds.items():
            if math.isnan(self._as_float(name, bound)):
                raise ValueError(
                    f"PropertyFilter on {self.column!r} has a NaN {name}; "
                    "every comparison with NaN is false, so it would keep everything."
                )
        for inclusive, exclusive in (
            ("minimum", "exclusive_minimum"),
            ("maximum", "exclusive_maximum"),
        ):
            if inclusive in bounds and exclusive in bounds:
                raise ValueError(
                    f"PropertyFilter on {self.column!r} has both {inclusive} and "
                    f"{exclusive}; a bound is either inclusive or exclusive, not both."
                )
        self._require_a_window_with_room(bounds)

    def _given_bounds(self) -> dict[str, Any]:
        """Return the bounds that were given, lower ones first."""
        given = ((name, getattr(self, name)) for name in _BOUNDS)
        return {name: bound for name, bound in given if bound is not None}

    def _require_a_window_with_room(self, bounds: Mapping[str, Any]) -> None:
        """Raise if the lower bound is above the upper one, or no value fits between.

        Raises:
            ValueError: Naming the two bounds.
        """
        low = bounds.get("minimum", bounds.get("exclusive_minimum"))
        high = bounds.get("maximum", bounds.get("exclusive_maximum"))
        if low is None or high is None:
            return
        if low > high:
            raise ValueError(
                f"PropertyFilter on {self.column!r} has minimum {low} "
                f"above maximum {high}."
            )
        strict = "exclusive_minimum" in bounds or "exclusive_maximum" in bounds
        if strict and low == high:
            raise ValueError(
                f"PropertyFilter on {self.column!r} is a window no value can fall "
                f"in ({self.describe()}), since a bound of {low} is excluded."
            )

    def _comparisons(self) -> list[tuple[Any, str]]:
        """Return each given bound with the comparison a value fails it by."""
        return [(bound, _BOUNDS[name]) for name, bound in self._given_bounds().items()]

    def _as_float(self, name: str, bound: Any) -> float:
        """Return ``bound`` as a float, or raise if it is not a usable number.

        Raises:
            TypeError: If ``bound`` is not a number. A ``bool`` is not accepted:
                it would act as 0 or 1 without anyone having asked for that. A
                NumPy time span and a complex number are not accepted either
                (see ``_refuse_odd_number``).
            ValueError: If ``bound`` is a whole number too large for a float.
        """
        if isinstance(
            bound, bool | np.timedelta64 | complex | np.complexfloating
        ) or not isinstance(bound, _Real):
            raise TypeError(
                f"PropertyFilter.{name} on {self.column!r} must be a number or "
                f"None, got {type(bound).__name__}: {bound!r}."
            )
        try:
            return float(bound)
        except OverflowError as error:
            raise ValueError(
                f"PropertyFilter.{name} on {self.column!r} is too large to compare "
                "with a property value."
            ) from error

    def describe(self) -> str:
        """Return a short human-readable form of this window."""
        low = self.minimum if self.minimum is not None else self.exclusive_minimum
        high = self.maximum if self.maximum is not None else self.exclusive_maximum
        above = ">" if self.exclusive_minimum is not None else ">="
        below = "<" if self.exclusive_minimum is not None else "<="
        under = "<" if self.exclusive_maximum is not None else "<="
        if low is None:
            return f"{self.column} {under} {high}"
        if high is None:
            return f"{self.column} {above} {low}"
        return f"{low} {below} {self.column} {under} {high}"


@lru_cache(maxsize=1)
def _salt_remover() -> SaltRemover:
    """Return RDKit's salt remover, built once."""
    return SaltRemover()


@lru_cache(maxsize=1)
def _uncharger() -> rdMolStandardize.Uncharger:
    """Return a charge neutralizer, built once."""
    return rdMolStandardize.Uncharger()


@lru_cache(maxsize=1)
def _tautomer_enumerator() -> rdMolStandardize.TautomerEnumerator:
    """Return a tautomer canonicalizer that keeps stereochemistry.

    RDKit's default drops stereo at any stereocentre next to a tautomerizable
    carbonyl, which would silently merge enantiomers of most amino acids and
    ketones. Both stereo removals are switched off.
    """
    enumerator = rdMolStandardize.TautomerEnumerator()
    enumerator.SetRemoveSp3Stereo(False)
    enumerator.SetRemoveBondStereo(False)
    return enumerator


@beartype
def normalize_structure(
    smiles: str,
    *,
    strip_salts: bool = True,
    neutralize: bool = True,
    canonical_tautomer: bool = False,
    require_carbon: bool = True,
) -> str | None:
    """Return a canonical SMILES suitable for comparing two compounds.

    A plain RDKit round-trip is not enough to decide that two rows are the same
    compound: a salt form, a charged form and a tautomer of one structure all
    canonicalize differently. This applies the normalizations that make those
    agree, so :func:`deduplicate` collapses them. It is deliberately
    conservative: where it cannot tell whether two structures are the same
    compound it keeps them apart, because a missed duplicate costs a docking
    slot but a false merge silently deletes a real candidate.

    Stereochemistry is always preserved, as are isotopes: ``[13CH4]`` and
    ``C`` are different keys. Unspecified stereochemistry is not the same as
    specified stereochemistry. A CXSMILES enhanced-stereo annotation (a racemate
    or a relative configuration, ``|&1:1|`` or ``|o1:1|``) is part of the key, so
    it never merges with a pure enantiomer; a plain absolute annotation
    (``|a:1|``) is the same compound as no annotation.

    Atom-map numbers (``[CH3:1]``) are ignored, so one compound mapped two ways
    has one key. Dummy atoms (``*``, ``[*:1]``) are not checked: they parse as
    ordinary atoms and keep their attachment-point numbers, so filter them out
    beforehand if a pool must hold only complete compounds.

    This differs from :func:`deeporigin.drug_discovery.chemistry.canonicalize_smiles`,
    which only round-trips one structure and raises on invalid input; this
    returns ``None`` instead, so a whole pool can be processed.

    Args:
        smiles: Structure to normalize.
        strip_salts: Remove counter-ions and solvents that appear in RDKit's
            standard salt list, so a hydrochloride and its free base agree.
            Fragments not on that list are kept: a drug with an unusual
            counter-ion stays distinct from its free base rather than being
            guessed at, and a mixture of compounds none of which is on the list
            is never reduced to one of them. A component that is on the list is
            removed even when it is a real second compound: ``CCO.CC(=O)O``
            (ethanol and acetic acid) gives ``CCO``. Pass ``False`` if a pool
            can hold a listed species as a compound in its own right. A
            hemi-salt (two identical parent fragments to one counter-ion)
            reduces to one copy of the parent, also when the copies differ only
            in protonation state (with ``neutralize``); fragments that differ in
            any way, enantiomers included, are never collapsed.
        neutralize: Remove formal charges where the structure allows it, so a
            carboxylate and its acid agree. Quaternary ammoniums cannot be
            neutralized and stay distinct.
        canonical_tautomer: Map to a canonical tautomer. Off by default: it is
            markedly slower, and whether two tautomers should count as one
            compound depends on what the caller is going to do with them.
            RDKit's canonical tautomer of some scaffolds (5-substituted
            hydantoins, 3-substituted oxindoles, 3-acyl tetramic acids,
            3-hydroxy-benzodiazepinones) is a planar form with no stereocentre.
            Where the canonical tautomer would lose any specified stereo, the
            tautomer is left as written, so enantiomers are never merged; those
            compounds just do not get tautomer merging.
        require_carbon: Return ``None`` for a structure with no carbon atom,
            such as a bare counter-ion or an inorganic species, which should
            not take a slot in a pool of candidate compounds.

    Returns:
        The normalized canonical SMILES, or ``None`` if the structure could not
        be parsed, has more than
        :data:`~deeporigin.utils.constants.CANDIDATE_MAX_ATOMS` atoms (RDKit's
        writer can run out of stack and crash the whole process, uncatchably, on
        a long chain) or a
        SMILES text longer than
        :data:`~deeporigin.utils.constants.CANDIDATE_MAX_SMILES_CHARS` (which
        is refused without being parsed, as parsing time grows quadratically),
        survived normalization empty, or contains no carbon while
        ``require_carbon`` is set.
    """
    with rdBase.BlockLogs():
        return _normalize_inner(
            smiles,
            strip_salts=strip_salts,
            neutralize=neutralize,
            canonical_tautomer=canonical_tautomer,
            require_carbon=require_carbon,
        )


def _normalize_inner(
    smiles: str,
    *,
    strip_salts: bool,
    neutralize: bool,
    canonical_tautomer: bool,
    require_carbon: bool,
) -> str | None:
    """Do the normalization. The caller suppresses RDKit's logs around this."""
    try:
        mol = _parse_eligible(smiles)
        if mol is None:
            return None
        _clear_atom_maps(mol)
        mol = rdMolStandardize.Cleanup(mol)
        if strip_salts:
            mol = _salt_remover().StripMol(mol, dontRemoveEverything=True)
            mol = _collapse_identical_fragments(mol)
        if neutralize:
            mol = _uncharger().uncharge(mol)
            if strip_salts:
                # Neutralizing can make the copies of a hemi-salt's parent
                # identical (an ammonium and its free base), so look again.
                mol = _collapse_identical_fragments(mol)
        if canonical_tautomer:
            mol = _canonical_tautomer_keeping_stereo(mol)
        if mol is None or mol.GetNumAtoms() == 0:
            return None
        if require_carbon and not any(a.GetAtomicNum() == 6 for a in mol.GetAtoms()):
            return None
        return _write_smiles(mol)
    except (
        ValueError,
        RuntimeError,
        Chem.AtomValenceException,
        Chem.KekulizeException,
    ):
        return None


def _parse_eligible(value: Any) -> Chem.Mol | None:
    """Parse ``value``, or return ``None`` if it is not a usable structure.

    The one definition of "usable to parse" shared by every function in this
    module: a string that RDKit parses to a molecule with at least one atom, and
    no more than :data:`~deeporigin.utils.constants.CANDIDATE_MAX_ATOMS`, whose
    SMILES text is not longer than
    :data:`~deeporigin.utils.constants.CANDIDATE_MAX_SMILES_CHARS`. An empty
    string parses to an empty molecule rather than failing, so it is checked
    for explicitly. Text that RDKit refuses to read at all, such as a lone
    surrogate left by decoding bytes with ``errors="surrogateescape"``, raises
    instead of returning no molecule, and counts as unusable too. The caller
    suppresses RDKit's logs around this.

    :func:`normalize_structure`, and so :func:`deduplicate`, go further: they
    also exclude a structure that parses but fails normalization (RDKit's
    cleanup rejects some valence errors only after parsing), and one with no
    carbon unless ``require_carbon`` is turned off. :func:`select_batch` and
    :func:`pick_diverse` only parse, so they can still take such a row.
    """
    if not isinstance(value, str):
        return None
    # Parsing is quadratic in length, so the atom limit below is not enough on
    # its own: refuse an absurdly long string before spending minutes on it. A
    # CX extension follows a space and can legitimately be long, so it is not
    # counted.
    words = value.split(None, 1)
    if words and len(words[0]) > CANDIDATE_MAX_SMILES_CHARS:
        return None
    try:
        mol = Chem.MolFromSmiles(value)
    except ValueError:
        return None
    if mol is None or not 0 < mol.GetNumAtoms() <= CANDIDATE_MAX_ATOMS:
        return None
    return mol


def _clear_atom_maps(mol: Chem.Mol) -> None:
    """Remove atom-map numbers in place, except on dummy atoms.

    A map number labels an atom within one reaction or enumeration, not part of
    the compound, so it must not keep two writings of one compound apart. On a
    dummy atom (``[*:1]``) it names an attachment point and is kept.
    """
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 0 and atom.GetAtomMapNum():
            atom.SetAtomMapNum(0)


def _collapse_identical_fragments(mol: Chem.Mol) -> Chem.Mol:
    """Reduce a molecule of several identical fragments to one copy.

    Stripping the counter-ion of a hemi-salt (two parents to one acid) leaves
    the parent twice, which would otherwise never match the free base or the
    one-to-one salt. Fragments that differ in any way, enantiomers included,
    are a real mixture and are left alone, as is any molecule carrying
    enhanced-stereo groups, which are tied to the atoms of the whole molecule.
    """
    if _relative_stereo_group_count(mol):
        return mol
    fragments = Chem.GetMolFrags(mol, asMols=True)
    if len(fragments) < 2:
        return mol
    if len({Chem.MolToSmiles(fragment) for fragment in fragments}) != 1:
        return mol
    return fragments[0]


def _stereo_signature(mol: Chem.Mol) -> tuple[int, int, int]:
    """Count the specified stereo a molecule carries.

    Returns the number of specified stereocentres, specified double-bond
    geometries, and enhanced-stereo groups other than plain absolute ones.
    """
    centres = Chem.FindMolChiralCenters(
        mol, includeUnassigned=False, useLegacyImplementation=False
    )
    bonds = sum(
        1 for bond in mol.GetBonds() if bond.GetStereo() != Chem.BondStereo.STEREONONE
    )
    return len(centres), bonds, _relative_stereo_group_count(mol)


def _relative_stereo_group_count(mol: Chem.Mol) -> int:
    """Count enhanced-stereo groups that are not plain absolute stereo."""
    absolute = Chem.StereoGroupType.STEREO_ABSOLUTE
    return sum(1 for group in mol.GetStereoGroups() if group.GetGroupType() != absolute)


def _canonical_tautomer_keeping_stereo(mol: Chem.Mol) -> Chem.Mol:
    """Return the canonical tautomer, unless that would lose specified stereo.

    RDKit's canonical tautomer of some chiral scaffolds is a planar enol or
    aromatic form with no stereocentre, which would map both enantiomers to one
    key. Turning RDKit's own stereo removal off does not prevent that, so the
    stereo is counted before and after, and the molecule is left as it was when
    any would be lost. That keeps two compounds apart that might be one, which
    costs a slot; the alternative silently deletes a real candidate.
    """
    canonical = _tautomer_enumerator().Canonicalize(mol)
    if canonical is None or _stereo_signature(canonical) != _stereo_signature(mol):
        return mol
    return canonical


def _write_smiles(mol: Chem.Mol) -> str:
    """Write the canonical SMILES, with enhanced stereo when the molecule has it."""
    if _relative_stereo_group_count(mol):
        # Only the enhanced-stereo field: coordinates, wedge flags and atom
        # properties are presentation, and must not split one compound's key.
        return Chem.MolToCXSmiles(
            mol, Chem.SmilesWriteParams(), Chem.CXSmilesFields.CX_ENHANCEDSTEREO
        )
    return Chem.MolToSmiles(mol, canonical=True)


@beartype
def merge_candidates(
    frames: Mapping[str, Any] | Iterable[Any],
    *,
    source_column: str = "source",
    smiles_column: str | None = None,
) -> pd.DataFrame:
    """Concatenate candidate frames from several sources into one pool.

    Columns are unioned, so a column present in only one source is kept and is
    null elsewhere. Nothing is deduplicated here: call :func:`deduplicate` next.

    Sources must agree on the name of their structure column. The frame from
    ``LigandSet.to_dataframe()`` calls it ``SMILES``, while the functions here
    default to ``smiles``; merged as they are, the two halves would sit in
    different columns and every row of one of them would later be excluded as
    having no structure. Pass ``smiles_column`` to have this checked up front,
    or rename first: ``ligand_set.to_dataframe().rename(columns={"SMILES":
    "smiles"})``.

    A source with no rows does not change the result: a header-only frame (for
    example a search that found nothing, read back from a CSV that holds only
    its header) contributes its column names but not its dtypes, so it does not
    turn numeric columns into object columns. The frame of an empty
    ``LigandSet`` has no columns at all, so it simply adds nothing. Either is
    exempt from the ``smiles_column`` check, since it has no structures to
    lose. Likewise a column that is entirely null in one source is treated as
    missing there, so a source with no values for a numeric column does not turn
    that column into an object column.

    Source frames may carry a repeated column label that the pipeline never
    uses, but only if every source has exactly the same labels, since a repeated
    label cannot be matched up with another source's columns.

    Args:
        frames: Either a mapping of source name to frame, in which case each
            row is labelled with its source, or any iterable of frames, in which
            case no label is added unless the frames already carry one. A key
            that is not a string is written as its text form, so the source
            column holds names whatever the mapping is keyed on and the next
            step is not handed a column of mixed types.
        source_column: Column to write the source name into. An existing column
            of that name in a source frame is kept as-is.
        smiles_column: When given, every source frame with rows must have a
            column of this name, so a source that spells it differently fails
            here rather than being dropped later. Nothing is renamed.

    Returns:
        One frame containing every input row, with a fresh index.

    Raises:
        ValueError: If no frames are given, or if a column label is repeated in
            a source and the sources do not all have the same labels.
        TypeError: If any source is not a ``DataFrame``, such as a ``LigandSet``
            passed where its ``to_dataframe()`` was meant. Every source is
            checked, wherever it sits in ``frames``. Also if ``frames`` is one
            frame rather than a mapping or a list of them: wrap it in a list.
        KeyError: If ``smiles_column`` is given and a source with rows lacks it.
            The message names the source and the columns it does have.
    """
    names, sources = _name_sources(frames)
    if not sources:
        raise ValueError("merge_candidates needs at least one frame.")
    if smiles_column is not None:
        _require_smiles_column(names, sources, smiles_column)

    parts = [source.copy() for source in sources]
    if isinstance(frames, Mapping):
        for name, part in zip(names, parts, strict=True):
            if source_column not in part.columns:
                part[source_column] = name

    if any(part.columns.has_duplicates for part in parts):
        return _concat_with_repeated_labels(parts)
    return _concat_unioned(parts)


def _name_sources(
    frames: Mapping[str, Any] | Iterable[Any],
) -> tuple[list[str], list[pd.DataFrame]]:
    """Return a display name and a frame for each source, in order.

    Raises:
        TypeError: If ``frames`` is itself one frame (or a series or a string),
            which would otherwise be read as a list of its column names or
            characters. Or naming the first source that is not a ``DataFrame``.
            The members are typed ``Any`` in the signature on purpose: the
            runtime type check only samples a container, so whether it caught a
            bad member depended on where the member sat.
    """
    if isinstance(frames, (pd.DataFrame, pd.Series, str, bytes)):
        raise TypeError(
            "frames must be a mapping of source name to DataFrame, or a list of "
            f"DataFrames, not a {type(frames).__name__}. To merge a single "
            "frame, wrap it in a list."
        )
    if isinstance(frames, Mapping):
        names, sources = [str(name) for name in frames], list(frames.values())
    else:
        sources = list(frames)
        names = [f"frame {position}" for position in range(len(sources))]
    for name, source in zip(names, sources, strict=True):
        if not isinstance(source, pd.DataFrame):
            hint = (
                " Call its to_dataframe() first."
                if hasattr(source, "to_dataframe")
                else ""
            )
            raise TypeError(
                f"Source {name!r} is a {type(source).__name__}, not a DataFrame.{hint}"
            )
    return names, sources


def _require_smiles_column(
    names: Sequence[str], sources: Sequence[pd.DataFrame], smiles_column: str
) -> None:
    """Raise if a source with rows does not have the structure column.

    Raises:
        KeyError: Naming the source and the columns it does have.
    """
    for name, source in zip(names, sources, strict=True):
        if len(source) and smiles_column not in source.columns:
            present = list(source.columns) or "no columns"
            raise KeyError(
                f"Source {name!r} has no column {smiles_column!r}. "
                f"Present: {present}. Its structure column must be named "
                f"{smiles_column!r} in every source."
            )


def _concat_with_repeated_labels(parts: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """Stack frames that repeat a column label, which only works positionally.

    Raises:
        ValueError: If the frames do not all have exactly the same labels.
    """
    labels = [list(part.columns) for part in parts]
    if any(label != labels[0] for label in labels):
        repeated = sorted(
            {
                str(label)
                for part in parts
                for label in part.columns[part.columns.duplicated()]
            }
        )
        raise ValueError(
            f"merge_candidates cannot combine sources whose columns differ "
            f"when a column label is repeated ({repeated}). Make the labels "
            "unique, or give every source the same labels."
        )
    return pd.concat(parts, ignore_index=True)


def _concat_unioned(parts: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """Stack frames with unique labels, taking the union of their columns.

    Zero-row frames add columns but must not add dtypes: concatenating an
    all-object empty frame turns numeric columns into object columns on recent
    pandas, and warns on older ones. The same goes for a column with no values
    at all in a source that has rows, wherever another source has values.
    """
    columns = list(dict.fromkeys(label for part in parts for label in part.columns))
    populated = [part for part in parts if len(part)]
    if not populated:
        return parts[0].reindex(columns=columns).reset_index(drop=True)
    has_values = {
        column
        for part in populated
        for column in part.columns
        if part[column].notna().any()
    }
    trimmed = [
        part.drop(
            columns=[
                column
                for column in part.columns
                if column in has_values and not part[column].notna().any()
            ]
        )
        for part in populated
    ]
    return pd.concat(trimmed, ignore_index=True, sort=False).reindex(columns=columns)


@beartype
def deduplicate(
    df: pd.DataFrame,
    *,
    smiles_column: str = "smiles",
    score_column: str | None = None,
    higher_is_better: bool = True,
    source_column: str = "source",
    strip_salts: bool = True,
    neutralize: bool = True,
    canonical_tautomer: bool = False,
    require_carbon: bool = True,
    drop_unparsable: bool = True,
) -> pd.DataFrame:
    """Collapse rows that describe the same compound.

    Rows are keyed on :func:`normalize_structure`, so salt forms, charge states
    and (optionally) tautomers of one compound collapse together rather than
    each taking a slot in a later budget.

    When ``score_column`` is given the best-scoring row of each group is kept; a
    row with no score never beats one that has one. Otherwise the first row is
    kept. Either way the surviving row gains a count of how many rows collapsed
    into it and the set of sources it was seen in, so a compound found by two
    independent routes stays visible as such.

    The count and sources accumulate: running this on its own output, or on a
    merge of an earlier result with new hits, sums the counts and unions the
    sources instead of resetting them. A row with no count stands for itself.
    The structure key is always recomputed. A column of your own named
    ``structure_key`` is overwritten, with a :class:`UserWarning` counting the
    rows whose value it was not already going to be; the frame is otherwise
    left untouched.

    Rows with no usable structure are excluded with a :class:`UserWarning` that
    says how many, so a mistake such as a source whose structure column is
    spelled differently does not silently empty the pool.

    Args:
        df: Candidate pool.
        smiles_column: Column holding each row's structure.
        score_column: Column to choose the surviving row by. ``None`` keeps the
            first row of each group in input order.
        higher_is_better: Whether a larger ``score_column`` value is better.
        source_column: Column naming where a row came from, if present.
        strip_salts: Passed to :func:`normalize_structure`.
        neutralize: Passed to :func:`normalize_structure`.
        canonical_tautomer: Passed to :func:`normalize_structure`.
        require_carbon: Passed to :func:`normalize_structure`.
        drop_unparsable: Drop rows with no usable structure: unparsable, empty,
            or (with ``require_carbon``) containing no carbon. When ``False``
            they are kept, each as its own group, and their structure key is
            null.

    Returns:
        One row per distinct compound, with the structure key, duplicate count
        and sources columns added. Input order is preserved and the index is
        reset.

    Raises:
        KeyError: If ``smiles_column`` or ``score_column`` is not a column.
        ValueError: If an existing ``duplicate_count`` column is not whole
            numbers of at least 1, or one of the columns it reads or writes
            (``smiles_column``, ``score_column``, ``source_column``, the count,
            sources and structure key columns) has a repeated label.
        TypeError: If an existing ``sources`` column is not lists of names, the
            ``source_column`` holds anything but names or nulls, or
            ``score_column`` has values but none of them is numeric.

    Warns:
        UserWarning: If some ``score_column`` values are not numeric, or no row
            has one, since the score then ranks nothing. Also if an existing
            ``structure_key`` column held anything but the structure key.
    """
    _require_columns(df, [smiles_column] + ([score_column] if score_column else []))
    # Columns that are read or written when present must be unambiguous too, or a
    # repeated label surfaces as a pandas error from deep inside.
    _require_unique_labels(
        df,
        [
            source_column,
            CANDIDATE_DUPLICATE_COUNT_COLUMN,
            CANDIDATE_SOURCES_COLUMN,
            CANDIDATE_STRUCTURE_KEY_COLUMN,
        ],
    )
    _check_score_column(df, score_column, "deduplicate")

    work = df.reset_index(drop=True).copy()
    keys = _structure_keys(
        work[smiles_column],
        strip_salts=strip_salts,
        neutralize=neutralize,
        canonical_tautomer=canonical_tautomer,
        require_carbon=require_carbon,
    )
    _warn_key_overwritten(work, keys)
    work[CANDIDATE_STRUCTURE_KEY_COLUMN] = pd.Series(
        keys, index=work.index, dtype="object"
    )

    if drop_unparsable:
        usable = work[CANDIDATE_STRUCTURE_KEY_COLUMN].notna()
        _warn_excluded(
            int((~usable).sum()),
            len(work),
            smiles_column,
            "deduplicate",
            _UNUSABLE_WITH_CARBON if require_carbon else _UNUSABLE,
        )
        work = work[usable].copy()

    # Every row gets a group id. A row with no structure key is its own group, so
    # two unparsable rows are never collapsed into each other.
    group = np.array(
        [
            key if isinstance(key, str) else f"\x00unparsed:{position}"
            for position, key in enumerate(work[CANDIDATE_STRUCTURE_KEY_COLUMN])
        ],
        dtype=object,
    )

    # A pool that is already deduplicated, or that merges one with new hits,
    # carries counts and sources of its own. Fold them in rather than reset them.
    row_counts = _prior_counts(work)
    row_sources = _row_sources(work, source_column)
    counts_by_group: dict[str, int] = {}
    sources_by_group: dict[str, set[str]] = {}
    for position, key in enumerate(group):
        counts_by_group[key] = counts_by_group.get(key, 0) + int(row_counts[position])
        sources_by_group.setdefault(key, set()).update(row_sources[position])

    best_first = _best_first_positions(
        work, score_column, higher_is_better=higher_is_better
    )
    seen: set[str] = set()
    survivors: list[int] = []
    for position in best_first:
        if group[position] not in seen:
            seen.add(group[position])
            survivors.append(int(position))
    survivors.sort()

    out = work.iloc[survivors].copy()
    out[CANDIDATE_DUPLICATE_COUNT_COLUMN] = np.array(
        [counts_by_group[group[position]] for position in survivors], dtype="int64"
    )
    out[CANDIDATE_SOURCES_COLUMN] = [
        sorted(sources_by_group[group[position]]) for position in survivors
    ]
    return out.reset_index(drop=True)


def _warn_key_overwritten(work: pd.DataFrame, keys: Sequence[str | None]) -> None:
    """Warn when a structure key column held something else and is replaced.

    The key is always recomputed, so a pool that was deduplicated before, or
    one keyed on its own normalized structures, is rewritten with the same
    values and nothing is said. A pool that arrived with a key of its own is a
    different matter: a compound identifier read into a column of this name is
    gone after this step, and a later join on it would match nothing.
    """
    if CANDIDATE_STRUCTURE_KEY_COLUMN not in work.columns:
        return
    existing = work[CANDIDATE_STRUCTURE_KEY_COLUMN]
    replaced = sum(
        1
        for was, now in zip(existing, keys, strict=True)
        if _held_something_else(was, now)
    )
    if replaced:
        _warn(
            f"deduplicate: column {CANDIDATE_STRUCTURE_KEY_COLUMN!r} already held "
            f"a value for {replaced} of {len(existing)} rows that is not the "
            "normalized structure, and was overwritten with it. Rename that "
            "column first to keep what it held."
        )


def _held_something_else(was: Any, now: str | None) -> bool:
    """Return whether a key cell held a value other than the key now written.

    A cell that is not a scalar (a list, an array, a series, a mapping) is never
    a normalized structure. Asking whether a list, an array or a series is
    missing raises instead of answering, which an advisory warning must not do.
    """
    if not pd.api.types.is_scalar(was):
        return True
    return not pd.isna(was) and was != now


def _structure_keys(values: Iterable[Any], **options: bool) -> list[str | None]:
    """Return the normalized structure of each value, or ``None`` if it has none.

    Overlapping hit lists repeat the same string many times, and normalizing is
    the expensive step, so each distinct string is normalized once. A value that
    is not a string has no structure.
    """
    seen: dict[str, str | None] = {}
    keys: list[str | None] = []
    for value in values:
        if not isinstance(value, str):
            keys.append(None)
            continue
        if value not in seen:
            seen[value] = normalize_structure(value, **options)
        keys.append(seen[value])
    return keys


def _caller_stacklevel() -> int:
    """Return the warning stack level of the first frame outside this module.

    A warning belongs on the line that called one of the functions here, so the
    frames in between are counted rather than assumed. The runtime type checker
    wraps every public function in a frame of its own, which it does not build
    when the interpreter runs with assertions off, and a fixed level then names
    the caller's caller or runs off the end of the stack. The wrapper runs with
    this module's globals, so it is skipped along with the functions here.
    """
    frame: Any = sys._getframe(1)
    level = 1
    while frame is not None:
        if frame.f_globals.get("__name__") != __name__:
            return level
        frame = frame.f_back
        level += 1
    return level


# Whether this module warns is a property of the thread that calls it. A caller
# that reports the same facts itself asks for quiet around its own calls, and a
# call that another thread makes at the same moment still warns. The filters of
# the warnings module cannot do that: they belong to the whole process, and a
# thread that changes them and puts them back is undone by any other thread that
# does the same while it is inside (pandas does, whenever it checks a dtype), so
# a rule meant for one call could stay for good.
_THREAD = threading.local()


@contextmanager
def _quiet() -> Iterator[None]:
    """Keep the warnings of this module from being shown to calls of this thread.

    Only the calls made by the thread that enters the block are affected, and
    only until the block ends, whether it ends normally or with an error. Blocks
    nest. The warning filters of the process are not touched.

    Yields:
        Nothing.
    """
    depth = getattr(_THREAD, "quiet", 0)
    _THREAD.quiet = depth + 1
    try:
        yield
    finally:
        _THREAD.quiet = depth


def _warn(message: str) -> None:
    """Warn the caller of a function of this module, unless this thread asked for quiet.

    The warning points at the first frame outside this module, so it names the
    line that made the call.

    Args:
        message: The text of the warning.
    """
    if getattr(_THREAD, "quiet", 0):
        return
    warnings.warn(message, UserWarning, stacklevel=_caller_stacklevel())


def _warn_excluded(
    excluded: int, total: int, column: str, caller: str, what: str
) -> None:
    """Warn that rows with no usable structure were left out.

    Rows are never dropped without a trace. A pool built from sources whose
    structure columns differ in name or case ends up with nulls where the
    structures should be, and every one of those rows would otherwise vanish
    without a signal.
    """
    if excluded:
        _warn(
            f"{caller}: {excluded} of {total} rows have no usable structure in "
            f"column {column!r} ({what}) and were excluded. Check the "
            "structures in those rows and, when several sources were merged, that "
            "every source names its structure column the same way."
        )


def _prior_counts(work: pd.DataFrame) -> np.ndarray:
    """Return how many original rows each row already stands for.

    Rows from a frame that was deduplicated before carry a count; a row with
    none, such as a fresh hit merged in afterwards, stands for itself.

    Raises:
        ValueError: If the existing count column is not numeric or holds a value
            below one, a fraction, or infinity.
    """
    if CANDIDATE_DUPLICATE_COUNT_COLUMN not in work.columns:
        return np.ones(len(work), dtype="int64")
    counts = pd.to_numeric(work[CANDIDATE_DUPLICATE_COUNT_COLUMN], errors="raise")
    counts = counts.fillna(1).to_numpy(dtype="float64")
    if (
        not np.isfinite(counts).all()
        or (counts < 1).any()
        or (counts != np.floor(counts)).any()
    ):
        raise ValueError(
            f"Column {CANDIDATE_DUPLICATE_COUNT_COLUMN!r} already exists and holds "
            "values that are not whole numbers of at least 1, so it cannot be "
            "accumulated. Drop or rename it."
        )
    return counts.astype("int64")


def _row_sources(work: pd.DataFrame, source_column: str) -> list[set[str]]:
    """Return the sources each row stands for: its own plus any it carries.

    Raises:
        TypeError: If the source column holds anything but names or nulls, or an
            existing sources column holds anything but lists of names (a list
            with a member that is neither a name nor a null counts).
    """
    own = (
        work[source_column].to_numpy(dtype=object)
        if source_column in work.columns
        else np.full(len(work), None, dtype=object)
    )
    carried = (
        work[CANDIDATE_SOURCES_COLUMN].to_numpy(dtype=object)
        if CANDIDATE_SOURCES_COLUMN in work.columns
        else np.full(len(work), None, dtype=object)
    )
    rows: list[set[str]] = []
    for mine, earlier in zip(own, carried, strict=True):
        names = _own_source(mine, source_column)
        if isinstance(earlier, list | tuple | set | np.ndarray):
            for member in earlier:
                names.update(_own_source(member, CANDIDATE_SOURCES_COLUMN))
        elif earlier is not None and not (
            isinstance(earlier, float) and math.isnan(earlier)
        ):
            raise TypeError(
                f"Column {CANDIDATE_SOURCES_COLUMN!r} already exists and holds "
                f"{type(earlier).__name__} values rather than lists of source "
                "names, so it cannot be accumulated. Drop or rename it."
            )
        rows.append(names)
    return rows


def _own_source(value: Any, source_column: str) -> set[str]:
    """Return the one source a row names for itself: a name, or none if null.

    Raises:
        TypeError: If the value is neither a string nor a null. Dropping it would
            lose the record of where a compound was seen without a trace.
    """
    if isinstance(value, str):
        return {value}
    if value is None or (pd.api.types.is_scalar(value) and pd.isna(value)):
        return set()
    raise TypeError(
        f"Column {source_column!r} holds {type(value).__name__} values rather "
        "than source names, so they cannot be recorded in the sources column. "
        "Convert it to strings first."
    )


def _best_first_positions(
    work: pd.DataFrame, score_column: str | None, *, higher_is_better: bool
) -> np.ndarray:
    """Return row positions best first; ties and missing scores keep row order.

    Without a score column this is just row order. A row with no score sorts
    after every row that has one. Sorting positions, rather than adding a helper
    column to the frame, leaves every caller column untouched.
    """
    if score_column is None:
        return np.arange(len(work))
    scores = pd.to_numeric(work[score_column], errors="coerce").to_numpy(
        dtype="float64"
    )
    keyed = -scores if higher_is_better else scores
    return np.argsort(keyed, kind="stable")


@beartype
def filter_by_properties(
    df: pd.DataFrame,
    filters: Sequence[PropertyFilter],
    *,
    on_missing: MissingValuePolicy,
    max_failures: _Int = 0,
    reason_column: str | None = None,
) -> pd.DataFrame:
    """Keep the compounds whose properties fall inside the given windows.

    ``on_missing`` has no default on purpose. A compound with no measured value
    for a filtered property has not failed that filter, and silently treating
    the two the same is how a pool shrinks for reasons nobody can explain.

    Args:
        df: Candidate pool.
        filters: Windows to apply. An empty sequence keeps everything.
        on_missing: What to do when a filtered property is null for a row.
            ``"drop"`` counts it as a failure, ``"keep"`` ignores it, and
            ``"error"`` raises. Use ``"error"`` when the pool is supposed to have
            been fully computed; it is checked for every filter before any row is
            judged, so it does not depend on which other filters a row fails.
            Under ``"drop"`` a missing value is one failure like any other, so
            ``max_failures`` can absorb it: with ``max_failures=1`` a compound
            missing one value is kept if every other window passes. To drop every
            compound with a missing value, leave ``max_failures`` at 0.
        max_failures: How many filters a compound may fail and still be kept.
            The default of 0 requires every filter to pass. Lipinski's rule of
            five, for instance, tolerates one violation: pass the four windows
            with ``max_failures=1``. A missing value counts as a failure only
            under ``on_missing="drop"``.
        reason_column: When given, no rows are removed. Instead every row is
            returned with this column set to why it would have been dropped (every
            failed window, joined by ``"; "``), or an empty string if it would
            have been kept. Use this to show a user why a pool shrank. It must
            not already be a column, so a structure or source column is never
            overwritten.

    Returns:
        Either the surviving rows, or, with ``reason_column``, every row plus the
        reason column. Input order and index are preserved.

    Raises:
        KeyError: If a filter names a column the frame does not have.
        TypeError: If a filtered column is not numeric, or ``max_failures`` is a
            bool, a numpy time span or a complex number.
        ValueError: If ``max_failures`` is negative, ``reason_column`` is already
            a column, or ``on_missing`` is ``"error"`` and a value is missing.
    """
    _refuse_odd_number("max_failures", max_failures)
    max_failures = int(max_failures)
    if max_failures < 0:
        raise ValueError(f"max_failures must not be negative, got {max_failures}.")
    _require_columns(df, [f.column for f in filters])
    if reason_column is not None and reason_column in df.columns:
        raise ValueError(
            f"{reason_column!r} is already a column; pass a different reason_column."
        )

    numeric = _numeric_columns(df, filters)
    if on_missing == "error":
        _require_no_missing(numeric)

    failure_count, reasons = _count_failures(
        numeric, filters, len(df), drop_missing=on_missing == "drop"
    )
    kept = failure_count <= max_failures

    if reason_column is not None:
        out = df.copy()
        out[reason_column] = [
            "" if kept[position] else "; ".join(reasons[position])
            for position in range(len(df))
        ]
        return out
    return df.iloc[np.flatnonzero(kept)].copy()


def _numeric_columns(
    df: pd.DataFrame, filters: Sequence[PropertyFilter]
) -> dict[str, np.ndarray]:
    """Return each filtered column as an array, with nulls as NaN.

    Raises:
        TypeError: If a filtered column is not numeric.
    """
    numeric: dict[str, np.ndarray] = {}
    for property_filter in filters:
        column = property_filter.column
        if column in numeric:
            continue
        if _is_date_like(df[column]):
            raise TypeError(
                f"Column {column!r} is not numeric, so it cannot be filtered on."
            )
        try:
            converted = pd.to_numeric(df[column], errors="raise")
        except (ValueError, TypeError) as error:
            raise TypeError(
                f"Column {column!r} is not numeric, so it cannot be filtered on."
            ) from error
        numeric[column] = _column_values(converted)
    return numeric


def _is_date_like(column: pd.Series) -> bool:
    """Return whether a column holds timestamps or durations.

    Both convert to whole numbers of nanoseconds without complaint, which would
    let a date pass as a property value and turn a missing date into the
    smallest whole number there is rather than into a missing value.
    """
    return bool(
        pd.api.types.is_datetime64_any_dtype(column)
        or pd.api.types.is_timedelta64_dtype(column)
    )


def _column_values(converted: pd.Series) -> np.ndarray:
    """Return a numeric column as an array that keeps its own precision.

    Widening every column to ``float64`` changes the numbers it holds: a
    ``float32`` 4.2 becomes 4.199999809, just below a bound of 4.2 written as an
    ordinary float, and a whole number above 2**53 cannot be held at all. The
    column's own precision is kept wherever it can carry the values and the
    missing-value marker, for a nullable or arrow-backed column as much as for a
    plain one. Only two kinds of column still widen to ``float64``: a column of
    whole numbers that has a missing value, since no whole number stands for
    one, and a column numbers were read into as objects.
    """
    dtype = converted.dtype
    if isinstance(dtype, np.dtype):
        if dtype.kind in "fiu":
            return converted.to_numpy(dtype=dtype)
        return converted.to_numpy(dtype="float64", na_value=np.nan)
    width = getattr(dtype, "numpy_dtype", None)
    if isinstance(width, np.dtype):
        if width.kind == "f":
            return converted.to_numpy(dtype=width, na_value=np.nan)
        if width.kind in "iu" and not converted.isna().any():
            return converted.to_numpy(dtype=width)
    return converted.to_numpy(dtype="float64", na_value=np.nan)


#: How a bound fails a value, and how it is rounded to compare with whole
#: numbers: ``v < b`` is ``v < ceil(b)`` and ``v <= b`` is ``v <= floor(b)``,
#: whatever ``b`` is, so a fractional bound on a column of counts is exact.
_COMPARISONS: Mapping[str, tuple[Callable[..., Any], Callable[[float], int]]] = (
    MappingProxyType(
        {
            "lt": (operator.lt, math.ceil),
            "le": (operator.le, math.floor),
            "gt": (operator.gt, math.floor),
            "ge": (operator.ge, math.ceil),
        }
    )
)


def _outside_bound(values: np.ndarray, bound: Any, comparison: str) -> np.ndarray:
    """Return which values fail one bound, compared in the column's own type."""
    compare, round_to_whole = _COMPARISONS[comparison]
    return compare(values, _comparable_bound(values, bound, round_to_whole))


def _comparable_bound(
    values: np.ndarray, bound: Any, round_to_whole: Callable[[float], int]
) -> Any:
    """Return ``bound`` expressed so it compares without widening the values.

    Widening is what a plain comparison does, and it moves the boundary: a
    ``float32`` 4.2 widens to 4.199999809, below a bound of 4.2 written as an
    ordinary float, and a whole number above 2**53 cannot be widened at all. So
    a bound is cast to the column's own float type instead, and on a column of
    whole numbers it is rounded in the direction that leaves the comparison
    unchanged. An infinite bound is already a boundary every type shares. A
    finite bound no whole-number column can hold is replaced by an infinity of
    the same sign, which every value of the column falls on the same side of,
    since casting it to the column's type would wrap it round. A finite bound
    too large for a narrow float column is widened to ``float64`` instead, which
    holds it and holds every value of the column exactly.
    """
    if not math.isfinite(bound):
        return bound
    if values.dtype.kind in "iu":
        whole = _as_whole(bound, round_to_whole)
        limits = np.iinfo(values.dtype)
        if limits.min <= whole <= limits.max:
            return whole
        return math.copysign(math.inf, whole)
    # What is left is a float column, the only other kind a column is read as,
    # and a bound a float can hold: PropertyFilter checked that.
    if abs(float(bound)) <= float(np.finfo(values.dtype).max):
        return values.dtype.type(bound)
    return np.float64(bound)


def _as_whole(bound: Any, round_to_whole: Callable[[float], int]) -> int:
    """Return a bound as the whole number it is compared against.

    A bound that is already a whole number is taken as it stands: rounding it
    would not move it, and a numpy integer has no rounding of its own, so
    rounding it goes through a float and loses every digit past the 53rd.
    Anything else is rounded in the direction that leaves the comparison
    unchanged.
    """
    if isinstance(bound, (int, np.integer)):
        return int(bound)
    return round_to_whole(bound)


def _require_no_missing(numeric: Mapping[str, np.ndarray]) -> None:
    """Raise if any filtered column has a missing value.

    Raises:
        ValueError: Naming the first column with a missing value.
    """
    for column, values in numeric.items():
        if np.isnan(values).any():
            raise ValueError(
                f"{column!r} is missing for at least one compound and "
                "on_missing is 'error'."
            )


def _count_failures(
    numeric: Mapping[str, np.ndarray],
    filters: Sequence[PropertyFilter],
    size: int,
    *,
    drop_missing: bool,
) -> tuple[np.ndarray, list[list[str]]]:
    """Return how many filters each row fails, and why, in filter order."""
    failure_count = np.zeros(size, dtype="int64")
    reasons: list[list[str]] = [[] for _ in range(size)]

    with np.errstate(invalid="ignore"):
        for property_filter in filters:
            values = numeric[property_filter.column]
            failed = np.zeros(size, dtype=bool)
            for bound, comparison in property_filter._comparisons():
                failed |= _outside_bound(values, bound, comparison)
            missing = np.isnan(values) if drop_missing else np.zeros(size, dtype=bool)

            failure_count += failed.astype("int64") + missing.astype("int64")
            for position in np.flatnonzero(failed):
                reasons[position].append(f"failed {property_filter.describe()}")
            for position in np.flatnonzero(missing):
                reasons[position].append(f"missing {property_filter.column}")
    return failure_count, reasons


@beartype
def allocate_budget(total: _Int, shares: Mapping[str, _Real]) -> dict[str, int]:
    """Split a whole-number budget across named shares.

    Uses the largest-remainder method, so the parts always sum to ``total``
    exactly rather than losing or gaining a compound to rounding. The split is
    worked out in exact arithmetic on the shares as written, a float being read
    as the decimal it prints as (``0.1`` is one tenth), so two remainders that
    are equal on paper are equal here and the tie rule below decides them
    instead of the rounding error of a division.

    Args:
        total: Number of slots to divide. Must not be negative.
        shares: Share per name. Need not sum to 1; they are normalized. Shares
            must not be negative and at least one must be positive. When the
            fractional remainders tie, the extra slot goes to the name that
            sorts last, so equal shares of ``score``, ``diversity`` and
            ``coverage`` give any extra slots to ``score`` first, then
            ``diversity``.

    Returns:
        A whole number of slots per name, summing to ``total``.

    Raises:
        ValueError: If ``total`` is negative, ``shares`` is empty, any share is
            negative, not a finite number (a whole number too large for a float
            included), their sum overflows, or all shares are zero.
        TypeError: If ``total`` or a share is a ``bool``, a numpy time span or
            a complex number.
    """
    _refuse_odd_number("total", total)
    total = int(total)
    if total < 0:
        raise ValueError(f"total must not be negative, got {total}.")
    values = _require_valid_shares(shares)
    # Fractions do not overflow and do not round, so a huge share needs no
    # scaling and a tie on paper is a tie here.
    written = {name: Fraction(repr(value)) for name, value in values.items()}
    denominator = sum(written.values())

    exact = {name: total * value / denominator for name, value in written.items()}
    allocation = {name: math.floor(value) for name, value in exact.items()}

    remaining = total - sum(allocation.values())
    if remaining:
        by_remainder = sorted(
            exact, key=lambda name: (exact[name] - allocation[name], name), reverse=True
        )
        for name in by_remainder[:remaining]:
            allocation[name] += 1
    return allocation


def _require_valid_shares(shares: Mapping[str, _Real]) -> dict[str, float]:
    """Return ``shares`` as floats, or raise if they cannot split a budget.

    The one definition of a usable ``shares`` mapping, shared by
    :func:`allocate_budget` and :func:`select_batch`, so a mistake is reported
    whatever the pool size or budget rather than only when the budget is smaller
    than the pool.

    Raises:
        ValueError: If ``shares`` is empty, any share is negative, NaN, infinite
            or a whole number too large for a float, their sum overflows, or no
            share is positive.
    """
    if not shares:
        raise ValueError("shares must name at least one strategy.")
    values: dict[str, float] = {}
    for name, value in shares.items():
        _refuse_odd_number(f"share {name!r}", value)
        try:
            values[name] = float(value)
        except OverflowError as error:
            raise ValueError(
                f"shares must be finite numbers, but share {name!r} is a whole "
                "number too large to be one."
            ) from error
    not_finite = {
        name: value for name, value in values.items() if not math.isfinite(value)
    }
    if not_finite:
        raise ValueError(f"shares must be finite numbers, got {dict(shares)}.")
    if any(value < 0 for value in values.values()):
        raise ValueError(f"shares must not be negative, got {dict(shares)}.")
    total = sum(values.values())
    if not math.isfinite(total):
        raise ValueError(
            f"shares must be finite numbers, but their sum overflows: {dict(shares)}."
        )
    if total <= 0:
        raise ValueError("at least one share must be positive.")
    return values


@beartype
def pick_diverse(
    df: pd.DataFrame,
    count: _Int,
    *,
    smiles_column: str = "smiles",
    score_column: str | None = None,
    higher_is_better: bool = True,
    seed: _Int = CANDIDATE_DEFAULT_SEED,
    radius: int = CANDIDATE_MORGAN_RADIUS,
    n_bits: int = CANDIDATE_MORGAN_BITS,
) -> pd.DataFrame:
    """Pick a structurally spread-out subset, using RDKit's MaxMin algorithm.

    MaxMin repeatedly takes the compound furthest from everything already
    picked, which gives a spread across the pool rather than a cluster around
    whatever scored best. That is also its weakness: it is drawn to outliers, so
    a pool containing junk fragments or odd structures will have them picked
    early. Apply :func:`filter_by_properties` first so the pool it sees is
    already drug-like.

    The pick is repeatable: the same pool and seed give the same subset, and the
    subset does not depend on the order of the rows, because compounds are
    considered in canonical-SMILES order, so a structure respelled differently
    is picked alike. Rows that are the same structure written the same way are
    interchangeable to the picker and fall back to row position, so
    :func:`deduplicate` first if they differ in other columns. With ``score_column`` the best-scoring
    compound is always the first pick, which leaves the picker nothing to
    choose at random: the seed then has no effect and the result is fully
    determined by the pool. Without it the seed chooses the starting compound,
    and different seeds give different subsets.

    Diversity is measured on ``smiles_column`` exactly as written, with no
    salt stripping or neutralizing, so a counter-ion adds fingerprint bits and
    changes which compounds are spread furthest apart. After :func:`deduplicate`
    pass ``smiles_column="structure_key"``, which holds the normalized
    structure.

    Rows whose structure is missing, empty, cannot be parsed, or is too large
    (:data:`~deeporigin.utils.constants.CANDIDATE_MAX_ATOMS`) are not eligible,
    and a :class:`UserWarning` says how many were left out. A bare ion or
    solvent such as ``[Na+]`` is eligible, and as an outlier MaxMin picks it
    early, so deduplicate or filter first. Cost grows with the
    pool size times ``count``; expect minutes, not seconds, for a six-figure pool.

    Args:
        df: Pool to pick from.
        count: How many to pick. More than the pool holds returns the whole
            eligible pool.
        smiles_column: Column holding each row's structure. It is fingerprinted
            as written; use ``"structure_key"`` after :func:`deduplicate` so
            salts and charge states do not affect the spread.
        score_column: Column to anchor the first pick on. ``None`` leaves the
            starting point to the seed; with a column the seed has no effect.
        higher_is_better: Whether a larger score is better.
        seed: Seed for the picker, from 0 to 2**31 - 1. A negative seed is
            rejected because RDKit treats it as 'random' and the pick would stop
            being repeatable; a larger one overflows RDKit's 32-bit seed.
        radius: Morgan fingerprint radius, 0 or more.
        n_bits: Morgan fingerprint length, 1 or more.

    Returns:
        The picked rows, in input order, with their original index.

    Raises:
        KeyError: If a named column is not in the frame.
        ValueError: If ``count`` is negative, ``seed`` is outside 0 to 2**31 - 1,
            ``radius`` is negative or ``n_bits`` is below 1.
        TypeError: If ``score_column`` has values but none of them is numeric, or
            ``count``, ``seed``, ``radius`` or ``n_bits`` is a ``bool``, a
            numpy time span or a complex number.

    Warns:
        UserWarning: If some ``score_column`` values are not numeric, or no row
            has one, since the score then anchors nothing.
    """
    _refuse_odd_number("count", count)
    _refuse_odd_number("seed", seed)
    _refuse_odd_number("radius", radius)
    _refuse_odd_number("n_bits", n_bits)
    count = int(count)
    seed = int(seed)
    _require_columns(df, [smiles_column] + ([score_column] if score_column else []))
    if count < 0:
        raise ValueError(f"count must not be negative, got {count}.")
    _require_valid_seed(seed)
    if radius < 0 or n_bits < 1:
        raise ValueError(
            f"radius must be at least 0 and n_bits at least 1, got {radius} and "
            f"{n_bits}."
        )
    _check_score_column(df, score_column, "pick_diverse")

    positions, excluded = _diverse_positions(
        df,
        count,
        smiles_column=smiles_column,
        score_column=score_column,
        higher_is_better=higher_is_better,
        seed=seed,
        radius=radius,
        n_bits=n_bits,
    )
    _warn_excluded(excluded, len(df), smiles_column, "pick_diverse", _UNUSABLE)
    return df.iloc[positions].copy()


def _morgan_generator(
    radius: int = CANDIDATE_MORGAN_RADIUS, n_bits: int = CANDIDATE_MORGAN_BITS
) -> Any:
    """Return the fingerprint generator structural diversity is measured with."""
    return rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)


def _diverse_positions(
    df: pd.DataFrame,
    count: int,
    *,
    smiles_column: str,
    score_column: str | None,
    higher_is_better: bool,
    seed: int,
    radius: int,
    n_bits: int,
) -> tuple[list[int], int]:
    """Return the sorted row positions MaxMin picks, and how many rows were ineligible.

    The rows are parsed even when nothing is asked for, so a caller probing a
    pool with a count of zero still learns how many of its rows have no usable
    structure; fingerprints are only built when there is something to pick.
    """
    if df.empty:
        return [], 0

    generator = _morgan_generator(radius, n_bits) if count else None
    smiles_values = df[smiles_column].to_numpy(dtype=object)
    with rdBase.BlockLogs():
        positions, fingerprints, unparsed = _parse_in_structure_order(
            smiles_values, generator
        )
    if count == 0 or not positions:
        return [], len(unparsed)

    structures = dict(zip(positions, fingerprints, strict=True))
    anchor = None
    if score_column is not None:
        anchor = _best_scoring_key(
            df[score_column].iloc[positions],
            positions,
            higher_is_better=higher_is_better,
        )
    picked = _pick_spread(structures, positions, count, anchor=anchor, seed=seed)
    return sorted(picked), len(unparsed)


def _pick_spread(
    structures: Mapping[int, Any],
    candidates: Sequence[int],
    count: int,
    *,
    already: Sequence[int] = (),
    anchor: int | None = None,
    seed: int,
) -> list[int]:
    """Return the ``count`` keys MaxMin spreads furthest apart, extending ``already``.

    ``structures`` holds one fingerprint per usable row, keyed however the
    caller keys its rows and in the order ties are broken by. ``already`` names
    rows an earlier pass of the same batch took: the picker is given them as
    its first picks, so what it takes now extends that pass instead of starting
    again and landing on structures the batch already holds. MaxMin is greedy,
    so two passes together take what one pass of their combined size would.
    """
    if count >= len(candidates):
        return list(candidates)
    taken = list(already)
    fingerprints = [structures[key] for key in (*taken, *candidates)]
    first_picks = list(range(len(taken)))
    if anchor is not None:
        first_picks.append(len(taken) + candidates.index(anchor))
    picked = rdSimDivPickers.MaxMinPicker().LazyBitVectorPick(
        fingerprints,
        len(fingerprints),
        len(taken) + count,
        firstPicks=first_picks,
        seed=seed,
    )
    offset = len(taken)
    return [candidates[int(index) - offset] for index in picked if int(index) >= offset]


def _best_scoring_key(
    column: pd.Series, keys: Sequence[int], *, higher_is_better: bool
) -> int | None:
    """Return the key of the best-scoring row, or ``None`` if none has a score.

    ``column`` holds the candidates' scores in the order of ``keys``, so among
    equal scores the first in structure order wins. Anything that does not read
    as a number is no score.
    """
    scores = pd.to_numeric(column, errors="coerce").to_numpy(dtype="float64")
    if scores.size == 0 or np.isnan(scores).all():
        return None
    best = np.nanargmax(scores) if higher_is_better else np.nanargmin(scores)
    return int(keys[int(best)])


@beartype
def select_batch(
    df: pd.DataFrame,
    budget: _Int,
    *,
    score_column: str | None = None,
    higher_is_better: bool = True,
    group_column: str | None = None,
    smiles_column: str = "smiles",
    shares: Mapping[str, _Real] | None = None,
    seed: _Int = CANDIDATE_DEFAULT_SEED,
    strategy_column: str = CANDIDATE_SELECTED_BY_COLUMN,
    drop_unparsable: bool = True,
) -> pd.DataFrame:
    """Cut a pool down to a budget, balancing score, diversity and coverage.

    The budget is split three ways:

    - **score** takes the best-scoring compounds outright.
    - **diversity** takes a structurally spread subset of what is left, anchored
      on the best-scoring remaining compound, so the batch is not all one
      chemotype. See :func:`pick_diverse` for its bias towards outliers.
    - **coverage** takes the best remaining compound from each distinct group in
      ``group_column``, round-robin, so every group is represented before any
      group gets a second slot. Groups are visited best first, so when the share
      is smaller than the number of groups it is the strongest groups that are
      represented. This is a coarse notion of coverage: within a group it takes
      the best by score, which may be near-duplicates, and a very large group
      does not crowd out small ones but does soak up whatever share is left once
      they are exhausted. Rows with no group are not eligible for it.

    A strategy that cannot fill its share hands the remainder on in the order
    score, diversity, coverage, and what the last cannot fill is offered to each
    of them once more, in the same order. This happens routinely: without
    ``score_column`` and ``group_column`` only diversity can take rows, so by
    default the whole budget is the spread that :func:`pick_diverse` would pick;
    with a score column an unfillable share goes to the best scores. A later
    diversity pass continues the earlier one rather than starting again, so no
    structure is picked for being far from a batch it is already in. Only if
    every strategy runs dry while budget remains is the rest taken in structure
    order and labelled ``fill``. A pool no larger than the budget is returned
    whole, labelled ``all``. Every row records which in ``strategy_column``, so a
    share that never filled is visible in the output.

    The result is repeatable and independent of row order: the same pool and
    seed give the same batch, and ties in score are broken by canonical SMILES
    rather than by position, so a structure respelled differently ties alike.
    Rows that are the same structure written the same way fall back to position,
    so :func:`deduplicate` first if their other columns differ.

    Args:
        df: Candidate pool, already filtered.
        budget: Total compounds to select.
        score_column: Column to rank by. ``None`` disables the score strategy
            and hands its share on. Rows with no score are never chosen by score.
        higher_is_better: Whether a larger score is better.
        group_column: Column naming each compound's group, for coverage.
            ``None`` disables the coverage strategy and hands its share on.
        smiles_column: Column holding each row's structure, for diversity. It
            is fingerprinted exactly as written, so a salt form and its free base
            are measured as different structures; after :func:`deduplicate` pass
            ``"structure_key"``, the normalized structure.
        shares: Split of the budget. Defaults to
            :data:`~deeporigin.utils.constants.CANDIDATE_DEFAULT_BUDGET_SHARES`
            (0.5 / 0.3 / 0.2).
        seed: Seed for the diversity pick, from 0 to 2**31 - 1. The diversity
            pick starts from the best-scoring remaining compound when
            ``score_column`` is given, so the seed then has no effect; it
            only varies the batch when the pick has no score to anchor on.
        strategy_column: Column to record which strategy took each row. Must
            not already be a column.
        drop_unparsable: Exclude rows whose structure is missing, empty, cannot
            be parsed, or is too large. They cannot be run through a
            calculation, so by default they never take a slot, and a
            :class:`UserWarning` says how many were left out.

    Returns:
        The selected rows in input order and with their original index, with
        ``strategy_column`` added. Works with any index, including a duplicated
        or non-monotonic one.

    Raises:
        KeyError: If a named column is not in the frame.
        ValueError: If ``budget`` is negative, ``seed`` is outside 0 to
            2**31 - 1, ``shares`` is empty, names an unknown strategy, has a
            negative or non-finite share, shares that sum to infinity, or no
            positive share (whatever the budget and pool size), or
            ``strategy_column`` already exists.
        TypeError: If ``score_column`` has values but none of them is numeric,
            or ``group_column`` holds values that cannot be grouped, such as
            lists (raised when the coverage strategy runs), or ``budget``,
            ``seed`` or a share is a ``bool``, a numpy time span or a complex
            number.

    Warns:
        UserWarning: If some ``score_column`` values are not numeric, or no row
            has one, since the score then ranks nothing.
    """
    _refuse_odd_number("budget", budget)
    _refuse_odd_number("seed", seed)
    budget = int(budget)
    seed = int(seed)
    if budget < 0:
        raise ValueError(f"budget must not be negative, got {budget}.")
    _require_valid_seed(seed)

    needed = [smiles_column]
    if score_column is not None:
        needed.append(score_column)
    if group_column is not None:
        needed.append(group_column)
    _require_columns(df, needed)
    _check_score_column(df, score_column, "select_batch")
    if strategy_column in df.columns:
        raise ValueError(
            f"{strategy_column!r} is already a column; pass a different strategy_column."
        )

    resolved_shares = (
        dict(shares) if shares is not None else dict(CANDIDATE_DEFAULT_BUDGET_SHARES)
    )
    unknown = sorted(set(resolved_shares) - set(CANDIDATE_SELECTION_STRATEGIES))
    if unknown:
        raise ValueError(
            f"Unknown selection strategies {unknown}. "
            f"Allowed: {list(CANDIDATE_SELECTION_STRATEGIES)}"
        )
    # Validated here, not only when the budget is split, so a bad share is
    # reported on a small test pool exactly as it is on the production one.
    _require_valid_shares(resolved_shares)

    # Everything below works on a frame whose labels are the row positions, so
    # selection never depends on what the caller's index looks like. The
    # caller's own index is restored from `df` at the end.
    work = df.reset_index(drop=True)

    # Fixed processing order, so ties and picks do not depend on row order. The
    # pool is parsed once here and every diversity pass reads what came out,
    # rather than parsing the rows still in play over again.
    splitting = 0 < budget < len(work)
    with rdBase.BlockLogs():
        parsable, fingerprints, unparsed = _parse_in_structure_order(
            work[smiles_column].to_numpy(dtype=object),
            _morgan_generator() if splitting else None,
        )
    if drop_unparsable:
        _warn_excluded(
            len(unparsed), len(work), smiles_column, "select_batch", _UNUSABLE
        )
        order = parsable
    else:
        order = parsable + unparsed
    pool = work.iloc[order]

    if budget == 0 or pool.empty:
        taken: dict[int, str] = {}
    elif budget >= len(pool):
        taken = {int(label): "all" for label in pool.index}
    else:
        taken = _split_budget(
            pool,
            budget,
            resolved_shares,
            score_column=score_column,
            higher_is_better=higher_is_better,
            group_column=group_column,
            structures=dict(zip(parsable, fingerprints, strict=True)),
            seed=seed,
        )

    positions = sorted(taken)
    selected = df.iloc[positions].copy()
    selected[strategy_column] = [taken[position] for position in positions]
    return selected


@dataclass
class _Selection:
    """The state of one batch selection: what is left, and what has been taken."""

    remaining: pd.DataFrame
    score_column: str | None
    higher_is_better: bool
    group_column: str | None
    structures: Mapping[int, Any]
    seed: int
    taken: dict[int, str] = field(default_factory=dict)

    def run(self, strategy: str, quota: int) -> int:
        """Take up to ``quota`` rows with ``strategy``; return how many were taken."""
        if quota <= 0:
            return 0
        if strategy == "score":
            labels = _pick_by_score(
                self.remaining, quota, self.score_column, self.higher_is_better
            )
        elif strategy == "diversity":
            labels = self._pick_diverse(quota)
        else:
            labels = _pick_for_coverage(
                self.remaining,
                quota,
                self.group_column,
                self.score_column,
                self.higher_is_better,
            )
        for label in labels:
            self.taken[int(label)] = strategy
        self.remaining = self.remaining.drop(index=list(labels))
        return len(labels)

    def _pick_diverse(self, quota: int) -> pd.Index:
        """Return the labels of a diversity pass, extending any earlier one.

        A share no other strategy can use reaches diversity a second time. The
        rows the first pass took are handed to the picker as its starting
        point, so the second pass spreads out from them instead of re-picking
        structures the batch already holds.
        """
        eligible = set(self.remaining.index)
        candidates = [key for key in self.structures if key in eligible]
        if not candidates:
            return pd.Index([])
        already = [
            label for label, strategy in self.taken.items() if strategy == "diversity"
        ]
        anchor = None
        if self.score_column is not None:
            anchor = _best_scoring_key(
                self.remaining[self.score_column].loc[candidates],
                candidates,
                higher_is_better=self.higher_is_better,
            )
        return pd.Index(
            _pick_spread(
                self.structures,
                candidates,
                quota,
                already=already,
                anchor=anchor,
                seed=self.seed,
            )
        )

    def hand_on(self, carry: int) -> int:
        """Offer ``carry`` unfilled slots to each strategy in turn, once.

        A share one strategy cannot use reaches one that has rows left. One
        round is enough: a strategy takes every row it can, so what it leaves
        is what it had no row for, and no later strategy gives it one back.
        Returns what is still unplaced, which is nonzero only when every
        strategy ran dry.
        """
        for strategy in CANDIDATE_SELECTION_STRATEGIES:
            carry -= self.run(strategy, carry)
        return carry


def _split_budget(
    pool: pd.DataFrame,
    budget: int,
    shares: Mapping[str, float],
    *,
    score_column: str | None,
    higher_is_better: bool,
    group_column: str | None,
    structures: Mapping[int, Any],
    seed: int,
) -> dict[int, str]:
    """Run the strategies over ``pool`` and return ``{row label: strategy}``."""
    quotas = allocate_budget(budget, shares)
    state = _Selection(
        remaining=pool,
        score_column=score_column,
        higher_is_better=higher_is_better,
        group_column=group_column,
        structures=structures,
        seed=seed,
    )

    # First pass: each strategy takes its own share plus whatever the one before
    # it could not fill.
    carry = 0
    for strategy in CANDIDATE_SELECTION_STRATEGIES:
        quota = quotas.get(strategy, 0) + carry
        carry = quota - state.run(strategy, quota)

    # Whatever the last strategy could not fill is offered to each strategy in
    # turn, so a share that one strategy cannot use (coverage with no group
    # column, say) goes to a strategy that still has rows, not to a fill.
    carry = state.hand_on(carry)

    # Every strategy ran dry while budget remained. Fill from what is left, in
    # structure order, and say so rather than pretending a strategy chose.
    for label in list(state.remaining.index)[:carry]:
        state.taken[int(label)] = "fill"
    return state.taken


def _pick_by_score(
    df: pd.DataFrame,
    count: int,
    score_column: str | None,
    higher_is_better: bool,
) -> pd.Index:
    """Return the labels of the ``count`` best-scoring rows."""
    if score_column is None or df.empty or count <= 0:
        return pd.Index([])
    scores = pd.to_numeric(df[score_column], errors="coerce").to_numpy(dtype="float64")
    ordered = _best_first_positions(df, score_column, higher_is_better=higher_is_better)
    ordered = ordered[~np.isnan(scores[ordered])]
    return df.index[ordered[:count]]


def _pick_for_coverage(
    df: pd.DataFrame,
    count: int,
    group_column: str | None,
    score_column: str | None,
    higher_is_better: bool,
) -> pd.Index:
    """Return labels spreading ``count`` slots across the distinct groups.

    Takes the best remaining row of each group in turn, so every group is
    represented before any group receives a second slot. Groups are visited in
    the order of their best member, so a share smaller than the number of groups
    goes to the strongest groups rather than to whichever sort first by name.
    """
    if group_column is None or df.empty or count <= 0:
        return pd.Index([])

    grouped = df[df[group_column].notna()]
    if grouped.empty:
        return pd.Index([])

    grouped = grouped.iloc[
        _best_first_positions(grouped, score_column, higher_is_better=higher_is_better)
    ]

    # Insertion order is the visiting order: best group first.
    queues: dict[Any, list[int]] = {}
    try:
        for label, group in zip(grouped.index, grouped[group_column], strict=True):
            queues.setdefault(group, []).append(int(label))
    except TypeError as error:
        raise TypeError(
            f"Column {group_column!r} holds values that cannot be grouped (for "
            "example lists). Use a hashable value such as a string or a number."
        ) from error
    return pd.Index(_round_robin(queues.values(), count))


def _round_robin(queues: Iterable[Sequence[int]], count: int) -> list[int]:
    """Take one from each queue in turn until ``count`` are taken or all are empty.

    A queue that has run out leaves the rotation, so the work is the number of
    rows taken, not the longest queue times the number of queues: a pool with
    thousands of one-member groups and one huge group stays linear.
    """
    chosen: list[int] = []
    active = [queue for queue in queues if queue]
    depth = 0
    while active and len(chosen) < count:
        for queue in active:
            chosen.append(queue[depth])
            if len(chosen) == count:
                return chosen
        depth += 1
        active = [queue for queue in active if len(queue) > depth]
    return chosen


def _parse_in_structure_order(
    values: Sequence[Any], generator: Any = None
) -> tuple[list[int], list[Any], list[int]]:
    """Parse every value, and order the usable ones by structure.

    Processing rows in structure order, rather than in the order they arrived, is
    what makes selection independent of row order. The order is the canonical
    SMILES, so two spellings of one structure sort and fingerprint alike, then
    the SMILES as written, then the position. Only rows that are the same
    structure written the same way fall back to position; deduplicate first if
    their other columns differ. The caller suppresses RDKit's logs.

    Args:
        values: The structure column.
        generator: A fingerprint generator, to fingerprint each usable row in the
            same pass. ``None`` skips fingerprints.

    Returns:
        The positions of the usable rows in structure order, their fingerprints
        in the same order (empty with no ``generator``), and the positions of
        the rows with no usable structure.
    """
    keyed: list[tuple[str, str, int, Any]] = []
    unparsed: list[int] = []
    for position, value in enumerate(values):
        mol = _parse_eligible(value)
        if mol is None:
            unparsed.append(position)
            continue
        fingerprint = generator.GetFingerprint(mol) if generator is not None else None
        keyed.append((Chem.MolToSmiles(mol), value, position, fingerprint))
    keyed.sort(key=lambda entry: entry[:3])
    return (
        [entry[2] for entry in keyed],
        [entry[3] for entry in keyed] if generator is not None else [],
        unparsed,
    )


def _require_valid_seed(seed: int) -> None:
    """Raise if ``seed`` is outside what RDKit's picker accepts.

    Raises:
        ValueError: If ``seed`` is negative, which RDKit treats as 'random', or
            above :data:`~deeporigin.utils.constants.CANDIDATE_MAX_SEED`, which
            overflows its 32-bit seed.
    """
    if seed < 0:
        raise ValueError(
            f"seed must not be negative, got {seed}. RDKit treats a negative seed "
            "as 'random', which would make the pick unrepeatable."
        )
    if seed > CANDIDATE_MAX_SEED:
        raise ValueError(
            f"seed must be at most {CANDIDATE_MAX_SEED} (2**31 - 1), got {seed}. "
            "RDKit's picker stores its seed in a signed 32-bit integer."
        )


def _check_score_column(
    df: pd.DataFrame, score_column: str | None, caller: str
) -> None:
    """Refuse a score column that is not numeric, and warn about a weak one.

    A score that cannot be read as numbers would otherwise be treated as 'no
    row has a score', silently turning scoring off. Values that are null are
    simply unscored; values that are present but not numeric are a mistake. A
    column of timestamps or durations reads as whole numbers of nanoseconds, so
    it is refused by its type rather than ranking rows by date.

    Raises:
        TypeError: If the column has values but none of them is numeric, or it
            holds timestamps or durations.

    Warns:
        UserWarning: If some values are not numeric, or no row has a score.
    """
    if score_column is None or df.empty:
        return
    column = df[score_column]
    if _is_date_like(column):
        raise TypeError(
            f"{caller}: score column {score_column!r} is not numeric, so it "
            "cannot be used to rank rows."
        )
    converted = pd.to_numeric(column, errors="coerce")
    present = int(column.notna().sum())
    unreadable = int((column.notna() & converted.isna()).sum())
    if present and unreadable == present:
        raise TypeError(
            f"{caller}: score column {score_column!r} is not numeric, so it "
            "cannot be used to rank rows."
        )
    if unreadable:
        _warn(
            f"{caller}: {unreadable} of {len(df)} values in score column "
            f"{score_column!r} are not numeric and are treated as having no score."
        )
    elif not present:
        _warn(
            f"{caller}: no row has a value in score column {score_column!r}, so "
            "nothing can be ranked by score."
        )


def _require_columns(df: pd.DataFrame, columns: Iterable[str]) -> None:
    """Raise if any named column is absent or its label is not unique.

    Raises:
        KeyError: Naming every missing column at once, rather than the first.
        ValueError: If a named column label appears more than once, since the
            column would then be a frame rather than a series.
    """
    wanted = set(columns)
    missing = sorted(column for column in wanted if column not in df.columns)
    if missing:
        raise KeyError(
            f"DataFrame is missing column(s) {missing}. Present: {list(df.columns)}"
        )
    _require_unique_labels(df, wanted)


def _require_unique_labels(df: pd.DataFrame, columns: Iterable[str]) -> None:
    """Raise if any named column label appears more than once.

    A column that is not there passes: this only guards against a label that
    would hand back a frame where a series is expected.

    Raises:
        ValueError: Naming every repeated label at once.
    """
    repeated = sorted(set(df.columns[df.columns.duplicated()]) & set(columns), key=str)
    if repeated:
        raise ValueError(
            f"Column label(s) {repeated} appear more than once in the DataFrame, so "
            "it is ambiguous which one to use. Rename or drop the duplicates first."
        )
