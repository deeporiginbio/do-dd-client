"""R-group decomposition of structures against a caller-supplied core.

The functions in this module are pure: they take a pandas DataFrame of
structures and a core, and return a DataFrame. They make no network or
platform calls.

The decomposition itself is done by RDKit's
[`rdRGroupDecomposition` :octicons-link-external-16:](https://www.rdkit.org/docs/source/rdkit.Chem.rdRGroupDecomposition.html).
This module wraps it so that every input row is accounted for in the output:
a structure that cannot be parsed, has more than one fragment, does not
contain the core, or matches the core in more than one place is returned with
a status and a reason, never silently dropped.

Conventions:

- Output has exactly one row per input row, in the input order, with the input
  index and columns preserved, unless `successes_only=True` is passed, which
  keeps only the rows that decomposed.
- R-group columns are named `R1`, `R2`, ... and follow the attachment-point
  labels of the core (the atom map numbers in `[*:1]`, between 1 and 99).
  Either label every attachment point of the core or none of them, and give
  each one its own label. If none
  is labelled (for example `*` or `[R1]`), RDKit numbers them; write `[*:n]`
  to choose the numbers. A core that labels some attachment points and not
  others is rejected, because RDKit would drop the substituent at an
  unlabelled one. R-group cells are SMILES that keep the attachment point,
  for example `C[*:1]`.
- A degree constraint on a core atom (`[cD3]`) is matched on the heavy atoms
  when the places the core occupies are counted, while RDKit adds the
  hydrogens when it decomposes, so the two can disagree. A structure RDKit
  accepted is then returned with the status `"error"` rather than with a
  decomposition whose match count is unknown.
- An attachment atom only marks a position. RDKit ignores any other
  constraint written on it (ring membership, degree, charge, hydrogen count,
  and so on, as in `[*;R0:1]` or `[*;+:1]`), so such a constraint does not
  restrict which structures match. Explicit hydrogens in the core (`[H]` or
  `[#1]`) are removed as the core is parsed, whichever `core_format` is used, so
  they do not restrict either: an `[H]` written on a core atom does not
  require that atom to carry a hydrogen. An explicit hydrogen bonded to more
  than one atom is rejected. To restrict the substituents, filter the R-group
  columns of the result.
- An R-group that is a hydrogen is reported as `[H][*:n]`. It is not dropped
  and it is not turned into an empty value, and `rgroup_count` does not count
  it. A deuterium or tritium R-group is reported as `[2H][*:n]` or `[3H][*:n]`
  (and is not counted either) only when another structure in the call has a
  non-hydrogen substituent at that position, and not with
  `only_match_at_rgroups=True`.
  Otherwise it comes back as `[H][*:n]`, or as no R-group at all at a position
  the core does not label, and the isotope stays in `rgroup_core`. Every
  labelled attachment point of the core always gets its column, even if it is
  hydrogen for every structure.
  In the default mode (`only_match_at_rgroups=False`), substituents at
  positions the core does not label add further R-group columns, but only
  when some structure in the call has one, so the columns can differ between
  calls and concatenating separate results can leave missing cells in rows
  whose status is `"ok"`. With `only_match_at_rgroups=True` the columns are
  fixed by the core. If no structure in the call decomposes, there are no
  R-group columns.
- Stereochemistry on R-groups is preserved as written in the input structure.
  Stereochemistry on atoms that belong to the core is generally not carried:
  structures that differ only there (for example the cis and trans isomers of
  1,4-dimethylcyclohexane, against a cyclohexane core) give identical rows.
  It can be kept in `rgroup_core` where the core labels the attachment points
  on those atoms: against `[*:1]C1CCC([*:2])CC1` the two isomers have the same
  R-group cells but different `rgroup_core`. For a stereocentre that carries an
  attachment point, the configuration can also change which substituent is
  reported as R1 and which as R2 (against `[*:1][C@H](F)c1ccccc1`, the two
  enantiomers of `CC(F)c1ccccc1` swap R1 and R2).
- A substituent that is fused or bridged to the core (for example the
  five-membered ring of indole against a benzene core) is returned by RDKit as
  a fragment with two attachment points, and it appears in each R column it is
  attached to. Such a cell may not be valid SMILES (aromatic atoms joined to
  the attachment point by `:` bonds), so the row is flagged with
  `rgroup_fused`; the status stays `"ok"`, because no part of the structure is
  missing, but a caller that parses the R-group cells or compares them between
  rows should look at the flag first. `rgroup_count` counts such a fragment
  once, however many attachment points it occupies. The second ring of
  naphthalene against a benzene core is fused in the same way, but the core
  matches naphthalene in two places, so that row is `"ambiguous"` unless
  `allow_multiple_matches=True` is given.
- Two substituents on the same atom of the core, where the core does not
  label that atom (for example the two methyl groups of 1,1-dimethylcyclohexane
  against a cyclohexane core), are returned in one cell as fragments joined by
  a dot, such as `C[*:2].C[*:2]`. `rgroup_count` counts each fragment. Label
  the atom in the core (`C1CCCCC1[*:1]`) to get one column per substituent.
- Rows with a status other than `"ok"` have a missing value in all R-group
  cells (except `"ambiguous"` rows, which carry RDKit's chosen decomposition,
  see below). An `"ok"` row can also have a missing value in a cell when that
  position does not exist for the structure (for example a core written with
  alternatives such as `[c,n]` that matched a nitrogen). A missing value is
  NaN or `pd.NA`, or `None` in the text columns on older pandas versions, so
  test for it with `pd.isna`, not `is None`.
"""

from collections.abc import Sequence
import inspect
import os
import re
import threading
from typing import Literal, Protocol, runtime_checkable
import warnings

from beartype import beartype
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import rdRGroupDecomposition as rgd

RGroupStatus = Literal[
    "ok", "ambiguous", "no_core_match", "multiple_fragments", "parse_error", "error"
]
CoreFormat = Literal["smarts", "smiles"]
CoreSource = Literal["given", "mcs"]

STATUS_COLUMN = "rgroup_status"
REASON_COLUMN = "rgroup_reason"
CORE_COLUMN = "rgroup_core"
N_MATCHES_COLUMN = "rgroup_n_core_matches"
N_RGROUPS_COLUMN = "rgroup_count"
FUSED_COLUMN = "rgroup_fused"

_RESERVED_COLUMNS = (
    STATUS_COLUMN,
    REASON_COLUMN,
    CORE_COLUMN,
    N_MATCHES_COLUMN,
    N_RGROUPS_COLUMN,
    FUSED_COLUMN,
)

# a hydrogen R-group, including the isotopes `[2H]` and `[3H]`
_HYDROGEN_RGROUP = re.compile(r"^\[\d*H\]\[\*:\d+\]$")
# an attachment point as RDKit writes it into an R-group cell
_RGROUP_ATTACHMENT = re.compile(r"\[\*:\d+\]")
# attachment points written as a plain wildcard: `*`, `[*:1]`, `[1*]`, `[1*:1]`,
# `[#0:1]`. Any other query atom that hangs off the core by a single bond (for
# example `[R1]` or `[#0;D1:1]`) is also an attachment point to RDKit, see
# `_is_attachment_atom`.
_ATTACHMENT_ATOM = re.compile(r"^\[?\d*(\*|#0)(:\d+)?\]?$")
# RDKit writes R-group labels into an atom map number or isotope and cannot
# represent a label of 100 or more
_MAX_ATTACHMENT_LABEL = 99
# a cell of about 20,000 atoms (a long chain or deeply nested branches) made RDKit
# crash the Python process with a segmentation fault, which cannot be caught, and
# a 15,000-atom chain took about 25 s; such a cell is rejected as a parse error
# instead of being handed to RDKit
_MAX_SMILES_CHARS = 5000
_MAX_ATOMS = 500
# number of distinct structures above which a core with no labelled attachment
# point is worth a warning: RDKit's run time and memory grow faster than
# linearly, and labelling the attachment points cuts both by several times
_SLOW_UNLABELLED_SET = 200
# explicit hydrogens written in a core, which are removed as it is parsed, see
# `_drop_explicit_hydrogens`
_EXPLICIT_HYDROGEN_ATOM = re.compile(r"^\[(H|#1)\]$")
_RGROUP_COLUMN = re.compile(r"^R(\d+)$")
# dtype of the text columns, fixed so that it does not depend on the data
# (an empty frame, or one where every reason is None, would otherwise infer a
# different dtype); the same dtype pandas infers for a column of strings
_TEXT_DTYPE = pd.Series(["x"]).dtype
# RDKit's decomposer and its log handling are process-global, so calls into
# it are serialised, see `decompose_rgroups`
_RDKIT_LOCK = threading.Lock()


def _reset_lock_in_child() -> None:
    """Give a forked child a fresh lock.

    A lock held by another thread at the moment of `fork()` stays locked in the
    child, where nothing can ever release it, so `decompose_rgroups` would
    hang forever there.
    """
    global _RDKIT_LOCK
    _RDKIT_LOCK = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_lock_in_child)
# lines of `Atom.DescribeQuery()` that constrain the element or the aromaticity
# of an atom; the atomic number is handled separately
_ELEMENT_QUERY = re.compile(
    r"^\s*(AtomType|RecursiveStructure|AtomIsAromatic|AtomIsAliphatic)\b"
)
_ATOMIC_NUMBER_QUERY = re.compile(r"^\s*AtomAtomicNum (\d+) (!?=) val")


@runtime_checkable
class _Decomposer(Protocol):
    """The part of the RDKit decomposer this module uses."""

    def Add(self, mol: Chem.Mol) -> int:  # noqa: N802 - RDKit's method name
        """Offer a structure; negative if it does not match the core."""

    def Process(self) -> bool:  # noqa: N802
        """Decompose everything offered so far."""

    def GetRGroupsAsRows(self, asSmiles: bool = True) -> list[dict]:  # noqa: N802, N803  # NOSONAR
        """Return one row per accepted structure."""


@beartype
def _parse_core(core: str, core_format: CoreFormat) -> Chem.Mol:
    """Parse the core into an RDKit molecule.

    Args:
        core: Core as SMARTS or SMILES, with attachment points written as
            `[*:1]`, `[*:2]`, ...
        core_format: How to parse `core`. `"smarts"` (the default of the public
            function) treats the string as a query, so it may contain
            alternatives such as `[c,n]` on atoms inside the core and is
            matched as written; `"smiles"` parses it as an ordinary molecule.
            A terminal atom (one bond) is an attachment point to RDKit, so it
            cannot carry element alternatives, see `_check_attachment_atoms`.

    Returns:
        The parsed core, without the explicit hydrogens written in it (see
        `_drop_explicit_hydrogens`), so that every caller sees the core that
        is matched.

    Raises:
        ValueError: If the core cannot be parsed, is empty, contains
            whitespace (RDKit would read only the text before the first space,
            which can silently drop an attachment point), has an explicit
            hydrogen bonded to more than one atom, or falls into more than one
            disconnected fragment once those hydrogens are gone.
    """
    text = core.strip()
    if any(c.isspace() for c in text):
        raise ValueError(
            f"Core {core!r} contains whitespace; write it as a single "
            f"{core_format.upper()} string with no spaces."
        )
    with rdBase.BlockLogs():
        if core_format == "smarts":
            mol = Chem.MolFromSmarts(text)
        else:
            mol = Chem.MolFromSmiles(text)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError(f"Could not parse core {core!r} as {core_format.upper()}.")
    mol = _drop_explicit_hydrogens(mol)
    n_fragments = len(Chem.GetMolFrags(mol))
    if n_fragments > 1:
        raise ValueError(
            f"Core {core!r} has {n_fragments} disconnected fragments. A core "
            "is one connected structure; a dotted core would be matched as "
            "the conjunction of its fragments, so a structure missing any of "
            "them would be reported as not containing the core."
        )
    return mol


@beartype
def _is_attachment_atom(atom: Chem.Atom) -> bool:
    """Tell whether a core atom is an attachment point.

    RDKit treats an atom with no element of its own that hangs off the core by
    one bond as an attachment point, whatever else the query says about it.
    That covers the plain spellings (see `_ATTACHMENT_ATOM`) and others such as
    `[R1]` and `[#0;D1:1]`. An atom with no element inside the core, such as
    the `[c,n]` of `[c,n]1ccccc1` or the `*` of `*1ccccc1`, is not one. A core
    that is a lone wildcard (no bonds) still counts as an attachment atom, so
    that it is rejected as having nothing to match.

    Args:
        atom: Atom of the parsed core.

    Returns:
        True if the atom is an attachment point.
    """
    if atom.GetAtomicNum() != 0:
        return False
    degree = atom.GetDegree()
    if degree == 1:
        return True
    # a plain wildcard bonded to two or more core atoms is part of the core
    return degree == 0 and bool(_ATTACHMENT_ATOM.match(atom.GetSmarts()))


@beartype
def _constrains_element(atom: Chem.Atom) -> bool:
    """Tell whether a query atom restricts which element (or aromaticity) it matches.

    Args:
        atom: Atom of the parsed core.

    Returns:
        True for queries such as `[N,O]`, `[Cl,Br]`, `[!#1]`, `[#7]` written as
        an alternative, `[$([CH3])]` or `[a]`. False for a plain wildcard and
        for queries that only restrict ring membership, degree, charge,
        isotope or hydrogen count, such as `[R1]` or `[#0;D1:1]`.
    """
    if not atom.HasQuery():
        return False
    for line in atom.DescribeQuery().splitlines():
        if _ELEMENT_QUERY.match(line):
            return True
        number = _ATOMIC_NUMBER_QUERY.match(line)
        if number and (number.group(1) != "0" or number.group(2) == "!="):
            return True
    return False


@beartype
def _check_attachment_atoms(core: Chem.Mol) -> None:
    """Reject a terminal core atom whose element constraint RDKit would drop.

    RDKit treats a query atom with no element of its own that hangs off the
    core by one bond as an attachment point, whatever else the query says
    about it. A terminal `[N,O]` or `[!#1]` would therefore match any
    substituent, silently, instead of the elements written.

    Args:
        core: Parsed core.

    Raises:
        ValueError: If a terminal atom is a query that constrains the element.
    """
    for atom in core.GetAtoms():
        if _is_attachment_atom(atom) and _constrains_element(atom):
            raise ValueError(
                f"Core atom {atom.GetSmarts()} is a terminal atom with an "
                "element constraint but no single element. RDKit would treat "
                "it as an attachment point and ignore the constraint. Write "
                "[*:n] for an attachment point, write one element (such as N) "
                "for a fixed terminal atom, or put element alternatives on an "
                "atom that has two or more bonds in the core."
            )


@beartype
def _check_attachment_labels(core: Chem.Mol) -> None:
    """Reject attachment labels that RDKit cannot decompose with.

    RDKit accepts a label of 100 or more when it builds the decomposer but then
    fails on every structure that matches, so the cause would otherwise only
    show up as a generic failure that depends on the data.

    It also rejects a core that labels some attachment points with an isotope
    (`[1*]`) and others with a map number (`[*:2]`, or `[1*:2]`, which is
    labelled by its map number): RDKit builds a decomposer from such a core
    but then matches no structure at all. And it rejects a
    core that labels some attachment points but not others (`c1ccc(*)cc1[*:1]`):
    RDKit does not number the unlabelled one, so the substituent there would
    be dropped from the output while the row is still reported as `"ok"`.

    Finally it rejects a label used twice (`[*:5]c1cc([*:5])ccc1`): RDKit keeps
    one of them and renumbers the other to one more than the highest label, so
    a column would be named after a label that is nowhere in the core. The
    label of an attachment point is its map number when it has one and its
    isotope otherwise, which is how RDKit reads it, so `[5*:1]c1ccc([1*:1])cc1`
    repeats the label 1 while `[2*:1]c1ccc([1*:2])cc1` does not.

    Args:
        core: Parsed core.

    Raises:
        ValueError: If an attachment point carries a label above 99, the two
            labelling styles are mixed, only some attachment points are
            labelled, or a label is used more than once.
    """
    attachments = [atom for atom in core.GetAtoms() if _is_attachment_atom(atom)]
    is_labelled = [bool(a.GetAtomMapNum() or a.GetIsotope()) for a in attachments]
    if any(is_labelled) and not all(is_labelled):
        raise ValueError(
            "Some attachment points of the core are labelled ([*:1] or [1*]) "
            "and some are not (such as * or [*:0]); RDKit would drop the "
            "substituent at an unlabelled one. Label every attachment point, "
            "or none of them."
        )
    if any(a.GetIsotope() and not a.GetAtomMapNum() for a in attachments) and any(
        a.GetAtomMapNum() for a in attachments
    ):
        raise ValueError(
            "Attachment points mix isotope labels such as [1*] with map "
            "numbers such as [*:2]; use one style for all of them. An "
            "attachment point written with both, such as [1*:2], counts as a "
            "map number."
        )
    # RDKit labels an attachment point by its map number when it has one and
    # falls back to the isotope, so an atom written with both (`[5*:1]`) is
    # label 1 and not label 5.
    labels = [a.GetAtomMapNum() or a.GetIsotope() for a in attachments]
    if labels and max(labels) > _MAX_ATTACHMENT_LABEL:
        raise ValueError(
            f"Attachment point label {max(labels)} is out of range; labels "
            f"must be between 1 and {_MAX_ATTACHMENT_LABEL}."
        )
    repeated = sorted({label for label in labels if label and labels.count(label) > 1})
    if repeated:
        raise ValueError(
            f"Attachment point label {repeated[0]} is on more than one atom of "
            "the core; RDKit renumbers the repeat, so a column would be named "
            "after a label that is not in the core. Give each attachment point "
            f"its own label between 1 and {_MAX_ATTACHMENT_LABEL}."
        )


@beartype
def _checked_core(core: str, core_format: CoreFormat) -> Chem.Mol:
    """Parse a core and apply every check that must hold before it is matched.

    Every caller that matches a user-supplied core, here or elsewhere in the
    package, goes through this function, so that the same core string is
    accepted or refused with the same message whatever uses it.

    Args:
        core: Core as SMARTS or SMILES, with attachment points written as
            `[*:1]`, `[*:2]`, ...
        core_format: How to read `core`, `"smarts"` or `"smiles"`.

    Returns:
        The parsed core, without the explicit hydrogens written in it and with
        its attachment points still in place.

    Raises:
        ValueError: If the core cannot be parsed or used (see `_parse_core`,
            `_check_attachment_atoms` and `_check_attachment_labels`).
    """
    core_mol = _parse_core(core, core_format)
    _check_attachment_atoms(core_mol)
    _check_attachment_labels(core_mol)
    return core_mol


@beartype
def _drop_explicit_hydrogens(core: Chem.Mol) -> Chem.Mol:
    """Remove explicit hydrogen atoms (`[H]`, `[#1]`) from the core.

    A hydrogen written in a SMILES core is already dropped by RDKit, but in a
    SMARTS core it is an atom that the structure must have, so a hydrogen on a
    ring position that carries a substituent would make the structure miss the
    core. Removing them makes both formats treat a hydrogen written in the core
    as no constraint.

    Args:
        core: Parsed core.

    Returns:
        The core without explicit hydrogen atoms; the same object if it has
        none.

    Raises:
        ValueError: If an explicit hydrogen is bonded to more than one atom,
            where removing it would change the shape of the core.
    """
    hydrogens = [
        atom
        for atom in core.GetAtoms()
        if _EXPLICIT_HYDROGEN_ATOM.match(atom.GetSmarts())
    ]
    if not hydrogens:
        return core
    if any(atom.GetDegree() > 1 for atom in hydrogens):
        raise ValueError(
            "The core has an explicit hydrogen bonded to more than one atom; "
            "write hydrogens as terminal atoms or leave them out."
        )
    editable = Chem.RWMol(core)
    for idx in sorted((atom.GetIdx() for atom in hydrogens), reverse=True):
        editable.RemoveAtom(idx)
    return editable.GetMol()


def _caller_stacklevel() -> int:
    """Find the stack level of the first frame outside this module.

    The functions of this module are wrapped by a runtime type checker, whose
    frames sit between them, so the number of frames to the caller cannot be
    written down as a constant. Not type checked itself, so that it counts the
    frames of the function that warns and not its own wrapper.

    Returns:
        The value to pass as `stacklevel` to `warnings.warn` from the function
        that calls this one, so that the warning points at the caller.
    """
    level = 0
    frame = inspect.currentframe()
    while frame is not None:
        frame = frame.f_back
        level += 1
        if frame is None:
            break
        outside = frame.f_globals.get("__name__") != __name__
        if outside and not frame.f_code.co_filename.startswith("<@beartype"):
            return level
    return max(level - 1, 1)


@beartype
def _warn_if_costly(core: Chem.Mol, n_structures: int) -> None:
    """Warn before a decomposition that is known to be slow and memory hungry.

    RDKit's matching slows down as the set of structures that match the core
    grows, and an attachment point that is not labelled multiplies the
    labellings it tries. The warning carries the two remedies: label the
    attachment points, or decompose in chunks.

    Args:
        core: Parsed core.
        n_structures: Number of distinct structures about to be decomposed.
    """
    if n_structures <= _SLOW_UNLABELLED_SET:
        return
    attachments = [atom for atom in core.GetAtoms() if _is_attachment_atom(atom)]
    if attachments and all(
        atom.GetAtomMapNum() or atom.GetIsotope() for atom in attachments
    ):
        return
    warnings.warn(
        f"Decomposing {n_structures} distinct structures against a core whose "
        "attachment points are not labelled: run time and memory grow faster "
        "than linearly with the number of matching structures, so this can "
        "take minutes and several gigabytes. Label the attachment points of "
        "the core (for example [*:1]) or decompose in chunks.",
        UserWarning,
        stacklevel=_caller_stacklevel(),
    )


@beartype
def _core_without_attachments(
    core: Chem.Mol,
) -> tuple[Chem.Mol, dict[int, int]] | None:
    """Return the core with its attachment-point dummy atoms removed.

    Used only to count how many places a core matches in a molecule: a
    wildcard attachment atom would otherwise match ring atoms of a neighbouring
    group and inflate the count.

    Args:
        core: Parsed core.

    Returns:
        None if nothing is left once attachment atoms are removed. Otherwise
        the core without attachment atoms, and how many attachment points each
        atom of that reduced core carried (atoms with none are left out).
    """
    attachment_atoms = {
        atom.GetIdx() for atom in core.GetAtoms() if _is_attachment_atom(atom)
    }
    kept = [i for i in range(core.GetNumAtoms()) if i not in attachment_atoms]
    if not kept:
        return None
    attachments = {}
    for new_index, old_index in enumerate(kept):
        count = sum(
            1
            for n in core.GetAtomWithIdx(old_index).GetNeighbors()
            if n.GetIdx() in attachment_atoms
        )
        if count:
            attachments[new_index] = count
    editable = Chem.RWMol(core)
    for idx in sorted(attachment_atoms, reverse=True):
        editable.RemoveAtom(idx)
    return editable.GetMol(), attachments


@beartype
def _n_substituents(mol: Chem.Mol, idx: int, matched: frozenset[int]) -> int:
    """Count the substituents an atom of a match carries outside that match.

    Args:
        mol: Molecule being searched.
        idx: Index of the matched atom in `mol`.
        matched: Indices of every atom of the match.

    Returns:
        Number of neighbours outside the match that are not hydrogen. RDKit
        ignores explicit hydrogens (such as deuterium) next to the core, so
        they are not substituents here either.
    """
    return sum(
        1
        for n in mol.GetAtomWithIdx(idx).GetNeighbors()
        if n.GetIdx() not in matched and n.GetAtomicNum() != 1
    )


@beartype
def _count_core_matches(
    mol: Chem.Mol,
    core_query: tuple[Chem.Mol, dict[int, int]],
    *,
    only_match_at_rgroups: bool,
) -> int:
    """Count the distinct places (atom sets) the core matches in a molecule.

    Matches that differ only by a symmetry of the core (for example the two
    ways to map a benzene core onto a benzene ring) cover the same atoms and
    count once. With `only_match_at_rgroups`, a match counts only if no atom
    of the core carries more substituents than it has attachment points, which
    approximates the rule RDKit applies when it decomposes: one attachment
    point is room for one substituent, and an atom with none takes no
    substituent at all.

    Args:
        mol: Molecule to search.
        core_query: Core with attachment atoms removed, and how many
            attachment points each of its atoms carried.
        only_match_at_rgroups: Apply the strict-attachment rule.

    Returns:
        Number of distinct matched atom sets.
    """
    query, attachments = core_query
    if not only_match_at_rgroups:
        return len(mol.GetSubstructMatches(query, uniquify=True, maxMatches=100000))
    valid: set[frozenset[int]] = set()
    for match in mol.GetSubstructMatches(query, uniquify=False, maxMatches=100000):
        matched = frozenset(match)
        if matched in valid:
            continue
        if all(
            _n_substituents(mol, idx, matched) <= attachments.get(position, 0)
            for position, idx in enumerate(match)
        ):
            valid.add(matched)
    return len(valid)


@beartype
def _rgroup_sort_key(column: str) -> int:
    """Sort key for R-group column names: numeric order of the label.

    Args:
        column: Column name such as `R10`.

    Returns:
        The integer label.
    """
    return int(_RGROUP_COLUMN.match(column).group(1))


@beartype
def derive_core_from_mcs(
    structures: pd.DataFrame,
    *,
    smiles_column: str = "smiles",
) -> str:
    """Derive a core from the maximum common substructure of a set of structures.

    Not supported. A core derived from the structures being decomposed would
    make the decomposition depend on the very set it describes, so the core has
    to be given: pass it to `decompose_rgroups` as `core` and leave
    `core_source` at its default, `"given"`.

    Args:
        structures: DataFrame of structures.
        smiles_column: Name of the column holding SMILES.

    Raises:
        NotImplementedError: Always.
    """
    raise NotImplementedError(
        "Deriving a core from the maximum common substructure of a set of "
        "structures is not implemented. Supply the core explicitly: pass it as "
        "the `core` argument of decompose_rgroups() and leave its `core_source` "
        'at "given", which is the default.'
    )


@beartype
def _single_column(structures: pd.DataFrame, column: str) -> pd.Series:
    """Select one column, refusing a label that more than one column carries.

    Args:
        structures: Input frame.
        column: Column label, known to be present.

    Returns:
        The column.

    Raises:
        ValueError: If several columns share the label (for example after
            concatenating two frames side by side).
    """
    selected = structures[column]
    if isinstance(selected, pd.DataFrame):
        raise ValueError(
            f"Column {column!r} appears {selected.shape[1]} times in the input; "
            "rename or drop the duplicates."
        )
    return selected


@beartype
def _smiles_values(structures: pd.DataFrame, smiles_column: str) -> list:
    """Read the structure cells, finding the column by name.

    An exact match wins. Otherwise a single column that differs only in case
    is used, so the table of a `LigandSet` (column `SMILES`) works with the
    default name.

    Args:
        structures: Input frame.
        smiles_column: Requested column name.

    Returns:
        The cell values. An input with no rows and no columns gives an empty
        list.

    Raises:
        ValueError: If no column matches, several differ only in case, or the
            matching label appears on more than one column.
    """
    if structures.shape == (0, 0):
        return []
    if smiles_column in structures.columns:
        return _single_column(structures, smiles_column).tolist()
    matches = [
        c
        for c in dict.fromkeys(structures.columns)
        if isinstance(c, str) and c.casefold() == smiles_column.casefold()
    ]
    if len(matches) == 1:
        return _single_column(structures, matches[0]).tolist()
    if matches:
        raise ValueError(
            f"Column {smiles_column!r} is ambiguous; columns {matches} differ "
            "only in case. Pass the exact name."
        )
    raise ValueError(
        f"Column {smiles_column!r} not found; columns are {list(structures.columns)}."
    )


@beartype
def decompose_rgroups(
    structures: pd.DataFrame,
    *,
    core: str | None = None,
    smiles_column: str = "smiles",
    core_format: CoreFormat = "smarts",
    core_source: CoreSource = "given",
    only_match_at_rgroups: bool = False,
    allow_multiple_matches: bool = False,
    successes_only: bool = False,
) -> pd.DataFrame:
    """Decompose structures into a core and R-groups.

    Every input row appears in the output, in the input order and with its
    original index and columns, followed by these columns (unless
    `successes_only=True`, which keeps only the rows whose status is `"ok"`):

    - `rgroup_status`: `"ok"`, `"ambiguous"`, `"no_core_match"`,
      `"multiple_fragments"`, `"parse_error"` or `"error"`.
    - `rgroup_reason`: a human-readable reason when the status is not `"ok"`,
      otherwise missing.
    - `rgroup_core`: the core as matched in this structure, as SMILES with the
      attachment points labelled (missing on failure).
    - `rgroup_n_core_matches`: how many distinct places in the structure the
      core matches. It is 0 for a row that was not examined (its SMILES cannot
      be parsed, or it has several fragments, even if one of them contains the
      core), for a structure that does not match, and for an `error` row that
      concerns one structure (RDKit failed on it, or the core could not be
      located in it); an `error` row for a failure of the whole set keeps the
      count. With `only_match_at_rgroups=True` only matches that put
      substituents at the attachment points, at most one per point, are
      counted.
    - `R1`, `R2`, ...: the R-groups as SMILES with the attachment point kept,
      for example `C[*:1]`. A hydrogen is reported as `[H][*:1]`. Cells are
      missing for rows that failed, and for positions that do not exist in the
      structure.
    - `rgroup_count`: number of R-groups that are not hydrogen (missing on
      failure). A substituent bonded to the core at more than one atom is one
      R-group, counted once.
    - `rgroup_fused`: True when some R-group of the row is bonded to the core
      at more than one atom, so its cell is repeated at every attachment point
      it occupies and may not be valid SMILES (missing on failure).

    A missing value is NaN or `pd.NA`, or `None` in the text columns on older
    pandas versions (`rgroup_count` is a nullable integer column and
    `rgroup_fused` a nullable boolean one, so they hold `pd.NA`): test for it
    with `pd.isna`, not `is None`.

    Statuses:

    - `ok`: the core matched and the decomposition is usable. The R-group
      cells of such a row are valid SMILES unless `rgroup_fused` is True.
    - `ambiguous`: the core matches the structure in more than one distinct
      place (different sets of atoms, as opposed to the same atoms matched in
      a symmetric way). The R-group columns hold the decomposition RDKit
      chose, but it should not be trusted without review. Pass
      `allow_multiple_matches=True` to accept it as `ok`.
    - `no_core_match`: the structure does not contain the core (or, with
      `only_match_at_rgroups=True`, has substituents at positions that are not
      attachment points).
    - `multiple_fragments`: the structure has more than one disconnected
      fragment (a salt or mixture). It is not decomposed, so that no fragment
      is silently discarded; strip salts before calling if that is intended.
    - `parse_error`: the cell is missing, empty, or not text at all (for
      example a bytes column read from a binary file; the reason names the
      type), or the SMILES is not valid, contains whitespace (a cell holds one structure; text after a space would
      otherwise be dropped silently), contains a character other than
      printable ASCII (RDKit would ignore some of them at the start or end of
      the cell, so the row would be decomposed as a different structure), is
      longer than 5000 characters, or describes more than 500 atoms (a very
      large cell can be slow to process, or crash the Python process inside
      RDKit).
    - `error`: RDKit failed in some other way, or accepted the structure but
      the core could not be located in it to count matches; the reason says
      how.

    Which core match is chosen. A symmetric core (for example a benzene
    ring) matches a structure in several equivalent ways, and some structures
    match the core in several different places. RDKit chooses the labelling
    greedily, a few structures at a time (its default matching strategy is
    GreedyChunks, with a chunk size of 5), and does not score every possible
    labelling over the whole set. This has two consequences that matter:

    - The labelling of one structure can depend on which other structures are
      in the call. The same structure decomposed alone and as part of a
      larger set may therefore number its R-groups differently.
    - Within one call the result is deterministic: identical structures are
      decomposed once and share a result, and structures are presented to
      RDKit in sorted canonical-SMILES order. The order matters: RDKit's
      labelling depends on the order in which structures are added, so the
      sort is what makes the result independent of the row order of the input.

    Cost. RDKit's matching slows down as the set of structures that match the
    core grows, so run time grows faster than linearly with the number of
    distinct matching structures. As a guide, a synthetic series of
    substituted benzenes against a labelled benzene core took about 0.6 s for
    100 rows, 4.5 s for 400 and 10 s for 800 on a laptop, almost all of it
    inside RDKit; a large set of structurally unrelated compounds that all
    contain the core can take minutes. Memory grows too: in one measurement,
    206 unrelated structures that each contain a cyclohexane ring needed
    about 2 GB and 21 s against the unlabelled core `C1CCCCC1`, and about
    0.2 GB and 6 s against the labelled core `C1CCCCC1[*:1]`, so labelling the
    attachment points of a symmetric core can help. A call that offers more
    than 200 distinct structures to a core whose attachment points are not
    labelled warns, since that is the costly combination. There is no timeout,
    so a caller with a time budget should decompose in chunks, bearing in mind
    that the labelling can then differ between chunks.

    Threads. RDKit's decomposer and its log settings are process-wide, so
    concurrent calls to this function are serialised by a lock. The lock does
    not cover other code that uses RDKit in the same process.

    Args:
        structures: DataFrame with one structure per row.
        core: The core, as SMARTS (default) or SMILES, with attachment points
            written as `[*:1]`, `[*:2]`, ... (labels 1 to 99). It must be one
            connected structure: a dotted core such as `c1ccccc1.CC` is
            rejected. Required when `core_source="given"`.
        smiles_column: Name of the column holding the structures as SMILES.
            If there is no column of exactly this name, a single column that
            differs only in case is used (so the table of a `LigandSet`, with
            a `SMILES` column, works with the default). An input with no rows
            and no columns is treated as empty.
        core_format: How to read `core`: `"smarts"` or `"smiles"`. A SMARTS
            core is matched as written, so its aromatic atoms must be lower
            case (`c1ccccc1[*:1]`); a Kekule core such as `C1=CC=CC=C1[*:1]`
            matches no aromatic structure. Use `"smiles"` for a core written
            that way.
        core_source: `"given"` uses `core`. `"mcs"` would derive the core from
            the set; it is not supported, and a call that asks for it is refused
            whether or not a `core` is passed with it, so leave this at
            `"given"`.
        only_match_at_rgroups: If True, only substituents at the attachment
            points of the core are allowed; a structure with a substituent
            elsewhere on the core does not match. If False,
            substituents at other positions of the core are reported as
            additional R-groups.
        allow_multiple_matches: If True, structures where the core matches in
            more than one distinct place are reported as `ok`.
        successes_only: If True, return only rows with status `"ok"`. Use
            this deliberately: it drops the failures the default output keeps.

    Returns:
        DataFrame as described above.

    Raises:
        NotImplementedError: If `core_source="mcs"`.
        ValueError: If `core` is missing or cannot be parsed, if
            `smiles_column` is not in `structures`, appears on more than
            one column (rename or drop the duplicates), or matches several
            columns that differ only in case (pass the exact name), if
            `structures`
            already has a column that this function writes, if the core consists
            only of attachment points, if an attachment label is above 99, if
            attachment labels mix the `[1*]` and `[*:1]` styles, if only some
            attachment points are labelled, if one label is used on more than
            one attachment point, if a terminal atom of the core is
            a query with element alternatives such as `[N,O]` (RDKit would
            treat it as an attachment point and drop the constraint), if an
            explicit hydrogen in the core is bonded to more than one atom, if
            the core falls into more than one disconnected fragment, or if the
            core contains whitespace. Whether RDKit accepts the core is
            checked whatever the data, including an empty frame; with
            `only_match_at_rgroups=True` the core needs at least one
            attachment point.
    """
    if core_source == "mcs":
        derive_core_from_mcs(structures, smiles_column=smiles_column)
    if core is None:
        raise ValueError("`core` is required when core_source='given'.")
    smiles_values = _smiles_values(structures, smiles_column)
    clashing = [
        c
        for c in structures.columns
        if c in _RESERVED_COLUMNS or _RGROUP_COLUMN.match(str(c))
    ]
    if clashing:
        raise ValueError(
            f"Input already has columns that the decomposition writes: {clashing}."
        )

    with _RDKIT_LOCK:
        records = _decompose_rows(
            smiles_values,
            core=core,
            core_format=core_format,
            only_match_at_rgroups=only_match_at_rgroups,
            allow_multiple_matches=allow_multiple_matches,
        )
    output = _assemble_output(structures, records)
    if successes_only:
        return successful_rgroups(output)
    return output


@beartype
def successful_rgroups(decomposition: pd.DataFrame) -> pd.DataFrame:
    """Keep only the rows of a decomposition that succeeded.

    Args:
        decomposition: Output of `decompose_rgroups`.

    Returns:
        The rows whose `rgroup_status` is `"ok"`, with the original index.

    Raises:
        ValueError: If `decomposition` has no `rgroup_status` column.
    """
    if STATUS_COLUMN not in decomposition.columns:
        raise ValueError(f"Column {STATUS_COLUMN!r} not found.")
    return decomposition[decomposition[STATUS_COLUMN] == "ok"]


@beartype
def failed_rgroups(decomposition: pd.DataFrame) -> pd.DataFrame:
    """Keep only the rows of a decomposition that did not succeed.

    Args:
        decomposition: Output of `decompose_rgroups`.

    Returns:
        The rows whose `rgroup_status` is not `"ok"`, with the original index.

    Raises:
        ValueError: If `decomposition` has no `rgroup_status` column.
    """
    if STATUS_COLUMN not in decomposition.columns:
        raise ValueError(f"Column {STATUS_COLUMN!r} not found.")
    return decomposition[decomposition[STATUS_COLUMN] != "ok"]


@beartype
def _unusable_cell_reason(value: object) -> str:
    """Explain why a cell that is not a string cannot be read as a structure.

    Args:
        value: Cell value of the SMILES column.

    Returns:
        Human-readable reason, naming the type of the value unless the cell
        holds no value at all.
    """
    if value is None or (pd.api.types.is_scalar(value) and pd.isna(value)):
        return "SMILES is missing or empty"
    return f"SMILES cell is not text ({type(value).__name__})"


@beartype
def _parse_cell(value: object) -> tuple[Chem.Mol | None, str | None]:
    """Parse one structure cell.

    Args:
        value: Cell value of the SMILES column.

    Returns:
        The molecule and None, or None and the reason it cannot be used.
    """
    if not isinstance(value, str):
        return None, _unusable_cell_reason(value)
    text = value.strip()
    if not text:
        return None, "SMILES is missing or empty"
    if any(c.isspace() for c in text):
        # RDKit would read everything after the first space as a name
        return None, "SMILES contains whitespace; only one structure per cell"
    if not (text.isascii() and text.isprintable()):
        # RDKit silently ignores some leading and trailing control and non-ASCII
        # characters, and a lone surrogate (from a mis-decoded file) makes it
        # raise for the whole call
        return None, "SMILES contains characters other than printable ASCII"
    if len(text) > _MAX_SMILES_CHARS:
        return None, f"SMILES is longer than {_MAX_SMILES_CHARS} characters"
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(text)
    if mol is None:
        return None, "SMILES could not be parsed"
    if mol.GetNumAtoms() > _MAX_ATOMS:
        return None, f"structure has more than {_MAX_ATOMS} atoms"
    return mol, None


@beartype
def _parse_structures(
    values: list,
) -> tuple[list[str | None], list[str | None], dict[str, int]]:
    """Parse the structure cells and canonicalise the ones that are usable.

    Args:
        values: Cell values of the SMILES column.

    Returns:
        The canonical SMILES of each cell (None if it cannot be parsed), the
        reason for each None (None where the cell parsed), and the number of
        fragments of every canonical SMILES that has more than one.
    """
    canonical: list[str | None] = []
    problems: list[str | None] = []
    fragment_counts: dict[str, int] = {}
    for value in values:
        mol, problem = _parse_cell(value)
        problems.append(problem)
        if mol is None:
            canonical.append(None)
            continue
        smiles = Chem.MolToSmiles(mol)
        canonical.append(smiles)
        n_fragments = len(Chem.GetMolFrags(mol))
        if n_fragments > 1:
            fragment_counts[smiles] = n_fragments
    return canonical, problems, fragment_counts


@beartype
def _assemble_output(structures: pd.DataFrame, records: list[dict]) -> pd.DataFrame:
    """Append the decomposition columns to a copy of the input.

    Args:
        structures: Input frame.
        records: One result record per input row, in the input order.

    Returns:
        The input with the status, reason, core, match count, R-group,
        R-group count and fused-R-group columns added, in that order.
    """
    r_columns = sorted(
        {key for record in records for key in record["rgroups"]},
        key=_rgroup_sort_key,
    )
    output = structures.copy()
    output[STATUS_COLUMN] = pd.array([r["status"] for r in records], dtype=_TEXT_DTYPE)
    output[REASON_COLUMN] = pd.array([r["reason"] for r in records], dtype=_TEXT_DTYPE)
    output[CORE_COLUMN] = pd.array([r["core"] for r in records], dtype=_TEXT_DTYPE)
    output[N_MATCHES_COLUMN] = pd.array(
        [r["n_matches"] for r in records], dtype="int64"
    )
    for column in r_columns:
        output[column] = [r["rgroups"].get(column) for r in records]
    decomposed = [r["status"] in ("ok", "ambiguous") for r in records]
    output[N_RGROUPS_COLUMN] = pd.array(
        [
            _count_non_hydrogen(r["rgroups"]) if ok else None
            for r, ok in zip(records, decomposed, strict=True)
        ],
        dtype="Int64",
    )
    output[FUSED_COLUMN] = pd.array(
        [
            _has_fused_rgroup(r["rgroups"]) if ok else None
            for r, ok in zip(records, decomposed, strict=True)
        ],
        dtype="boolean",
    )
    return output


@beartype
def _rgroup_fragments(rgroups: dict[str, str | None]) -> list[str]:
    """List the substituent fragments of a row, skipping bare hydrogens.

    A cell can hold several substituents joined by a dot (two substituents on
    the same core atom), and each is a fragment of its own.

    Args:
        rgroups: Mapping of R-group column name to SMILES.

    Returns:
        One entry per fragment of every cell that is not a bare hydrogen.
    """
    return [
        fragment
        for value in rgroups.values()
        if value
        for fragment in value.split(".")
        if not _HYDROGEN_RGROUP.match(fragment)
    ]


@beartype
def _is_fused_fragment(fragment: str) -> bool:
    """Tell whether a fragment is bonded to the core at more than one atom.

    Args:
        fragment: One substituent of an R-group cell.

    Returns:
        True if the fragment carries more than one attachment point.
    """
    return len(_RGROUP_ATTACHMENT.findall(fragment)) > 1


@beartype
def _has_fused_rgroup(rgroups: dict[str, str | None]) -> bool:
    """Tell whether any R-group of a row is bonded to the core twice or more.

    Args:
        rgroups: Mapping of R-group column name to SMILES.

    Returns:
        True if some fragment carries more than one attachment point.
    """
    return any(_is_fused_fragment(f) for f in _rgroup_fragments(rgroups))


@beartype
def _count_non_hydrogen(rgroups: dict[str, str | None]) -> int:
    """Count R-groups that are not a bare hydrogen.

    A substituent bonded to the core at more than one atom (a fused or
    bridging group) is written into the cell of every attachment point it
    occupies; it is one substituent and is counted once.

    Args:
        rgroups: Mapping of R-group column name to SMILES.

    Returns:
        Number of non-hydrogen R-groups.
    """
    fragments = _rgroup_fragments(rgroups)
    fused = {f for f in fragments if _is_fused_fragment(f)}
    return sum(1 for f in fragments if f not in fused) + len(fused)


@beartype
def _failure(status: RGroupStatus, reason: str, n_matches: int = 0) -> dict:
    """Build a result record for a structure that did not decompose.

    Args:
        status: Failure status.
        reason: Human-readable reason.
        n_matches: Number of distinct core matches found.

    Returns:
        Result record.
    """
    return {
        "status": status,
        "reason": reason,
        "core": None,
        "n_matches": n_matches,
        "rgroups": {},
    }


@beartype
def _make_decomposer(
    core_mol: Chem.Mol, only_match_at_rgroups: bool
) -> rgd.RGroupDecomposition:
    """Build the RDKit decomposer for a core, validating the core.

    Hydrogen-only R-groups are kept (and so are their labels), so the R-group
    columns follow the labels of the core whatever the data.

    Args:
        core_mol: Parsed core.
        only_match_at_rgroups: Passed to RDKit as `onlyMatchAtRGroups`.

    Returns:
        The decomposer.

    Raises:
        ValueError: If RDKit rejects the core.
    """
    params = rgd.RGroupDecompositionParameters()
    params.onlyMatchAtRGroups = only_match_at_rgroups
    params.removeAllHydrogenRGroups = False
    params.removeAllHydrogenRGroupsAndLabels = False
    try:
        with rdBase.BlockLogs():
            return rgd.RGroupDecomposition([core_mol], params)
    except (ValueError, RuntimeError) as exc:
        # only the first two lines: later ones are RDKit's source file and line
        detail = " ".join(str(exc).split("\n")[:2])
        detail = detail.removeprefix("Invariant Violation").strip().rstrip(".")
        hint = ""
        if only_match_at_rgroups and "Could not prepare" in detail:
            hint = (
                " With only_match_at_rgroups=True the core needs at least "
                "one attachment point such as [*:1]."
            )
        raise ValueError(f"RDKit cannot use this core: {detail}.{hint}") from exc


@beartype
def _no_match_reason(only_match_at_rgroups: bool) -> str:
    """Explain why RDKit did not accept a structure.

    Args:
        only_match_at_rgroups: Whether substituents are only allowed at
            attachment points.

    Returns:
        Human-readable reason.
    """
    if only_match_at_rgroups:
        return (
            "structure does not contain the core, or has substituents "
            "at positions that are not attachment points"
        )
    return "structure does not contain the core"


@beartype
def _add_structures(
    unique_smiles: Sequence[str],
    *,
    decomposer: _Decomposer,
    core_query: tuple[Chem.Mol, dict[int, int]],
    only_match_at_rgroups: bool,
) -> tuple[dict[str, dict], dict[str, int]]:
    """Offer each structure to the RDKit decomposer, in the given order.

    Args:
        unique_smiles: Distinct canonical SMILES, in the order to present them.
        decomposer: RDKit decomposer built for the core.
        core_query: Core with attachment atoms removed, and how many
            attachment points each of its atoms carried, for counting matches.
        only_match_at_rgroups: Whether substituents are only allowed at
            attachment points.

    Returns:
        Failure records for the structures that were not accepted, and the
        number of distinct core matches of each structure that was.
    """
    failures: dict[str, dict] = {}
    n_matches: dict[str, int] = {}
    for smiles in unique_smiles:
        with rdBase.BlockLogs():
            mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            # RDKit wrote a canonical SMILES that it cannot read back
            failures[smiles] = _failure(
                "error",
                "the structure could not be read back from its canonical SMILES",
            )
            continue
        try:
            with rdBase.BlockLogs():
                position = decomposer.Add(mol)
        except Exception as exc:  # RDKit raises assorted exception types
            failures[smiles] = _failure(
                "error", f"RDKit failed on this structure: {exc}"
            )
            continue
        if position < 0:
            failures[smiles] = _failure(
                "no_core_match", _no_match_reason(only_match_at_rgroups)
            )
            continue
        n_matches[smiles] = _count_core_matches(
            mol, core_query, only_match_at_rgroups=only_match_at_rgroups
        )
    return failures, n_matches


@beartype
def _collect_results(
    n_matches: dict[str, int],
    *,
    decomposer: _Decomposer,
    allow_multiple_matches: bool,
) -> dict[str, dict]:
    """Run the decomposition over the accepted structures and read it back.

    Args:
        n_matches: Number of distinct core matches of each accepted
            structure, in the order they were added.
        decomposer: RDKit decomposer the structures were added to.
        allow_multiple_matches: Whether multiple distinct matches are `ok`.

    Returns:
        Mapping of canonical SMILES to a result record. If RDKit fails, or
        does not return one row per structure, every structure gets an
        `error` record.
    """
    try:
        with rdBase.BlockLogs():
            # no rows are read when processing failed, so that case also fails
            # the count check below
            rows = (
                decomposer.GetRGroupsAsRows(asSmiles=True)
                if decomposer.Process()
                else []
            )
        problem = (
            None
            if len(rows) == len(n_matches)
            else "RDKit could not produce a consistent decomposition for the set"
        )
    except Exception as exc:  # RDKit raises assorted exception types
        rows, problem = [], f"RDKit failed on the set: {exc}"
    if problem:
        return {s: _failure("error", problem, n) for s, n in n_matches.items()}

    results: dict[str, dict] = {}
    for (smiles, count), row in zip(n_matches.items(), rows, strict=True):
        if count == 0:
            # RDKit accepted it but the core cannot be found in it by the
            # counting query, so whether it is ambiguous cannot be known
            results[smiles] = _failure(
                "error",
                "RDKit accepted this structure but the core could not be "
                "located in it to count matches; check how the attachment "
                "points of the core are written (use [*:1], [*:2], ...), and "
                "any degree constraint such as [cD3], which is matched here "
                "on the heavy atoms and can therefore disagree with RDKit",
            )
            continue
        ambiguous = count > 1 and not allow_multiple_matches
        results[smiles] = {
            "status": "ambiguous" if ambiguous else "ok",
            "reason": (
                f"core matches in {count} distinct places; the R-groups shown "
                "are the decomposition RDKit chose and should be reviewed"
                if ambiguous
                else None
            ),
            "core": row.get("Core"),
            "n_matches": count,
            "rgroups": {k: v for k, v in row.items() if _RGROUP_COLUMN.match(k)},
        }
    return results


@beartype
def _decompose_unique(
    unique_smiles: Sequence[str],
    *,
    decomposer: _Decomposer,
    core_query: tuple[Chem.Mol, dict[int, int]],
    only_match_at_rgroups: bool,
    allow_multiple_matches: bool,
) -> dict[str, dict]:
    """Decompose distinct canonical SMILES against the core with RDKit.

    Args:
        unique_smiles: Distinct canonical SMILES, in the order to present them.
        decomposer: RDKit decomposer built for the core.
        core_query: Core with attachment atoms removed, and how many
            attachment points each of its atoms carried, for counting matches.
        only_match_at_rgroups: Whether substituents are only allowed at
            attachment points.
        allow_multiple_matches: Whether multiple distinct matches are `ok`.

    Returns:
        Mapping of canonical SMILES to a result record.
    """
    results, n_matches = _add_structures(
        unique_smiles,
        decomposer=decomposer,
        core_query=core_query,
        only_match_at_rgroups=only_match_at_rgroups,
    )
    if n_matches:
        results.update(
            _collect_results(
                n_matches,
                decomposer=decomposer,
                allow_multiple_matches=allow_multiple_matches,
            )
        )
    return results


@beartype
def _decompose_rows(
    smiles_values: list,
    *,
    core: str,
    core_format: CoreFormat,
    only_match_at_rgroups: bool,
    allow_multiple_matches: bool,
) -> list[dict]:
    """Validate the core and decompose every row; the part that uses RDKit.

    Args:
        smiles_values: Cell values of the SMILES column.
        core: The core as text.
        core_format: How to read `core`.
        only_match_at_rgroups: Whether substituents are only allowed at
            attachment points.
        allow_multiple_matches: Whether multiple distinct matches are `ok`.

    Returns:
        One result record per row, in the input order.

    Raises:
        ValueError: If the core cannot be used.
    """
    core_mol = _checked_core(core, core_format)
    core_query = _core_without_attachments(core_mol)
    if core_query is None:
        raise ValueError(
            f"Core {core!r} has no atoms other than attachment points; "
            "there is nothing to match."
        )
    # Build the decomposer before looking at any row, so that a core RDKit
    # cannot use is rejected whatever the data (including an empty frame).
    decomposer = _make_decomposer(core_mol, only_match_at_rgroups)

    canonical, problems, fragment_counts = _parse_structures(smiles_values)

    # one decomposition per distinct structure, in a fixed (sorted) order
    unique = sorted(
        {c for c in canonical if c is not None and c not in fragment_counts}
    )
    _warn_if_costly(core_mol, len(unique))
    per_structure = _decompose_unique(
        unique,
        decomposer=decomposer,
        core_query=core_query,
        only_match_at_rgroups=only_match_at_rgroups,
        allow_multiple_matches=allow_multiple_matches,
    )
    for smiles, n_frags in fragment_counts.items():
        per_structure[smiles] = _failure(
            "multiple_fragments",
            f"structure has {n_frags} disconnected fragments (salt or mixture); "
            "it was not decomposed so that no fragment is discarded",
        )

    return [
        _failure("parse_error", problem or "SMILES could not be parsed")
        if smiles is None
        else per_structure[smiles]
        for smiles, problem in zip(canonical, problems, strict=True)
    ]
