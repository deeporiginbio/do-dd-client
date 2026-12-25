"""R-group decomposition of structures against a caller-supplied core.

The functions in this module are pure: they take a pandas DataFrame of
structures and a core, and return a DataFrame. They make no network or
platform calls.

The decomposition itself is done by RDKit's
[`rdRGroupDecomposition` :octicons-link-external-16:](https://www.rdkit.org/docs/source/rdkit.Chem.rdRGroupDecomposition.html).
This module wraps it so that every input row is accounted for in the output:
a structure that cannot be parsed, has more than one fragment, does not
contain the core, or matches the core in more than one place is returned with a status and a reason, never
silently dropped.

Conventions:

- Output has exactly one row per input row, in the input order, with the input
  index and columns preserved.
- R-group columns are named `R1`, `R2`, ... and follow the attachment-point
  labels of the core (the atom map numbers in `[*:1]`). R-group cells are
  SMILES that keep the attachment point, for example `C[*:1]`.
- An R-group that is a hydrogen is reported as `[H][*:n]`. It is not dropped
  and it is not turned into an empty value. A label that is hydrogen for every
  structure still gets its column, so the columns do not depend on the data
  and results from separate calls can be concatenated. If no structure in the
  call decomposes, there are no R-group columns.
- Stereochemistry on R-groups is preserved as written in the input structure.
  Stereochemistry on atoms that belong to the core is not carried: structures
  that differ only there (for example the cis and trans isomers of a
  substituted cyclohexane, against a cyclohexane core) give identical rows.
- A substituent that is fused to the core (for example the second ring of
  naphthalene against a benzene core) is returned by RDKit as a fragment with
  two attachment points, and it appears in each R column it is attached to.
  Such a cell may not be valid SMILES (aromatic atoms joined to the attachment
  point by `:` bonds), and `rgroup_count` counts such a fragment once per
  attachment point.
- Rows with a status other than `"ok"` have `None` in all R-group cells (except
  `"ambiguous"` rows, which carry RDKit's chosen decomposition, see below).
  An `"ok"` row can also have `None` in a cell when that position does not
  exist for the structure (for example a core written with alternatives such
  as `[c,n]` that matched a nitrogen).
"""

from collections.abc import Sequence
import re
from typing import Literal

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

_RESERVED_COLUMNS = (
    STATUS_COLUMN,
    REASON_COLUMN,
    CORE_COLUMN,
    N_MATCHES_COLUMN,
    N_RGROUPS_COLUMN,
)

_HYDROGEN_RGROUP = re.compile(r"^\[H\]\[\*:\d+\]$")
# attachment points as RDKit accepts them: `*`, `[*:1]`, `[1*]`, `[1*:1]`, `[#0:1]`
_ATTACHMENT_ATOM = re.compile(r"^\[?\d*(\*|#0)(:\d+)?\]?$")
# explicit hydrogens written in a core; RDKit ignores them, so they are not
# part of the pattern used to count matches
_EXPLICIT_HYDROGEN_ATOM = re.compile(r"^\[(H|#1)\]$")
_RGROUP_COLUMN = re.compile(r"^R(\d+)$")


@beartype
def _parse_core(core: str, core_format: CoreFormat) -> Chem.Mol:
    """Parse the core into an RDKit molecule.

    Args:
        core: Core as SMARTS or SMILES, with attachment points written as
            `[*:1]`, `[*:2]`, ...
        core_format: How to parse `core`. `"smarts"` (the default of the public
            function) treats the string as a query, so it may contain
            alternatives such as `[c,n]` and is matched as written; `"smiles"`
            parses it as an ordinary molecule.

    Returns:
        The parsed core.

    Raises:
        ValueError: If the core cannot be parsed or is empty.
    """
    with rdBase.BlockLogs():
        if core_format == "smarts":
            mol = Chem.MolFromSmarts(core)
        else:
            mol = Chem.MolFromSmiles(core)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError(f"Could not parse core {core!r} as {core_format.upper()}.")
    return mol


@beartype
def _core_without_attachments(
    core: Chem.Mol,
) -> tuple[Chem.Mol, frozenset[int]] | None:
    """Return the core with its attachment-point dummy atoms removed.

    Used only to count how many places a core matches in a molecule: a
    wildcard attachment atom would otherwise match ring atoms of a neighbouring
    group and inflate the count.

    Args:
        core: Parsed core.

    Returns:
        None if nothing is left once attachment atoms are removed. Otherwise
        the core without attachment atoms (and without explicit hydrogens),
        and the indices, in that reduced core, of the atoms that carried an
        attachment point.
    """
    to_remove = {
        atom.GetIdx()
        for atom in core.GetAtoms()
        if (atom.GetAtomicNum() == 0 and _ATTACHMENT_ATOM.match(atom.GetSmarts()))
        or _EXPLICIT_HYDROGEN_ATOM.match(atom.GetSmarts())
    }
    kept = [i for i in range(core.GetNumAtoms()) if i not in to_remove]
    if not kept:
        return None
    new_index = {old: new for new, old in enumerate(kept)}
    attachment_atoms = {
        atom.GetIdx()
        for atom in core.GetAtoms()
        if atom.GetAtomicNum() == 0 and _ATTACHMENT_ATOM.match(atom.GetSmarts())
    }
    attached = frozenset(
        new_index[i]
        for i in kept
        if any(
            n.GetIdx() in attachment_atoms
            for n in core.GetAtomWithIdx(i).GetNeighbors()
        )
    )
    editable = Chem.RWMol(core)
    for idx in sorted(to_remove, reverse=True):
        editable.RemoveAtom(idx)
    return editable.GetMol(), attached


@beartype
def _count_core_matches(
    mol: Chem.Mol,
    core_query: tuple[Chem.Mol, frozenset[int]],
    *,
    only_match_at_rgroups: bool,
) -> int:
    """Count the distinct places (atom sets) the core matches in a molecule.

    Matches that differ only by a symmetry of the core (for example the two
    ways to map a benzene core onto a benzene ring) cover the same atoms and
    count once. With `only_match_at_rgroups`, a match counts only if every
    atom of the molecule bonded to the matched atoms from outside the match
    sits on an atom of the core that carries an attachment point, which is the
    rule RDKit applies when it decomposes.

    Args:
        mol: Molecule to search.
        core_query: Core with attachment atoms removed, and the indices of the
            atoms in it that carried an attachment point.
        only_match_at_rgroups: Apply the strict-attachment rule.

    Returns:
        Number of distinct matched atom sets.
    """
    query, attached = core_query
    if not only_match_at_rgroups:
        return len(mol.GetSubstructMatches(query, uniquify=True))
    valid: set[frozenset[int]] = set()
    for match in mol.GetSubstructMatches(query, uniquify=False, maxMatches=100000):
        matched = frozenset(match)
        if matched in valid:
            continue
        if all(
            n.GetIdx() in matched
            for position, idx in enumerate(match)
            if position not in attached
            for n in mol.GetAtomWithIdx(idx).GetNeighbors()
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

    Not implemented. A core derived from the structures being decomposed makes
    the decomposition depend on the very set it describes, and the intended
    policy for that case (which structures contribute, how ties and
    partial matches are handled) has not been decided. This function exists so
    that the boundary is in place; until the policy is decided, pass the core
    to `decompose_rgroups` explicitly.

    Args:
        structures: DataFrame of structures.
        smiles_column: Name of the column holding SMILES.

    Raises:
        NotImplementedError: Always.
    """
    raise NotImplementedError(
        "Deriving a core from the maximum common substructure of a set of "
        "structures is not implemented. Supply the core explicitly via the "
        "`core` argument of decompose_rgroups()."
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
    original index and columns, followed by these columns:

    - `rgroup_status`: `"ok"`, `"ambiguous"`, `"no_core_match"`,
      `"multiple_fragments"`, `"parse_error"` or `"error"`.
    - `rgroup_reason`: a human-readable reason when the status is not `"ok"`,
      otherwise None.
    - `rgroup_core`: the core as matched in this structure, as SMILES with the
      attachment points labelled (None on failure).
    - `rgroup_n_core_matches`: how many distinct places in the structure the
      core matches (0 if it cannot be parsed or does not match). With
      `only_match_at_rgroups=True` only matches that put substituents solely at
      the labelled attachment points are counted.
    - `R1`, `R2`, ...: the R-groups as SMILES with the attachment point kept,
      for example `C[*:1]`. A hydrogen is reported as `[H][*:1]`. Cells are
      None for rows that failed, and for positions that do not exist in the
      structure.
    - `rgroup_count`: number of R-groups that are not hydrogen (None on
      failure).

    Statuses:

    - `ok`: the core matched and the decomposition is usable.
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
    - `parse_error`: the SMILES is missing, empty or not valid.
    - `error`: RDKit failed in some other way; the reason says how.

    Which core match is chosen. A symmetric core (for example a benzene
    ring) matches a structure in several equivalent ways, and some structures
    match the core in several different places. RDKit scores the possible
    labellings over the whole set and picks the one that gives the most
    consistent R-groups. This has two consequences that matter:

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
    distinct matching structures. A congeneric series is fast; a large set of
    structurally unrelated compounds that all contain the core can take
    minutes. There is no timeout. For large heterogeneous sets, decompose in
    chunks, bearing in mind that the labelling can then differ between chunks.

    Args:
        structures: DataFrame with one structure per row.
        core: The core, as SMARTS (default) or SMILES, with attachment points
            written as `[*:1]`, `[*:2]`, ... Required when
            `core_source="given"`.
        smiles_column: Name of the column holding the structures as SMILES.
        core_format: How to read `core`: `"smarts"` or `"smiles"`.
        core_source: `"given"` uses `core`. `"mcs"` is reserved for deriving
            the core from the set and is not implemented.
        only_match_at_rgroups: If True, only substituents at the labelled
            attachment points of the core are allowed; a structure with a
            substituent elsewhere on the core does not match. If False,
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
            `smiles_column` is not in `structures`, if `structures` already
            has a column that this function writes, or if the core consists
            only of attachment points. Whether RDKit accepts the core is
            checked whatever the data, including an empty frame; with
            `only_match_at_rgroups=True` the core needs at least one labelled
            attachment point.
    """
    if core_source == "mcs":
        derive_core_from_mcs(structures, smiles_column=smiles_column)
    if core is None:
        raise ValueError("`core` is required when core_source='given'.")
    if smiles_column not in structures.columns:
        raise ValueError(
            f"Column {smiles_column!r} not found; columns are "
            f"{list(structures.columns)}."
        )
    clashing = [
        c
        for c in structures.columns
        if c in _RESERVED_COLUMNS or _RGROUP_COLUMN.match(str(c))
    ]
    if clashing:
        raise ValueError(
            f"Input already has columns that the decomposition writes: {clashing}."
        )

    core_mol = _parse_core(core, core_format)
    core_query = _core_without_attachments(core_mol)
    if core_query is None:
        raise ValueError(
            f"Core {core!r} has no atoms other than attachment points; "
            "there is nothing to match."
        )
    # Build the decomposer before looking at any row, so that a core RDKit
    # cannot use is rejected whatever the data (including an empty frame).
    decomposer = _make_decomposer(core_mol, only_match_at_rgroups)

    # parse every row, remembering canonical SMILES for deduplication
    canonical: list[str | None] = []
    fragment_counts: dict[str, int] = {}
    for value in structures[smiles_column].tolist():
        mol = None
        if isinstance(value, str) and value.strip():
            with rdBase.BlockLogs():
                mol = Chem.MolFromSmiles(value.strip())
        canonical.append(Chem.MolToSmiles(mol) if mol is not None else None)
        if mol is not None:
            n_frags = len(Chem.GetMolFrags(mol))
            if n_frags > 1:
                fragment_counts[canonical[-1]] = n_frags

    # one decomposition per distinct structure, in a fixed (sorted) order
    unique = sorted(
        {c for c in canonical if c is not None and c not in fragment_counts}
    )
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

    r_columns = sorted(
        {key for record in per_structure.values() for key in record["rgroups"]},
        key=_rgroup_sort_key,
    )

    records = []
    for smiles in canonical:
        if smiles is None:
            records.append(
                {
                    "status": "parse_error",
                    "reason": "SMILES is missing, empty or could not be parsed",
                    "core": None,
                    "n_matches": 0,
                    "rgroups": {},
                }
            )
        else:
            records.append(per_structure[smiles])

    output = structures.copy()
    output[STATUS_COLUMN] = [r["status"] for r in records]
    output[REASON_COLUMN] = [r["reason"] for r in records]
    output[CORE_COLUMN] = [r["core"] for r in records]
    output[N_MATCHES_COLUMN] = [r["n_matches"] for r in records]
    for column in r_columns:
        output[column] = [r["rgroups"].get(column) for r in records]
    output[N_RGROUPS_COLUMN] = pd.array(
        [
            _count_non_hydrogen(r["rgroups"])
            if r["status"] in ("ok", "ambiguous")
            else None
            for r in records
        ],
        dtype="Int64",
    )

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
def _count_non_hydrogen(rgroups: dict[str, str | None]) -> int:
    """Count R-groups that are not a bare hydrogen.

    Args:
        rgroups: Mapping of R-group column name to SMILES.

    Returns:
        Number of non-hydrogen R-groups.
    """
    return sum(
        1 for value in rgroups.values() if value and not _HYDROGEN_RGROUP.match(value)
    )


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
        detail = " ".join(str(exc).split("\n")[:2]).strip()
        hint = ""
        if only_match_at_rgroups:
            hint = (
                " With only_match_at_rgroups=True the core needs at least "
                "one labelled attachment point such as [*:1]."
            )
        raise ValueError(f"RDKit cannot use this core: {detail}.{hint}") from exc


@beartype
def _decompose_unique(
    unique_smiles: Sequence[str],
    *,
    decomposer: rgd.RGroupDecomposition,
    core_query: tuple[Chem.Mol, frozenset[int]],
    only_match_at_rgroups: bool,
    allow_multiple_matches: bool,
) -> dict[str, dict]:
    """Decompose distinct canonical SMILES against the core with RDKit.

    Args:
        unique_smiles: Distinct canonical SMILES, in the order to present them.
        decomposer: RDKit decomposer built for the core.
        core_query: Core with attachment atoms removed, and the atoms in it
            that carried an attachment point, for counting matches.
        only_match_at_rgroups: Whether substituents are only allowed at
            attachment points.
        allow_multiple_matches: Whether multiple distinct matches are `ok`.

    Returns:
        Mapping of canonical SMILES to a result record.

    """
    results: dict[str, dict] = {}
    if not unique_smiles:
        return results

    added: list[str] = []
    n_matches: dict[str, int] = {}
    for smiles in unique_smiles:
        mol = Chem.MolFromSmiles(smiles)
        try:
            with rdBase.BlockLogs():
                position = decomposer.Add(mol)
        except Exception as exc:  # RDKit raises assorted exception types
            results[smiles] = _failure(
                "error", f"RDKit failed on this structure: {exc}"
            )
            continue
        if position < 0:
            if only_match_at_rgroups:
                reason = (
                    "structure does not contain the core, or has substituents "
                    "at positions that are not attachment points"
                )
            else:
                reason = "structure does not contain the core"
            results[smiles] = _failure("no_core_match", reason)
            continue
        added.append(smiles)
        n_matches[smiles] = _count_core_matches(
            mol, core_query, only_match_at_rgroups=only_match_at_rgroups
        )

    if not added:
        return results

    with rdBase.BlockLogs():
        processed = decomposer.Process()
        rows = decomposer.GetRGroupsAsRows(asSmiles=True) if processed else []

    if not processed or len(rows) != len(added):
        for smiles in added:
            results[smiles] = _failure(
                "error",
                "RDKit could not produce a consistent decomposition for the set",
                n_matches[smiles],
            )
        return results

    for smiles, row in zip(added, rows, strict=True):
        rgroups = {k: v for k, v in row.items() if _RGROUP_COLUMN.match(k)}
        count = n_matches[smiles]
        if count > 1 and not allow_multiple_matches:
            status: RGroupStatus = "ambiguous"
            reason = (
                f"core matches in {count} distinct places; the R-groups shown "
                "are the decomposition RDKit chose and should be reviewed"
            )
        else:
            status = "ok"
            reason = None
        results[smiles] = {
            "status": status,
            "reason": reason,
            "core": row.get("Core"),
            "n_matches": count,
            "rgroups": rgroups,
        }
    return results
