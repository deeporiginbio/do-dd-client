"""Register candidate structures as project ligands and reconcile what came back.

A docking run needs a platform id for every ligand: a ligand that only has a
structure is skipped by the docking tool, and the run still ends as succeeded
with no result for it. This module gives every candidate such an id, and does
it safely, because the platform's batch create is a thin primitive. The
working model of that primitive, which the mock server implements and which
this module is written to survive, is:

- Its answer is not one record per row and not in the order of the rows, so
  records are matched back to rows by the name the row carried, never by
  position or by count.
- It skips a structure its chemistry cartridge cannot read, without an error.
- It has no idempotency key, and a structure the project already has is not
  rejected: the existing ligand is merged into a new version whose name and tags
  are overwritten by the new row.
- It identifies a structure by the text its chemistry cartridge writes when it
  reads the structure and writes it again, so a structure written another way, or
  with an extension such as an enhanced-stereo group, is the ligand the project
  already has for it. The look-up therefore asks for a key as it is and for the
  spelling RDKit writes for it.
- A structure the project deleted is matched like a live one: the create brings
  the deleted ligand back, as a new version that is not deleted, under the new
  name and tags. The look-up never returns deleted ligands, so it cannot tell
  beforehand.
- It tells ligands of one structure apart by a variant tag, and the rows this
  module sends carry an empty one. The look-up does not look at the tag: a live
  ligand of the structure under a variant tag is found and used as it is,
  although a create would have made a ligand of its own.
- A request that times out may or may not have landed.

That model was read from the endpoint's schema, not measured on a live
platform, so every step below checks what came back instead of trusting it: a
batch that is rejected as a whole, a record that never arrives and a ligand
that turns up at a version above the first are all handled, whichever of them
the platform really does.

So the steps are: look up what the project already has (and never send it), send
the rest in sequential chunks, match each answer to its rows, give the rows that
did not come back one more look-up, and report every row that still has no
ligand instead of docking it. All state is on the platform: calling again with
the same inputs finds what an earlier call created and sends nothing for it, as
long as the platform's look-up can see it.

The look-up is what keeps a registration from overwriting a ligand somebody else
made, so it is not trusted blindly. An answer that is not a list of ligands stops
the registration. Before the first write, a ligand the project already has is
looked up in the same way, and a look-up that cannot find it stops the
registration too. A create that merged into a ligand the run had not made stops
the call after its chunk, unless merges were allowed, even when a candidate of
the call had already adopted that ligand. A ligand the project had deleted is
such a ligand: the create has already brought it back when the call stops, and
the next call finds it as it is then.

One exception: two candidates whose structures the platform treats as one
molecule, although they are written differently, end up with one ligand: the
one the project already had, or, when both are new, the ligand that the request
handled first made, into which the other request is merged. The candidate with
the lowest id is the one labelled ``created``, whichever request that was. In
the second case a later call finds the ligand under the spelling RDKit writes
for the candidate whose text was not stored, and sends nothing, as long as the
platform stores the same spelling. When it stores another one, that candidate's
own spelling matches neither the stored text nor the canonical form of the
ligand, and a later call may send it once more. Such candidates are counted
(``shared`` in the stage notes) and logged, and the ``ligand_id`` column of the
outcome is not unique when there are any.

**Who owns a ligand.** A ligand is owned by the run, and its candidate is marked
``created``, when the run made it: a create call of this run answered with
``version == 1``, or a look-up found it carrying the run's session and either
``version == 1`` or one of the tags an annotation writes
(``LIGAND_TAG_RUN_NAME`` or ``LIGAND_TAG_PARENT`` of
``deeporigin.utils.constants``, written when a ligand is annotated, which adds a
version; the parent tag is kept when a later call takes the annotation back, so
the run keeps the ligand). Everything else is ``existing``. In particular a
ligand the project already had under another spelling, which a
create call merged into (so its name and tags now carry this run's session), is
``existing``: it was not made by the run and must not be renamed or re-tagged
by it.

The rule is careful in one direction. A ligand the run itself created, and that
a second candidate of the same run then merged into, is at version 2 with no
name tag, which is the state of a ligand of somebody else that the run merged
into. A call that reads it through a look-up instead of through the echo of its
own create -- a second call with the same run id -- therefore reports it
``existing`` as well. So a repeated call can report fewer ``created``
candidates than the call that made them, and a step that only acts on
``created`` ligands, such as annotating them, leaves those out. Nothing is
written wrongly by this: the cost is that a ligand of the run is treated as one
the project already had.

The name a registration writes is the candidate id it was given, and this step
writes it once: a ligand that a later call finds is bound, not renamed by this
step. A candidate id that changes between calls therefore leaves the name of the
earlier call in the project. A step above this one may rename the ligands the
run owns, so the name is not a key to join on; use the ligand id.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import logging
import time
from typing import TYPE_CHECKING, Any

import httpx
import numpy as np
import pandas as pd
from rdkit import Chem, rdBase

from deeporigin.drug_discovery.candidate_pool import StageCount
from deeporigin.exceptions import PlatformRestrictionError, RegistrationError
from deeporigin.utils.constants import (
    CANDIDATE_REASON_REGISTRATION_UNRESOLVED,
    CANDIDATE_REGISTRATION_CREATED,
    CANDIDATE_REGISTRATION_EXISTING,
    CANDIDATE_REGISTRATION_UNRESOLVED,
    CANDIDATE_STRUCTURE_KEY_COLUMN,
    LIGAND_LOOKUP_BATCH_SIZE,
    LIGAND_LOOKUP_KEY_MAX_CHARS,
    LIGAND_REGISTRATION_FIRST_CHUNK_ROWS,
    LIGAND_REGISTRATION_MAX_CHUNK_SIZE,
    LIGAND_REGISTRATION_MAX_SPLIT_DEPTH,
    LIGAND_REGISTRATION_PROBE_ROWS,
    LIGAND_REGISTRATION_UNRESOLVED_TOLERATED,
    LIGAND_TAG_PARENT,
    LIGAND_TAG_RUN_NAME,
)

if TYPE_CHECKING:
    from deeporigin.platform.client import DeepOriginClient

__all__ = [
    "RegistrationOutcome",
    "find_ligands",
    "register_ligands",
    "too_many_unresolved",
]

logger = logging.getLogger(__name__)

_STAGE = "register"
_DATA = "data"
_ID = "id"
_VERSION = "version"
_NAME = "name"
_TAGS = "tags"
_SESSION = "session"
_SMILES = "smiles"
_CANONICAL_SMILES = "canonical_smiles"
_PROJECT_ID = "project_id"
_VARIANT_NAME_TAG = "variant_name_tag"
_CANDIDATE_ID = "candidate_id"
_SOURCE = "source"
_LIGAND_ID = "ligand_id"
_REGISTRATION = "registration"
_DETAIL = "detail"
_MATCHED_ON = "matched_on"
_ANNOTATED = "annotated"

_REQUIRED_COLUMNS = (_CANDIDATE_ID, CANDIDATE_STRUCTURE_KEY_COLUMN, _SOURCE)
_LOOKUP_SELECT = [
    _ID,
    _VERSION,
    _CANONICAL_SMILES,
    _SMILES,
    _NAME,
    _TAGS,
    _PROJECT_ID,
]
_FOUND_COLUMNS = (
    CANDIDATE_STRUCTURE_KEY_COLUMN,
    _MATCHED_ON,
    _LIGAND_ID,
    _CANONICAL_SMILES,
    _NAME,
    _VERSION,
    _SESSION,
    _ANNOTATED,
)
_DROPPED_COLUMNS = (_SMILES, _SOURCE, "stage", "reason", _DETAIL)
_RESTRICTION = "restriction"
_CONFLICT = "conflict"
_TIMEOUT = "timeout"
_OTHER = "other"
_HTTP_CONFLICT = 409
_HTTP_TIMEOUT_STATUSES = frozenset((408, 504))
_UNRESOLVED_LISTED = 10
_PROVEN = "proven"
_BLIND = "blind"
_UNCONFIRMED = "unconfirmed"
_LOOKUP_FIX = (
    "Nothing was overwritten by this check. Look at the platform's ligand "
    "search for this project before calling again: ligands that were created "
    "stay, and a call finds them only if the platform's look-up can see them."
)
_BLIND_FIX = (
    f"Up to {LIGAND_REGISTRATION_PROBE_ROWS} ligand(s) the project already had "
    "may have been merged into by the rows that were sent, with their names and "
    "tags overwritten, without this call being able to see it: n_overwritten "
    "does not count those. Ligands that were created stay. Find out why the "
    "look-up cannot see what was written, or why the platform stored none of "
    "these structures, before calling again: while the same rows leave no "
    "ligand the call stops in the same place. Take those candidates out, or "
    "pass allow_merges=True to send without this check."
)


@dataclass(frozen=True, eq=False)
class RegistrationOutcome:
    """What registering a set of candidates produced.

    Attributes:
        table: The candidates that were passed in, in the same order, with two
            more columns: ``ligand_id`` (object; the platform id, or ``None``
            for an unresolved row) and ``registration`` (object; ``created``
            when the run owns the ligand, ``existing`` when the project had it
            or an existing ligand was merged into, ``unresolved`` when no ligand
            could be matched). Candidates whose structures the platform treats
            as one molecule share a ligand id, so ``ligand_id`` is not
            guaranteed to be unique; the stage notes count them (``shared``).
            Of those that share a ligand the call made, the one with the lowest
            candidate id is ``created`` and the others are ``existing``.
        dropped: The unresolved rows, with the columns ``smiles``, ``source``,
            ``stage``, ``reason`` and ``detail`` (all of ``object`` dtype).
            These rows must not be docked.
        stages: One :class:`~deeporigin.drug_discovery.candidate_pool.StageCount`
            for the registration stage. Unresolved rows count as failed.
        n_overwritten: Existing ligands that a create call merged into, whose
            name and tags it overwrote. They are ``existing`` in ``table``.
        owned_names: The name the look-up found on the platform for each
            candidate whose ligand the run owns, by candidate id. A candidate
            whose ligand this call created, or whose ligand the run does not
            own, is not in it. A caller that writes names of its own can tell
            from it what a ligand is called before it writes.
    """

    table: pd.DataFrame
    dropped: pd.DataFrame
    stages: tuple[StageCount, ...]
    n_overwritten: int
    owned_names: Mapping[str, str] = field(default_factory=dict)


# -- looking ligands up ---------------------------------------------------------


def _batches(items: Sequence[Any], size: int) -> Iterator[list[Any]]:
    """Yield consecutive lists of at most ``size`` items."""
    for start in range(0, len(items), size):
        yield list(items[start : start + size])


def _as_int(value: Any) -> int | None:
    """Return ``value`` as an ``int`` when it is a whole number, else ``None``."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int | np.integer):
        return int(value)
    if isinstance(value, float | np.floating) and float(value).is_integer():
        return int(value)
    return None


def _is_first_version(version: Any) -> bool:
    """Tell whether a version says the ligand was created by the request that got it.

    Args:
        version: The ``version`` of a ligand record, which may be missing.

    Returns:
        ``True`` when the version is known and is the first one.
    """
    return version is not None and not pd.isna(version) and version == 1


def _tag_facts(record: dict[str, Any]) -> tuple[Any, bool]:
    """Return the session tag (``NaN`` when absent) and the annotation marker.

    A run writes the parent tag together with the run name tag and keeps it when
    it takes an annotation back, so either of them marks a ligand the run
    annotated.
    """
    tags = record.get(_TAGS)
    if not isinstance(tags, dict):
        return np.nan, False
    session = tags.get(_SESSION)
    annotated = any(
        tags.get(key) is not None for key in (LIGAND_TAG_RUN_NAME, LIGAND_TAG_PARENT)
    )
    return (np.nan if session is None else session), annotated


def _found_row(key: str, column: str, record: dict[str, Any]) -> dict[str, Any]:
    """Describe one ligand record that matched a structure key."""
    session, annotated = _tag_facts(record)
    return {
        CANDIDATE_STRUCTURE_KEY_COLUMN: key,
        _MATCHED_ON: column,
        _LIGAND_ID: record.get(_ID),
        _CANONICAL_SMILES: record.get(_CANONICAL_SMILES),
        _NAME: record.get(_NAME),
        _VERSION: _as_int(record.get(_VERSION)),
        _SESSION: session,
        _ANNOTATED: annotated,
    }


def _plain_spelling(key: str) -> str | None:
    """Return the spelling RDKit writes for a structure, or ``None``.

    The platform stores as the canonical form of a structure the text its
    chemistry cartridge writes after reading it again, without any extension
    such as an enhanced-stereo group. RDKit writes the same text for the same
    structure, so it is the spelling a ligand of this structure is stored under
    whatever way the key is written.

    Args:
        key: A structure.

    Returns:
        The spelling, or ``None`` when RDKit cannot read the structure.
    """
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(key)
        return None if mol is None else Chem.MolToSmiles(mol)


def _spellings(key: str) -> list[str]:
    """Return the texts a ligand of a structure can have as its canonical form.

    The key itself, because an earlier registration or the platform may have
    stored it as it is, and the spelling RDKit writes for it when that differs.
    A text longer than the platform's look-up accepts is left out.

    Args:
        key: A structure key.

    Returns:
        The texts to ask the canonical column for, the key first.
    """
    spelling = _plain_spelling(key)
    texts = [key] if spelling is None or spelling == key else [key, spelling]
    return [text for text in texts if len(text) <= LIGAND_LOOKUP_KEY_MAX_CHARS]


def _lookup_arguments(column: str, batch: list[str], project_id: str) -> dict[str, Any]:
    """Return the ``search_ligands`` arguments that look a batch up on one column.

    Only the canonical column has a keyword of its own; any other column is
    filtered through a ``props`` entry, which the method keeps next to its own.
    """
    arguments: dict[str, Any] = {
        "filter_dict": {_PROJECT_ID: project_id},
        "select": list(_LOOKUP_SELECT),
        "limit": None,
    }
    if column == _CANONICAL_SMILES:
        arguments["smiles_list"] = batch
    else:
        arguments["filter_dict"]["props"] = [
            {"column": column, "op": "in", "value": batch}
        ]
    return arguments


def _answer_records(response: Any, project_id: str) -> list[Any]:
    """Return the records of a look-up answer, or stop when it is not a listing.

    An empty list is a listing: the project has none of what was asked for. Any
    other shape (no mapping, no ``data``, ``data`` that is not a list) says
    nothing about what the project has, and acting on it as if it said "nothing"
    would send structures that already exist.

    Args:
        response: What ``search_ligands`` answered.
        project_id: The project that was searched.

    Returns:
        The records of the answer.

    Raises:
        RegistrationError: If the answer is not a list of ligands.
    """
    data = response.get(_DATA) if isinstance(response, dict) else None
    if not isinstance(data, list):
        raise RegistrationError(
            f"The platform's answer to a look-up of the ligands of project "
            f"{project_id} is not a list of ligands, so the registration cannot "
            "tell which structures the project already has. It stopped; "
            "ligands that were already created stay, and the counts and the "
            "outcome of this error say how far it got.",
            fix=_LOOKUP_FIX,
        )
    return data


def _keep_smallest_id(
    found: dict[str, dict[str, Any]],
    record: Any,
    column: str,
    owners: dict[str, list[str]],
) -> None:
    """Keep ``record`` for every key that asked for its text, when its id is the smallest."""
    if not isinstance(record, dict):
        return
    text, ligand_id = record.get(column), record.get(_ID)
    if not isinstance(text, str) or not ligand_id:
        return
    for key in owners.get(text, ()):
        current = found.get(key)
        if current is None or str(ligand_id) < str(current[_ID]):
            found[key] = record


def _lookup(
    client: DeepOriginClient,
    keys: list[str],
    project_id: str,
    column: str,
    spelled: bool = False,
) -> list[dict[str, Any]]:
    """Look structures up on one column and return one row per key found.

    With ``spelled``, each key is asked for under every text ``_spellings``
    gives for it, and a record that carries any of them matches the key. When several
    ligands of the project match one key, the one with the smallest id is
    taken, so the answer does not depend on the order the platform returns
    them in.
    """
    owners: dict[str, list[str]] = {}
    for key in keys:
        for text in _spellings(key) if spelled else (key,):
            owners.setdefault(text, []).append(key)
    found: dict[str, dict[str, Any]] = {}
    for batch in _batches(list(owners), LIGAND_LOOKUP_BATCH_SIZE):
        response = client.entities.search_ligands(
            **_lookup_arguments(column, batch, project_id)
        )
        for record in _answer_records(response, project_id):
            _keep_smallest_id(found, record, column, owners)
    return [_found_row(key, column, record) for key, record in found.items()]


def _found_frame(rows: list[dict[str, Any]], order: list[str]) -> pd.DataFrame:
    """Build the frame ``find_ligands`` returns, in the order of ``order``."""
    position = {key: i for i, key in enumerate(order)}
    rows = sorted(rows, key=lambda row: position[row[CANDIDATE_STRUCTURE_KEY_COLUMN]])
    frame = pd.DataFrame(rows, columns=list(_FOUND_COLUMNS))
    return frame.astype(
        {
            CANDIDATE_STRUCTURE_KEY_COLUMN: object,
            _MATCHED_ON: object,
            _LIGAND_ID: object,
            _CANONICAL_SMILES: object,
            _NAME: object,
            _VERSION: "Int64",
            _SESSION: object,
            _ANNOTATED: bool,
        }
    )


def find_ligands(
    client: DeepOriginClient,
    structure_keys: Sequence[str],
    *,
    project_id: str,
) -> pd.DataFrame:
    """Find the ligands a project already has for a list of structures.

    Two look-ups run in this order, each in batches, and only the keys the first
    did not match go to the second: the stored ``smiles`` (the exact text an
    earlier registration sent, so a re-run finds its own ligands whatever the
    database's canonical spelling of them is), then ``canonical_smiles`` (a
    ligand the project already had under another spelling), asked for under
    the key itself and under the spelling RDKit writes for it, which is the
    text the platform stores as the canonical form of a structure, so a key
    that is written another way than the ligand's is found too. A structure
    RDKit cannot read is asked for as it is. Deleted ligands are
    never returned, although a create of the same structure matches one and
    brings it back (see :func:`register_ligands`). The look-up is by structure
    only: a ligand of the structure under a variant tag is returned like any
    other, although a create would not have merged into it. A key longer than
    :data:`~deeporigin.utils.constants.LIGAND_LOOKUP_KEY_MAX_CHARS` characters
    is looked up on the stored text only, because the platform refuses it, and
    the whole request, in the canonical look-up. When the project has several
    ligands for one key, the one with the smallest id is returned.

    Args:
        client: Client to search with.
        structure_keys: Structures to look up, as the text a registration sends.
            Duplicates are looked up once.
        project_id: Project whose ligands are searched.

    Returns:
        One row per key that was found, in the order of ``structure_keys``, with
        the columns ``structure_key`` (the key that matched), ``matched_on``
        (``smiles`` or ``canonical_smiles``), ``ligand_id``, ``canonical_smiles``,
        ``name``, ``version`` (``Int64``), ``session`` (the ``session`` tag, or
        ``NaN`` when the ligand has none) and ``annotated`` (``bool``; the tags
        carry the run name tag or the parent tag, so the ligand was annotated by
        a run).

    Raises:
        ValueError: If ``project_id`` is not a non-empty string, if
            ``structure_keys`` is a string instead of a sequence of them, or if
            a structure key is not a non-empty string.
        RegistrationError: If the platform's answer to a look-up is not a list
            of ligands.
    """
    if not isinstance(project_id, str) or not project_id:
        raise ValueError("project_id must be a non-empty string.")
    if isinstance(structure_keys, str):
        raise ValueError(
            "structure_keys must be a sequence of structures, not one string: "
            "pass [structure_keys] to look one structure up."
        )
    if any(not isinstance(key, str) or not key for key in structure_keys):
        raise ValueError("structure_keys must all be non-empty strings.")
    keys = list(dict.fromkeys(structure_keys))
    rows = _lookup(client, keys, project_id, _SMILES)
    matched = {row[CANDIDATE_STRUCTURE_KEY_COLUMN] for row in rows}
    rest = [
        key
        for key in keys
        if key not in matched and len(key) <= LIGAND_LOOKUP_KEY_MAX_CHARS
    ]
    rows += _lookup(client, rest, project_id, _CANONICAL_SMILES, spelled=True)
    return _found_frame(rows, keys)


# -- error classes --------------------------------------------------------------


def _http_status(error: BaseException) -> int | None:
    """Return the HTTP status an error carries, if it carries one.

    The client turns every HTTP error status into an exception that holds the
    status as ``http_status``, so that is the only place it is read from.
    """
    status = getattr(error, "http_status", None)
    return status if isinstance(status, int) else None


def _is_conflict(error: BaseException) -> bool:
    """Tell whether an error is the rollback of a whole batch (HTTP 409)."""
    return _http_status(error) == _HTTP_CONFLICT


def _is_timeout(error: BaseException) -> bool:
    """Tell whether a request may have landed although no answer came back.

    That holds for a timeout, for HTTP 408 and 504, and for a connection that
    broke after the request was sent (an error while writing or reading, a
    server that closed the connection without answering): the server may have
    acted on the request before the connection went. A connection that was never
    made cannot have landed anything, so it is not counted here and stops the
    call like any other error.
    """
    return (
        isinstance(
            error,
            httpx.TimeoutException
            | TimeoutError
            | httpx.ReadError
            | httpx.WriteError
            | httpx.CloseError
            | httpx.RemoteProtocolError,
        )
        or _http_status(error) in _HTTP_TIMEOUT_STATUSES
    )


def _error_kind(error: BaseException) -> str:
    """Sort an error of a create request into the kind the policy acts on.

    A platform restriction is checked first because it can carry any status.
    """
    if isinstance(error, PlatformRestrictionError):
        return _RESTRICTION
    if _is_conflict(error):
        return _CONFLICT
    if _is_timeout(error):
        return _TIMEOUT
    return _OTHER


def _choose_fatal(
    failed: list[tuple[dict[str, Any], BaseException]],
) -> BaseException | None:
    """Choose the error to raise when several rows of one fallback failed for good.

    A platform restriction goes first, because it names a limit that the caller
    has to change and that another call would meet again. Among the rest the row
    that comes first reports. The errors that are not raised are logged, one line
    for each kind of error with the number of rows it hit, so that none of them
    goes unseen.

    Args:
        failed: The rows with the error each of them failed with, in row order.

    Returns:
        The error to raise, or ``None`` when no row failed.
    """
    if not failed:
        return None
    chosen = min(failed, key=lambda pair: _error_kind(pair[1]) != _RESTRICTION)[1]
    others: dict[tuple[str, str], list[str]] = {}
    for row, error in failed:
        if error is not chosen:
            key = (type(error).__name__, str(error))
            others.setdefault(key, []).append(str(row.get(_NAME)))
    for (kind, message), names in others.items():
        logger.warning(
            "%d more row(s) failed while the rows were sent one at a time, the "
            "first of them %s: %s: %s",
            len(names),
            names[0],
            kind,
            message,
        )
    return chosen


# -- the registration itself ------------------------------------------------------


class _Registrar:
    """State and platform work of one ``register_ligands`` call.

    Candidates are tracked by candidate id (the name the rows carry). ``bound``
    maps a candidate id to ``(ligand id, registration)`` once it has a ligand.
    """

    def __init__(
        self,
        client: DeepOriginClient,
        *,
        project_id: str,
        run_id: str,
        max_workers: int,
        total: int,
    ):
        """Keep what every step needs and start the counters at zero."""
        self.client = client
        self.project_id = project_id
        self.run_id = run_id
        self.max_workers = max_workers
        self.total = total
        self.bound: dict[str, tuple[str, str]] = {}
        self.n_overwritten = 0
        self.n_foreign_merges = 0
        self.merge_stopped_after = 0
        self.blind_after: tuple[int, str] | None = None
        self.n_unsent = 0
        """Rows of the chunks that were not sent, kept up to date as they go out."""
        self.n_unconfirmed = 0
        self.lookup_proven = False
        self._made_ids: set[str] = set()
        self._foreign_ids: set[str] = set()
        self.owned_names: dict[str, str] = {}
        """The platform name a look-up found for each candidate the run owns."""
        self.n_chunks = 0
        self.n_fallbacks = 0
        self.n_timeouts = 0
        self.n_adopted = 0
        self.too_long: set[str] = set()

    # binding

    def _bind(self, candidate_id: str, ligand_id: str, registration: str) -> None:
        """Record the ligand a candidate resolved to (the first binding wins)."""
        self.bound.setdefault(candidate_id, (str(ligand_id), registration))
        if registration == CANDIDATE_REGISTRATION_CREATED:
            self._made_ids.add(str(ligand_id))

    def _note_merge(self, ligand_id: Any) -> None:
        """Count a create that merged into an existing ligand.

        A merge into a ligand that an earlier candidate of this call made is a
        candidate that shares its molecule with that one; it is counted as
        overwritten, as every merge is, but it is not a merge into somebody
        else's ligand. A ligand that an earlier candidate only adopted is not
        the run's: the project had it, and the merge replaces its name and tags.
        Each such ligand is counted once, however many creates merged into it.

        Args:
            ligand_id: The ligand that was merged into.
        """
        self.n_overwritten += 1
        ligand = str(ligand_id)
        if ligand not in self._made_ids and ligand not in self._foreign_ids:
            self._foreign_ids.add(ligand)
            self.n_foreign_merges += 1

    def _bind_echo(self, row: dict[str, Any], record: dict[str, Any]) -> bool:
        """Bind a row to the record a create call answered with.

        Returns:
            ``True`` when the row is bound, ``False`` when the record carries no
            id or version and so cannot be trusted (the row then gets the
            second look-up).
        """
        version = _as_int(record.get(_VERSION))
        if not record.get(_ID) or version is None:
            return False
        if _is_first_version(version):
            registration = CANDIDATE_REGISTRATION_CREATED
        else:
            registration = CANDIDATE_REGISTRATION_EXISTING
            self._note_merge(record[_ID])
        self._bind(row[_NAME], record[_ID], registration)
        return True

    def _bind_echoes(
        self, pairs: list[tuple[dict[str, Any], dict[str, Any]]]
    ) -> list[dict[str, Any]]:
        """Bind rows to the records of one answer, the newly created ligands first.

        A record at its first version is a ligand this call has just made. All
        of those are bound before any record of a ligand a create merged into,
        so that a merge into one of them is recognised as this call's own
        whatever order the requests of the answer landed in.

        Args:
            pairs: Each row with the record that answered it.

        Returns:
            The rows whose record could not be used, which need a look-up.
        """
        ordered = sorted(
            pairs,
            key=lambda pair: not _is_first_version(_as_int(pair[1].get(_VERSION))),
        )
        return [row for row, record in ordered if not self._bind_echo(row, record)]

    def _bind_found(
        self, candidate_id: str, found: dict[str, Any], *, sent: bool
    ) -> None:
        """Bind a candidate to a ligand a look-up found, by the ownership rule.

        Args:
            candidate_id: The candidate to bind.
            found: One row of :func:`find_ligands`, as a dict.
            sent: Whether this run sent the candidate's row just before the
                look-up. A found ligand that carries this run's session at a
                version above 1 and neither the run name tag nor the parent tag
                was then merged into by that very request, and counts as
                overwritten.
        """
        version = found[_VERSION]
        same_run = found[_SESSION] == self.run_id
        owned = same_run and (_is_first_version(version) or bool(found[_ANNOTATED]))
        if owned:
            registration = CANDIDATE_REGISTRATION_CREATED
            name = found[_NAME]
            if isinstance(name, str) and name:
                self.owned_names[candidate_id] = name
        else:
            registration = CANDIDATE_REGISTRATION_EXISTING
            if sent and same_run and not pd.isna(version) and version > 1:
                self._note_merge(found[_LIGAND_ID])
        self._bind(candidate_id, found[_LIGAND_ID], registration)

    def _bind_lookup(self, rows: list[dict[str, Any]], *, sent: bool) -> None:
        """Look the rows' structures up and bind every one that is found."""
        if not rows:
            return
        found = find_ligands(
            self.client, [row[_SMILES] for row in rows], project_id=self.project_id
        )
        candidate_of = {row[_SMILES]: row[_NAME] for row in rows}
        ordered = sorted(
            found.to_dict("records"),
            key=lambda found_row: not _is_first_version(found_row[_VERSION]),
        )
        for found_row in ordered:
            key = found_row[CANDIDATE_STRUCTURE_KEY_COLUMN]
            self._bind_found(candidate_of[key], found_row, sent=sent)

    def adopt(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Bind the rows the project already has and return the rows it lacks."""
        self._bind_lookup(rows, sent=False)
        self.n_adopted = len(self.bound)
        return [row for row in rows if row[_NAME] not in self.bound]

    def unbound(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Return the rows that have no ligand yet."""
        return [row for row in rows if row[_NAME] not in self.bound]

    def check_lookup(self) -> None:
        """Check, before the first write, that the look-up finds a ligand the project has.

        A look-up that returns nothing for everything looks the same as a
        project that has none of the structures, and a create into a structure
        the project already has overwrites that ligand's name and tags. So one
        ligand the project is known to have is asked for the way the
        registration asks. Nothing is checked when the adoption look-ups already
        found a ligand (they proved the look-up works), or when the project has
        no ligand at all (there is nothing to overwrite).

        Raises:
            RegistrationError: If the project has a ligand that the look-up
                does not find, or the platform's answers are not listings.
        """
        if self.n_adopted:
            self.lookup_proven = True
            return
        answer = self.client.entities.search_ligands(
            filter_dict={_PROJECT_ID: self.project_id},
            select=[_ID, _SMILES],
            limit=1,
        )
        known = next(
            (
                record
                for record in _answer_records(answer, self.project_id)
                if isinstance(record, dict)
                and isinstance(record.get(_SMILES), str)
                and record[_SMILES]
            ),
            None,
        )
        if known is None:
            return
        found = find_ligands(self.client, [known[_SMILES]], project_id=self.project_id)
        if found.empty:
            raise RegistrationError(
                f"The look-up of project {self.project_id} did not find ligand "
                f"{known.get(_ID)}, which the project has. A registration that "
                "cannot see the ligands the project has could overwrite their "
                "names and tags, so nothing was written.",
                fix=_LOOKUP_FIX,
            )
        self.lookup_proven = True

    def _first_write_verdict(self, row: dict[str, Any]) -> tuple[str, str]:
        """Judge what a single row that was just sent says about the look-up.

        Args:
            row: The row that was sent on its own.

        Returns:
            ``(_PROVEN, "")`` when the look-up has shown that it sees the
            project's ligands, ``(_BLIND, ligand id)`` when the ligand the row
            created cannot be looked up, and ``(_UNCONFIRMED, "")`` when the row
            has no ligand of its own, which proves nothing either way.

        Raises:
            RegistrationError: If the answer of the look-up is not a listing.
        """
        bound = self.bound.get(row[_NAME])
        if bound is None:
            return _UNCONFIRMED, ""
        if bound[1] != CANDIDATE_REGISTRATION_CREATED:
            return _PROVEN, ""
        found = find_ligands(self.client, [row[_SMILES]], project_id=self.project_id)
        return (_BLIND, bound[0]) if found.empty else (_PROVEN, "")

    def _keep_probing(self, row: dict[str, Any], number: int) -> bool:
        """Say whether the next chunk is one row again, after judging this one.

        A row that produced no ligand says nothing about the look-up: the
        database may have skipped its structure, or the look-up may be blind.
        The next row is then sent on its own too, so that a blind look-up puts
        one ligand at a time at risk, and a whole run of such rows at most
        ``LIGAND_REGISTRATION_PROBE_ROWS`` of them; a run of such rows is
        itself treated as a blind look-up.

        Args:
            row: The row that was sent on its own.
            number: The number of the chunk it was sent in.

        Returns:
            ``True`` when the next chunk must be a single row as well. When the
            look-up cannot be trusted, ``blind_after`` is set and the caller
            stops.
        """
        verdict, ligand_id = self._first_write_verdict(row)
        if verdict == _PROVEN:
            return False
        if verdict == _BLIND:
            self.blind_after = (number, ligand_id)
            return False
        self.n_unconfirmed += 1
        if self.n_unconfirmed >= LIGAND_REGISTRATION_PROBE_ROWS:
            self.blind_after = (number, "")
            return False
        return True

    # sending

    def _post(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        """Send rows once: a mutating request is never retried by the client."""
        return self.client.entities.batch_create_ligands(rows=rows, retry=False)

    def _log_restriction(self) -> None:
        """Say how far the registration got when the platform refused it."""
        logger.warning(
            "the platform refused the registration after %d of %d candidates "
            "had a ligand; calling again finds them and continues",
            len(self.bound),
            self.total,
        )

    def send(self, rows: list[dict[str, Any]], depth: int = 0) -> None:
        """Send rows and bind what comes back, by the error policy of the module.

        A 409 sends the rows one at a time; a single row is looked up instead.
        A timeout, or a connection that broke after the request was sent, looks
        up what landed and sends only what did not, in halves, to a bounded
        depth. A platform restriction is logged and re-raised as it is. Any
        other error propagates.
        """
        try:
            response = self._post(rows)
        except Exception as error:
            kind = _error_kind(error)
            if kind == _RESTRICTION:
                self._log_restriction()
            if kind not in (_CONFLICT, _TIMEOUT):
                raise
        else:
            self._reconcile(rows, response)
            return
        if kind == _CONFLICT:
            self._on_conflict(rows)
        else:
            self._recover(rows, depth)

    def _on_conflict(self, rows: list[dict[str, Any]]) -> None:
        """Handle a request the platform refused because a structure exists.

        A batch is sent again one row at a time. A single row has nothing to
        split, and sending it again would be the same request, which merges
        into the ligand that now exists and overwrites its name and tags. So
        the row's structure is looked up and bound instead.
        """
        if len(rows) > 1:
            self._send_singly(rows)
            return
        logger.warning(
            "a one-row registration request was refused because its structure "
            "already exists; looking it up instead of sending it again"
        )
        self._bind_lookup(rows, sent=False)

    def _reconcile(self, rows: list[dict[str, Any]], response: Any) -> None:
        """Match the records of an answer to the rows, by name then by structure.

        The answer is neither one record per row nor in the order of the rows, so
        nothing here uses a position or a length. A row with no matching record
        gets one more look-up, because its insert may have landed unechoed.
        """
        records = response.get(_DATA) if isinstance(response, dict) else None
        records = [r for r in records or [] if isinstance(r, dict)]
        by_name: dict[Any, dict[str, Any]] = {}
        by_canonical: dict[Any, dict[str, Any]] = {}
        for record in records:
            by_name.setdefault(record.get(_NAME), record)
            by_canonical.setdefault(record.get(_CANONICAL_SMILES), record)
        pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        missing = []
        for row in rows:
            record = by_name.get(row[_NAME]) or by_canonical.get(row[_SMILES])
            if record is None:
                missing.append(row)
            else:
                pairs.append((row, record))
        missing += self._bind_echoes(pairs)
        self._bind_lookup(missing, sent=True)

    def _recover(self, rows: list[dict[str, Any]], depth: int) -> None:
        """Handle a request that may have landed: look up, then send the rest."""
        self.n_timeouts += 1
        logger.warning(
            "a registration request of %d rows got no answer; looking up what landed",
            len(rows),
        )
        self._bind_lookup(rows, sent=True)
        remaining = self.unbound(rows)
        if not remaining:
            return
        if depth >= LIGAND_REGISTRATION_MAX_SPLIT_DEPTH:
            logger.warning(
                "giving up on %d rows that no look-up found after %d splits",
                len(remaining),
                depth,
            )
            return
        middle = (len(remaining) + 1) // 2
        for half in (remaining[:middle], remaining[middle:]):
            if half:
                self.send(half, depth + 1)

    def _post_single(self, row: dict[str, Any]) -> tuple[Any, BaseException | None]:
        """Send one row from a worker thread and return its answer or its error."""
        try:
            return self._post([row]), None
        except Exception as error:
            return None, error

    def _send_singly(self, rows: list[dict[str, Any]]) -> None:
        """Send the rows of a rolled-back batch one by one, with a few workers.

        A row that gets a conflict means its structure now exists; a row whose
        request timed out, or whose connection broke, may have landed. Both are
        looked up afterwards, once
        for all of them, and bound. Any other error is raised after every row
        has been tried: a platform restriction if a row met one, otherwise the
        error of the first row that failed; the others are logged.
        """
        self.n_fallbacks += 1
        logger.warning(
            "a registration request of %d rows was rolled back as a whole; "
            "sending the rows one at a time",
            len(rows),
        )
        with ThreadPoolExecutor(max_workers=min(self.max_workers, len(rows))) as pool:
            outcomes = list(pool.map(self._post_single, rows))
        landed, existing, fatal = self._sort_singles(rows, outcomes)
        if fatal is not None:
            if _error_kind(fatal) == _RESTRICTION:
                self._log_restriction()
            raise fatal
        self._bind_lookup(landed, sent=True)
        self._bind_lookup(existing, sent=False)

    def _sort_singles(
        self,
        rows: list[dict[str, Any]],
        outcomes: list[tuple[Any, BaseException | None]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], BaseException | None]:
        """Bind the rows that were echoed and sort out the rest.

        Returns:
            The rows that may have landed (echoed without a usable record, or
            timed out), the rows whose structure now exists (conflict), and the
            error to raise, if a row failed with one that cannot be recovered
            from (see :func:`_choose_fatal`).
        """
        landed: list[dict[str, Any]] = []
        existing: list[dict[str, Any]] = []
        pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        failed: list[tuple[dict[str, Any], BaseException]] = []
        for row, (response, error) in zip(rows, outcomes, strict=True):
            kind = None if error is None else _error_kind(error)
            if error is None:
                record = _single_record(response)
                if record is None:
                    landed.append(row)
                else:
                    pairs.append((row, record))
            elif kind == _CONFLICT:
                existing.append(row)
            elif kind == _TIMEOUT:
                landed.append(row)
            else:
                failed.append((row, error))
        landed += self._bind_echoes(pairs)
        return landed, existing, _choose_fatal(failed)

    def _log_chunk(
        self, number: int, chunk: list[dict[str, Any]], started: float, before: int
    ) -> None:
        """Report what one chunk did, and warn about the ligands it merged into.

        Args:
            number: The number of the chunk.
            chunk: The rows it carried.
            started: When the chunk was sent, as a performance counter.
            before: ``n_overwritten`` before the chunk was sent.
        """
        matched = [row for row in chunk if row[_NAME] in self.bound]
        created = [
            row
            for row in matched
            if self.bound[row[_NAME]][1] == CANDIDATE_REGISTRATION_CREATED
        ]
        logger.info(
            "registration chunk %d: %d rows sent, %d matched, %d created, %.1f s",
            number,
            len(chunk),
            len(matched),
            len(created),
            time.perf_counter() - started,
        )
        if self.n_overwritten > before:
            logger.warning(
                "%d existing ligands were merged into by registration "
                "chunk %d: their names and tags were overwritten, and they "
                "are reported as existing",
                self.n_overwritten - before,
                number,
            )

    def register(
        self,
        rows: list[dict[str, Any]],
        chunk_size: int,
        *,
        stop_on_merge: bool = False,
    ) -> None:
        """Send the rows in sequential chunks, in the order given.

        Args:
            rows: The rows to create.
            chunk_size: Rows per request.
            stop_on_merge: Whether to send no further chunk once a chunk has
                merged into a ligand the run had not made. The chunk number is
                then kept in ``merge_stopped_after``. Chunks are then single
                rows (:data:`~deeporigin.utils.constants.LIGAND_REGISTRATION_FIRST_CHUNK_ROWS`)
                until one of them has shown that the look-up sees what was
                written, so that a look-up that cannot see the project's
                ligands costs one merge when the platform echoes it and at most
                :data:`~deeporigin.utils.constants.LIGAND_REGISTRATION_PROBE_ROWS`
                merges when it does not.
        """
        probing = stop_on_merge and not self.lookup_proven
        sent = 0
        number = 0
        while sent < len(rows):
            size = (
                min(chunk_size, LIGAND_REGISTRATION_FIRST_CHUNK_ROWS)
                if probing
                else chunk_size
            )
            chunk = rows[sent : sent + size]
            number += 1
            sent += len(chunk)
            self.n_unsent = len(rows) - sent
            started = time.perf_counter()
            overwritten = self.n_overwritten
            foreign = self.n_foreign_merges
            self.send(chunk)
            self.n_chunks += 1
            self._log_chunk(number, chunk, started, overwritten)
            if stop_on_merge and self.n_foreign_merges > foreign:
                self.merge_stopped_after = number
                return
            if probing and sent < len(rows):
                probing = self._keep_probing(chunk[0], number)
                if self.blind_after is not None:
                    return


# -- arguments and results ----------------------------------------------------


def _check_candidates(candidates: pd.DataFrame) -> None:
    """Check the candidate table has the columns and unique text keys needed."""
    if not isinstance(candidates, pd.DataFrame):
        raise TypeError("candidates must be a pandas DataFrame.")
    missing = [c for c in _REQUIRED_COLUMNS if c not in candidates.columns]
    if missing:
        raise ValueError(f"candidates lacks the column(s) {', '.join(missing)}.")
    for column in (_CANDIDATE_ID, CANDIDATE_STRUCTURE_KEY_COLUMN):
        values = candidates[column]
        if any(not isinstance(v, str) or not v for v in values):
            raise ValueError(f"{column} must hold non-empty text in every row.")
        if values.duplicated().any():
            raise ValueError(
                f"{column} must be unique: remove duplicate candidates before "
                "registering them."
            )


def _single_record(response: Any) -> dict[str, Any] | None:
    """Return the record a one-row create answered with, if it answered with one.

    Args:
        response: What the create request answered.

    Returns:
        The first record of the answer, or ``None``.
    """
    records = response.get(_DATA) if isinstance(response, dict) else None
    return next((r for r in records or [] if isinstance(r, dict)), None)


def _is_whole(value: Any) -> bool:
    """Tell whether ``value`` is an integer (a ``bool`` and a numpy time span are not).

    A numpy time span is a numpy integer, but what it means depends on its unit.
    """
    return isinstance(value, int | np.integer) and not isinstance(
        value, bool | np.timedelta64
    )


def _check_settings(
    chunk_size: int,
    ligand_headroom: int | None,
    max_unresolved_fraction: float,
    max_workers: int,
) -> None:
    """Check the numeric settings are in range."""
    if not _is_whole(chunk_size) or not (
        1 <= chunk_size <= LIGAND_REGISTRATION_MAX_CHUNK_SIZE
    ):
        raise ValueError(
            f"chunk_size must be a whole number from 1 to "
            f"{LIGAND_REGISTRATION_MAX_CHUNK_SIZE}, got {chunk_size!r}."
        )
    if ligand_headroom is not None and (
        not _is_whole(ligand_headroom) or ligand_headroom < 0
    ):
        raise ValueError(
            f"ligand_headroom must be None or a whole number of at least 0, "
            f"got {ligand_headroom!r}."
        )
    if (
        isinstance(
            max_unresolved_fraction,
            bool | np.timedelta64 | complex | np.complexfloating,
        )
        or not isinstance(max_unresolved_fraction, int | float | np.number)
        or not 0 <= max_unresolved_fraction <= 1
    ):
        raise ValueError(
            f"max_unresolved_fraction must be a number from 0 to 1, "
            f"got {max_unresolved_fraction!r}."
        )
    if not _is_whole(max_workers) or max_workers < 1:
        raise ValueError(
            f"max_workers must be a whole number of at least 1, got {max_workers!r}."
        )


def _check_run(client: DeepOriginClient, project_id: str, run_id: str) -> None:
    """Check the project and run ids, and that the client stamps the run's session."""
    for name, value in (("project_id", project_id), ("run_id", run_id)):
        if not isinstance(value, str) or not value:
            raise ValueError(f"{name} must be a non-empty string.")
    session = getattr(client, "_session", run_id)
    if session != run_id:
        raise ValueError(
            "the client's session must be the run id, because the session is "
            "what marks a ligand as made by the run; build the client with "
            "the run id as its session."
        )


def _count_shared(table: pd.DataFrame) -> int:
    """Count the candidates whose ligand is already the ligand of an earlier row."""
    return int(table[_LIGAND_ID].dropna().duplicated().sum())


def _stage_count(total: int, unresolved: int, notes: tuple[str, ...]) -> StageCount:
    """Build the registration stage count; unresolved rows are failed rows."""
    return StageCount(
        _STAGE,
        n_in=total,
        n_out=total - unresolved,
        n_dropped=0,
        n_failed=unresolved,
        n_skipped=0,
        reasons={CANDIDATE_REASON_REGISTRATION_UNRESOLVED: unresolved},
        notes=notes,
    )


def _labels(
    candidate_ids: Sequence[str], bound: Mapping[str, tuple[str, str]]
) -> dict[str, str]:
    """Return the registration label of each bound candidate.

    Candidates the platform treats as one molecule share a ligand. When such a
    ligand is new, the request that the platform handled first made it and the
    others merged into it, and the requests of a fallback go out at the same
    time, so which candidate made the ligand is a matter of timing. The
    candidate that ranks, the one with the lowest id, is the one labelled
    ``created`` whatever the order was, so the ligand is written by the
    candidate that stands for it. The labels are exchanged, so the counts of
    ``created`` and ``existing`` stay as they were. A ligand that no candidate
    made keeps its labels, and so does one the run already owned.

    Args:
        candidate_ids: The candidates of the call.
        bound: For each bound candidate, its ligand id and label.

    Returns:
        The label of every bound candidate; an unbound one is not in it.
    """
    labels = {c: bound[c][1] for c in candidate_ids if c in bound}
    by_ligand: dict[str, list[str]] = {}
    for candidate in sorted(labels):
        by_ligand.setdefault(bound[candidate][0], []).append(candidate)
    for group in by_ligand.values():
        first = group[0]
        made = next(
            (c for c in group if labels[c] == CANDIDATE_REGISTRATION_CREATED), None
        )
        if made is not None:  # nothing changes when the lowest id made it
            labels[first], labels[made] = labels[made], labels[first]
    return labels


def _outcome(candidates: pd.DataFrame, registrar: _Registrar) -> RegistrationOutcome:
    """Turn the bindings of a finished registration into the outcome."""
    table = candidates.copy()
    ids = table[_CANDIDATE_ID]
    table[_LIGAND_ID] = pd.Series(
        [registrar.bound[c][0] if c in registrar.bound else None for c in ids],
        index=table.index,
        dtype=object,
    )
    labels = _labels(ids.tolist(), registrar.bound)
    table[_REGISTRATION] = pd.Series(
        [labels.get(c, CANDIDATE_REGISTRATION_UNRESOLVED) for c in ids],
        index=table.index,
        dtype=object,
    )
    unresolved = table[table[_LIGAND_ID].isna()]
    dropped = pd.DataFrame(
        {
            _SMILES: unresolved[CANDIDATE_STRUCTURE_KEY_COLUMN].tolist(),
            _SOURCE: unresolved[_SOURCE].tolist(),
            "stage": _STAGE,
            "reason": CANDIDATE_REASON_REGISTRATION_UNRESOLVED,
            _DETAIL: [
                f"candidate {candidate_id}: "
                + (
                    f"its structure is longer than the {LIGAND_LOOKUP_KEY_MAX_CHARS:,} "
                    "characters the platform's look-up accepts, so it was not sent"
                    if candidate_id in registrar.too_long
                    else "no platform ligand matched"
                )
                for candidate_id in unresolved[_CANDIDATE_ID]
            ],
        },
        columns=list(_DROPPED_COLUMNS),
    ).astype(object)
    counts = table[_REGISTRATION].value_counts()
    shared = _count_shared(table)
    if shared:
        logger.warning(
            "%d candidates share a ligand with an earlier candidate: the "
            "platform treats their structures as one molecule, so ligand_id is "
            "not unique in the table, and calling again may send one of them "
            "once more",
            shared,
        )
    notes = (
        f"created:{counts.get(CANDIDATE_REGISTRATION_CREATED, 0)}",
        f"existing:{counts.get(CANDIDATE_REGISTRATION_EXISTING, 0)}",
        f"adopted:{registrar.n_adopted}",
        f"overwritten:{registrar.n_overwritten}",
        f"shared:{shared}",
        f"chunks:{registrar.n_chunks}",
        f"fallbacks:{registrar.n_fallbacks}",
        f"timeouts:{registrar.n_timeouts}",
    )
    return RegistrationOutcome(
        table=table,
        dropped=dropped.reset_index(drop=True),
        stages=(_stage_count(len(table), len(unresolved), notes),),
        n_overwritten=registrar.n_overwritten,
        owned_names=dict(registrar.owned_names),
    )


def _left_of(stage: StageCount, unsent: int) -> str:
    """Say how many candidates have no ligand at a stop and how many were never sent.

    Args:
        stage: The registration stage count.
        unsent: How many candidates were in chunks that were never sent.

    Returns:
        A clause for the error text, such as
        ``"3 of 40 candidates have no ligand yet and no request was sent for them"``.
    """
    if not stage.n_failed:
        return "every candidate has a ligand"
    left = f"{_unresolved_of(stage)} have no ligand yet"
    if unsent == stage.n_failed:
        return f"{left} and no request was sent for them"
    if unsent == 0:
        return f"{left}, although a request was sent for each"
    return f"{left}, and no request was sent for {unsent} of them"


def _unresolved_of(stage: StageCount) -> str:
    """Say how many of the candidates have no ligand.

    Args:
        stage: The registration stage count.

    Returns:
        The count as text, such as ``"3 of 40 candidates"``.
    """
    return f"{stage.n_failed} of {stage.n_in} candidates"


def _unresolved_error(outcome: RegistrationOutcome, limit: float) -> RegistrationError:
    """Build the error that stops a run whose unresolved fraction is too high."""
    stage = outcome.stages[0]
    table = outcome.table
    ids = table.loc[
        table[_REGISTRATION] == CANDIDATE_REGISTRATION_UNRESOLVED, _CANDIDATE_ID
    ].tolist()
    listed = ", ".join(ids[:_UNRESOLVED_LISTED])
    more = (
        f" and {len(ids) - _UNRESOLVED_LISTED} more"
        if len(ids) > _UNRESOLVED_LISTED
        else ""
    )
    return RegistrationError(
        f"{_unresolved_of(stage)} "
        f"({stage.n_failed / stage.n_in:.1%}) have no platform ligand, above the "
        f"limit of {limit:.1%}; {stage.n_out} have one. First unresolved "
        f"candidate ids: {listed}{more}.",
        registered=stage.n_out,
        unresolved=stage.n_failed,
        remaining=0,
        outcome=outcome,
        fix=(
            "Nothing is lost: ligands that were created stay. Call again with "
            "the same inputs to retry the rest; a call finds the ligands "
            "created earlier only if the platform's look-up can see them, so if "
            "the same candidates stay unresolved, look at the platform's ligand "
            "search for this project before calling again. Or raise "
            "max_unresolved_fraction to continue without the unresolved "
            "candidates."
        ),
    )


def too_many_unresolved(unresolved: int, total: int, limit: float) -> bool:
    """Tell whether the unresolved candidates stop the call.

    Up to ``LIGAND_REGISTRATION_UNRESOLVED_TOLERATED`` unresolved candidates never stop it, so that
    a small run is not stopped by one structure the database cannot parse; a
    limit of ``0`` allows none.

    Args:
        unresolved: How many candidates have no ligand.
        total: How many candidates there are. With none there is nothing to
            stop, whatever the limit.
        limit: The largest share that may stay unresolved.

    Returns:
        ``True`` if the call must raise.
    """
    if total <= 0:
        return False
    if unresolved / total <= limit:
        return False
    return limit == 0 or unresolved > LIGAND_REGISTRATION_UNRESOLVED_TOLERATED


def _merge_error(
    outcome: RegistrationOutcome, registrar: _Registrar
) -> RegistrationError:
    """Build the error that stops a registration after a create merged into a ligand.

    Args:
        outcome: What the registration had produced when it stopped.
        registrar: The registrar, for the counts.

    Returns:
        The error, carrying the partial outcome.
    """
    stage = outcome.stages[0]
    left = _left_of(stage, registrar.n_unsent)
    return RegistrationError(
        f"{registrar.n_foreign_merges} existing ligand(s) of the project were "
        "merged into by a create request, so their names and tags were "
        f"overwritten. Registration stopped after chunk "
        f"{registrar.merge_stopped_after}; {left}.",
        registered=stage.n_out,
        unresolved=stage.n_failed,
        remaining=registrar.n_unsent,
        outcome=outcome,
        fix=(
            "Find out why the look-up did not find these structures before "
            "calling again. A call whose look-up can see the merged ligands "
            "finds them and uses them as they are; one whose look-up still "
            "misses them under the structure text that was sent merges into "
            "them again and stops in the same place, so that cause has to be "
            "found, or merges accepted with allow_merges=True. A ligand that "
            "was deleted from the project is a different case: a create matches "
            "it and brings it back under the new name and tags, which a "
            "look-up that never returns deleted ligands could not see, and the "
            "next call finds it as it is now."
        ),
    )


def _with_progress(
    error: RegistrationError,
    outcome: RegistrationOutcome,
    registrar: _Registrar,
) -> RegistrationError:
    """Give a stop raised during the writing the counts of what was done.

    A look-up answer that is not a listing stops the call wherever it is read,
    which may be after chunks have been written. The error is built where the
    answer is read, and that place knows nothing about the progress of the
    call, so the counts and the partial outcome are filled in here.

    Args:
        error: The error that was raised.
        outcome: What the registration had produced when it stopped.
        registrar: The registrar, for the rows that were never sent.

    Returns:
        The same error, with its counts set.
    """
    stage = outcome.stages[0]
    error.registered = stage.n_out
    error.unresolved = stage.n_failed
    error.remaining = registrar.n_unsent
    error.outcome = outcome
    return error


def _blind_error(
    outcome: RegistrationOutcome, registrar: _Registrar
) -> RegistrationError:
    """Build the error that stops a registration whose look-up cannot see its first write.

    Args:
        outcome: What the registration had produced when it stopped.
        registrar: The registrar, for the chunk number and the ligand.

    Returns:
        The error, carrying the partial outcome.
    """
    stage = outcome.stages[0]
    number, ligand_id = registrar.blind_after or (0, "")
    what = (
        f"The look-up of project {registrar.project_id} did not find ligand "
        f"{ligand_id}, which this call created in chunk {number}."
        if ligand_id
        else (
            f"The first {number} create request(s) of project "
            f"{registrar.project_id}, of one row each, left no ligand that the "
            "look-up could find."
        )
    )
    return RegistrationError(
        f"{what} A look-up that cannot see what was just written cannot see "
        "the ligands the project already had, so registration stopped to avoid "
        "overwriting their names and tags; "
        f"{_left_of(stage, registrar.n_unsent)}.",
        registered=stage.n_out,
        unresolved=stage.n_failed,
        remaining=registrar.n_unsent,
        outcome=outcome,
        fix=_BLIND_FIX,
    )


def register_ligands(
    client: DeepOriginClient,
    candidates: pd.DataFrame,
    *,
    project_id: str,
    run_id: str,
    chunk_size: int = 500,
    ligand_headroom: int | None = None,
    max_unresolved_fraction: float = 0.02,
    max_workers: int = 4,
    allow_merges: bool = False,
) -> RegistrationOutcome:
    """Give every candidate a platform ligand id, safely and resumably.

    The project's existing ligands are looked up first (see
    :func:`find_ligands`) and are never sent again. A candidate whose structure
    key is longer than
    :data:`~deeporigin.utils.constants.LIGAND_LOOKUP_KEY_MAX_CHARS` characters is
    not sent, because the platform refuses it in the look-up: it stays
    unresolved and is listed in ``dropped`` with that reason. The rest are created in
    sequential chunks, in ``candidate_id`` order, as rows holding the structure
    (``structure_key``), the candidate id as the name, the project and the empty
    variant name tag that every write path of the SDK sends, which is part of
    the key the platform identifies a ligand by; the
    client stamps its app and session into the tags of every row, so the run's
    client must be the one passed in. Each answer is matched back to its rows by
    the echoed name, then by canonical structure, never by order or count. A row
    without a record gets one more look-up, and a row still without one is
    unresolved: it is listed in ``dropped`` and must not be docked.

    Errors of a chunk are handled as follows. A conflict (HTTP 409, the whole
    batch was rolled back) sends the rows one at a time with ``max_workers``
    threads. A timeout (HTTP 408 or 504, or a client timeout), or a connection
    that broke after the request was sent, looks up what
    landed and sends only the rest, in two halves, down to a depth of 3; rows
    left after that are unresolved. A platform restriction is logged and raised
    as it is. Any other error propagates; when rows sent one at a time fail for
    different reasons, a platform restriction is raised ahead of the error of
    an earlier row, and the errors that are not raised are logged. Nothing is sent twice blindly, because
    the client's own retries are switched off for these requests, and nothing
    sleeps. Calling again with the same inputs finds what was created and sends
    nothing for it, except for a candidate that shares its ligand with another
    candidate (see the module description).

    The look-up is checked before anything is written. An answer that is not a
    list of ligands stops the call, and so does a look-up that cannot find a
    ligand the project is known to have, which is asked for once before the
    first write unless an adoption look-up has already found one. A chunk whose
    create merged into a ligand that the run had not made, whose name and tags
    were therefore overwritten, is the last chunk sent unless ``allow_merges``
    is true: the call then raises, carrying the partial outcome. When the project
    looked empty and merges are not allowed, chunks are single rows
    (:data:`~deeporigin.utils.constants.LIGAND_REGISTRATION_FIRST_CHUNK_ROWS`),
    because a look-up that wrongly answers an empty list to every query cannot be
    told from an empty project. The ligand each such row created is looked up at
    once: finding it ends the careful start and the rest goes out in full
    chunks, not finding it stops the call, and a row that left no ligand at all
    (its structure was skipped, or its create was not echoed and could not be
    looked up afterwards) only means that the next row goes out on its own too.
    A run of
    :data:`~deeporigin.utils.constants.LIGAND_REGISTRATION_PROBE_ROWS` such rows
    stops the call as well. A look-up that sees nothing therefore costs one
    ligand of the project when the platform echoes what a row created or merged
    into, because that row is seen for what it is; when the creates are stored
    but not echoed (or echoed without a version) every row of the careful start
    looks as if it left no ligand, so the cost is up to
    :data:`~deeporigin.utils.constants.LIGAND_REGISTRATION_PROBE_ROWS` ligands,
    which the call cannot see and does not count in ``n_overwritten``.

    Args:
        client: The run's client. Its session must be ``run_id``.
        candidates: Candidates with the columns ``candidate_id``,
            ``structure_key`` and ``source``. Both ids and keys must be unique
            text: deduplicating is the caller's job.
        project_id: Project to register the ligands in.
        run_id: The run's id, which is the session of the run's client.
        chunk_size: Rows per create request, 1 to 1000.
        ligand_headroom: How many new ligands the project may take, or ``None``
            for no limit. More new ligands than that stop the call before the
            first write. The number compared against it is the candidates the
            look-up did not match, which is an upper bound on what is created:
            a candidate the project already holds under a spelling the look-up
            cannot see is counted among them, although it merges into that
            ligand rather than adding one.
        max_unresolved_fraction: Largest share of the candidates that may stay
            unresolved, 0 to 1. A larger share raises, except that up to
            :data:`~deeporigin.utils.constants.LIGAND_REGISTRATION_UNRESOLVED_TOLERATED`
            unresolved candidates never do (a value of 0 allows none).
        max_workers: Threads for the one-row fallback after a conflict.
        allow_merges: Whether a create that merges into an existing ligand lets
            the call go on with its next chunk. Merges are counted and reported
            either way.

    Returns:
        The outcome: the candidates with ``ligand_id`` and ``registration``, the
        unresolved rows, the stage count and the number of overwritten ligands.

    Raises:
        ValueError: If an argument is invalid, or the client's session is not
            ``run_id``. Nothing was sent.
        RegistrationError: If the new ligands exceed ``ligand_headroom`` (before
            any write); if a look-up answer is not a list of ligands, or the
            look-up cannot find a ligand the project has (before the first write
            when the project has a ligand to ask for); if a chunk merged into an
            existing ligand and ``allow_merges`` is false (the exception carries
            the partial outcome); if the look-up does not find the ligand a
            single-row chunk created, or enough single-row chunks in a row left
            no ligand to look for (the exception carries the partial
            outcome); or if the unresolved share is above
            ``max_unresolved_fraction`` (after all writes; the exception carries
            the partial outcome).
        PlatformRestrictionError: If the platform refuses the registration under
            its licensing or billing rules. Progress is kept, and calling again
            resumes.
    """
    _check_candidates(candidates)
    _check_settings(chunk_size, ligand_headroom, max_unresolved_fraction, max_workers)
    if not isinstance(allow_merges, bool):
        raise ValueError(f"allow_merges must be a bool, got {allow_merges!r}.")
    _check_run(client, project_id, run_id)
    registrar = _Registrar(
        client,
        project_id=project_id,
        run_id=run_id,
        max_workers=max_workers,
        total=len(candidates),
    )
    if candidates.empty:
        return _outcome(candidates, registrar)

    ordered = candidates.sort_values(_CANDIDATE_ID, kind="stable")
    pairs = list(
        zip(
            ordered[CANDIDATE_STRUCTURE_KEY_COLUMN], ordered[_CANDIDATE_ID], strict=True
        )
    )
    registrar.too_long = {
        candidate_id
        for key, candidate_id in pairs
        if len(key) > LIGAND_LOOKUP_KEY_MAX_CHARS
    }
    if registrar.too_long:
        logger.warning(
            "%d candidate(s) have a structure longer than %d characters, which "
            "the platform's look-up refuses: they are not sent and stay unresolved",
            len(registrar.too_long),
            LIGAND_LOOKUP_KEY_MAX_CHARS,
        )
    rows = [
        {
            _SMILES: key,
            _NAME: candidate_id,
            _PROJECT_ID: project_id,
            _VARIANT_NAME_TAG: "",
        }
        for key, candidate_id in pairs
        if candidate_id not in registrar.too_long
    ]
    to_create = registrar.adopt(rows)
    if ligand_headroom is not None and len(to_create) > ligand_headroom:
        raise RegistrationError(
            f"Up to {len(to_create)} new ligands would be created in project "
            f"{project_id}, above the headroom of {ligand_headroom}; nothing was "
            "written. The number counts every candidate the look-up did not "
            "match, so a candidate the project holds under a spelling the "
            "look-up cannot see is counted among them, although creating it "
            "merges into that ligand instead of adding one.",
            registered=0,
            unresolved=0,
            remaining=len(to_create),
            fix="Register fewer candidates, or make room in the project first.",
        )
    logger.info(
        "registering up to %d new ligands in project %s (%d already exist)",
        len(to_create),
        project_id,
        len(rows) - len(to_create),
    )
    if to_create:
        registrar.check_lookup()
    try:
        registrar.register(to_create, chunk_size, stop_on_merge=not allow_merges)
    except RegistrationError as error:
        if error.outcome is None:
            _with_progress(error, _outcome(candidates, registrar), registrar)
        raise
    outcome = _outcome(candidates, registrar)
    if registrar.merge_stopped_after:
        raise _merge_error(outcome, registrar)
    if registrar.blind_after:
        raise _blind_error(outcome, registrar)
    unresolved = outcome.stages[0].n_failed
    if too_many_unresolved(unresolved, len(candidates), max_unresolved_fraction):
        raise _unresolved_error(outcome, max_unresolved_fraction)
    return outcome
