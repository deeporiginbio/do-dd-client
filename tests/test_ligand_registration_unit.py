"""Unit tests for ligand_registration, with a small in-memory fake of the entities API."""

from __future__ import annotations

import ast
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
import logging
from pathlib import Path
import threading
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pytest

from deeporigin.drug_discovery import ligand_registration
from deeporigin.drug_discovery.ligand_registration import (
    RegistrationOutcome,
    find_ligands,
    register_ligands,
    too_many_unresolved,
)
from deeporigin.exceptions import (
    DeepOriginException,
    PlatformRestrictionError,
    RegistrationError,
    WorkflowError,
)
from deeporigin.platform.entities import Entities
from deeporigin.utils.constants import (
    CANDIDATE_REASON_REGISTRATION_UNRESOLVED,
    CANDIDATE_REGISTRATION_CREATED,
    CANDIDATE_REGISTRATION_EXISTING,
    CANDIDATE_REGISTRATION_UNRESOLVED,
    LIGAND_LOOKUP_BATCH_SIZE,
    LIGAND_LOOKUP_KEY_MAX_CHARS,
    LIGAND_REGISTRATION_FIRST_CHUNK_ROWS,
    LIGAND_REGISTRATION_PROBE_ROWS,
    LIGAND_REGISTRATION_UNRESOLVED_TOLERATED,
    LIGAND_TAG_PARENT,
    LIGAND_TAG_RANK,
    LIGAND_TAG_RUN_NAME,
)

RUN_ID = "abcdefgh-1234"
OTHER_SESSION = "zzzzzzzz-9999"
PROJECT = "project-1"
LOGGER_NAME = "deeporigin.drug_discovery.ligand_registration"
CREATED = CANDIDATE_REGISTRATION_CREATED
EXISTING = CANDIDATE_REGISTRATION_EXISTING
UNRESOLVED = CANDIDATE_REGISTRATION_UNRESOLVED
ETHANOL = "CCO"
ETHANOL_OTHER_SPELLING = "OCC"
PROPANOL = "CCCO"


@pytest.fixture(autouse=True)
def whole_first_chunk(monkeypatch: pytest.MonkeyPatch) -> None:
    """Send the first chunk whole: most tests here script the requests by position.

    The tests of the single-row first chunk put the real value back.
    """
    monkeypatch.setattr(
        ligand_registration, "LIGAND_REGISTRATION_FIRST_CHUNK_ROWS", 10**6
    )


# -- fakes -------------------------------------------------------------------


@dataclass
class Fault:
    """An error a create call raises, and which of its rows landed before that."""

    error: BaseException
    lands: Callable[[dict[str, Any]], bool] = lambda row: False


def http_error(status: int) -> DeepOriginException:
    """Return the exception the client raises for an HTTP error status."""
    return DeepOriginException("Request failed", f"HTTP {status}", http_status=status)


class FakeEntities:
    """In-memory stand-in for the ligand part of the entities API.

    A create call inserts a row that is new to the project, merges one that is
    not (new version, name and tags overwritten), skips the structures listed in
    ``skip``, and answers with the inserted records first, then the merged ones,
    each group in reverse order, so the answer matches the rows neither in
    length nor in order. Two rows that are both new to the project and have one
    identity are refused with an HTTP 409 for the whole request and nothing is
    written, as the platform's unique identity does. Every call is recorded.

    A deleted ligand is hidden from every look-up but is matched by a create,
    which brings it back as the next version, as the platform does. When
    ``max_key`` is set, a canonical look-up with a longer structure is refused
    with an HTTP 400 for the whole request, as the platform does. A create
    matches a ligand on its structure and its variant tag; a look-up filters on
    the tag only when it is asked to.
    """

    def __init__(self, session: str = RUN_ID) -> None:
        self.session = session
        self.records: list[dict[str, Any]] = []
        self.creates: list[list[dict[str, Any]]] = []
        self.create_kwargs: list[dict[str, Any]] = []
        self.searches: list[dict[str, Any]] = []
        self.skip: set[str] = set()
        self.unechoed: set[str] = set()
        self.identity_of: dict[str, str] = {}
        self.canonical_of: dict[str, str] = {}
        self.fault: Callable[[list[dict[str, Any]]], Fault | None] = lambda rows: None
        self.blind_searches = 0
        self.max_key: int | None = None
        self.echo_names = True
        self.echo_versions = True
        self._lock = threading.Lock()
        self._counter = 0

    # state helpers used by the tests

    def add(
        self,
        smiles: str,
        *,
        session: str | None = OTHER_SESSION,
        version: int = 1,
        canonical: str | None = None,
        tags: dict[str, Any] | None = None,
        name: str = "user ligand",
        project_id: str = PROJECT,
        deleted: bool = False,
        variant: str = "",
    ) -> dict[str, Any]:
        """Add a ligand to the project and return its record."""
        all_tags = dict(tags or {})
        if session is not None:
            all_tags["session"] = session
        record = {
            "id": self._next_id(),
            "version": version,
            "smiles": smiles,
            "canonical_smiles": canonical or self.canonical_of.get(smiles, smiles),
            "name": name,
            "tags": all_tags,
            "project_id": project_id,
            "deleted": deleted,
            "variant_name_tag": variant,
            "_identity": self.identity_of.get(smiles, smiles),
        }
        self.records.append(record)
        return record

    def _next_id(self) -> str:
        self._counter += 1
        return f"L{self._counter:04d}"

    @staticmethod
    def _public(record: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in record.items() if not k.startswith("_")}

    # the API the module calls

    def batch_create_ligands(
        self, *, rows: list[dict[str, Any]], retry: bool = True
    ) -> dict[str, Any]:
        """Insert or merge rows, record the call, and raise a scripted fault."""
        with self._lock:
            self.creates.append([dict(row) for row in rows])
            self.create_kwargs.append({"retry": retry})
            fault = self.fault(rows)
            stored = [r for r in rows if fault is None or fault.lands(r)]
            inserted, merged = self._apply(stored)
        if fault is not None:
            raise fault.error
        echoed = [*reversed(inserted), *reversed(merged)]
        echoed = [self._public(r) for r in echoed if r["name"] not in self.unechoed]
        for record in echoed:
            if not self.echo_names:
                record["name"] = None
            if not self.echo_versions:
                record["version"] = None
        return {"data": echoed, "meta": {"inserted": len(inserted)}}

    def _match(self, row: dict[str, Any]) -> dict[str, Any] | None:
        """Return the stored ligand that a row matches, by identity, project and variant tag."""
        identity = self.identity_of.get(row["smiles"], row["smiles"])
        return next(
            (
                r
                for r in self.records
                if r["_identity"] == identity
                and r["project_id"] == row["project_id"]
                and r["variant_name_tag"] == row.get("variant_name_tag", "")
            ),
            None,
        )

    def _refuse_a_pair_that_is_new_twice(self, rows: list[dict[str, Any]]) -> None:
        """Raise an HTTP 409 when two rows new to the project have one identity."""
        new_slots: set[tuple[str, str, str]] = set()
        for row in rows:
            key = row["smiles"]
            if key in self.skip or self._match(row) is not None:
                continue
            slot = (
                self.identity_of.get(key, key),
                row["project_id"],
                row.get("variant_name_tag", ""),
            )
            if slot in new_slots:
                raise http_error(409)
            new_slots.add(slot)

    def _apply(
        self, rows: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        self._refuse_a_pair_that_is_new_twice(rows)
        inserted: list[dict[str, Any]] = []
        merged: list[dict[str, Any]] = []
        for row in rows:
            key = row["smiles"]
            if key in self.skip:
                continue
            existing = self._match(row)
            tags = {"app": "test", "session": self.session}
            if existing is None:
                record = self.add(
                    key, session=None, name=row["name"], project_id=row["project_id"]
                )
                record["tags"] = tags
                inserted.append(record)
            else:
                existing["version"] += 1
                existing["name"] = row["name"]
                existing["tags"] = tags
                existing["deleted"] = False
                merged.append(existing)
        return inserted, merged

    def search_ligands(
        self,
        *,
        filter_dict: dict[str, Any] | None = None,
        smiles_list: list[str] | None = None,
        select: list[str] | None = None,
        limit: int | None = 100,
    ) -> dict[str, Any]:
        """Answer a project-scoped look-up by stored or canonical smiles."""
        filter_dict = filter_dict or {}
        with self._lock:
            self.searches.append(
                {
                    "filter_dict": {
                        k: list(v) if k == "props" else v
                        for k, v in filter_dict.items()
                    },
                    "smiles_list": None if smiles_list is None else list(smiles_list),
                    "select": select,
                    "limit": limit,
                }
            )
            if self.blind_searches > 0:
                self.blind_searches -= 1
                return {"data": [], "count": 0}
            if (
                self.max_key is not None
                and smiles_list is not None
                and any(len(key) > self.max_key for key in smiles_list)
            ):
                raise DeepOriginException(
                    "Request failed",
                    "HTTP 400 canonical_smiles too_long",
                    http_status=400,
                )
            matches = [
                r
                for r in self.records
                if r["project_id"] == filter_dict.get("project_id") and not r["deleted"]
            ]
            if "variant_name_tag" in filter_dict:
                matches = [
                    r
                    for r in matches
                    if r["variant_name_tag"] == filter_dict["variant_name_tag"]
                ]
            for prop in filter_dict.get("props", []):
                matches = [r for r in matches if r[prop["column"]] in prop["value"]]
            if smiles_list is not None:
                matches = [r for r in matches if r["canonical_smiles"] in smiles_list]
            data = [self._public(r) for r in matches]
        return {"data": data, "count": len(data)}


def test_the_fake_refuses_two_new_rows_of_one_identity_in_one_request() -> None:
    """The platform's unique identity refuses the pair for the whole request, so nothing is written and the answer is not one record twice."""
    fake = FakeEntities()
    fake.identity_of = {"OCC": "CCO"}
    rows = [
        {"smiles": "CCO", "name": "a", "project_id": PROJECT},
        {"smiles": "OCC", "name": "b", "project_id": PROJECT},
    ]

    with pytest.raises(DeepOriginException) as caught:
        fake.batch_create_ligands(rows=rows)

    assert caught.value.http_status == 409
    assert fake.records == []
    fake.batch_create_ligands(rows=rows[:1])
    answer = fake.batch_create_ligands(rows=rows[1:])
    assert [record["version"] for record in answer["data"]] == [2], (
        "a row that matches a stored ligand is merged, one at a time"
    )


def make_client(entities: FakeEntities | None = None, session: str = RUN_ID) -> Any:
    """Return a fake client exposing ``.entities`` and the session it stamps."""
    return SimpleNamespace(
        entities=entities if entities is not None else FakeEntities(session),
        _session=session,
    )


def make_candidates(n: int, *, shuffle: bool = False) -> pd.DataFrame:
    """Return ``n`` candidates with distinct ids and distinct structure keys."""
    frame = pd.DataFrame(
        {
            "candidate_id": [f"abcdefgh-{i:06d}" for i in range(n)],
            "structure_key": ["C" * (i + 2) + "O" for i in range(n)],
            "source": ["search:ecfp4"] * n,
        }
    )
    return frame.iloc[::-1].reset_index(drop=True) if shuffle else frame


def one_candidate(structure_key: str = ETHANOL) -> pd.DataFrame:
    """Return a table of one candidate for ``structure_key``."""
    return pd.DataFrame(
        {
            "candidate_id": ["abcdefgh-000000"],
            "structure_key": [structure_key],
            "source": ["search:ecfp4"],
        }
    )


def first_fault_only(fault: Fault) -> Callable[[list[dict[str, Any]]], Fault | None]:
    """Return a fault script that raises ``fault`` on the first create call only."""
    scripted = iter([fault])
    return lambda rows: next(scripted, None)


def register(
    fake: FakeEntities, candidates: pd.DataFrame, **kwargs: Any
) -> RegistrationOutcome:
    """Run ``register_ligands`` against ``fake`` with the usual run arguments."""
    return register_ligands(
        make_client(fake, fake.session),
        candidates,
        project_id=PROJECT,
        run_id=RUN_ID,
        **kwargs,
    )


def row_of(outcome: RegistrationOutcome, candidate_id: str) -> pd.Series:
    """Return the table row of one candidate."""
    table = outcome.table
    return table[table["candidate_id"] == candidate_id].iloc[0]


def sent_names(fake: FakeEntities) -> list[list[str]]:
    """Return the candidate ids of every create call."""
    return [[row["name"] for row in call] for call in fake.creates]


def assert_stage_invariant(outcome: RegistrationOutcome) -> None:
    """Check the stage counts add up and every candidate is in the table."""
    (stage,) = outcome.stages
    assert stage.stage == "register"
    removed = stage.n_dropped + stage.n_failed + stage.n_skipped
    assert stage.n_in == stage.n_out + removed
    assert sum(stage.reasons.values()) == removed
    assert stage.n_in == len(outcome.table)
    unresolved = (outcome.table["registration"] == UNRESOLVED).sum()
    assert stage.n_failed == unresolved == len(outcome.dropped)
    assert stage.reasons == {CANDIDATE_REASON_REGISTRATION_UNRESOLVED: unresolved}


# -- registering and binding ------------------------------------------------------


def test_registers_new_candidates_and_binds_ids_by_name_not_order() -> None:
    """Ids follow the echoed name, although the answer is reversed and shuffled."""
    fake = FakeEntities()
    candidates = make_candidates(6)

    outcome = register(fake, candidates)

    assert len(fake.creates) == 1
    by_structure = {r["smiles"]: r["id"] for r in fake.records}
    for _, row in outcome.table.iterrows():
        assert row["ligand_id"] == by_structure[row["structure_key"]]
        assert row["registration"] == CREATED
    # the fake answers in reverse order, so an order-based binding would differ
    assert outcome.table["ligand_id"].is_unique
    assert_stage_invariant(outcome)


def test_created_ligand_is_owned_on_echo_version_one() -> None:
    """A record echoed with version 1 is a ligand the run made, and is owned."""
    fake = FakeEntities()

    outcome = register(fake, make_candidates(3))

    assert set(outcome.table["registration"]) == {CREATED}
    assert outcome.n_overwritten == 0


def test_existing_structures_are_adopted_and_not_sent() -> None:
    """A structure the project has is looked up, bound and never sent."""
    fake = FakeEntities()
    candidates = make_candidates(4)
    known = fake.add(candidates.loc[1, "structure_key"], session=OTHER_SESSION)

    outcome = register(fake, candidates)

    sent = {name for call in sent_names(fake) for name in call}
    assert candidates.loc[1, "candidate_id"] not in sent
    assert len(sent) == 3
    row = row_of(outcome, candidates.loc[1, "candidate_id"])
    assert row["ligand_id"] == known["id"]
    assert row["registration"] == EXISTING
    assert_stage_invariant(outcome)


def test_rerun_is_idempotent_and_sends_nothing() -> None:
    """A second call with the same inputs makes no create call and keeps the ids."""
    fake = FakeEntities()
    candidates = make_candidates(5)
    first = register(fake, candidates)
    creates_after_first = len(fake.creates)

    second = register(fake, candidates)

    assert len(fake.creates) == creates_after_first
    pd.testing.assert_series_equal(first.table["ligand_id"], second.table["ligand_id"])
    assert set(second.table["registration"]) == {CREATED}


def test_rerun_with_canonicaliser_mismatch_sends_nothing() -> None:
    """A rerun finds its ligands by the stored text even if the canonical form differs."""
    fake = FakeEntities()
    fake.canonical_of = {ETHANOL: ETHANOL_OTHER_SPELLING}
    candidates = pd.DataFrame(
        {
            "candidate_id": ["abcdefgh-000000", "abcdefgh-000001"],
            "structure_key": [ETHANOL, PROPANOL],
            "source": ["search:ecfp4"] * 2,
        }
    )
    first = register(fake, candidates)
    creates_after_first = len(fake.creates)

    second = register(fake, candidates)

    assert len(fake.creates) == creates_after_first
    pd.testing.assert_series_equal(first.table["ligand_id"], second.table["ligand_id"])
    assert set(second.table["registration"]) == {CREATED}
    # the stored canonical spelling really differs from the key that was sent
    stored = next(r for r in fake.records if r["smiles"] == ETHANOL)
    assert stored["canonical_smiles"] == ETHANOL_OTHER_SPELLING


def test_lookup_order_is_stored_smiles_then_canonical() -> None:
    """The stored text is searched first; only the keys it missed go to the second search."""
    fake = FakeEntities()
    fake.add(ETHANOL)
    fake.add(ETHANOL_OTHER_SPELLING + "C", canonical=PROPANOL)

    found = find_ligands(
        make_client(fake), [ETHANOL, PROPANOL, "CCCCO"], project_id=PROJECT
    )

    first, second = fake.searches
    assert first["filter_dict"]["props"] == [
        {"column": "smiles", "op": "in", "value": [ETHANOL, PROPANOL, "CCCCO"]}
    ]
    assert first["smiles_list"] is None
    assert second["smiles_list"] == [PROPANOL, "CCCCO"]
    assert "props" not in second["filter_dict"]
    for call in fake.searches:
        assert call["filter_dict"]["project_id"] == PROJECT
        assert call["limit"] is None
        assert set(call["select"]) == {
            "id",
            "version",
            "canonical_smiles",
            "smiles",
            "name",
            "tags",
            "project_id",
        }
    assert found["structure_key"].tolist() == [ETHANOL, PROPANOL]
    assert found["matched_on"].tolist() == ["smiles", "canonical_smiles"]


def test_a_key_written_another_way_than_the_ligand_is_found_by_its_spelling() -> None:
    """The canonical look-up asks for the spelling RDKit writes, not only for the key."""
    fake = FakeEntities()
    theirs = fake.add(ETHANOL)

    found = find_ligands(
        make_client(fake), [ETHANOL_OTHER_SPELLING], project_id=PROJECT
    )

    assert found["structure_key"].tolist() == [ETHANOL_OTHER_SPELLING]
    assert found["matched_on"].tolist() == ["canonical_smiles"]
    assert found["ligand_id"].tolist() == [theirs["id"]]
    assert fake.searches[0]["filter_dict"]["props"] == [
        {"column": "smiles", "op": "in", "value": [ETHANOL_OTHER_SPELLING]}
    ]
    assert fake.searches[1]["smiles_list"] == [ETHANOL_OTHER_SPELLING, ETHANOL]


def test_a_key_with_an_enhanced_stereo_group_finds_the_ligand_without_it() -> None:
    """The platform stores no extension, so the key is looked up without one too."""
    plain = "C[C@H](N)CO"
    fake = FakeEntities()
    theirs = fake.add(plain)

    found = find_ligands(make_client(fake), [plain + " |&1:1|"], project_id=PROJECT)

    assert found["structure_key"].tolist() == [plain + " |&1:1|"]
    assert found["matched_on"].tolist() == ["canonical_smiles"]
    assert found["ligand_id"].tolist() == [theirs["id"]]


def test_a_structure_written_another_way_is_adopted_and_not_merged_into() -> None:
    """A candidate whose key is spelled another way than the project's ligand sends nothing."""
    fake = FakeEntities()
    fake.identity_of = {ETHANOL_OTHER_SPELLING: ETHANOL}
    theirs = fake.add(ETHANOL, name="THEIR-LIGAND")
    candidates = pd.DataFrame(
        {
            "candidate_id": ["abcdefgh-000000"],
            "structure_key": [ETHANOL_OTHER_SPELLING],
            "source": ["search:ecfp4"],
        }
    )

    outcome = register(fake, candidates)

    assert fake.creates == []
    assert outcome.table["registration"].tolist() == [EXISTING]
    assert outcome.table["ligand_id"].tolist() == [theirs["id"]]
    assert outcome.n_overwritten == 0
    assert (theirs["name"], theirs["version"]) == ("THEIR-LIGAND", 1)


def test_a_structure_rdkit_cannot_read_is_looked_up_as_it_is() -> None:
    """Nothing is lost for a key that has no spelling: it is asked for as written."""
    fake = FakeEntities()
    theirs = fake.add("stored as another text", canonical="X1")

    found = find_ligands(make_client(fake), ["X1"], project_id=PROJECT)

    assert found["ligand_id"].tolist() == [theirs["id"]]
    assert fake.searches[1]["smiles_list"] == ["X1"]


def test_keys_that_share_a_spelling_each_find_the_ligand() -> None:
    """Two keys written differently for one structure both match its ligand."""
    fake = FakeEntities()
    theirs = fake.add(ETHANOL)

    found = find_ligands(
        make_client(fake), [ETHANOL_OTHER_SPELLING, "C(C)O"], project_id=PROJECT
    )

    assert found["structure_key"].tolist() == [ETHANOL_OTHER_SPELLING, "C(C)O"]
    assert found["ligand_id"].tolist() == [theirs["id"]] * 2
    assert fake.searches[1]["smiles_list"] == [
        ETHANOL_OTHER_SPELLING,
        ETHANOL,
        "C(C)O",
    ]


@pytest.mark.parametrize("key_text_first", [True, False])
def test_of_two_ligands_the_smaller_id_is_found_whichever_text_matched(
    key_text_first: bool,
) -> None:
    """A ligand stored under the key's own text and one under its spelling: the smaller id wins."""
    fake = FakeEntities()
    by_key = "by_key"
    by_spelling = "by_spelling"
    first_text, second_text = (
        (ETHANOL_OTHER_SPELLING, ETHANOL)
        if key_text_first
        else (ETHANOL, ETHANOL_OTHER_SPELLING)
    )
    first = fake.add(by_key if key_text_first else by_spelling, canonical=first_text)
    fake.add(by_spelling if key_text_first else by_key, canonical=second_text)

    found = find_ligands(
        make_client(fake), [ETHANOL_OTHER_SPELLING], project_id=PROJECT
    )

    assert found["ligand_id"].tolist() == [first["id"]]


def test_a_spelling_longer_than_the_platform_accepts_is_not_asked_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RDKit writes this nitro group longer than the key does; the limit holds for the text."""
    monkeypatch.setattr(ligand_registration, "LIGAND_LOOKUP_KEY_MAX_CHARS", 10)
    fake = FakeEntities()
    key = "CN(=O)=O"

    find_ligands(make_client(fake), [key], project_id=PROJECT)

    assert len("C[N+](=O)[O-]") > 10 >= len(key)
    assert fake.searches[1]["smiles_list"] == [key]


def test_the_look_up_batch_size_bounds_the_texts_asked_for_not_the_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A key asked for under two texts takes two places in a request."""
    monkeypatch.setattr(ligand_registration, "LIGAND_LOOKUP_BATCH_SIZE", 2)
    fake = FakeEntities()

    find_ligands(
        make_client(fake), [ETHANOL_OTHER_SPELLING, "OCCC"], project_id=PROJECT
    )

    canonical_calls = [c["smiles_list"] for c in fake.searches if c["smiles_list"]]
    assert canonical_calls == [
        [ETHANOL_OTHER_SPELLING, ETHANOL],
        ["OCCC", PROPANOL],
    ]


def test_rows_sent_carry_name_project_smiles_and_the_variant_tag() -> None:
    """The client stamps the tags; the row itself holds the identity of the ligand.

    The empty variant name tag is part of the key the platform identifies a
    ligand by, and every other write path of the SDK sends it, so a row of a
    registration sends it too.
    """
    fake = FakeEntities()
    candidates = make_candidates(2)

    register(fake, candidates)

    (call,) = fake.creates
    assert {frozenset(row) for row in call} == {
        frozenset({"smiles", "name", "project_id", "variant_name_tag"})
    }
    assert {row["variant_name_tag"] for row in call} == {""}
    assert {row["project_id"] for row in call} == {PROJECT}
    assert [row["smiles"] for row in call] == candidates["structure_key"].tolist()
    assert fake.create_kwargs == [{"retry": False}]


def test_chunking_sizes_and_order() -> None:
    """Chunks are sent in order of candidate id, whatever order the table is in."""
    fake = FakeEntities()
    candidates = make_candidates(10, shuffle=True)

    outcome = register(fake, candidates, chunk_size=3)

    names = sent_names(fake)
    assert [len(call) for call in names] == [3, 3, 3, 1]
    flat = [name for call in names for name in call]
    assert flat == sorted(candidates["candidate_id"])
    assert outcome.table["candidate_id"].tolist() == candidates["candidate_id"].tolist()
    assert "chunks:4" in outcome.stages[0].notes


def test_input_table_is_not_modified_and_keeps_its_order_and_index() -> None:
    """The outcome table is a copy that keeps the input's order and index."""
    fake = FakeEntities()
    candidates = make_candidates(4, shuffle=True)
    candidates.index = [10, 11, 12, 13]
    before = candidates.copy()

    outcome = register(fake, candidates)

    pd.testing.assert_frame_equal(candidates, before)
    assert outcome.table.index.tolist() == [10, 11, 12, 13]
    assert list(outcome.table.columns) == [*before.columns, "ligand_id", "registration"]
    assert outcome.table["ligand_id"].dtype == object
    assert outcome.table["registration"].dtype == object


@pytest.mark.parametrize(
    "candidates",
    [
        pytest.param(make_candidates(6, shuffle=True), id="reversed"),
        pytest.param(
            make_candidates(6).iloc[[3, 0, 5, 1, 4, 2]].reset_index(drop=True),
            id="permuted",
        ),
    ],
)
def test_shuffled_input_keeps_every_id_with_its_own_structure(
    candidates: pd.DataFrame,
) -> None:
    """Out of order, each id is sent with, and gets the ligand of, its own structure."""
    ids = candidates["candidate_id"].tolist()
    assert ids != sorted(ids)  # the table really is out of order
    structure_of = dict(zip(ids, candidates["structure_key"], strict=True))
    fake = FakeEntities()

    outcome = register(fake, candidates, chunk_size=4)

    sent = [row for call in fake.creates for row in call]
    assert [row["name"] for row in sent] == sorted(ids)
    for row in sent:
        assert row["smiles"] == structure_of[row["name"]]
    stored = {record["id"]: record for record in fake.records}
    assert outcome.table["candidate_id"].tolist() == ids
    assert set(outcome.table["registration"]) == {CREATED}
    for _, row in outcome.table.iterrows():
        record = stored[row["ligand_id"]]
        assert row["structure_key"] == structure_of[row["candidate_id"]]
        assert record["smiles"] == row["structure_key"]
        assert record["name"] == row["candidate_id"]
    assert outcome.table["ligand_id"].is_unique


# -- unresolved rows -----------------------------------------------------------------


def test_short_registration_return_counts_unresolved_and_blocks_docking_over_the_limit() -> (
    None
):
    """A row the platform dropped is counted, listed, and stops a run over the limit."""
    fake = FakeEntities()
    candidates = make_candidates(10)
    lost = candidates.loc[3]
    fake.skip = {lost["structure_key"], *candidates.loc[4:5, "structure_key"]}

    with pytest.raises(RegistrationError) as info:
        register(fake, candidates)

    error = info.value
    assert isinstance(error, WorkflowError)
    assert (error.registered, error.unresolved, error.remaining) == (7, 3, 0)
    assert isinstance(error.outcome, RegistrationOutcome)
    assert lost["candidate_id"] in str(error)
    assert "30.0%" in str(error)
    outcome = error.outcome
    assert row_of(outcome, lost["candidate_id"])["registration"] == UNRESOLVED
    assert pd.isna(row_of(outcome, lost["candidate_id"])["ligand_id"])
    assert_stage_invariant(outcome)


@pytest.mark.parametrize("shuffle", [False, True])
def test_every_row_of_the_table_carries_the_state_of_its_own_ligand(
    shuffle: bool,
) -> None:
    """With the input out of order and mixed states, each row's label is its own.

    One candidate is adopted from another session (existing), two are never
    stored (unresolved) and the rest are created; the labels and the missing ids
    must stay with the candidates they belong to, not with their position.
    """
    candidates = make_candidates(6, shuffle=shuffle)
    keys = dict(
        zip(candidates["candidate_id"], candidates["structure_key"], strict=True)
    )
    fake = FakeEntities()
    fake.add(keys["abcdefgh-000000"], session=OTHER_SESSION)
    fake.skip = {keys["abcdefgh-000002"], keys["abcdefgh-000003"]}

    outcome = register(fake, candidates, max_unresolved_fraction=0.5)

    labels = dict(
        zip(outcome.table["candidate_id"], outcome.table["registration"], strict=True)
    )
    assert labels == {
        "abcdefgh-000000": EXISTING,
        "abcdefgh-000001": CREATED,
        "abcdefgh-000002": UNRESOLVED,
        "abcdefgh-000003": UNRESOLVED,
        "abcdefgh-000004": CREATED,
        "abcdefgh-000005": CREATED,
    }
    without_ligand = {
        candidate
        for candidate, missing in zip(
            outcome.table["candidate_id"],
            outcome.table["ligand_id"].isna(),
            strict=True,
        )
        if missing
    }
    assert without_ligand == {"abcdefgh-000002", "abcdefgh-000003"}


def test_database_skipped_row_is_reported_not_retried() -> None:
    """A structure the database skips is listed once and is not sent again."""
    fake = FakeEntities()
    candidates = make_candidates(5)
    lost = candidates.loc[2]
    fake.skip = {lost["structure_key"]}

    outcome = register(fake, candidates, max_unresolved_fraction=0.5)

    sent = [name for call in sent_names(fake) for name in call]
    assert sent.count(lost["candidate_id"]) == 1
    assert len(fake.creates) == 1
    (dropped,) = outcome.dropped.to_dict("records")
    assert dropped["smiles"] == lost["structure_key"]
    assert dropped["source"] == "search:ecfp4"
    assert dropped["stage"] == "register"
    assert dropped["reason"] == CANDIDATE_REASON_REGISTRATION_UNRESOLVED
    assert lost["candidate_id"] in dropped["detail"]
    assert list(outcome.dropped.columns) == [
        "smiles",
        "source",
        "stage",
        "reason",
        "detail",
    ]
    assert outcome.dropped.dtypes.map(str).eq("object").all()
    assert_stage_invariant(outcome)


@pytest.mark.parametrize("shuffle", [False, True], ids=["sorted", "reversed"])
def test_dropped_rows_pair_each_structure_with_its_own_source_and_candidate(
    shuffle: bool,
) -> None:
    """With several unresolved rows, each dropped row is made from one input row."""
    fake = FakeEntities()
    candidates = make_candidates(6, shuffle=shuffle)
    candidates["source"] = [f"source-{i}" for i in range(6)]
    lost = candidates.iloc[[1, 3, 4]].to_dict("records")
    fake.skip = {row["structure_key"] for row in lost}

    outcome = register(fake, candidates, max_unresolved_fraction=0.5)

    dropped = outcome.dropped.to_dict("records")
    assert [row["smiles"] for row in dropped] == [row["structure_key"] for row in lost]
    for row, source in zip(dropped, lost, strict=True):
        assert row["source"] == source["source"]
        assert source["candidate_id"] in row["detail"]
        for other in lost:
            if other is not source:
                assert other["candidate_id"] not in row["detail"]
    assert_stage_invariant(outcome)


def test_unechoed_rows_are_recovered_by_second_lookup() -> None:
    """A row that landed but was not echoed is found by the look-up that follows."""
    fake = FakeEntities()
    candidates = make_candidates(5)
    fake.unechoed = {
        candidates.loc[1, "candidate_id"],
        candidates.loc[4, "candidate_id"],
    }

    outcome = register(fake, candidates)

    assert len(fake.creates) == 1
    assert set(outcome.table["registration"]) == {CREATED}
    assert outcome.table["ligand_id"].notna().all()
    assert len(fake.searches) > 2  # the adoption look-ups, then the second chance
    assert_stage_invariant(outcome)


def test_echo_without_name_is_matched_by_canonical_smiles() -> None:
    """When no name comes back, the canonical structure is the second key."""
    fake = FakeEntities()
    fake.echo_names = False
    candidates = make_candidates(4)

    outcome = register(fake, candidates)

    assert set(outcome.table["registration"]) == {CREATED}
    # matched from the answer itself: the two adoption look-ups and the one
    # probe that asks the empty project for a ligand it has were made, no more
    assert len(fake.searches) == 3
    assert outcome.table["ligand_id"].is_unique


def test_echo_without_version_is_not_trusted_and_gets_the_second_lookup() -> None:
    """A record with no version cannot be classified, so its row is looked up again."""
    fake = FakeEntities()
    fake.echo_versions = False
    candidates = make_candidates(3)

    outcome = register(fake, candidates)

    assert set(outcome.table["registration"]) == {CREATED}
    assert len(fake.searches) > 2


def test_unresolved_fraction_at_the_limit_is_accepted() -> None:
    """A share exactly at the limit passes; one row more does not."""
    candidates = make_candidates(60)
    fake = FakeEntities()
    fake.skip = set(candidates.loc[:2, "structure_key"])

    outcome = register(fake, candidates, max_unresolved_fraction=0.05)

    assert outcome.stages[0].n_failed == 3
    fake = FakeEntities()
    fake.skip = set(candidates.loc[:3, "structure_key"])
    with pytest.raises(RegistrationError):
        register(fake, candidates, max_unresolved_fraction=0.05)


def test_up_to_two_unresolved_candidates_never_stop_a_small_run() -> None:
    """One structure the database cannot parse does not stop a run of ten candidates."""
    candidates = make_candidates(10)
    fake = FakeEntities()
    fake.skip = set(candidates.loc[:1, "structure_key"])

    outcome = register(fake, candidates)

    assert outcome.stages[0].n_failed == LIGAND_REGISTRATION_UNRESOLVED_TOLERATED == 2
    assert outcome.stages[0].n_out == 8


def test_a_third_unresolved_candidate_stops_a_small_run_above_the_limit() -> None:
    """Above the tolerance the share applies as before: 3 of 10 is above 2 percent."""
    candidates = make_candidates(10)
    fake = FakeEntities()
    fake.skip = set(candidates.loc[:2, "structure_key"])

    with pytest.raises(RegistrationError, match="30.0%"):
        register(fake, candidates)


def test_a_limit_of_zero_allows_no_unresolved_candidate() -> None:
    """The tolerance is for a limit above zero: a limit of 0 still stops on one."""
    candidates = make_candidates(10)
    fake = FakeEntities()
    fake.skip = {candidates.loc[0, "structure_key"]}

    with pytest.raises(RegistrationError, match="have no platform ligand"):
        register(fake, candidates, max_unresolved_fraction=0.0)


def test_the_unresolved_stop_does_not_promise_that_calling_again_finds_the_created_ligands() -> (
    None
):
    """Calling again finds the ligands an earlier call created only while the look-up can see them, and the remedy says so."""
    candidates = make_candidates(10)
    fake = FakeEntities()
    fake.skip = {candidates.loc[0, "structure_key"]}

    with pytest.raises(RegistrationError, match="have no platform ligand") as excinfo:
        register(fake, candidates, max_unresolved_fraction=0.0)

    text = str(excinfo.value)
    assert "ligands that were created stay" in text
    assert "only if the platform's look-up can see them" in text
    assert "max_unresolved_fraction" in text


@pytest.mark.parametrize(
    ("unresolved", "total", "limit", "stops"),
    [
        (0, 10, 0.0, False),
        (1, 10, 0.0, True),
        (2, 100, 0.001, False),
        (3, 100, 0.001, True),
        (3, 10, 0.5, False),
        (6, 10, 0.5, True),
        (0, 0, 0.0, False),
        (0, 0, 0.5, False),
    ],
)
def test_the_rule_that_stops_a_call_on_unresolved_candidates_is_public(
    unresolved: int, total: int, limit: float, stops: bool
) -> None:
    """The rule the registration applies can be applied by the code that resumes a run, with the same answers."""
    assert too_many_unresolved(unresolved, total, limit) is stops


def test_registration_error_names_the_first_ten_unresolved_candidates() -> None:
    """The message lists ten candidate ids and says how many more there are."""
    candidates = make_candidates(30)
    fake = FakeEntities()
    fake.skip = set(candidates.loc[:14, "structure_key"])

    with pytest.raises(RegistrationError) as info:
        register(fake, candidates)

    message = str(info.value)
    listed = candidates["candidate_id"][:10]
    assert all(candidate_id in message for candidate_id in listed)
    assert candidates.loc[10, "candidate_id"] not in message
    assert "and 5 more" in message
    assert info.value.unresolved == 15
    assert info.value.registered == 15


# -- headroom, empty input and validation -----------------------------------------------


def test_headroom_counts_candidates_held_under_another_spelling_as_an_upper_bound() -> (
    None
):
    """The headroom check counts rows the look-up missed, which may merge rather than create."""
    fake = FakeEntities()
    fake.identity_of = {ETHANOL: "ethanol", ETHANOL_OTHER_SPELLING: "ethanol"}
    seeded_user_ligand(fake, ETHANOL_OTHER_SPELLING)

    with pytest.raises(RegistrationError) as caught:
        register(fake, one_candidate(ETHANOL), ligand_headroom=0)

    message = str(caught.value)
    assert "Up to 1 new ligands" in message
    assert "look-up cannot see is counted among them" in message
    assert fake.creates == []


def test_headroom_exceeded_registers_nothing() -> None:
    """More new ligands than the headroom stop the call before the first write."""
    fake = FakeEntities()
    candidates = make_candidates(6)
    fake.add(candidates.loc[0, "structure_key"])

    with pytest.raises(RegistrationError) as info:
        register(fake, candidates, ligand_headroom=4)

    assert fake.creates == []
    assert (info.value.registered, info.value.unresolved, info.value.remaining) == (
        0,
        0,
        5,
    )
    assert info.value.outcome is None
    outcome = register(fake, candidates, ligand_headroom=5)
    assert outcome.stages[0].n_out == 6


def test_empty_candidates_make_no_calls() -> None:
    """An empty table gives an empty outcome without touching the platform."""
    fake = FakeEntities()
    empty = make_candidates(0)

    outcome = register(fake, empty)

    assert fake.creates == [] and fake.searches == []
    assert outcome.table.empty and outcome.dropped.empty
    assert list(outcome.table.columns) == [*empty.columns, "ligand_id", "registration"]
    assert outcome.n_overwritten == 0
    assert_stage_invariant(outcome)


def test_duplicate_structure_keys_are_rejected() -> None:
    """Duplicates are the caller's to remove: both kinds raise before any call."""
    fake = FakeEntities()
    same_key = make_candidates(3)
    same_key.loc[2, "structure_key"] = same_key.loc[0, "structure_key"]
    same_id = make_candidates(3)
    same_id.loc[2, "candidate_id"] = same_id.loc[0, "candidate_id"]

    with pytest.raises(ValueError, match="structure_key must be unique"):
        register(fake, same_key)
    with pytest.raises(ValueError, match="candidate_id must be unique"):
        register(fake, same_id)

    assert fake.creates == [] and fake.searches == []


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"chunk_size": 0}, "chunk_size"),
        ({"chunk_size": 1001}, "chunk_size"),
        ({"chunk_size": 2.5}, "chunk_size"),
        ({"chunk_size": True}, "chunk_size"),
        ({"ligand_headroom": -1}, "ligand_headroom"),
        ({"ligand_headroom": 1.5}, "ligand_headroom"),
        ({"max_unresolved_fraction": -0.1}, "max_unresolved_fraction"),
        ({"max_unresolved_fraction": 1.1}, "max_unresolved_fraction"),
        ({"max_unresolved_fraction": "0.1"}, "max_unresolved_fraction"),
        ({"max_workers": 0}, "max_workers"),
        # A numpy time span is a numpy integer and a complex number a numpy
        # number, so the checks for a number used to take them.
        ({"chunk_size": np.timedelta64(5, "s")}, "chunk_size"),
        ({"chunk_size": np.timedelta64(5, "ns")}, "chunk_size"),
        ({"ligand_headroom": np.timedelta64(5, "D")}, "ligand_headroom"),
        ({"max_workers": np.timedelta64(2, "ns")}, "max_workers"),
        (
            {"max_unresolved_fraction": np.timedelta64(0, "s")},
            "max_unresolved_fraction",
        ),
        (
            {"max_unresolved_fraction": np.complex128(0.5 + 1j)},
            "max_unresolved_fraction",
        ),
        ({"max_unresolved_fraction": np.complex64(0.5)}, "max_unresolved_fraction"),
        ({"allow_merges": "no"}, "allow_merges"),
        ({"allow_merges": 1}, "allow_merges"),
        ({"allow_merges": None}, "allow_merges"),
    ],
)
def test_invalid_settings_are_rejected_before_any_call(
    kwargs: dict[str, Any], message: str
) -> None:
    """Out-of-range settings raise ValueError and nothing is sent."""
    fake = FakeEntities()

    with pytest.raises(ValueError, match=message):
        register(fake, make_candidates(2), **kwargs)

    assert fake.creates == [] and fake.searches == []


def test_the_reference_of_the_batch_create_says_what_callers_can_rely_on() -> None:
    """The public reference does not report how the behaviour was verified."""
    text = " ".join(Entities.batch_create_ligands.__doc__.split())

    assert "not checked against a live platform" not in text
    assert "may be merged into a new version of the existing ligand" in text
    assert "matched back to the rows by name" in text


def test_settings_at_their_bounds_are_accepted() -> None:
    """The documented bounds are inclusive."""
    for kwargs in (
        {"chunk_size": 1},
        {"chunk_size": 1000},
        {"ligand_headroom": 0, "max_unresolved_fraction": 0},
        {"max_unresolved_fraction": 1, "max_workers": 1},
    ):
        fake = FakeEntities()
        fake.add(make_candidates(1).loc[0, "structure_key"])
        outcome = register(fake, make_candidates(1), **kwargs)
        assert outcome.stages[0].n_out == 1


@pytest.mark.parametrize(
    "bad",
    [
        pd.DataFrame({"candidate_id": ["a"], "structure_key": ["CC"]}),
        pd.DataFrame({"structure_key": ["CC"], "source": ["s"]}),
        pd.DataFrame({"candidate_id": ["a"], "source": ["s"]}),
    ],
)
def test_missing_columns_are_rejected(bad: pd.DataFrame) -> None:
    """The three required columns must be there."""
    with pytest.raises(ValueError, match="lacks the column"):
        register(FakeEntities(), bad)


def test_non_text_keys_and_non_frames_are_rejected() -> None:
    """Keys must be non-empty text; the table must be a DataFrame."""
    bad_key = make_candidates(2)
    bad_key.loc[1, "structure_key"] = None
    bad_id = make_candidates(2)
    bad_id.loc[0, "candidate_id"] = ""

    with pytest.raises(ValueError, match="structure_key must hold non-empty text"):
        register(FakeEntities(), bad_key)
    with pytest.raises(ValueError, match="candidate_id must hold non-empty text"):
        register(FakeEntities(), bad_id)
    with pytest.raises(TypeError, match="DataFrame"):
        register(FakeEntities(), [{"candidate_id": "a"}])  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("project_id", "run_id"), [("", RUN_ID), (PROJECT, ""), (None, RUN_ID)]
)
def test_project_and_run_ids_must_be_text(project_id: Any, run_id: Any) -> None:
    """An empty or missing id raises before any call."""
    fake = FakeEntities()

    with pytest.raises(ValueError, match="non-empty string"):
        register_ligands(
            make_client(fake), make_candidates(1), project_id=project_id, run_id=run_id
        )

    assert fake.creates == [] and fake.searches == []


def test_client_session_must_be_the_run_id() -> None:
    """A client that stamps another session would make the run lose its ligands."""
    fake = FakeEntities(session=OTHER_SESSION)

    with pytest.raises(ValueError, match="session"):
        register_ligands(
            make_client(fake, OTHER_SESSION),
            make_candidates(1),
            project_id=PROJECT,
            run_id=RUN_ID,
        )

    assert fake.creates == [] and fake.searches == []


# -- the ownership rule -------------------------------------------------------------------


def test_found_ligand_with_this_session_and_version_one_is_owned() -> None:
    """On a resume, a ligand this run created (session, version 1) is owned."""
    fake = FakeEntities()
    candidates = make_candidates(1)
    record = fake.add(candidates.loc[0, "structure_key"], session=RUN_ID, version=1)

    outcome = register(fake, candidates)

    assert fake.creates == []
    row = outcome.table.iloc[0]
    assert (row["ligand_id"], row["registration"]) == (record["id"], CREATED)


def test_found_ligand_with_this_session_version_above_one_and_no_marker_is_existing() -> (
    None
):
    """The resume of a merge: this session, version above 1, no marker: not owned."""
    fake = FakeEntities()
    candidates = make_candidates(1)
    record = fake.add(candidates.loc[0, "structure_key"], session=RUN_ID, version=2)

    outcome = register(fake, candidates)

    row = outcome.table.iloc[0]
    assert (row["ligand_id"], row["registration"]) == (record["id"], EXISTING)
    assert outcome.n_overwritten == 0  # counted by the call that did the merge


def test_annotated_ligand_stays_owned_after_version_bump() -> None:
    """The run name tag marks a ligand the run annotated: it stays owned at any version."""
    fake = FakeEntities()
    candidates = make_candidates(1)
    fake.add(
        candidates.loc[0, "structure_key"],
        session=RUN_ID,
        version=5,
        tags={LIGAND_TAG_RUN_NAME: "run-0001"},
    )

    outcome = register(fake, candidates)

    assert outcome.table.loc[0, "registration"] == CREATED


def test_a_ligand_whose_annotation_was_taken_back_stays_owned() -> None:
    """A run that unnames a ligand keeps the parent tag, and that marks the ligand as its own."""
    fake = FakeEntities()
    candidates = make_candidates(1)
    fake.add(
        candidates.loc[0, "structure_key"],
        session=RUN_ID,
        version=6,
        tags={LIGAND_TAG_PARENT: "brd-2"},
    )

    outcome = register(fake, candidates)

    assert outcome.table.loc[0, "registration"] == CREATED


def test_the_name_of_an_owned_ligand_is_reported_by_candidate() -> None:
    """A caller that writes names of its own learns what each ligand it owns is called."""
    fake = FakeEntities()
    candidates = make_candidates(2)
    fake.add(
        candidates.loc[0, "structure_key"],
        session=RUN_ID,
        version=5,
        tags={LIGAND_TAG_RUN_NAME: "run-0001"},
        name="my-run-0003",
    )
    fake.add(candidates.loc[1, "structure_key"], session=OTHER_SESSION, version=1)

    outcome = register(fake, candidates)

    assert outcome.owned_names == {candidates.loc[0, "candidate_id"]: "my-run-0003"}


@pytest.mark.parametrize("name", ["", None])
def test_an_owned_ligand_with_no_name_is_left_out_of_the_reported_names(
    name: str | None,
) -> None:
    """A name that is empty or missing is no name to report: the ligand is still the run's own."""
    fake = FakeEntities()
    candidates = make_candidates(2)
    fake.add(
        candidates.loc[0, "structure_key"],
        session=RUN_ID,
        version=1,
        name=name,  # type: ignore[arg-type]
    )
    fake.add(
        candidates.loc[1, "structure_key"],
        session=RUN_ID,
        version=1,
        name="run-0002",
    )

    outcome = register(fake, candidates)

    assert outcome.table["registration"].tolist() == [CREATED, CREATED]
    assert outcome.owned_names == {candidates.loc[1, "candidate_id"]: "run-0002"}


def test_a_second_call_reports_a_ligand_of_the_run_that_was_merged_into_as_existing() -> (
    None
):
    """The careful ownership rule costs the run its own ligand on a repeat call.

    Two spellings of one molecule leave the ligand this run made at version 2
    with no name tag, which is the state of a ligand of somebody else that the
    run merged into. A second call with the same run id reads it through a
    look-up instead of through the echo of its own create, so it reports it
    ``existing``, and a step that only acts on ``created`` ligands leaves it
    out. The module documents this; the test is here so that a change of the
    rule is a deliberate one.
    """
    fake = FakeEntities()
    fake.identity_of = {ETHANOL: "ethanol", ETHANOL_OTHER_SPELLING: "ethanol"}
    candidates = pd.DataFrame(
        {
            "candidate_id": ["abcdefgh-000000", "abcdefgh-000001"],
            "structure_key": [ETHANOL, ETHANOL_OTHER_SPELLING],
            "source": ["search:ecfp4"] * 2,
        }
    )

    first = register(fake, candidates, chunk_size=1)
    again = register(fake, candidates, chunk_size=1)

    assert first.table["registration"].tolist() == [CREATED, EXISTING]
    assert again.table["registration"].tolist() == [EXISTING, EXISTING]
    assert "created:0" in again.stages[0].notes
    assert again.table["ligand_id"].tolist() == first.table["ligand_id"].tolist()


def test_marker_without_this_session_does_not_make_a_ligand_owned() -> None:
    """The marker counts only together with the run's own session."""
    fake = FakeEntities()
    candidates = make_candidates(1)
    fake.add(
        candidates.loc[0, "structure_key"],
        session=OTHER_SESSION,
        version=1,
        tags={LIGAND_TAG_RUN_NAME: "another-run"},
    )

    assert register(fake, candidates).table.loc[0, "registration"] == EXISTING


@pytest.mark.parametrize("session", [OTHER_SESSION, None])
def test_foreign_session_ligand_is_existing(session: str | None) -> None:
    """A ligand another session made, or one with no session tag, is existing."""
    fake = FakeEntities()
    candidates = make_candidates(1)
    fake.add(candidates.loc[0, "structure_key"], session=session, version=1)

    outcome = register(fake, candidates)

    assert outcome.table.loc[0, "registration"] == EXISTING
    assert fake.creates == []


def test_overwritten_existing_ligand_is_reported(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A create call that merges into an existing ligand is counted and warned about."""
    fake = FakeEntities()
    fake.identity_of = {ETHANOL: "ethanol", ETHANOL_OTHER_SPELLING: "ethanol"}
    pre_existing = fake.add(ETHANOL_OTHER_SPELLING, session=OTHER_SESSION)
    candidates = pd.DataFrame(
        {
            "candidate_id": ["abcdefgh-000000", "abcdefgh-000001"],
            "structure_key": [ETHANOL, PROPANOL],
            "source": ["search:ecfp4"] * 2,
        }
    )

    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        outcome = register(fake, candidates, allow_merges=True)

    assert outcome.n_overwritten == 1
    assert "overwritten:1" in outcome.stages[0].notes
    merged = row_of(outcome, "abcdefgh-000000")
    assert merged["ligand_id"] == pre_existing["id"]
    assert merged["registration"] == EXISTING
    assert row_of(outcome, "abcdefgh-000001")["registration"] == CREATED
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert any("1 existing ligands" in r.getMessage() for r in warnings)


def test_merged_existing_ligand_is_existing_and_counted_overwritten() -> None:
    """A merged ligand carries this run's session now, but is still not owned."""
    fake = FakeEntities()
    fake.identity_of = {ETHANOL: "ethanol", ETHANOL_OTHER_SPELLING: "ethanol"}
    fake.add(ETHANOL_OTHER_SPELLING, session=OTHER_SESSION)
    candidates = pd.DataFrame(
        {
            "candidate_id": ["abcdefgh-000000"],
            "structure_key": [ETHANOL],
            "source": ["search:ecfp4"],
        }
    )

    first = register(fake, candidates, allow_merges=True)
    assert first.table.loc[0, "registration"] == EXISTING
    assert first.n_overwritten == 1
    merged = fake.records[0]
    assert merged["version"] == 2 and merged["tags"]["session"] == RUN_ID

    # once the platform's canonical form of the ligand matches the key, a resume
    # finds it: this session, version 2 and no run name tag, so it stays existing
    merged["canonical_smiles"] = ETHANOL
    creates_before = len(fake.creates)
    second = register(fake, candidates)
    assert len(fake.creates) == creates_before
    assert second.table.loc[0, "registration"] == EXISTING
    assert second.n_overwritten == 0


def test_merge_seen_only_by_the_lookup_after_a_lost_answer_is_counted() -> None:
    """When the merge was not echoed, the look-up that follows still counts it."""
    fake = FakeEntities()
    fake.add(ETHANOL, session=OTHER_SESSION)
    fake.blind_searches = 2  # the adoption look-ups miss it (a spelling mismatch)
    candidates = pd.DataFrame(
        {
            "candidate_id": ["abcdefgh-000000"],
            "structure_key": [ETHANOL],
            "source": ["search:ecfp4"],
        }
    )
    fake.unechoed = {"abcdefgh-000000"}

    outcome = register(fake, candidates, allow_merges=True)

    assert outcome.table.loc[0, "registration"] == EXISTING
    assert outcome.n_overwritten == 1


def test_merge_that_landed_before_a_timeout_is_counted_and_warned(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A merge whose answer was lost is only seen by the look-up, which counts and warns."""
    fake = FakeEntities()
    fake.add(ETHANOL, session=OTHER_SESSION)
    fake.blind_searches = 2  # both adoption look-ups miss it (a spelling mismatch)
    fake.fault = first_fault_only(
        Fault(httpx.ReadTimeout("timed out"), lands=lambda row: True)
    )

    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        outcome = register(fake, one_candidate(), allow_merges=True)

    assert len(fake.creates) == 1  # the merged row is looked up, never sent again
    assert outcome.table.loc[0, "registration"] == EXISTING
    assert outcome.table.loc[0, "ligand_id"] == fake.records[0]["id"]
    assert outcome.n_overwritten == 1
    assert "overwritten:1" in outcome.stages[0].notes
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert any("1 existing ligands" in r.getMessage() for r in warnings)


def test_foreign_ligand_found_after_a_request_that_never_landed_is_no_overwrite(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Only a ligand carrying this run's session was merged into by this run."""
    fake = FakeEntities()
    foreign = fake.add(ETHANOL, session=OTHER_SESSION, version=3)
    fake.blind_searches = 2
    fake.fault = first_fault_only(
        Fault(httpx.ReadTimeout("timed out"))
    )  # lands nothing

    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        outcome = register(fake, one_candidate())

    assert len(fake.creates) == 1
    assert outcome.table.loc[0, "registration"] == EXISTING
    assert outcome.table.loc[0, "ligand_id"] == foreign["id"]
    assert (foreign["version"], foreign["tags"]["session"]) == (3, OTHER_SESSION)
    assert outcome.n_overwritten == 0
    assert "overwritten:0" in outcome.stages[0].notes
    assert not any("existing ligands" in r.getMessage() for r in caplog.records)


def test_the_candidate_that_ranks_is_the_one_labelled_created_on_a_shared_ligand() -> (
    None
):
    """Of the candidates bound to a ligand the call made, the lowest id is the created one."""
    bound = {
        "c1": ("L1", EXISTING),
        "c2": ("L1", CREATED),
        "c3": ("L1", EXISTING),
        "c4": ("L2", CREATED),
        "c5": ("L3", EXISTING),
        "c6": ("L3", EXISTING),
    }

    labels = ligand_registration._labels(["c6", "c3", "c1", "c2", "c4", "c5"], bound)

    assert labels == {
        "c1": CREATED,
        "c2": EXISTING,
        "c3": EXISTING,
        "c4": CREATED,
        "c5": EXISTING,
        "c6": EXISTING,
    }


def test_a_shared_ligand_the_run_already_owned_keeps_its_labels() -> None:
    """Candidates found on a ligand the run owns are all created, and stay so."""
    bound = {"c1": ("L1", CREATED), "c2": ("L1", CREATED), "c3": ("L2", EXISTING)}

    labels = ligand_registration._labels(["c1", "c2", "c3", "c4"], bound)

    assert labels == {"c1": CREATED, "c2": CREATED, "c3": EXISTING}


def test_two_spellings_that_merge_into_one_ligand_are_reported_as_shared(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Candidates the platform treats as one molecule share a ligand, and the outcome says so."""
    fake = FakeEntities()
    fake.identity_of = {ETHANOL: "ethanol", ETHANOL_OTHER_SPELLING: "ethanol"}
    candidates = pd.DataFrame(
        {
            "candidate_id": ["abcdefgh-000000", "abcdefgh-000001"],
            "structure_key": [ETHANOL, ETHANOL_OTHER_SPELLING],
            "source": ["search:ecfp4"] * 2,
        }
    )

    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        outcome = register(fake, candidates, chunk_size=1)

    first, second = outcome.table["ligand_id"]
    assert first == second  # the table does not promise one ligand per candidate
    assert outcome.table["registration"].tolist() == [CREATED, EXISTING]
    assert outcome.n_overwritten == 1
    assert "shared:1" in outcome.stages[0].notes
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("1 candidates share a ligand" in message for message in warnings)


def test_candidates_adopted_onto_one_existing_ligand_are_reported_as_shared(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Two keys found on one ligand, by stored text and by canonical form, are shared."""
    fake = FakeEntities()
    fake.add(ETHANOL_OTHER_SPELLING, canonical=ETHANOL)
    candidates = pd.DataFrame(
        {
            "candidate_id": ["abcdefgh-000000", "abcdefgh-000001"],
            "structure_key": [ETHANOL, ETHANOL_OTHER_SPELLING],
            "source": ["search:ecfp4"] * 2,
        }
    )

    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        outcome = register(fake, candidates)

    assert fake.creates == []
    assert outcome.table["ligand_id"].nunique() == 1
    assert set(outcome.table["registration"]) == {EXISTING}
    assert "shared:1" in outcome.stages[0].notes
    assert any("share a ligand" in r.getMessage() for r in caplog.records)


def test_distinct_ligands_are_not_reported_as_shared(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """With one ligand per candidate there is no shared note and no warning."""
    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        outcome = register(FakeEntities(), make_candidates(4))

    assert "shared:0" in outcome.stages[0].notes
    assert not any("share a ligand" in r.getMessage() for r in caplog.records)


# -- error policy ---------------------------------------------------------------------------


def two_spellings_of_one_new_molecule() -> tuple[FakeEntities, pd.DataFrame]:
    """Return a fake and two candidates the platform treats as one new molecule."""
    fake = FakeEntities()
    fake.identity_of = {ETHANOL: "ethanol", ETHANOL_OTHER_SPELLING: "ethanol"}
    fake.fault = lambda rows: Fault(http_error(409)) if len(rows) > 1 else None
    candidates = pd.DataFrame(
        {
            "candidate_id": ["abcdefgh-000000", "abcdefgh-000001"],
            "structure_key": [ETHANOL, ETHANOL_OTHER_SPELLING],
            "source": ["search:ecfp4"] * 2,
        }
    )
    return fake, candidates


def land_last(fake: FakeEntities, structure: str) -> None:
    """Hold the one-row request for ``structure`` until another one has landed."""
    original = fake.batch_create_ligands
    landed = threading.Event()

    def create(*, rows: list[dict[str, Any]], retry: bool = True) -> dict[str, Any]:
        if len(rows) == 1 and rows[0]["smiles"] == structure:
            landed.wait(5)
            return original(rows=rows, retry=retry)
        answer = original(rows=rows, retry=retry)
        landed.set()
        return answer

    fake.batch_create_ligands = create  # type: ignore[method-assign]


@pytest.mark.parametrize("held", [ETHANOL, ETHANOL_OTHER_SPELLING])
def test_a_rolled_back_batch_of_two_spellings_shares_a_ligand_whatever_lands_first(
    held: str,
) -> None:
    """The lower candidate is the one created, whichever request landed second, and neither order stops the call.

    The two rows go out concurrently after the 409, so which of them inserts and
    which merges is decided by the platform, not by the order of the rows. The
    merge is into a ligand this very call made, so it is never a merge into a
    ligand the run had not made. The candidate that ranks, the lower id, is the
    one labelled created, so the ligand is written by the candidate that stands
    for it whatever the order was.
    """
    fake, candidates = two_spellings_of_one_new_molecule()
    land_last(fake, held)

    outcome = register(fake, candidates, max_workers=2)

    assert outcome.table["ligand_id"].nunique() == 1
    assert outcome.table["registration"].tolist() == [CREATED, EXISTING]
    assert outcome.n_overwritten == 1
    assert "shared:1" in outcome.stages[0].notes
    assert_stage_invariant(outcome)


def test_a_merge_onto_a_ligand_of_the_same_batch_does_not_hide_a_foreign_merge() -> (
    None
):
    """A ligand the run had not made is still a foreign merge in the same fallback."""
    fake, candidates = two_spellings_of_one_new_molecule()
    candidates = pd.concat(
        [
            candidates,
            pd.DataFrame(
                {
                    "candidate_id": ["abcdefgh-000002"],
                    "structure_key": [PROPANOL],
                    "source": ["search:ecfp4"],
                }
            ),
        ],
        ignore_index=True,
    )
    theirs = seeded_user_ligand(fake, PROPANOL)
    fake.blind_searches = 2  # the adoption look-ups miss the user's ligand

    with pytest.raises(RegistrationError, match="merged into by a create") as caught:
        register(fake, candidates, max_workers=3)

    assert theirs["version"] == 2
    assert "1 existing ligand(s)" in str(caught.value)


def test_batch_conflict_falls_back_to_single_rows() -> None:
    """A rolled-back batch is sent row by row, and every row ends up bound."""
    fake = FakeEntities()
    fake.fault = lambda rows: Fault(http_error(409)) if len(rows) > 1 else None
    candidates = make_candidates(6)

    outcome = register(fake, candidates, max_workers=3)

    sizes = sorted(len(call) for call in fake.creates)
    assert sizes == [1] * 6 + [6]
    assert len(fake.creates[0]) == 6
    assert set(outcome.table["registration"]) == {CREATED}
    assert outcome.table["ligand_id"].is_unique
    assert "fallbacks:1" in outcome.stages[0].notes
    assert_stage_invariant(outcome)


def test_batch_conflict_fallback_warns(caplog: pytest.LogCaptureFixture) -> None:
    """The fallback is never silent."""
    fake = FakeEntities()
    fake.fault = lambda rows: Fault(http_error(409)) if len(rows) > 1 else None

    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        register(fake, make_candidates(3))

    assert any("one at a time" in r.getMessage() for r in caplog.records)


def test_single_row_conflict_binds_the_structure_that_now_exists() -> None:
    """A conflict on one row means the structure exists: it is looked up and bound."""
    fake = FakeEntities()
    fake.blind_searches = 2  # the adoption look-ups do not see the sibling's ligand
    candidates = make_candidates(3)
    clash = candidates.loc[1, "structure_key"]
    # a sibling spelling landed first and made this run's ligand for the structure
    sibling = fake.add(clash, session=RUN_ID, version=1)

    def fault(rows: list[dict[str, Any]]) -> Fault | None:
        if len(rows) > 1 or rows[0]["smiles"] == clash:
            return Fault(http_error(409))
        return None

    fake.fault = fault

    outcome = register(fake, candidates)

    sent = [row["smiles"] for call in fake.creates for row in call]
    assert sent.count(clash) == 2  # once in the batch, once alone: never again
    row = outcome.table.loc[1]
    assert (row["ligand_id"], row["registration"]) == (sibling["id"], CREATED)
    assert set(outcome.table["registration"]) == {CREATED}
    assert outcome.n_overwritten == 0


def test_single_row_conflict_after_the_batch_is_looked_up_and_not_counted_overwritten() -> (
    None
):
    """In the fallback a conflict wrote nothing, so a hit there is no overwrite."""
    fake = FakeEntities()
    fake.blind_searches = 2
    candidates = make_candidates(2)
    clash = candidates.loc[0, "structure_key"]
    existing = fake.add(clash, session=RUN_ID, version=3)

    def fault(rows: list[dict[str, Any]]) -> Fault | None:
        if len(rows) > 1 or rows[0]["smiles"] == clash:
            return Fault(http_error(409))
        return None

    fake.fault = fault

    outcome = register(fake, candidates)

    row = row_of(outcome, candidates.loc[0, "candidate_id"])
    assert (row["ligand_id"], row["registration"]) == (existing["id"], EXISTING)
    assert outcome.n_overwritten == 0
    assert row_of(outcome, candidates.loc[1, "candidate_id"])["registration"] == CREATED


def test_one_row_conflict_is_looked_up_and_the_row_is_not_sent_again() -> None:
    """A refused one-row request has nothing to split: sending it again is the same request."""
    fake = FakeEntities()
    fake.fault = lambda rows: Fault(http_error(409))

    outcome = register(fake, one_candidate(), max_unresolved_fraction=1.0)

    assert [len(call) for call in fake.creates] == [1]
    assert outcome.table.loc[0, "registration"] == UNRESOLVED
    assert "fallbacks:0" in outcome.stages[0].notes
    assert_stage_invariant(outcome)


def test_one_row_conflict_binds_a_ligand_made_meanwhile_and_does_not_overwrite_it(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """When another writer wins the race, its ligand is bound and its name is kept."""
    fake = FakeEntities()
    rivals: list[dict[str, Any]] = []

    def fault(rows: list[dict[str, Any]]) -> Fault | None:
        if not rivals:
            rivals.append(fake.add(ETHANOL, session=OTHER_SESSION))
            return Fault(http_error(409))  # the request is refused, nothing is written
        return None

    fake.fault = fault

    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        outcome = register(fake, one_candidate())

    (rival,) = rivals
    assert len(fake.creates) == 1
    assert outcome.table.loc[0, "ligand_id"] == rival["id"]
    assert outcome.table.loc[0, "registration"] == EXISTING
    assert outcome.n_overwritten == 0
    assert (rival["name"], rival["version"]) == ("user ligand", 1)
    assert not any("existing ligands" in r.getMessage() for r in caplog.records)


def test_one_row_conflict_on_a_ligand_of_this_run_at_a_later_version_is_no_overwrite(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A refused one-row request wrote nothing, whatever the ligand it finds carries."""
    fake = FakeEntities()
    found = fake.add(ETHANOL, session=RUN_ID, version=3)  # merged by an earlier call
    fake.blind_searches = 2  # the adoption look-ups miss it
    fake.fault = lambda rows: Fault(http_error(409))

    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        outcome = register(fake, one_candidate())

    assert len(fake.creates) == 1
    assert outcome.table.loc[0, "ligand_id"] == found["id"]
    assert outcome.table.loc[0, "registration"] == EXISTING
    assert outcome.n_overwritten == 0
    assert "overwritten:0" in outcome.stages[0].notes
    assert found["version"] == 3
    assert not any("overwritten" in r.getMessage() for r in caplog.records)


def test_conflict_on_a_row_re_sent_alone_after_a_timeout_is_looked_up() -> None:
    """The one-row rule also holds for the halves of a timed-out request."""
    fake = FakeEntities()
    candidates = make_candidates(2)
    first_key = candidates.loc[0, "structure_key"]
    refused: list[dict[str, Any]] = []

    def fault(rows: list[dict[str, Any]]) -> Fault | None:
        if len(rows) > 1:
            return Fault(httpx.ReadTimeout("timed out"))  # nothing lands
        if rows[0]["smiles"] == first_key and not refused:
            refused.append(fake.add(first_key, session=OTHER_SESSION))
            return Fault(http_error(409))
        return None

    fake.fault = fault

    outcome = register(fake, candidates)

    assert [len(call) for call in fake.creates] == [2, 1, 1]
    row = row_of(outcome, candidates.loc[0, "candidate_id"])
    assert (row["ligand_id"], row["registration"]) == (refused[0]["id"], EXISTING)
    assert row_of(outcome, candidates.loc[1, "candidate_id"])["registration"] == CREATED
    assert outcome.n_overwritten == 0
    assert refused[0]["version"] == 1


def test_registration_timeout_resends_only_missing_rows_in_halves() -> None:
    """After a timeout the rows that landed are looked up and only the rest is re-sent."""
    fake = FakeEntities()
    candidates = make_candidates(8)
    landed = set(candidates["candidate_id"][:3])
    state = {"first": True}

    def fault(rows: list[dict[str, Any]]) -> Fault | None:
        if state["first"]:
            state["first"] = False
            return Fault(
                httpx.ReadTimeout("timed out"), lands=lambda r: r["name"] in landed
            )
        return None

    fake.fault = fault

    outcome = register(fake, candidates)

    names = sent_names(fake)
    assert [len(call) for call in names] == [8, 3, 2]
    remaining = sorted(set(candidates["candidate_id"]) - landed)
    assert names[1] + names[2] == remaining
    assert set(outcome.table["registration"]) == {CREATED}
    assert outcome.table["ligand_id"].is_unique
    assert "timeouts:1" in outcome.stages[0].notes
    assert_stage_invariant(outcome)


@pytest.mark.parametrize(
    "error",
    [
        httpx.ReadTimeout("timed out"),
        httpx.ConnectTimeout("timed out"),
        TimeoutError("timed out"),
        http_error(504),
        http_error(408),
        httpx.ReadError("connection reset by peer"),
        httpx.WriteError("broken pipe"),
        httpx.CloseError("closed while answering"),
        httpx.RemoteProtocolError("server disconnected without sending a response"),
    ],
)
def test_every_kind_of_lost_answer_is_looked_up_then_resent(
    error: BaseException,
) -> None:
    """Timeouts, HTTP 408 or 504 and a connection that broke after the request was sent take the same path."""
    fake = FakeEntities()
    state = {"first": True}

    def fault(rows: list[dict[str, Any]]) -> Fault | None:
        if state["first"]:
            state["first"] = False
            return Fault(error)
        return None

    fake.fault = fault
    outcome = register(fake, make_candidates(4))

    assert [len(call) for call in fake.creates] == [4, 2, 2]
    assert set(outcome.table["registration"]) == {CREATED}


def test_a_dropped_connection_after_the_write_landed_is_looked_up_and_not_sent_again() -> (
    None
):
    """A connection that breaks after the rows were stored is not a reason to send them a second time."""
    fake = FakeEntities()
    state = {"first": True}

    def fault(rows: list[dict[str, Any]]) -> Fault | None:
        if state["first"]:
            state["first"] = False
            return Fault(
                httpx.ReadError("connection reset by peer"), lands=lambda row: True
            )
        return None

    fake.fault = fault
    outcome = register(fake, make_candidates(4))

    assert [len(call) for call in fake.creates] == [4]
    assert set(outcome.table["registration"]) == {CREATED}
    assert outcome.table["ligand_id"].is_unique


def test_a_dropped_connection_of_a_single_row_in_the_fallback_is_looked_up_not_resent() -> (
    None
):
    """The single-row fallback treats a broken connection like a timeout."""
    fake = FakeEntities()
    candidates = make_candidates(4)
    slow = candidates.loc[2, "structure_key"]

    def fault(rows: list[dict[str, Any]]) -> Fault | None:
        if len(rows) > 1:
            return Fault(http_error(409))
        if rows[0]["smiles"] == slow:
            return Fault(
                httpx.RemoteProtocolError("server disconnected"),
                lands=lambda row: True,
            )
        return None

    fake.fault = fault

    outcome = register(fake, candidates)

    singles = [call[0]["smiles"] for call in fake.creates[1:]]
    assert singles.count(slow) == 1
    assert set(outcome.table["registration"]) == {CREATED}


def test_a_connection_that_was_never_made_is_not_taken_for_a_lost_answer() -> None:
    """Nothing can have landed through a connection that was not made, so the call stops."""
    fake = FakeEntities()
    fake.fault = lambda rows: Fault(httpx.ConnectError("refused"))

    with pytest.raises(httpx.ConnectError):
        register(fake, make_candidates(3))

    assert len(fake.creates) == 1, "nothing was looked up or sent again"


def test_timeout_that_keeps_happening_stops_at_depth_three() -> None:
    """Splitting stops after three levels; what is left is unresolved, never retried blindly."""
    fake = FakeEntities()
    fake.fault = lambda rows: Fault(httpx.ReadTimeout("timed out"))
    candidates = make_candidates(8)

    outcome = register(fake, candidates, max_unresolved_fraction=1.0)

    assert [len(call) for call in fake.creates].count(8) == 1
    assert len(fake.creates) == 1 + 2 + 4 + 8
    assert max(len(call) for call in fake.creates[1:]) <= 4
    assert set(outcome.table["registration"]) == {UNRESOLVED}
    assert_stage_invariant(outcome)


@pytest.mark.parametrize(
    ("n_candidates", "n_lost", "sizes"),
    [
        pytest.param(4, 1, [4, 2, 2], id="first-half"),
        pytest.param(8, 2, [8, 4, 2, 2, 4], id="second-level"),
        pytest.param(16, 3, [16, 8, 4, 2, 2, 4, 8], id="third-level"),
    ],
)
def test_a_part_that_timed_out_after_it_landed_is_looked_up_at_every_depth(
    n_candidates: int, n_lost: int, sizes: list[int]
) -> None:
    """A re-sent part that landed before its timeout is looked up, not sent a second time."""
    fake = FakeEntities()
    calls = {"made": 0}

    def fault(rows: list[dict[str, Any]]) -> Fault | None:
        calls["made"] += 1
        if calls["made"] <= n_lost:
            return Fault(httpx.ReadTimeout("timed out"))  # nothing landed
        if calls["made"] == n_lost + 1:
            return Fault(httpx.ReadTimeout("timed out"), lands=lambda row: True)
        return None

    fake.fault = fault

    outcome = register(fake, make_candidates(n_candidates))

    assert [len(call) for call in fake.creates] == sizes
    assert set(outcome.table["registration"]) == {CREATED}
    assert len(fake.records) == n_candidates
    assert {record["version"] for record in fake.records} == {1}
    assert outcome.n_overwritten == 0
    assert f"timeouts:{n_lost + 1}" in outcome.stages[0].notes
    assert_stage_invariant(outcome)


def test_single_row_that_landed_without_an_echo_is_looked_up() -> None:
    """In the fallback, a row whose answer holds no record gets the look-up too."""
    fake = FakeEntities()
    candidates = make_candidates(3)
    fake.fault = lambda rows: Fault(http_error(409)) if len(rows) > 1 else None
    fake.unechoed = {candidates.loc[1, "candidate_id"]}

    outcome = register(fake, candidates)

    assert [len(call) for call in fake.creates] == [3, 1, 1, 1]
    assert set(outcome.table["registration"]) == {CREATED}
    assert outcome.table["ligand_id"].is_unique


def test_timeout_with_one_row_left_sends_that_row_alone() -> None:
    """When only one row did not land, the halves are that row and nothing."""
    fake = FakeEntities()
    candidates = make_candidates(3)
    landed = set(candidates["candidate_id"][:2])
    state = {"first": True}

    def fault(rows: list[dict[str, Any]]) -> Fault | None:
        if state["first"]:
            state["first"] = False
            return Fault(http_error(504), lands=lambda row: row["name"] in landed)
        return None

    fake.fault = fault

    outcome = register(fake, candidates)

    assert sent_names(fake) == [
        list(candidates["candidate_id"]),
        [candidates.loc[2, "candidate_id"]],
    ]
    assert set(outcome.table["registration"]) == {CREATED}


def test_single_row_timeout_in_the_fallback_is_looked_up_not_resent() -> None:
    """A timed-out single row may have landed: it is looked up, not sent a second time."""
    fake = FakeEntities()
    candidates = make_candidates(4)
    slow = candidates.loc[2, "structure_key"]

    def fault(rows: list[dict[str, Any]]) -> Fault | None:
        if len(rows) > 1:
            return Fault(http_error(409))
        if rows[0]["smiles"] == slow:
            return Fault(httpx.ReadTimeout("timed out"), lands=lambda row: True)
        return None

    fake.fault = fault

    outcome = register(fake, candidates)

    singles = [call[0]["smiles"] for call in fake.creates[1:]]
    assert singles.count(slow) == 1
    assert set(outcome.table["registration"]) == {CREATED}


def test_merge_that_landed_before_a_single_row_timeout_is_counted(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """In the one-row fallback, a timed-out row that merged is counted by its look-up."""
    fake = FakeEntities()
    fake.blind_searches = 2
    candidates = make_candidates(2)
    clash = candidates.loc[0, "structure_key"]
    fake.add(clash, session=OTHER_SESSION)

    def fault(rows: list[dict[str, Any]]) -> Fault | None:
        if len(rows) > 1:
            return Fault(http_error(409))
        if rows[0]["smiles"] == clash:
            return Fault(httpx.ReadTimeout("timed out"), lands=lambda row: True)
        return None

    fake.fault = fault

    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        outcome = register(fake, candidates, allow_merges=True)

    assert [len(call) for call in fake.creates] == [2, 1, 1]
    row = row_of(outcome, candidates.loc[0, "candidate_id"])
    assert (row["ligand_id"], row["registration"]) == (fake.records[0]["id"], EXISTING)
    assert row_of(outcome, candidates.loc[1, "candidate_id"])["registration"] == CREATED
    assert outcome.n_overwritten == 1
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert any("1 existing ligands" in r.getMessage() for r in warnings)


def test_every_create_call_has_client_retries_off_also_in_fallback_and_resend() -> None:
    """No create request is retried by the client: not a one-row call, not a re-sent half."""
    after_conflict = FakeEntities()
    after_conflict.fault = lambda rows: (
        Fault(http_error(409)) if len(rows) > 1 else None
    )
    register(after_conflict, make_candidates(4))

    after_timeout = FakeEntities()
    after_timeout.fault = first_fault_only(Fault(httpx.ReadTimeout("timed out")))
    register(after_timeout, make_candidates(4))

    assert len(after_conflict.create_kwargs) == 5  # the batch, then its four rows
    assert len(after_timeout.create_kwargs) == 3  # the batch, then its two halves
    for fake in (after_conflict, after_timeout):
        assert all(kwargs == {"retry": False} for kwargs in fake.create_kwargs)


def test_platform_restriction_stops_and_is_reraised(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A restriction is logged with the counts so far and raised unchanged."""
    fake = FakeEntities()
    restriction = PlatformRestrictionError("limit reached", action="upgrade")
    fake.fault = lambda rows: Fault(restriction) if len(fake.creates) == 2 else None
    candidates = make_candidates(6)

    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        with pytest.raises(PlatformRestrictionError) as info:
            register(fake, candidates, chunk_size=2)

    assert info.value is restriction
    assert info.value.__context__ is None
    assert len(fake.creates) == 2
    message = next(
        r.getMessage() for r in caplog.records if "refused" in r.getMessage()
    )
    assert "2 of 6" in message


def test_platform_restriction_with_a_conflict_status_is_still_a_restriction() -> None:
    """The restriction check comes first, whatever status the error carries."""
    fake = FakeEntities()
    restriction = PlatformRestrictionError("limit reached", http_status=409)
    fake.fault = lambda rows: Fault(restriction)

    with pytest.raises(PlatformRestrictionError) as info:
        register(fake, make_candidates(3))

    assert info.value is restriction
    assert len(fake.creates) == 1  # no fallback to single rows


def test_restriction_in_the_single_row_fallback_is_reraised() -> None:
    """A restriction met while sending rows one by one stops the call, unwrapped."""
    fake = FakeEntities()
    restriction = PlatformRestrictionError("limit reached")
    fake.fault = lambda rows: (
        Fault(http_error(409)) if len(rows) > 1 else Fault(restriction)
    )

    with pytest.raises(PlatformRestrictionError) as info:
        register(fake, make_candidates(3), max_workers=2)

    assert info.value is restriction


def test_restriction_in_the_single_row_fallback_is_logged_with_the_counts(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The progress made so far is logged when the fallback meets a restriction too."""
    fake = FakeEntities()
    candidates = make_candidates(4)
    fake.add(candidates.loc[0, "structure_key"], session=RUN_ID)  # one is adopted
    restriction = PlatformRestrictionError("limit reached")
    fake.fault = lambda rows: (
        Fault(http_error(409)) if len(rows) > 1 else Fault(restriction)
    )

    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        with pytest.raises(PlatformRestrictionError) as info:
            register(fake, candidates, max_workers=2)

    assert info.value is restriction
    assert len(fake.creates) == 1 + 3  # the batch, then each of its three rows
    refused = [r.getMessage() for r in caplog.records if "refused" in r.getMessage()]
    assert len(refused) == 1
    assert "1 of 4" in refused[0]


@pytest.mark.parametrize("status", [400, 401, 422, 500, 502, 503])
def test_any_other_error_propagates_and_nothing_is_retried(status: int) -> None:
    """An error that is not a conflict or a timeout is raised as it is."""
    fake = FakeEntities()
    error = http_error(status)
    fake.fault = lambda rows: Fault(error)

    with pytest.raises(DeepOriginException) as info:
        register(fake, make_candidates(3))

    assert info.value is error
    assert len(fake.creates) == 1


def test_non_http_errors_propagate() -> None:
    """A programming or transport error that is no timeout is not swallowed."""
    fake = FakeEntities()
    fake.fault = lambda rows: Fault(httpx.ConnectError("refused"))

    with pytest.raises(httpx.ConnectError):
        register(fake, make_candidates(2))

    assert len(fake.creates) == 1


def test_error_in_the_single_row_fallback_propagates_after_every_row_was_tried() -> (
    None
):
    """The first non-recoverable error of the fallback is raised, after the others finished."""
    fake = FakeEntities()
    error = http_error(500)
    candidates = make_candidates(4)
    bad = candidates.loc[1, "structure_key"]

    def fault(rows: list[dict[str, Any]]) -> Fault | None:
        if len(rows) > 1:
            return Fault(http_error(409))
        return Fault(error) if rows[0]["smiles"] == bad else None

    fake.fault = fault

    with pytest.raises(DeepOriginException) as info:
        register(fake, candidates, max_workers=2)

    assert info.value is error
    assert len(fake.creates) == 1 + 4


def test_a_limit_met_by_a_later_row_of_the_fallback_is_raised_and_the_other_errors_are_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A row that fails for good does not hide the limit that another row met behind it."""
    fake = FakeEntities()
    candidates = make_candidates(5)
    broken = {candidates.loc[number, "structure_key"] for number in (1, 2)}
    limit = candidates.loc[4, "structure_key"]
    restriction = PlatformRestrictionError("limit reached")

    def fault(rows: list[dict[str, Any]]) -> Fault | None:
        if len(rows) > 1:
            return Fault(http_error(409))
        if rows[0]["smiles"] in broken:
            return Fault(http_error(500))
        return Fault(restriction) if rows[0]["smiles"] == limit else None

    fake.fault = fault

    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        with pytest.raises(PlatformRestrictionError) as info:
            register(fake, candidates, max_workers=2)

    assert info.value is restriction
    assert len(fake.creates) == 1 + 1 + 4, (
        "the first row, the batch, then each row alone"
    )
    more = [
        r.getMessage() for r in caplog.records if "more row(s) failed" in r.getMessage()
    ]
    assert len(more) == 1, "the two rows that failed alike are one line"
    assert more[0].startswith("2 more row(s) failed")
    assert candidates.loc[1, "candidate_id"] in more[0]
    assert sum("refused" in r.getMessage() for r in caplog.records) == 1


def test_an_error_of_the_fallback_is_raised_as_it_was_when_no_row_met_a_limit(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Without a limit the first failing row reports, and the rows that failed otherwise are named in the log."""
    fake = FakeEntities()
    candidates = make_candidates(4)
    first = candidates.loc[1, "structure_key"]
    second = candidates.loc[2, "structure_key"]
    error = http_error(500)
    other = http_error(502)

    def fault(rows: list[dict[str, Any]]) -> Fault | None:
        if len(rows) > 1:
            return Fault(http_error(409))
        if rows[0]["smiles"] == first:
            return Fault(error)
        return Fault(other) if rows[0]["smiles"] == second else None

    fake.fault = fault

    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        with pytest.raises(DeepOriginException) as info:
            register(fake, candidates, max_workers=2)

    assert info.value is error
    more = [
        r.getMessage() for r in caplog.records if "more row(s) failed" in r.getMessage()
    ]
    assert len(more) == 1 and more[0].startswith("1 more row(s) failed")
    assert candidates.loc[2, "candidate_id"] in more[0]
    assert not any("refused" in r.getMessage() for r in caplog.records)


class MeetingEntities(FakeEntities):
    """A fake whose one-row creates wait for each other, so they must overlap."""

    def __init__(self, parties: int) -> None:
        """Make the fake; ``parties`` one-row requests must be in flight together."""
        super().__init__()
        self.meeting = threading.Barrier(parties, timeout=5)

    def batch_create_ligands(
        self, *, rows: list[dict[str, Any]], retry: bool = True
    ) -> dict[str, Any]:
        """Hold a one-row request until the other parties have arrived."""
        if len(rows) == 1:
            self.meeting.wait()
        return super().batch_create_ligands(rows=rows, retry=retry)


def test_single_row_fallback_sends_up_to_max_workers_rows_at_once() -> None:
    """With two workers, two one-row requests are in flight at the same time."""
    fake = MeetingEntities(parties=2)
    fake.fault = lambda rows: Fault(http_error(409)) if len(rows) > 1 else None

    outcome = register(fake, make_candidates(2), max_workers=2)

    assert not fake.meeting.broken
    assert [len(call) for call in fake.creates] == [2, 1, 1]
    assert set(outcome.table["registration"]) == {CREATED}


def test_nothing_sleeps(monkeypatch: pytest.MonkeyPatch) -> None:
    """Recovery never waits: time.sleep is not called on any of the paths."""

    def no_sleep(_seconds: float) -> None:
        raise AssertionError("registration must not sleep")

    monkeypatch.setattr(ligand_registration.time, "sleep", no_sleep)
    fake = FakeEntities()
    state = {"calls": 0}

    def fault(rows: list[dict[str, Any]]) -> Fault | None:
        state["calls"] += 1
        if state["calls"] == 1:
            return Fault(httpx.ReadTimeout("timed out"))
        if state["calls"] == 2:
            return Fault(http_error(409))
        return None

    fake.fault = fault

    outcome = register(fake, make_candidates(5))

    assert outcome.table["ligand_id"].notna().all()
    assert "timeouts:1" in outcome.stages[0].notes
    assert "fallbacks:1" in outcome.stages[0].notes


# -- logging --------------------------------------------------------------------------------


def test_one_info_line_per_chunk(caplog: pytest.LogCaptureFixture) -> None:
    """Each chunk logs its size, how many rows matched and how many were created."""
    fake = FakeEntities()

    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        register(fake, make_candidates(5), chunk_size=2)

    chunk_lines = [
        r.getMessage() for r in caplog.records if "registration chunk" in r.getMessage()
    ]
    assert len(chunk_lines) == 3
    assert "2 rows sent, 2 matched, 2 created" in chunk_lines[0]
    assert "1 rows sent, 1 matched, 1 created" in chunk_lines[2]


# -- find_ligands --------------------------------------------------------------------------


def test_found_ligands_frame_has_the_documented_columns_and_dtypes() -> None:
    """The frame holds one row per key found, with the session and annotation facts."""
    fake = FakeEntities()
    plain = fake.add(ETHANOL, session=RUN_ID, version=2)
    marked = fake.add(
        PROPANOL, session=RUN_ID, version=4, tags={LIGAND_TAG_RUN_NAME: "n"}
    )
    fake.add("CCCCO", session=None)

    frame = find_ligands(
        make_client(fake), [PROPANOL, ETHANOL, "CCCCO", "CCCCCO"], project_id=PROJECT
    )

    assert list(frame.columns) == [
        "structure_key",
        "matched_on",
        "ligand_id",
        "canonical_smiles",
        "name",
        "version",
        "session",
        "annotated",
    ]
    assert frame["structure_key"].tolist() == [PROPANOL, ETHANOL, "CCCCO"]
    assert frame["ligand_id"].tolist() == [
        marked["id"],
        plain["id"],
        frame.loc[2, "ligand_id"],
    ]
    assert str(frame["version"].dtype) == "Int64"
    assert frame["version"].tolist()[:2] == [4, 2]
    assert frame["annotated"].dtype == bool
    assert frame["annotated"].tolist() == [True, False, False]
    assert frame.loc[0, "session"] == RUN_ID
    assert pd.isna(frame.loc[2, "session"])


@pytest.mark.parametrize(
    "ids",
    [
        ("A0001", "B0002", "C0003"),
        ("A0001", "C0003", "B0002"),
        ("B0002", "A0001", "C0003"),
        ("B0002", "C0003", "A0001"),
        ("C0003", "A0001", "B0002"),
        ("C0003", "B0002", "A0001"),
    ],
)
def test_find_ligands_takes_the_smallest_id_when_several_match(
    ids: tuple[str, ...],
) -> None:
    """The answer does not depend on the order the platform returns records in: the smallest id is taken wherever it comes, first, between the others or last."""
    fake = FakeEntities()
    for ligand_id in ids:
        fake.add(ETHANOL)["id"] = ligand_id
    assert [record["id"] for record in fake.records] == list(ids)

    frame = find_ligands(make_client(fake), [ETHANOL], project_id=PROJECT)

    assert frame["ligand_id"].tolist() == ["A0001"]


def test_a_candidate_keeps_the_first_ligand_it_is_bound_to() -> None:
    """Binding is first come, first kept: a second ligand offered to a bound candidate changes nothing the call records."""
    registrar = ligand_registration._Registrar(
        object(), project_id=PROJECT, run_id="abcdefgh", max_workers=1, total=2
    )

    registrar._bind("c-1", "L2", CREATED)
    registrar._bind("c-1", "L1", EXISTING)
    registrar._bind("c-2", "L3", EXISTING)

    assert registrar.bound == {"c-1": ("L2", CREATED), "c-2": ("L3", EXISTING)}


def test_find_ligands_scopes_by_project_and_ignores_unrelated_records() -> None:
    """Only the project's own ligands are returned, and only for the keys asked for."""
    fake = FakeEntities()
    fake.add(ETHANOL, project_id="project-2")
    fake.add(PROPANOL)

    frame = find_ligands(make_client(fake), [ETHANOL], project_id=PROJECT)

    assert frame.empty
    assert str(frame["version"].dtype) == "Int64"


def test_find_ligands_batches_keys_and_looks_up_duplicates_once() -> None:
    """Keys go out in batches of the lookup size, without repeats."""
    fake = FakeEntities()
    keys = [f"{'C' * (i + 2)}O" for i in range(LIGAND_LOOKUP_BATCH_SIZE + 5)]

    find_ligands(make_client(fake), [*keys, keys[0]], project_id=PROJECT)

    stored_calls = [c for c in fake.searches if c["smiles_list"] is None]
    assert [len(c["filter_dict"]["props"][0]["value"]) for c in stored_calls] == [
        LIGAND_LOOKUP_BATCH_SIZE,
        5,
    ]
    canonical_calls = [c for c in fake.searches if c["smiles_list"] is not None]
    assert [len(c["smiles_list"]) for c in canonical_calls] == [
        LIGAND_LOOKUP_BATCH_SIZE,
        5,
    ]


def test_find_ligands_looks_keys_up_in_batches_of_five_hundred() -> None:
    """A thousand and one keys go out as 500, 500 and 1 on each of the two columns."""
    fake = FakeEntities()
    keys = [f"{'C' * (i % 900 + 2)}{'N' * (i // 900)}O" for i in range(1001)]
    assert len(set(keys)) == 1001 and max(map(len, keys)) <= LIGAND_LOOKUP_KEY_MAX_CHARS

    find_ligands(make_client(fake), keys, project_id=PROJECT)

    stored = [
        len(c["filter_dict"]["props"][0]["value"])
        for c in fake.searches
        if c["smiles_list"] is None
    ]
    canonical = [len(c["smiles_list"]) for c in fake.searches if c["smiles_list"]]
    assert stored == [500, 500, 1]
    assert canonical == [500, 500, 1]


def test_find_ligands_with_no_keys_makes_no_call() -> None:
    """An empty list is answered without a request."""
    fake = FakeEntities()

    frame = find_ligands(make_client(fake), [], project_id=PROJECT)

    assert frame.empty and fake.searches == []


def test_find_ligands_rejects_a_bare_structure_as_the_key_list() -> None:
    """One SMILES is not a list of keys: its characters would be looked up."""
    fake = FakeEntities()

    with pytest.raises(ValueError, match="not one string"):
        find_ligands(make_client(fake), ETHANOL, project_id=PROJECT)  # type: ignore[arg-type]

    assert fake.searches == []


@pytest.mark.parametrize(
    ("keys", "project_id"),
    [(["CC", ""], PROJECT), (["CC", None], PROJECT), (["CC"], ""), (["CC"], None)],
)
def test_find_ligands_rejects_bad_arguments(keys: list[Any], project_id: Any) -> None:
    """Keys and the project id must be non-empty text."""
    fake = FakeEntities()

    with pytest.raises(ValueError, match="non-empty"):
        find_ligands(make_client(fake), keys, project_id=project_id)

    assert fake.searches == []


def test_find_ligands_tolerates_odd_records() -> None:
    """A record with no tags, no id or a float version does not break the look-up."""

    class OddEntities:
        def search_ligands(self, **kwargs: Any) -> dict[str, Any]:
            return {
                "data": [
                    {"id": "A1", "smiles": ETHANOL, "version": 2.0, "tags": None},
                    {"id": None, "smiles": PROPANOL},
                    "not a record",
                    {"id": "A3", "smiles": "elsewhere"},
                    {"id": "A4", "smiles": "CCCCO", "version": True},
                ]
            }

    client = SimpleNamespace(entities=OddEntities(), _session=RUN_ID)

    frame = find_ligands(client, [ETHANOL, PROPANOL, "CCCCO"], project_id=PROJECT)

    assert frame["structure_key"].tolist() == [ETHANOL, "CCCCO"]
    assert frame.loc[0, "version"] == 2
    assert pd.isna(frame.loc[1, "version"])  # a boolean is not a version
    assert pd.isna(frame.loc[0, "session"]) and not frame.loc[0, "annotated"]


# -- a look-up that cannot be trusted ---------------------------------------------------------

UNUSABLE_ANSWERS = [
    pytest.param({}, id="empty-object"),
    pytest.param({"data": None}, id="data-none"),
    pytest.param({"data": "no"}, id="data-not-a-list"),
    pytest.param([], id="not-a-mapping"),
    pytest.param(None, id="nothing"),
]


def seeded_user_ligand(fake: FakeEntities, structure: str) -> dict[str, Any]:
    """Add a ligand somebody else made, with a name and a tag a merge would overwrite."""
    return fake.add(structure, name="a scientist's ligand", tags={"note": "keep me"})


def keeps_its_name_and_tags(record: dict[str, Any]) -> bool:
    """Tell whether a seeded ligand is exactly as it was made."""
    return (
        record["name"] == "a scientist's ligand"
        and record["tags"]["note"] == "keep me"
        and record["version"] == 1
    )


@pytest.mark.parametrize("answer", UNUSABLE_ANSWERS)
def test_an_unusable_lookup_answer_stops_before_any_write(answer: Any) -> None:
    """An answer that is not a list of ligands is not read as "the project has none"."""
    fake = FakeEntities()
    theirs = seeded_user_ligand(fake, ETHANOL)
    fake.search_ligands = lambda **kwargs: answer  # type: ignore[method-assign]

    with pytest.raises(RegistrationError, match="not a list of ligands") as caught:
        register(fake, one_candidate(ETHANOL))

    assert fake.creates == []
    assert keeps_its_name_and_tags(theirs)
    assert caught.value.outcome is None
    assert "project-1" in str(caught.value)
    assert "not filled in" not in str(caught.value)


@pytest.mark.parametrize("answer", UNUSABLE_ANSWERS)
def test_find_ligands_refuses_an_unusable_answer(answer: Any) -> None:
    """The public look-up raises instead of returning an empty frame for such an answer."""
    fake = FakeEntities()
    fake.search_ligands = lambda **kwargs: answer  # type: ignore[method-assign]

    with pytest.raises(RegistrationError, match="not a list of ligands"):
        find_ligands(make_client(fake), [ETHANOL], project_id=PROJECT)


def test_an_empty_listing_is_a_listing() -> None:
    """``data`` as an empty list means the project has none of the structures."""
    fake = FakeEntities()

    frame = find_ligands(make_client(fake), [ETHANOL], project_id=PROJECT)

    assert frame.empty


class PagedEntities(Entities):
    """The real ligand search in front of a scripted answer for every page.

    The tests that use it need the normalisation the wrapper does between the
    HTTP answer and the registration, which the in-memory fake above skips.
    """

    def __init__(self, answer: Any) -> None:
        """Answer every page with ``answer`` and count the pages asked for."""
        super().__init__(SimpleNamespace(org_key="org"))
        self.answer = answer
        self.pages = 0

    def search(self, entity: str, **kwargs: Any) -> Any:
        """Answer one page without going near the network."""
        self.pages += 1
        return self.answer

    def batch_create_ligands(
        self, *, rows: list[dict[str, Any]], retry: bool = True
    ) -> dict[str, Any]:
        """Refuse to write: no test here may reach a create."""
        raise AssertionError("a create was sent although the look-up is unusable")


@pytest.mark.parametrize("answer", UNUSABLE_ANSWERS)
def test_the_real_ligand_search_does_not_turn_an_unusable_answer_into_an_empty_project(
    answer: Any,
) -> None:
    """The wrapper must not fabricate the list of records the guard reads.

    An HTTP 200 whose body is not a listing (an error envelope, another shape,
    an empty object from a gateway) reaches the registration as it is, so the
    look-up guard sees it and stops before anything is written.
    """
    entities = PagedEntities(answer)

    with pytest.raises(RegistrationError, match="not a list of ligands"):
        register_ligands(
            SimpleNamespace(entities=entities, _session=RUN_ID),
            one_candidate(ETHANOL),
            project_id=PROJECT,
            run_id=RUN_ID,
        )

    assert entities.pages == 1


class ScriptedPages(Entities):
    """The real ligand search in front of one scripted answer for each page."""

    def __init__(self, answers: list[Any]) -> None:
        """Answer the pages with ``answers``, in order, and record what was asked."""
        super().__init__(SimpleNamespace(org_key="org"))
        self.answers = list(answers)
        self.calls: list[dict[str, Any]] = []

    def search(self, entity: str, **kwargs: Any) -> Any:
        """Answer one page without going near the network."""
        self.calls.append(kwargs)
        return self.answers.pop(0)


def assert_handed_back_as_it_came(answer: Any, result: Any) -> None:
    """Check that a body which is not a listing was not turned into one."""
    if isinstance(answer, dict):
        assert result is answer
    assert isinstance(result, dict)
    assert not isinstance(result.get("data"), list)


@pytest.mark.parametrize("answer", UNUSABLE_ANSWERS)
def test_the_real_ligand_search_hands_back_a_page_that_is_not_a_listing_as_it_came(
    answer: Any,
) -> None:
    """A mapping comes back as itself, anything else as a mapping whose data is not a list.

    Either way the caller can tell "the search did not answer" from "the search
    matched nothing", which a list of no records would hide.
    """
    entities = ScriptedPages([answer])

    result = entities.search_ligands()

    assert_handed_back_as_it_came(answer, result)
    assert len(entities.calls) == 1


@pytest.mark.parametrize("later", UNUSABLE_ANSWERS)
def test_a_later_page_that_is_not_a_listing_is_handed_back_not_the_records_read_so_far(
    later: Any,
) -> None:
    """The records of earlier pages are not written into a body that says nothing about them."""
    first = {"data": [{"id": "a"}], "meta": {"nextCursor": "c1"}}
    entities = ScriptedPages([first, later])

    result = entities.search_ligands(limit=None)

    assert_handed_back_as_it_came(later, result)
    assert [call["cursor"] for call in entities.calls] == [None, "c1"]


def test_the_offset_is_sent_with_the_first_page_only() -> None:
    """Later pages continue from a cursor, so an offset sent again would skip records."""
    entities = ScriptedPages(
        [
            {"data": [{"id": "a"}], "meta": {"nextCursor": "c1"}},
            {"data": [{"id": "b"}], "meta": {}},
        ]
    )

    result = entities.search_ligands(limit=None, offset=5)

    assert [call["offset"] for call in entities.calls] == [5, None]
    assert [row["id"] for row in result["data"]] == ["a", "b"]


def test_the_real_ligand_search_still_pages_a_listing() -> None:
    """A listing is read as before: the guard must not fire on a good answer."""
    entities = PagedEntities({"data": [], "meta": {}})

    frame = find_ligands(
        SimpleNamespace(entities=entities, _session=RUN_ID),
        [ETHANOL],
        project_id=PROJECT,
    )

    assert frame.empty


def blind_to_structure_filters(fake: FakeEntities) -> None:
    """Make the look-up by structure answer nothing while a plain listing still works."""
    plain = fake.search_ligands

    def search(**kwargs: Any) -> dict[str, Any]:
        filters = kwargs.get("filter_dict") or {}
        if kwargs.get("smiles_list") is not None or "props" in filters:
            plain(**kwargs)  # recorded, then answered with nothing
            return {"data": [], "count": 0}
        return plain(**kwargs)

    fake.search_ligands = search  # type: ignore[method-assign]


def test_a_lookup_that_cannot_find_a_ligand_the_project_has_stops_before_any_write() -> (
    None
):
    """Empty answers for a structure the project has are caught by asking for a known ligand."""
    fake = FakeEntities()
    theirs = seeded_user_ligand(fake, ETHANOL)
    blind_to_structure_filters(fake)

    with pytest.raises(RegistrationError, match="did not find ligand") as caught:
        register(fake, one_candidate(ETHANOL))

    assert fake.creates == []
    assert keeps_its_name_and_tags(theirs)
    assert theirs["id"] in str(caught.value)
    assert "nothing was written" in str(caught.value)


def test_the_stop_before_any_write_does_not_promise_that_calling_again_finds_ligands() -> (
    None
):
    """A look-up that misses a ligand the project has is why the call stops, so calling again would stop in the same place."""
    fake = FakeEntities()
    seeded_user_ligand(fake, ETHANOL)
    blind_to_structure_filters(fake)

    with pytest.raises(RegistrationError, match="did not find ligand") as caught:
        register(fake, one_candidate(ETHANOL))

    text = f"{caught.value} {caught.value.footer or ''}"
    assert "ligands that were created stay" in text
    assert "only if the platform's look-up can see them" in text
    assert "calling again finds them" not in text


def test_the_canary_runs_before_the_first_create_and_lets_a_sound_lookup_through() -> (
    None
):
    """A look-up that finds the project's own ligand lets the registration go on."""
    fake = FakeEntities()
    theirs = seeded_user_ligand(fake, PROPANOL)
    searches_at_first_create: list[int] = []
    create = fake.batch_create_ligands

    def watched(*, rows: list[dict[str, Any]], retry: bool = True) -> dict[str, Any]:
        searches_at_first_create.append(len(fake.searches))
        return create(rows=rows, retry=retry)

    fake.batch_create_ligands = watched  # type: ignore[method-assign]

    outcome = register(fake, one_candidate(ETHANOL))

    assert outcome.table.loc[0, "registration"] == CREATED
    probe = [s for s in fake.searches if s["limit"] == 1]
    assert len(probe) == 1 and probe[0]["filter_dict"] == {"project_id": PROJECT}
    # two adoption look-ups, the probe, and the look-up of the probed ligand
    assert searches_at_first_create == [4]
    assert keeps_its_name_and_tags(theirs)


def test_the_canary_is_skipped_when_an_adoption_look_up_already_found_a_ligand() -> (
    None
):
    """A found ligand proves the look-up works, so no extra request is made."""
    fake = FakeEntities()
    candidates = make_candidates(2)
    fake.add(candidates.loc[0, "structure_key"], session=RUN_ID)

    outcome = register(fake, candidates)

    assert outcome.table["registration"].tolist() == [CREATED, CREATED]
    assert [s for s in fake.searches if s["limit"] == 1] == []


def test_the_canary_is_not_needed_when_there_is_nothing_to_create() -> None:
    """A run that finds everything it needs writes nothing and asks for nothing more."""
    fake = FakeEntities()
    candidates = make_candidates(2)
    for key in candidates["structure_key"]:
        fake.add(key, session=RUN_ID)

    register(fake, candidates)

    assert fake.creates == []
    assert [s for s in fake.searches if s["limit"] == 1] == []


@pytest.mark.usefixtures("single_row_first_chunk")
def test_no_request_is_sent_when_everything_is_found_and_merges_are_not_allowed() -> (
    None
):
    """With every candidate found, the small first chunk of a guarded run is not an empty request."""
    fake = FakeEntities()
    candidates = make_candidates(3)
    for key in candidates["structure_key"]:
        fake.add(key, session=RUN_ID)

    outcome = register(fake, candidates, allow_merges=False)

    assert fake.creates == [], "an empty create is refused by the platform"
    assert set(outcome.table["registration"]) == {CREATED}, "all three were adopted"


def test_the_canary_answer_must_be_a_listing_too() -> None:
    """The probe for a known ligand is read with the same rule as any look-up."""
    fake = FakeEntities()
    plain = fake.search_ligands

    def search(**kwargs: Any) -> Any:
        return {"data": "?"} if kwargs.get("limit") == 1 else plain(**kwargs)

    fake.search_ligands = search  # type: ignore[method-assign]

    with pytest.raises(RegistrationError, match="not a list of ligands"):
        register(fake, one_candidate(ETHANOL))

    assert fake.creates == []


def blind_to_everything(fake: FakeEntities) -> None:
    """Make every look-up answer a valid empty list, as a platform that ignores filters would."""
    plain = fake.search_ligands

    def search(**kwargs: Any) -> dict[str, Any]:
        plain(**kwargs)  # recorded, then answered with nothing
        return {"data": [], "count": 0}

    fake.search_ligands = search  # type: ignore[method-assign]


@pytest.fixture
def single_row_first_chunk(monkeypatch: pytest.MonkeyPatch) -> None:
    """Put the real size of the first chunk back for the tests that are about it."""
    monkeypatch.setattr(
        ligand_registration,
        "LIGAND_REGISTRATION_FIRST_CHUNK_ROWS",
        LIGAND_REGISTRATION_FIRST_CHUNK_ROWS,
    )


def test_the_first_chunk_is_one_row() -> None:
    """The size of the first chunk is pinned: the page names it."""
    assert LIGAND_REGISTRATION_FIRST_CHUNK_ROWS == 1


@pytest.mark.usefixtures("single_row_first_chunk")
def test_a_blind_look_up_that_misses_the_first_write_stops_after_one_row() -> None:
    """A look-up that answers an empty list to everything cannot see its own write.

    The project looks empty, so the first chunk is one row; its ligand is then
    looked up, is not found, and the 500-row chunk that would have merged into
    the user's ligand is never sent.
    """
    fake = FakeEntities()
    candidates = make_candidates(4)
    theirs = seeded_user_ligand(fake, candidates.loc[3, "structure_key"])
    blind_to_everything(fake)

    with pytest.raises(RegistrationError, match="did not find ligand") as caught:
        register(fake, candidates, chunk_size=500)

    assert [len(call) for call in fake.creates] == [1]
    assert keeps_its_name_and_tags(theirs)
    error = caught.value
    assert "created in chunk 1" in str(error)
    assert (error.registered, error.unresolved, error.remaining) == (1, 3, 3)
    assert (
        "3 of 4 candidates have no ligand yet and no request was sent for them"
        in str(error)
    )
    assert isinstance(error.outcome, RegistrationOutcome)
    assert error.outcome.table["registration"].tolist() == [
        CREATED,
        UNRESOLVED,
        UNRESOLVED,
        UNRESOLVED,
    ]


@pytest.mark.usefixtures("single_row_first_chunk")
def test_a_blind_look_up_costs_one_merge_when_the_first_row_is_the_users() -> None:
    """When the first row is the user's own structure the merge stop is what ends the call."""
    fake = FakeEntities()
    candidates = make_candidates(4)
    first = seeded_user_ligand(fake, candidates.loc[0, "structure_key"])
    last = seeded_user_ligand(fake, candidates.loc[3, "structure_key"])
    blind_to_everything(fake)

    with pytest.raises(RegistrationError, match="merged into by a create"):
        register(fake, candidates, chunk_size=500)

    assert [len(call) for call in fake.creates] == [1]
    assert first["version"] == 2
    assert keeps_its_name_and_tags(last)


@pytest.mark.usefixtures("single_row_first_chunk")
def test_a_working_look_up_goes_on_after_the_first_row_and_sends_the_rest_together() -> (
    None
):
    """Looking up the first ligand finds it, so the other rows follow in one chunk."""
    fake = FakeEntities()

    outcome = register(fake, make_candidates(4), chunk_size=500)

    assert [len(call) for call in fake.creates] == [1, 3]
    assert set(outcome.table["registration"]) == {CREATED}
    assert len(fake.records) == 4


@pytest.mark.usefixtures("single_row_first_chunk")
def test_the_first_chunk_is_whole_when_the_look_up_has_proved_itself() -> None:
    """A found ligand proves the look-up works, so the first chunk is the usual one."""
    fake = FakeEntities()
    candidates = make_candidates(4)
    fake.add(candidates.loc[0, "structure_key"], session=RUN_ID)

    register(fake, candidates, chunk_size=500)

    assert [len(call) for call in fake.creates] == [3]


@pytest.mark.usefixtures("single_row_first_chunk")
def test_the_first_chunk_is_whole_when_merges_are_allowed() -> None:
    """Nothing stops on a merge, so there is nothing to be careful about."""
    fake = FakeEntities()

    register(fake, make_candidates(4), chunk_size=500, allow_merges=True)

    assert [len(call) for call in fake.creates] == [4]


@pytest.mark.usefixtures("single_row_first_chunk")
def test_a_first_row_the_database_skips_keeps_the_next_chunk_small_too() -> None:
    """A row without a ligand proves nothing about the look-up, so one row follows.

    The next row is the one that proves it, and only then does the rest go out
    in one chunk.
    """
    fake = FakeEntities()
    candidates = make_candidates(4)
    fake.skip = {candidates.loc[0, "structure_key"]}

    outcome = register(fake, candidates, chunk_size=500)

    assert [len(call) for call in fake.creates] == [1, 1, 2]
    assert outcome.stages[0].n_failed == 1
    assert set(outcome.table["registration"][1:]) == {CREATED}


@pytest.mark.usefixtures("single_row_first_chunk")
def test_a_blind_look_up_behind_a_skipped_first_row_costs_one_ligand_at_most() -> None:
    """A look-up that sees nothing cannot hide behind a row the database skipped.

    The first row leaves no ligand, so the chunk after it is one row again
    instead of the whole rest, and the merge it makes stops the call with the
    other ligands of the project untouched.
    """
    fake = FakeEntities()
    candidates = make_candidates(6)
    theirs = [
        seeded_user_ligand(fake, candidates.loc[i, "structure_key"])
        for i in range(1, 6)
    ]
    fake.skip = {candidates.loc[0, "structure_key"]}
    blind_to_everything(fake)

    with pytest.raises(RegistrationError, match="merged into by a create"):
        register(fake, candidates, chunk_size=500)

    assert [len(call) for call in fake.creates] == [1, 1]
    assert sum(not keeps_its_name_and_tags(record) for record in theirs) == 1


@pytest.mark.usefixtures("single_row_first_chunk")
def test_a_blind_look_up_behind_an_unechoed_first_row_stops_before_a_whole_chunk() -> (
    None
):
    """An unechoed create leaves the row unbound, which proves nothing either."""
    fake = FakeEntities()
    candidates = make_candidates(6)
    theirs = [
        seeded_user_ligand(fake, candidates.loc[i, "structure_key"])
        for i in range(2, 6)
    ]
    fake.unechoed = {candidates.loc[0, "candidate_id"]}
    blind_to_everything(fake)

    with pytest.raises(RegistrationError) as caught:
        register(fake, candidates, chunk_size=500)

    assert [len(call) for call in fake.creates] == [1, 1]
    assert all(keeps_its_name_and_tags(record) for record in theirs)
    assert caught.value.remaining == 4


@pytest.mark.usefixtures("single_row_first_chunk")
def test_rows_that_leave_no_ligand_stop_the_call_after_the_third_one() -> None:
    """A run of rows with no ligand is read as a look-up that sees nothing."""
    fake = FakeEntities()
    candidates = make_candidates(8)
    fake.skip = {candidates.loc[i, "structure_key"] for i in range(3)}

    with pytest.raises(RegistrationError, match="left no ligand") as caught:
        register(fake, candidates, chunk_size=500)

    assert [len(call) for call in fake.creates] == [1, 1, 1]
    assert LIGAND_REGISTRATION_PROBE_ROWS == 3
    assert caught.value.remaining == 5
    assert "no request was sent for 5 of them" in str(caught.value)
    assert isinstance(caught.value.outcome, RegistrationOutcome)


@pytest.mark.usefixtures("single_row_first_chunk")
@pytest.mark.parametrize("fault", ["unechoed", "no-version"])
def test_a_blind_look_up_behind_creates_it_cannot_bind_costs_the_probe_rows(
    fault: str,
) -> None:
    """Creates that land without a usable answer bound what a blind look-up costs.

    Every candidate is a structure the project's user already has, every create
    merges into one of them, and neither the answer nor the look-up lets the
    call see it. Each row still goes out on its own, so the run of rows that
    left no ligand stops the call after
    :data:`~deeporigin.utils.constants.LIGAND_REGISTRATION_PROBE_ROWS` of them:
    that many of the user's ligands are overwritten, and the call cannot count
    them.
    """
    fake = FakeEntities()
    candidates = make_candidates(8)
    theirs = [seeded_user_ligand(fake, key) for key in candidates["structure_key"]]
    if fault == "unechoed":
        fake.unechoed = set(candidates["candidate_id"])
    else:
        fake.echo_versions = False
    blind_to_everything(fake)

    with pytest.raises(RegistrationError, match="left no ligand") as caught:
        register(fake, candidates, chunk_size=500)

    assert [len(call) for call in fake.creates] == [1, 1, 1]
    damaged = [not keeps_its_name_and_tags(record) for record in theirs]
    assert sum(damaged) == LIGAND_REGISTRATION_PROBE_ROWS
    assert damaged == [True, True, True, False, False, False, False, False]
    assert caught.value.outcome is not None
    assert caught.value.outcome.n_overwritten == 0


@pytest.mark.usefixtures("single_row_first_chunk")
def test_a_repeat_call_stops_in_the_same_place_while_the_rows_leave_no_ligand() -> None:
    """The same rows leave no ligand again, so an identical call stops again.

    The way past it is to take the candidates out or to accept merges, which
    is what the remedy of the error says.
    """
    fake = FakeEntities()
    candidates = make_candidates(8)
    fake.skip = {candidates.loc[i, "structure_key"] for i in range(3)}

    with pytest.raises(RegistrationError, match="left no ligand") as first:
        register(fake, candidates, chunk_size=500)
    with pytest.raises(RegistrationError, match="left no ligand") as again:
        register(fake, candidates, chunk_size=500)

    assert again.value.remaining == first.value.remaining == 5
    assert "allow_merges=True" in str(first.value)

    outcome = register(
        fake,
        candidates,
        chunk_size=500,
        allow_merges=True,
        max_unresolved_fraction=1.0,
    )

    assert (outcome.table["registration"] == CREATED).sum() == 5


@pytest.mark.usefixtures("single_row_first_chunk")
def test_two_rows_without_a_ligand_do_not_stop_the_call() -> None:
    """One row below the limit the call goes on, so a skipped structure is tolerated."""
    fake = FakeEntities()
    candidates = make_candidates(8)
    fake.skip = {candidates.loc[i, "structure_key"] for i in range(2)}

    outcome = register(fake, candidates, chunk_size=500)

    assert [len(call) for call in fake.creates] == [1, 1, 1, 5]
    assert outcome.stages[0].n_failed == 2


def spelling_clash_fake() -> tuple[FakeEntities, pd.DataFrame, dict[str, Any]]:
    """Return a fake whose look-ups miss a user's ligand that a create then merges into."""
    fake = FakeEntities()
    fake.identity_of = {ETHANOL: "ethanol", ETHANOL_OTHER_SPELLING: "ethanol"}
    theirs = seeded_user_ligand(fake, ETHANOL_OTHER_SPELLING)
    candidates = pd.DataFrame(
        {
            "candidate_id": [f"abcdefgh-{i:06d}" for i in range(4)],
            "structure_key": [ETHANOL, PROPANOL, "CCCCO", "CCCCCO"],
            "source": ["search:ecfp4"] * 4,
        }
    )
    return fake, candidates, theirs


def test_a_merge_into_a_ligand_the_call_had_not_met_stops_after_its_chunk() -> None:
    """The first chunk that merged is the last one sent; the error carries what was done."""
    fake, candidates, theirs = spelling_clash_fake()

    with pytest.raises(RegistrationError, match="merged into by a create") as caught:
        register(fake, candidates, chunk_size=1)

    error = caught.value
    assert len(fake.creates) == 1
    assert (error.registered, error.unresolved, error.remaining) == (1, 3, 3)
    assert (
        "3 of 4 candidates have no ligand yet and no request was sent for them"
        in str(error)
    )
    assert isinstance(error.outcome, RegistrationOutcome)
    assert error.outcome.n_overwritten == 1
    assert error.outcome.table["registration"].tolist() == [
        EXISTING,
        UNRESOLVED,
        UNRESOLVED,
        UNRESOLVED,
    ]
    assert "stopped after chunk 1" in str(error)
    assert "allow_merges=True" in (error.footer or "")
    assert theirs["version"] == 2  # the chunk that merged did write


def deleted_ethanol_fake() -> tuple[FakeEntities, dict[str, Any]]:
    """Return a fake holding a deleted ligand of ethanol that an earlier run had named."""
    fake = FakeEntities()
    deleted = fake.add(
        ETHANOL, version=2, deleted=True, name="runA-rank1", session="run-aaaa"
    )
    return fake, deleted


def test_a_create_brings_back_a_deleted_ligand_and_the_stop_says_so() -> None:
    """A deleted ligand is invisible to the look-up and matched by the create: it comes back renamed, and the stop names that cause."""
    fake, deleted = deleted_ethanol_fake()

    with pytest.raises(RegistrationError, match="merged into by a create") as caught:
        register(fake, one_candidate(ETHANOL))

    assert fake.search_ligands(filter_dict={"project_id": PROJECT})["data"] != []
    assert deleted["deleted"] is False
    assert deleted["version"] == 3
    assert deleted["name"] == "abcdefgh-000000"
    assert deleted["tags"]["session"] == RUN_ID
    error = caught.value
    assert error.outcome.n_overwritten == 1
    assert error.outcome.table["registration"].tolist() == [EXISTING]
    text = str(error)
    assert "was deleted from the project" in text
    assert "brings it back under the new name and tags" in text
    assert "the next call finds it as it is now" in text


def test_a_deleted_ligand_is_hidden_from_the_look_up_until_a_create_brings_it_back() -> (
    None
):
    """The look-up never returns a deleted ligand, and finds the one a create has brought back."""
    fake, deleted = deleted_ethanol_fake()
    client = make_client(fake)

    assert find_ligands(client, [ETHANOL], project_id=PROJECT).empty
    with pytest.raises(RegistrationError):
        register(fake, one_candidate(ETHANOL))
    found = find_ligands(client, [ETHANOL], project_id=PROJECT)

    assert found["ligand_id"].tolist() == [deleted["id"]]
    assert found["version"].tolist() == [3]


def test_calling_again_after_a_deleted_ligand_came_back_uses_it_as_it_is_now() -> None:
    """The stop is once: the ligand is live again, so the next call binds it and writes nothing."""
    fake, deleted = deleted_ethanol_fake()
    with pytest.raises(RegistrationError):
        register(fake, one_candidate(ETHANOL))
    creates = len(fake.creates)

    outcome = register(fake, one_candidate(ETHANOL))

    assert len(fake.creates) == creates
    assert outcome.table.loc[0, "ligand_id"] == deleted["id"]
    assert outcome.table.loc[0, "registration"] == EXISTING
    assert outcome.n_overwritten == 0


def test_allowing_merges_goes_on_after_a_deleted_ligand_came_back() -> None:
    """With merges allowed the call is not stopped, and counts the ligand as overwritten."""
    fake, deleted = deleted_ethanol_fake()

    outcome = register(fake, one_candidate(ETHANOL), allow_merges=True)

    assert outcome.table.loc[0, "ligand_id"] == deleted["id"]
    assert outcome.table.loc[0, "registration"] == EXISTING
    assert outcome.n_overwritten == 1


LONG_KEY = "C" * LIGAND_LOOKUP_KEY_MAX_CHARS + "O"


def test_a_structure_too_long_for_the_look_up_is_not_sent_and_stays_unresolved(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """One structure above the look-up limit does not fail the whole call: it is listed with its reason and the rest is registered."""
    fake = FakeEntities()
    fake.max_key = LIGAND_LOOKUP_KEY_MAX_CHARS
    candidates = make_candidates(3)
    candidates.loc[3] = ["abcdefgh-000003", LONG_KEY, "search:ecfp4"]
    assert len(LONG_KEY) == LIGAND_LOOKUP_KEY_MAX_CHARS + 1

    with caplog.at_level("WARNING", logger=LOGGER_NAME):
        outcome = register(fake, candidates)

    assert outcome.table["registration"].tolist() == [CREATED] * 3 + [UNRESOLVED]
    assert outcome.dropped["reason"].tolist() == [
        CANDIDATE_REASON_REGISTRATION_UNRESOLVED
    ]
    assert outcome.dropped["detail"].tolist() == [
        "candidate abcdefgh-000003: its structure is longer than the 1,000 "
        "characters the platform's look-up accepts, so it was not sent"
    ]
    sent = [row["smiles"] for rows in fake.creates for row in rows]
    searched = [key for call in fake.searches for key in call["smiles_list"] or []]
    assert LONG_KEY not in sent and LONG_KEY not in searched
    assert any("not sent and stay unresolved" in r.getMessage() for r in caplog.records)


def test_a_structure_at_the_look_up_limit_is_sent_like_any_other() -> None:
    """The limit is inclusive: a structure of exactly that many characters is registered."""
    fake = FakeEntities()
    fake.max_key = LIGAND_LOOKUP_KEY_MAX_CHARS
    key = "C" * (LIGAND_LOOKUP_KEY_MAX_CHARS - 1) + "O"
    candidates = pd.DataFrame(
        {
            "candidate_id": ["abcdefgh-000000"],
            "structure_key": [key],
            "source": ["search:ecfp4"],
        }
    )
    assert len(key) == LIGAND_LOOKUP_KEY_MAX_CHARS

    outcome = register(fake, candidates)

    assert outcome.table["registration"].tolist() == [CREATED]
    assert [row["smiles"] for rows in fake.creates for row in rows] == [key]


def test_find_ligands_looks_a_long_structure_up_on_its_stored_text_only() -> None:
    """A key above the canonical look-up limit is still found by the stored text, and does not fail the request."""
    fake = FakeEntities()
    fake.max_key = LIGAND_LOOKUP_KEY_MAX_CHARS
    mine = fake.add(LONG_KEY, session=RUN_ID)
    fake.add(ETHANOL)
    at_the_limit = "C" * (LIGAND_LOOKUP_KEY_MAX_CHARS - 1) + "O"
    unknown_and_long = "N" + LONG_KEY

    found = find_ligands(
        make_client(fake),
        [LONG_KEY, unknown_and_long, at_the_limit, ETHANOL, PROPANOL],
        project_id=PROJECT,
    )

    assert sorted(found["structure_key"]) == sorted([LONG_KEY, ETHANOL])
    assert found.set_index("structure_key").loc[LONG_KEY, "ligand_id"] == mine["id"]
    asked = [key for call in fake.searches for key in call["smiles_list"] or []]
    assert LONG_KEY not in asked
    assert at_the_limit in asked, "a key of exactly the limit is still looked up"


def test_a_merge_stop_counts_only_the_candidates_never_sent_as_remaining() -> None:
    """A row of the chunk that merged which the database skipped was sent, so it is not remaining."""
    fake, candidates, _ = spelling_clash_fake()
    fake.skip = {PROPANOL}

    with pytest.raises(RegistrationError, match="merged into by a create") as caught:
        register(fake, candidates, chunk_size=2)

    error = caught.value
    assert [len(call) for call in fake.creates] == [2]
    assert (error.registered, error.unresolved, error.remaining) == (1, 3, 2)
    assert (
        "3 of 4 candidates have no ligand yet, and no request was sent for 2 of them"
        in str(error)
    )


def test_a_merge_stop_after_the_last_chunk_says_a_request_was_sent_for_each() -> None:
    """When every chunk was sent, the candidates without a ligand were all sent: none remain."""
    fake, candidates, _ = spelling_clash_fake()
    fake.skip = {PROPANOL}

    with pytest.raises(RegistrationError, match="merged into by a create") as caught:
        register(fake, candidates.iloc[:2], chunk_size=2)

    error = caught.value
    assert (error.registered, error.unresolved, error.remaining) == (1, 1, 0)
    assert (
        "1 of 2 candidates have no ligand yet, although a request was sent for each"
        in str(error)
    )


def test_a_merge_that_is_the_last_chunk_still_raises_with_every_candidate_matched() -> (
    None
):
    """When nothing is left to send the error says so instead of counting zero candidates."""
    fake, candidates, _ = spelling_clash_fake()

    with pytest.raises(RegistrationError, match="every candidate has a ligand"):
        register(fake, candidates.iloc[:1])


def test_allowing_merges_sends_the_remaining_chunks() -> None:
    """With ``allow_merges`` the same registration finishes and reports the merge."""
    fake, candidates, theirs = spelling_clash_fake()

    outcome = register(fake, candidates, chunk_size=1, allow_merges=True)

    assert len(fake.creates) == 4
    assert outcome.n_overwritten == 1
    assert "overwritten:1" in outcome.stages[0].notes
    assert set(outcome.table["registration"]) == {CREATED, EXISTING}
    assert theirs["version"] == 2


def test_calling_again_after_a_merge_stop_adopts_the_merged_ligand_and_goes_on() -> (
    None
):
    """The stop is once: the merged ligand is found as it is now, and the rest is created."""
    fake, candidates, theirs = spelling_clash_fake()
    with pytest.raises(RegistrationError):
        register(fake, candidates, chunk_size=1)
    fake.canonical_of[ETHANOL_OTHER_SPELLING] = ETHANOL
    theirs["canonical_smiles"] = ETHANOL

    outcome = register(fake, candidates, chunk_size=1)

    assert outcome.n_overwritten == 0
    assert outcome.table.loc[0, "ligand_id"] == theirs["id"]
    assert (outcome.table["registration"] != UNRESOLVED).all()
    assert theirs["version"] == 2


def test_calling_again_after_a_merge_stop_stops_again_while_the_look_up_misses() -> (
    None
):
    """When the cause is the spelling, calling again merges again: the remedy says so.

    A merge overwrites the name and the tags of the ligand, never the structure
    text it is stored under, so a look-up that missed it under the text the row
    carries misses it again. The remedy of the error must not promise that the
    merged ligands are found by the next call.
    """
    fake, candidates, theirs = spelling_clash_fake()

    with pytest.raises(RegistrationError) as first:
        register(fake, candidates, chunk_size=1)
    with pytest.raises(RegistrationError) as again:
        register(fake, candidates, chunk_size=1)

    assert str(first.value) == str(again.value)
    assert theirs["version"] == 3  # merged into once per call
    fix = str(again.value)
    assert "still misses them" in fix
    assert "allow_merges=True" in fix


def test_a_look_up_that_stops_being_a_listing_after_a_chunk_carries_the_progress() -> (
    None
):
    """A stop during the writing reports what was written, as the exception promises.

    The error is built where the answer is read, which knows nothing about the
    chunks that already went out, so the counts and the partial outcome are
    filled in before it leaves the call.
    """
    fake = FakeEntities()
    candidates = make_candidates(6)
    plain = fake.search_ligands
    answered = iter(range(3))

    def search(**kwargs: Any) -> Any:
        if next(answered, None) is None:
            return {"data": "no"}
        return plain(**kwargs)

    fake.search_ligands = search  # type: ignore[method-assign]

    with pytest.raises(RegistrationError, match="not a list of ligands") as caught:
        register(fake, candidates, chunk_size=2)

    error = caught.value
    assert [len(call) for call in fake.creates] == [2]
    assert (error.registered, error.unresolved, error.remaining) == (2, 4, 4)
    assert isinstance(error.outcome, RegistrationOutcome)
    assert error.outcome.table["registration"].tolist()[:2] == [CREATED, CREATED]
    assert "instead of sending them" not in str(error)
    assert "not filled in" not in str(error)


def test_a_merge_into_a_ligand_an_earlier_candidate_of_the_call_made_does_not_stop() -> (
    None
):
    """Two spellings of one new molecule merge into the run's own ligand: counted, not a stop."""
    fake = FakeEntities()
    fake.identity_of = {ETHANOL: "ethanol", ETHANOL_OTHER_SPELLING: "ethanol"}
    candidates = pd.DataFrame(
        {
            "candidate_id": ["abcdefgh-000000", "abcdefgh-000001", "abcdefgh-000002"],
            "structure_key": [ETHANOL, ETHANOL_OTHER_SPELLING, PROPANOL],
            "source": ["search:ecfp4"] * 3,
        }
    )

    outcome = register(fake, candidates, chunk_size=1)

    assert len(fake.creates) == 3
    assert outcome.n_overwritten == 1
    assert "shared:1" in outcome.stages[0].notes


# -- the exception and the outcome -----------------------------------------------------------


def test_two_outcomes_can_be_compared_and_are_identity_only() -> None:
    """Comparing outcomes must not try to compare their tables element by element."""
    outcome = register(FakeEntities(), make_candidates(2))
    other = register(FakeEntities(), make_candidates(2))

    assert outcome == outcome
    assert outcome != other
    assert outcome in [other, outcome]


def test_outcome_is_frozen() -> None:
    """The outcome cannot be reassigned field by field."""
    outcome = register(FakeEntities(), make_candidates(1))

    with pytest.raises(AttributeError):
        outcome.n_overwritten = 3  # type: ignore[misc]


def test_stage_invariant_holds() -> None:
    """In every mix of created, adopted and unresolved rows the counts add up."""
    candidates = make_candidates(12)
    fake = FakeEntities()
    fake.add(candidates.loc[0, "structure_key"], session=RUN_ID, version=1)
    fake.add(candidates.loc[1, "structure_key"], session=OTHER_SESSION)
    fake.skip = {candidates.loc[5, "structure_key"], candidates.loc[6, "structure_key"]}

    outcome = register(fake, candidates, max_unresolved_fraction=0.5)

    assert_stage_invariant(outcome)
    counts = outcome.table["registration"].value_counts().to_dict()
    assert counts == {CREATED: 9, EXISTING: 1, UNRESOLVED: 2}
    notes = outcome.stages[0].notes
    assert {"created:9", "existing:1", "adopted:2", "overwritten:0"} <= set(notes)
    assert "shared:0" in notes  # two unresolved rows have no ligand to share
    assert set(outcome.dropped["smiles"]) == set(
        candidates.loc[[5, 6], "structure_key"]
    )


def test_ligand_tag_keys_are_distinct_text_constants() -> None:
    """The three keys the final annotation writes exist and do not collide."""
    keys = [LIGAND_TAG_RUN_NAME, LIGAND_TAG_PARENT, LIGAND_TAG_RANK]

    assert all(isinstance(key, str) and key for key in keys)
    assert len(set(keys)) == 3
    assert keys == ["cw_run_name", "cw_parent", "cw_rank"]


def test_no_string_literal_is_repeated_three_times_in_the_module() -> None:
    """Text used in three places is named once, as a constant."""
    tree = ast.parse(Path(ligand_registration.__file__).read_text())
    bare = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Expr)}
    pieces = {
        id(part)
        for n in ast.walk(tree)
        if isinstance(n, ast.JoinedStr)
        for part in n.values
    }
    counts = Counter(
        n.value
        for n in ast.walk(tree)
        if isinstance(n, ast.Constant)
        and isinstance(n.value, str)
        and len(n.value) >= 4
        and id(n) not in bare | pieces
    )

    assert {text: n for text, n in counts.items() if n >= 3} == {}


# -- the edges of the rules above, one at a time -------------------------------


@pytest.mark.usefixtures("single_row_first_chunk")
def test_the_error_of_a_blind_look_up_names_the_ligand_it_could_not_find() -> None:
    """The ligand the call created and could not look up is named by its id.

    The id is what lets the user find that ligand again; the way it was
    registered is not an id.
    """
    fake = FakeEntities()
    candidates = make_candidates(4)
    seeded_user_ligand(fake, candidates.loc[3, "structure_key"])
    blind_to_everything(fake)

    with pytest.raises(RegistrationError) as caught:
        register(fake, candidates, chunk_size=500)

    created = caught.value.outcome.table["ligand_id"].iloc[0]
    assert isinstance(created, str)
    assert created.strip()
    assert created != CREATED
    assert f"did not find ligand {created}, which this call created" in str(
        caught.value
    )


@pytest.mark.usefixtures("single_row_first_chunk")
def test_the_first_chunk_is_whole_when_the_look_up_found_a_ligand_no_candidate_is() -> (
    None
):
    """Finding any ligand the project holds proves the look-up works.

    The check made before the first write asks for one ligand of the project,
    whichever it is, and none of the candidates has to be that ligand.
    """
    fake = FakeEntities()
    fake.add("c1ccccc1")
    candidates = make_candidates(4)

    outcome = register(fake, candidates, chunk_size=500)

    assert [len(call) for call in fake.creates] == [4]
    assert set(outcome.table["registration"]) == {CREATED}


def test_one_candidate_the_database_skips_stops_a_call_that_allows_none() -> None:
    """The tolerance of a few unresolved candidates is for a limit above zero.

    A run of one candidate has no share to speak of, so the limit of zero is
    what applies to it.
    """
    fake = FakeEntities()
    fake.skip = {ETHANOL}

    with pytest.raises(RegistrationError, match="have no platform ligand"):
        register(fake, one_candidate(ETHANOL), max_unresolved_fraction=0.0)

    assert too_many_unresolved(1, 1, 0.0) is True
    assert too_many_unresolved(1, 1, 0.5) is False


@pytest.mark.usefixtures("single_row_first_chunk")
def test_a_first_row_whose_structure_the_look_up_now_finds_as_existing_proves_the_look_up() -> (
    None
):
    """A row that left no ligand of its own, but whose structure is found, is proof enough.

    The look-ups made before the first write (the two that adopt, and the check
    that asks for a ligand the project holds) all miss the user's ligand, and
    the create for it never lands; the look-up made after it finds the ligand.
    That look-up works, so the rest of the rows go out together.
    """
    fake = FakeEntities()
    candidates = make_candidates(4)
    theirs = seeded_user_ligand(fake, candidates.loc[0, "structure_key"])
    fake.blind_searches = 3
    fake.skip = {candidates.loc[0, "structure_key"]}

    outcome = register(fake, candidates, chunk_size=500)

    assert [len(call) for call in fake.creates] == [1, 3]
    assert keeps_its_name_and_tags(theirs)
    assert outcome.table["registration"].tolist() == [EXISTING] + [CREATED] * 3


def project_ligand_one_candidate_adopts_and_another_merges_into(
    *, siblings: int = 1
) -> tuple[FakeEntities, pd.DataFrame, dict[str, Any]]:
    """Return a fake, candidates and a project ligand, for the merge into an adopted ligand.

    The first candidate is written as the project's ligand is and adopts it. The
    others are written another way; the platform treats them as the same
    molecule, and the look-up by spelling misses them, so their create merges
    into the ligand.
    """
    others = [ETHANOL_OTHER_SPELLING, "C(C)O", "OC(C)"][:siblings]
    fake = FakeEntities()
    fake.identity_of = {ETHANOL: "ethanol", **{other: "ethanol" for other in others}}
    fake.canonical_of = {ETHANOL: "the platform's own spelling"}
    fake.fault = lambda rows: Fault(http_error(409)) if len(rows) > 1 else None
    theirs = fake.add(ETHANOL, name="THEIR-LIGAND")
    candidates = pd.DataFrame(
        {
            "candidate_id": [f"abcdefgh-{i:06d}" for i in range(len(others) + 1)],
            "structure_key": [ETHANOL, *others],
            "source": ["search:ecfp4"] * (len(others) + 1),
        }
    )
    return fake, candidates, theirs


def test_the_description_says_the_stop_is_for_a_ligand_the_run_did_not_make() -> None:
    """The module and the function say which merge stops the call, and that an adopted ligand is one."""
    overview = " ".join(ligand_registration.__doc__.split())
    function = " ".join(ligand_registration.register_ligands.__doc__.split())

    assert (
        "A create that merged into a ligand the run had not made stops the call "
        "after its chunk, unless merges were allowed, even when a candidate of the "
        "call had already adopted that ligand."
    ) in overview
    assert "a ligand that the run had not made, whose name and tags" in function


def test_a_merge_into_a_ligand_the_call_adopted_for_another_candidate_stops_the_call() -> (
    None
):
    """A ligand of the project that one candidate adopted is still the project's.

    Another candidate's create merges into it and replaces its name and tags,
    which is the overwrite the stop is there for.
    """
    fake, candidates, theirs = (
        project_ligand_one_candidate_adopts_and_another_merges_into()
    )

    with pytest.raises(RegistrationError, match="merged into by a create") as caught:
        register(fake, candidates)

    assert (theirs["name"], theirs["version"]) == ("abcdefgh-000001", 2)
    assert "1 existing ligand(s)" in str(caught.value)
    assert caught.value.outcome.n_overwritten == 1


def test_two_merges_into_one_ligand_of_the_project_count_it_once() -> None:
    """The message counts ligands that were overwritten, not the requests that did it."""
    fake, candidates, theirs = (
        project_ligand_one_candidate_adopts_and_another_merges_into(siblings=2)
    )

    with pytest.raises(RegistrationError, match="merged into by a create") as caught:
        register(fake, candidates, max_workers=2)

    assert theirs["version"] == 3
    assert "1 existing ligand(s)" in str(caught.value)
    assert caught.value.outcome.n_overwritten == 2


def test_allowing_merges_goes_on_after_a_merge_into_an_adopted_ligand() -> None:
    """With merges allowed the call ends, and the merge is counted as any other."""
    fake, candidates, theirs = (
        project_ligand_one_candidate_adopts_and_another_merges_into()
    )

    outcome = register(fake, candidates, allow_merges=True)

    assert outcome.table["ligand_id"].nunique() == 1
    assert outcome.table["registration"].tolist() == [EXISTING, EXISTING]
    assert outcome.n_overwritten == 1


def test_a_merge_into_a_ligand_the_same_batch_made_is_not_a_foreign_merge() -> None:
    """The platform handled the second row first, so the first row's record is the merge into the ligand the second row made.

    That merge is not one into a ligand somebody else made, and the call ends
    with one ligand, one created, one existing and one overwritten.
    """
    fake, candidates = two_spellings_of_one_new_molecule()
    fake.fault = lambda rows: None

    def create(*, rows: list[dict[str, Any]], retry: bool = True) -> dict[str, Any]:
        fake.creates.append([dict(row) for row in rows])
        fake.create_kwargs.append({"retry": retry})
        record = fake.add(
            rows[1]["smiles"],
            session=None,
            name=rows[1]["name"],
            project_id=rows[1]["project_id"],
        )
        record["tags"] = {"app": "test", "session": fake.session}
        insert = fake._public(record)
        record["version"], record["name"] = 2, rows[0]["name"]
        merge = fake._public(record)
        return {"data": [merge, insert], "meta": {"inserted": 1}}

    fake.batch_create_ligands = create  # type: ignore[method-assign]

    outcome = register(fake, candidates)

    assert outcome.table["ligand_id"].nunique() == 1
    assert sorted(outcome.table["registration"]) == [CREATED, EXISTING]
    assert outcome.n_overwritten == 1


@pytest.mark.usefixtures("single_row_first_chunk")
def test_the_blind_stop_says_what_may_be_overwritten_and_promises_no_later_find() -> (
    None
):
    """A look-up that cannot see what was written cannot find it later either, and the error does not say it can."""
    fake = FakeEntities()
    candidates = make_candidates(8)
    for key in candidates["structure_key"]:
        seeded_user_ligand(fake, key)
    fake.unechoed = set(candidates["candidate_id"])
    blind_to_everything(fake)

    with pytest.raises(RegistrationError, match="left no ligand") as caught:
        register(fake, candidates, chunk_size=500)

    text = f"{caught.value} {caught.value.footer or ''}"
    assert f"Up to {LIGAND_REGISTRATION_PROBE_ROWS} ligand(s)" in text
    assert "n_overwritten does not count those" in text
    assert "allow_merges=True" in text
    assert "calling again finds them" not in text
    assert "Nothing was overwritten by this check" not in text


def test_a_ligand_under_a_variant_tag_is_used_because_the_look_up_is_by_structure_only() -> (
    None
):
    """A live ligand of the structure under a variant tag is found and used as it is, although a create would have made a ligand of its own."""
    fake = FakeEntities()
    variant = fake.add(ETHANOL, name="protomer A", variant="protomer-A")

    found = find_ligands(make_client(fake), [ETHANOL], project_id=PROJECT)
    outcome = register(fake, one_candidate(ETHANOL))

    assert found["ligand_id"].tolist() == [variant["id"]]
    assert fake.creates == []
    assert outcome.table["ligand_id"].tolist() == [variant["id"]]
    assert outcome.table["registration"].tolist() == [EXISTING]
    assert (variant["version"], variant["name"]) == (1, "protomer A")


def test_the_double_keeps_a_ligand_under_another_variant_tag_apart_from_a_created_one() -> (
    None
):
    """The platform matches a create on the variant tag too, which the test above relies on."""
    fake = FakeEntities()
    variant = fake.add(ETHANOL, name="protomer A", variant="protomer-A")

    answer = fake.batch_create_ligands(
        rows=[
            {
                "smiles": ETHANOL,
                "name": "own",
                "project_id": PROJECT,
                "variant_name_tag": "",
            }
        ]
    )

    assert [record["id"] for record in answer["data"]] != [variant["id"]]
    assert len(fake.records) == 2
    assert variant["version"] == 1
