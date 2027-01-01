"""Unit tests for LigandSearch (no platform client)."""

from __future__ import annotations

import ast
import inspect
import math
from pathlib import Path
import re
import sys
import warnings

import pandas as pd
import pytest

from deeporigin.drug_discovery import ligand_search
from deeporigin.drug_discovery.ligand_search import LigandSearch
from deeporigin.drug_discovery.structures.ligand import Ligand
from deeporigin.exceptions import DeepOriginException, PlatformRestrictionError
from deeporigin.platform.constants import TOOL_KEYS_AND_VERSIONS
from deeporigin.utils.constants import (
    LIGAND_SEARCH_CAPPED_LIMIT_MAX,
    LIGAND_SEARCH_DEFAULT_FINGERPRINT,
    LIGAND_SEARCH_DEFAULT_LIBRARIES,
    LIGAND_SEARCH_DEFAULT_LIMIT,
    LIGAND_SEARCH_DEFAULT_THRESHOLD,
    LIGAND_SEARCH_LARGE_LIMIT_MIN_VERSION,
    LIGAND_SEARCH_RESULT_ROWS_LIMIT,
    LIGAND_SEARCH_RESULTS_CSV_COLUMNS,
    SYNC_RUN_INGESTION_TIMEOUT_SECONDS,
)

_RESTRICTION_CODE = "MASON.TOOL_EXECUTION.TIER_LIMIT_EXCEEDED"
_QUERY_SMILES = "CC(=O)Nc1ccc(O)cc1"
_TOOL_BLOCK = {
    "key": TOOL_KEYS_AND_VERSIONS["ligand_search"]["tool_key"],
    "version": TOOL_KEYS_AND_VERSIONS["ligand_search"]["tool_version"],
}


def _query(ligand_id: str | None = None) -> Ligand:
    """Build a query ligand, optionally with an entity id."""
    lig = Ligand.from_smiles(_QUERY_SMILES)
    if ligand_id is not None:
        lig.id = ligand_id
    return lig


def _summary(**overrides) -> dict:
    """Build the body a search returns in its create call.

    This is the key set of the tool's own result summary, which the platform
    stores verbatim as ``jobOutputs``.
    """
    body = {
        "results_csv": "tool-runs/exec-1/results.csv",
        "results_meta": "tool-runs/exec-1/results.meta.json",
        "row_count": 42,
        "truncated": False,
        "search_mode": "ONEPOT",
        "libraries": [{"library_id": "onepot", "hit_count": 42, "warning": None}],
        "query_ligand_id": None,
    }
    body.update(overrides)
    return body


def _result_row(**overrides) -> dict:
    """Build the result row a queued search publishes to the data platform."""
    row = {
        "search_mode": "MCS",
        "csv_file_path": "tool-runs/exec-2/results.csv",
        "row_count": 7,
        "cap_hit": True,
        "libraries": "enamine_real_synthons",
    }
    row.update(overrides)
    return row


# -- construction and defaults ------------------------------------------------


# The expected values below are written as literals taken from the tool's input
# schema, not imported from the SDK, so a default that drifts fails here instead
# of passing against itself.
def test_defaults_match_the_tool_defaults() -> None:
    """An unconfigured search uses the tool's own defaults."""
    search = LigandSearch(query=_query())
    assert search.libraries == ["enamine_real_synthons"]
    assert search.fingerprint == "MCS"
    assert search.threshold == 0.4
    assert search.limit == 1000
    inputs = search._make_payload()["inputs"]
    assert (inputs["limit"], inputs["threshold"], inputs["fingerprint"]) == (
        1000,
        0.4,
        "MCS",
    )


def test_defaults_constants_are_the_tool_defaults() -> None:
    """The exported default constants carry the same literal values."""
    assert LIGAND_SEARCH_DEFAULT_LIBRARIES == ("enamine_real_synthons",)
    assert LIGAND_SEARCH_DEFAULT_FINGERPRINT == "MCS"
    assert LIGAND_SEARCH_DEFAULT_THRESHOLD == 0.4
    assert LIGAND_SEARCH_DEFAULT_LIMIT == 1000


def test_tool_is_pinned_to_the_registered_version() -> None:
    """The SDK targets the tool version it was written against."""
    assert TOOL_KEYS_AND_VERSIONS["ligand_search"] == {
        "tool_key": "deeporigin.ligand-search",
        "tool_version": "3",
    }


def test_documented_csv_columns_are_the_tools_columns() -> None:
    """The documented column list is the tool's own, in the tool's order."""
    assert list(LIGAND_SEARCH_RESULTS_CSV_COLUMNS) == [
        "row_id",
        "smiles",
        "inchikey",
        "library",
        "vendor_name",
        "vendor_catalog_id",
        "vendor_url",
        "price_usd",
        "supplier_risk",
        "result_type",
        "reaction_rules",
        "score",
        "score_is_lower_bound",
        "match_size",
        "vendor_molecular_weight",
        "vendor_logp",
        "vendor_tpsa",
        "hbd",
        "hba",
        "rotatable_bonds",
        "heavy_atoms",
    ]


def test_tool_key_is_registered() -> None:
    """The class points at the registered ligand search tool key."""
    assert LigandSearch.tool_key == TOOL_KEYS_AND_VERSIONS["ligand_search"]["tool_key"]
    assert LigandSearch.tool_key == "deeporigin.ligand-search"


def test_onepot_is_not_searched_by_default() -> None:
    """The query is not sent to a third party unless the caller asks."""
    search = LigandSearch(query=_query())
    assert "onepot" not in search.libraries
    assert search.sends_query_to_third_party is False


def test_selecting_onepot_flags_third_party_egress() -> None:
    """Choosing onepot is reported as sending the query outside Deep Origin."""
    search = LigandSearch(query=_query(), libraries=["enamine_real_synthons", "onepot"])
    assert search.sends_query_to_third_party is True


def test_properties_are_read_only_copies() -> None:
    """Mutating a returned list does not change the instance."""
    search = LigandSearch(query=_query())
    search.libraries.append("onepot")
    assert search.libraries == list(LIGAND_SEARCH_DEFAULT_LIBRARIES)


def test_results_fields_are_none_before_a_run() -> None:
    """Result metadata is unset until results are read."""
    search = LigandSearch(query=_query())
    assert search.cap_hit is None
    assert search.row_count is None
    assert search.search_mode is None
    assert search.results_csv_path is None


# -- validation ---------------------------------------------------------------


def test_query_without_smiles_is_rejected() -> None:
    """A query molecule must carry a SMILES string."""
    lig = Ligand.from_smiles(_QUERY_SMILES)
    lig.smiles = ""
    with pytest.raises(ValueError, match="SMILES"):
        LigandSearch(query=lig)


def test_unknown_library_is_rejected() -> None:
    """A library the tool does not serve fails before create."""
    with pytest.raises(ValueError, match="Unknown libraries"):
        LigandSearch(query=_query(), libraries=["zinc"])


def test_empty_library_list_is_rejected() -> None:
    """At least one library must be searched."""
    with pytest.raises(ValueError, match="at least one"):
        LigandSearch(query=_query(), libraries=[])


def test_duplicate_libraries_are_rejected() -> None:
    """The tool requires unique library ids."""
    with pytest.raises(ValueError, match="duplicates"):
        LigandSearch(query=_query(), libraries=["onepot", "onepot"])


def test_unknown_fingerprint_is_rejected() -> None:
    """Only the tool's similarity methods are accepted."""
    with pytest.raises(ValueError, match="Unknown fingerprint"):
        LigandSearch(query=_query(), fingerprint="ErG")


@pytest.mark.parametrize("threshold", [-0.1, 1.1])
def test_threshold_outside_zero_to_one_is_rejected(threshold: float) -> None:
    """Similarity threshold is bounded to [0, 1]."""
    with pytest.raises(ValueError, match="threshold must be between"):
        LigandSearch(query=_query(), threshold=threshold)


@pytest.mark.parametrize("threshold", [0, 1, 0.0, 1.0, 0.5])
def test_threshold_endpoints_are_accepted_as_int_or_float(threshold: float) -> None:
    """The closed range [0, 1] is valid whether spelled as an int or a float."""
    search = LigandSearch(query=_query(), threshold=threshold)
    assert search.threshold == threshold
    assert isinstance(search.threshold, float)
    assert isinstance(search._make_payload()["inputs"]["threshold"], float)


def test_boolean_threshold_is_rejected() -> None:
    """True is an int to Python but is never a similarity threshold."""
    with pytest.raises(ValueError, match="threshold must be a number"):
        LigandSearch(query=_query(), threshold=True)


def test_boolean_limit_is_rejected() -> None:
    """True is an int to Python but would be sent as JSON ``true``."""
    with pytest.raises(ValueError, match="limit must be an integer"):
        LigandSearch(query=_query(), limit=True)


# The ceilings are written as literals, not constants, so a constant that drifts
# from what the tool accepts fails here instead of passing against itself.
@pytest.mark.parametrize(
    ("libraries", "limit"),
    [
        (None, 1),
        (None, 1000),
        (None, 1001),
        (None, 100000),
        (["enamine_real_synthons", "onepot"], 100000),
        (["onepot"], 1),
        (["onepot"], 1000),
    ],
)
def test_limits_the_tool_accepts_are_accepted(
    libraries: list[str] | None, limit: int
) -> None:
    """Limits up to 100,000 (1,000 for an Onepot-only search) pass validation."""
    search = LigandSearch(query=_query(), libraries=libraries, limit=limit)
    assert search.limit == limit
    assert search._make_payload()["inputs"]["limit"] == limit


@pytest.mark.parametrize(
    ("libraries", "limit"),
    [
        (None, 0),
        (None, 100001),
        (["enamine_real_synthons", "onepot"], 100001),
        (["onepot"], 0),
        (["onepot"], 1001),
        (["onepot"], 100000),
    ],
)
def test_limits_the_tool_rejects_are_rejected(
    libraries: list[str] | None, limit: int
) -> None:
    """A limit the tool would answer with a 400 fails before any request."""
    with pytest.raises(ValueError, match="limit must be"):
        LigandSearch(query=_query(), libraries=libraries, limit=limit)


def test_onepot_only_limit_error_says_how_to_search_for_more() -> None:
    """The Onepot-only ceiling error points at the way past it."""
    with pytest.raises(ValueError, match="enamine_real_synthons"):
        LigandSearch(query=_query(), libraries=["onepot"], limit=5000)


# -- payload ------------------------------------------------------------------


def test_payload_carries_every_input_the_tool_takes() -> None:
    """The create body matches the tool's input schema."""
    search = LigandSearch(
        query=_query(),
        libraries=["enamine_real_synthons", "onepot"],
        fingerprint="ECFP4",
        threshold=0.6,
        limit=250,
    )
    payload = search._make_payload(sync=True)

    assert payload["sync"] is True
    assert payload["inputs"] == {
        "query": {"smiles": _QUERY_SMILES},
        "libraries": ["enamine_real_synthons", "onepot"],
        "fingerprint": "ECFP4",
        "threshold": 0.6,
        "limit": 250,
    }
    assert "approveAmount" not in payload


def test_payload_includes_ligand_id_when_the_query_has_one() -> None:
    """A query entity id is carried through so results can be traced back."""
    search = LigandSearch(query=_query(ligand_id="lig-7"))
    assert search._make_payload()["inputs"]["query"]["ligand_id"] == "lig-7"


def test_payload_omits_ligand_id_when_the_query_has_none() -> None:
    """The schema forbids unknown and empty properties, so the key is omitted."""
    assert (
        "ligand_id"
        not in LigandSearch(query=_query())._make_payload()["inputs"]["query"]
    )


def test_payload_forwards_approve_amount() -> None:
    """A spend cap reaches the platform as approveAmount."""
    search = LigandSearch(query=_query())
    assert search._make_payload(approve_amount=25)["approveAmount"] == 25


@pytest.mark.parametrize("amount", [0, 0.5])
def test_a_cap_of_nothing_is_forwarded_and_is_not_a_quote_request(
    amount: float,
) -> None:
    """Only a negative amount asks for a quote, which this tool has none of."""
    search = LigandSearch(query=_query())

    assert search._make_payload(approve_amount=amount)["approveAmount"] == amount


def test_payload_forwards_the_execution_name() -> None:
    """The user-settable label is sent at the top level, never inside the inputs."""
    search = LigandSearch(query=_query())
    search.name = "my hit search"
    payload = search._make_payload()
    assert payload["name"] == "my hit search"
    assert "name" not in payload["inputs"]


def test_payload_omits_the_name_when_none_is_set() -> None:
    """An unnamed search sends no name key at all."""
    assert "name" not in LigandSearch(query=_query())._make_payload()


def test_async_payload_is_not_sync() -> None:
    """start() submits a persisted execution, not a direct one."""
    search = LigandSearch(query=_query())
    assert search._make_payload(sync=False)["sync"] is False


# -- results pointer ---------------------------------------------------------


def test_pointer_from_a_create_call_summary() -> None:
    """A search that returns in the create call names its CSV as results_csv."""
    pointer = LigandSearch._pointer_from_summary(_summary(truncated=True))
    assert pointer == {
        "csv_file_path": "tool-runs/exec-1/results.csv",
        "search_mode": "ONEPOT",
        "row_count": 42,
        "cap_hit": True,
    }


def test_pointer_from_a_published_result_row() -> None:
    """A queued search publishes its CSV as csv_file_path with a cap_hit flag."""
    pointer = LigandSearch._pointer_from_summary(_result_row())
    assert pointer == {
        "csv_file_path": "tool-runs/exec-2/results.csv",
        "search_mode": "MCS",
        "row_count": 7,
        "cap_hit": True,
    }


def test_pointer_defaults_cap_hit_to_false() -> None:
    """A source that does not say it was truncated is not treated as truncated."""
    source = _result_row()
    del source["cap_hit"]
    assert LigandSearch._pointer_from_summary(source)["cap_hit"] is False


@pytest.mark.parametrize("source", [{}, {"row_count": 3}, {"results_csv": ""}])
def test_source_naming_no_csv_has_no_pointer(source: dict) -> None:
    """Without a results file there is nothing to follow."""
    assert LigandSearch._pointer_from_summary(source) is None


def test_get_results_on_an_unfinished_execution_says_so() -> None:
    """Results are not read from a run that has not finished."""
    search = LigandSearch.from_dto({**_dto(), "status": "Running"})
    with pytest.raises(DeepOriginException, match="has not finished"):
        search.get_results({**_dto(), "status": "Running"})


def test_get_results_on_a_failed_execution_names_the_reason() -> None:
    """A failed run reports why, not that it had no results."""
    dto = {**_dto(), "status": "Failed", "statusReason": "index volume unavailable"}
    search = LigandSearch.from_dto(dto)
    with pytest.raises(DeepOriginException, match="index volume unavailable"):
        search.get_results(dto)


def test_start_requires_an_execution_id_in_the_response() -> None:
    """A create response with no executionId is an error, not a silent no-op."""

    class _Executions:
        def create(self, **_: object) -> dict:
            return {"status": "Created"}

    class _Client:
        executions = _Executions()
        project_id = "p"

    search = LigandSearch(query=_query())
    search.client = _Client()  # ty:ignore[invalid-assignment]
    with pytest.raises(ValueError, match="executionId"):
        search.start()


# -- column ordering ----------------------------------------------------------


def test_columns_are_returned_in_the_documented_order() -> None:
    """Hits come back in the documented column order regardless of CSV order."""
    df = pd.DataFrame({"score": [0.9], "smiles": ["CCO"], "row_id": [1]})
    ordered = LigandSearch._order_columns(df)
    assert list(ordered.columns) == ["row_id", "smiles", "score"]


def test_unknown_columns_are_kept_at_the_end() -> None:
    """A newer tool version's extra column is preserved, not dropped."""
    df = pd.DataFrame({"future_column": ["x"], "smiles": ["CCO"]})
    ordered = LigandSearch._order_columns(df)
    assert list(ordered.columns) == ["smiles", "future_column"]


def test_every_documented_column_survives_ordering() -> None:
    """A full CSV round-trips with all columns intact."""
    df = pd.DataFrame({c: ["x"] for c in LIGAND_SEARCH_RESULTS_CSV_COLUMNS})
    ordered = LigandSearch._order_columns(df)
    assert list(ordered.columns) == list(LIGAND_SEARCH_RESULTS_CSV_COLUMNS)


# -- rehydration --------------------------------------------------------------


def _dto(**input_overrides) -> dict:
    """Build an execution DTO carrying stored ligand search inputs."""
    inputs = {
        "query": {"smiles": _QUERY_SMILES, "ligand_id": "lig-7"},
        "libraries": ["enamine_real_synthons", "onepot"],
        "fingerprint": "ECFP4",
        "threshold": 0.7,
        "limit": 300,
    }
    inputs.update(input_overrides)
    return {
        "executionId": "exec-1",
        "status": "Completed",
        "tool": _TOOL_BLOCK,
        "userInputs": inputs,
    }


def test_from_dto_restores_the_search_parameters() -> None:
    """A stored execution rehydrates into an equivalent LigandSearch."""
    search = LigandSearch.from_dto(_dto())
    assert search.query is not None
    assert search.query.smiles == _QUERY_SMILES
    assert search.query.id == "lig-7"
    assert search.libraries == ["enamine_real_synthons", "onepot"]
    assert search.fingerprint == "ECFP4"
    assert search.threshold == 0.7
    assert search.limit == 300


def test_from_dto_falls_back_to_defaults_for_absent_inputs() -> None:
    """Inputs the stored payload omits fall back to the tool's defaults."""
    search = LigandSearch.from_dto(
        {
            "executionId": "e",
            "tool": _TOOL_BLOCK,
            "userInputs": {"query": {"smiles": _QUERY_SMILES}},
        }
    )
    assert search.libraries == list(LIGAND_SEARCH_DEFAULT_LIBRARIES)
    assert search.fingerprint == LIGAND_SEARCH_DEFAULT_FINGERPRINT
    assert search.threshold == LIGAND_SEARCH_DEFAULT_THRESHOLD
    assert search.limit == LIGAND_SEARCH_DEFAULT_LIMIT


@pytest.mark.parametrize(
    "user_inputs",
    [
        {"query": {"molblock": "\n  mock\n\n  0  0  0  0  0  0\nM  END\n"}},
        {"self_test": True},
        {"query": {}},
    ],
)
def test_from_dto_without_query_smiles_rehydrates_without_a_query(
    user_inputs: dict,
) -> None:
    """An execution that stored no query SMILES is still rehydrated."""
    search = LigandSearch.from_dto(
        {"executionId": "e", "tool": _TOOL_BLOCK, "userInputs": user_inputs}
    )
    assert search.query is None
    assert search.id == "e"
    assert "LigandSearch" in repr(search)


def test_a_rehydrated_search_with_no_query_cannot_be_rerun() -> None:
    """Re-submitting needs a query, so it fails before any request."""
    search = LigandSearch.from_dto(
        {"executionId": "e", "tool": _TOOL_BLOCK, "userInputs": {"self_test": True}}
    )
    with pytest.raises(ValueError, match="requires a query ligand"):
        search._make_payload()


def test_from_dto_reads_legacy_inputs_key() -> None:
    """Older payloads stored inputs under ``inputs``."""
    search = LigandSearch.from_dto(
        {
            "executionId": "e",
            "tool": _TOOL_BLOCK,
            "inputs": {"query": {"smiles": _QUERY_SMILES}},
        }
    )
    assert search.query is not None
    assert search.query.smiles == _QUERY_SMILES


def test_from_dto_leaves_result_metadata_unset() -> None:
    """Rehydration does not invent result metadata it has not read."""
    search = LigandSearch.from_dto(_dto())
    assert search.cap_hit is None
    assert search.row_count is None
    assert search.results_csv_path is None


@pytest.mark.parametrize(
    ("overrides", "attribute", "default"),
    [
        ({"threshold": None}, "threshold", LIGAND_SEARCH_DEFAULT_THRESHOLD),
        ({"threshold": "abc"}, "threshold", LIGAND_SEARCH_DEFAULT_THRESHOLD),
        ({"threshold": [0.5]}, "threshold", LIGAND_SEARCH_DEFAULT_THRESHOLD),
        ({"limit": None}, "limit", LIGAND_SEARCH_DEFAULT_LIMIT),
        ({"limit": "x"}, "limit", LIGAND_SEARCH_DEFAULT_LIMIT),
        ({"limit": float("inf")}, "limit", LIGAND_SEARCH_DEFAULT_LIMIT),
        ({"fingerprint": None}, "fingerprint", LIGAND_SEARCH_DEFAULT_FINGERPRINT),
        ({"libraries": "onepot"}, "libraries", list(LIGAND_SEARCH_DEFAULT_LIBRARIES)),
        (
            {"libraries": {"onepot": 1}},
            "libraries",
            list(LIGAND_SEARCH_DEFAULT_LIBRARIES),
        ),
        ({"libraries": []}, "libraries", list(LIGAND_SEARCH_DEFAULT_LIBRARIES)),
        ({"libraries": None}, "libraries", list(LIGAND_SEARCH_DEFAULT_LIBRARIES)),
    ],
    ids=[
        "threshold-none",
        "threshold-str",
        "threshold-list",
        "limit-none",
        "limit-str",
        "limit-inf",
        "fingerprint-none",
        "libraries-str",
        "libraries-dict",
        "libraries-empty",
        "libraries-none",
    ],
)
def test_from_dto_reads_a_stored_input_it_cannot_convert_as_absent(
    overrides: dict, attribute: str, default: object
) -> None:
    """A stored input that cannot be read as its type takes its default.

    That is a ``threshold`` or ``limit`` that cannot be converted to a number,
    and ``libraries`` that is not a non-empty list. Rehydration is meant to
    survive any stored record, so list() can return the rest. The other stored
    inputs are still restored.
    """
    search = LigandSearch.from_dto(_dto(**overrides))
    intact = LigandSearch.from_dto(_dto())

    assert getattr(search, attribute) == default
    for other in ("libraries", "fingerprint", "threshold", "limit"):
        if other != attribute:
            assert getattr(search, other) == getattr(intact, other)
    assert search.query is not None
    assert search.query.smiles == _QUERY_SMILES


@pytest.mark.parametrize(
    ("overrides", "attribute", "expected"),
    [
        ({"threshold": "0.5"}, "threshold", 0.5),
        ({"threshold": True}, "threshold", 1.0),
        ({"limit": "12"}, "limit", 12),
        ({"limit": 1.9}, "limit", 1),
        ({"fingerprint": 5}, "fingerprint", "5"),
    ],
    ids=[
        "threshold-numeric-str",
        "threshold-bool",
        "limit-numeric-str",
        "limit-float",
        "fingerprint-int",
    ],
)
def test_from_dto_converts_a_stored_input_that_is_not_the_expected_type(
    overrides: dict, attribute: str, expected: object
) -> None:
    """A stored input that can be converted is kept, in converted form.

    ``from_dto`` is a record of what ran, not a validation: only a value that
    cannot be converted falls back to the default (see the test above).
    Re-running the instance validates the converted value again.
    """
    search = LigandSearch.from_dto(_dto(**overrides))
    assert getattr(search, attribute) == expected


@pytest.mark.parametrize(
    "user_inputs",
    ["oops", ["x"], 5, {"query": "CCO"}, {"query": ["CCO"]}, {"query": None}],
    ids=["str", "list", "int", "query-str", "query-list", "query-none"],
)
def test_from_dto_with_malformed_stored_inputs_rehydrates_without_a_query(
    user_inputs: object,
) -> None:
    """Inputs that are not the expected objects leave an inspectable record."""
    search = LigandSearch.from_dto(
        {"executionId": "e", "tool": _TOOL_BLOCK, "userInputs": user_inputs}
    )
    assert search.query is None
    assert search.id == "e"
    assert search.libraries == list(LIGAND_SEARCH_DEFAULT_LIBRARIES)
    assert search.fingerprint == LIGAND_SEARCH_DEFAULT_FINGERPRINT
    assert search.threshold == LIGAND_SEARCH_DEFAULT_THRESHOLD
    assert search.limit == LIGAND_SEARCH_DEFAULT_LIMIT


def test_from_dto_falls_back_to_legacy_inputs_when_user_inputs_is_not_an_object() -> (
    None
):
    """A junk ``userInputs`` does not hide a usable legacy ``inputs``."""
    search = LigandSearch.from_dto(
        {
            "executionId": "e",
            "tool": _TOOL_BLOCK,
            "userInputs": "oops",
            "inputs": {"query": {"smiles": _QUERY_SMILES}, "limit": 25},
        }
    )
    assert search.query is not None
    assert search.query.smiles == _QUERY_SMILES
    assert search.limit == 25


def test_from_dto_prefers_user_inputs_and_skips_an_empty_one() -> None:
    """``userInputs`` is read first; an empty one falls back to ``inputs``."""
    stored = {"query": {"smiles": _QUERY_SMILES}}

    both = LigandSearch.from_dto(
        {
            "executionId": "e",
            "tool": _TOOL_BLOCK,
            "userInputs": {**stored, "limit": 25},
            "inputs": {**stored, "limit": 50},
        }
    )
    assert both.limit == 25

    empty_user_inputs = LigandSearch.from_dto(
        {
            "executionId": "e",
            "tool": _TOOL_BLOCK,
            "userInputs": {},
            "inputs": {**stored, "limit": 50},
        }
    )
    assert empty_user_inputs.limit == 50


def test_every_lazily_imported_name_is_in_all() -> None:
    """A name served by ``__getattr__`` must also be in ``__all__``.

    Tests that iterate ``__all__`` (tab completion and ``import *`` use it too)
    silently skip a tool whose entry is missing, and nothing else fails,
    because the lazy import keeps working.
    """
    from deeporigin import drug_discovery

    assert set(drug_discovery._LAZY_IMPORTS) <= set(drug_discovery.__all__)
    assert "LigandSearch" in drug_discovery.__all__


def test_repr_names_the_libraries() -> None:
    """repr is useful in a notebook without being noisy."""
    text = repr(LigandSearch(query=_query(ligand_id="lig-7")))
    assert "LigandSearch" in text
    assert "enamine_real_synthons" in text
    assert "lig-7" in text
    assert " id=" not in text, "a search that was never submitted has no execution id"
    assert "status=" not in text


# -- what is sent, and how run() waits (recording client) ---------------------


class _RecordingExecutions:
    """Executions API double that records what the SDK sends it."""

    def __init__(self, *, created: dict, finished: dict | None = None) -> None:
        self.created = created
        self.finished = finished or created
        self.create_calls: list[dict] = []
        self.wait_calls: list[dict] = []

    def create(self, *, tool_key: str, tool_version: str, data: dict) -> dict:
        self.create_calls.append(
            {"tool_key": tool_key, "tool_version": tool_version, "data": data}
        )
        return self.created

    def wait(self, executions: str, *, poll_interval: float, timeout) -> list[dict]:
        self.wait_calls.append({"poll_interval": poll_interval, "timeout": timeout})
        return [self.finished]

    def get(self, execution_id: str) -> dict:
        return self.finished


class _CsvFiles:
    """Files API double that writes a one-row results CSV."""

    def download(self, *, remote_path: str, local_path: str) -> str:
        Path(local_path).write_text("row_id,smiles,score\n1,CCO,0.9\n")
        return local_path


class _RecordingClient:
    """Platform client double backed by :class:`_RecordingExecutions`."""

    project_id = "p"

    def __init__(self, executions: _RecordingExecutions) -> None:
        self.executions = executions
        self.files = _CsvFiles()


def _search(client: _RecordingClient, **kwargs) -> LigandSearch:
    """Build a search that talks to ``client`` (the constructor takes a real one)."""
    search = LigandSearch(query=_query(), **kwargs)
    search.client = client  # ty:ignore[invalid-assignment]
    return search


def _completed_dto() -> dict:
    """A finished execution that carries its results summary."""
    return {**_dto(), "jobOutputs": _summary()}


def _recording_client(
    *, created: dict | None = None, finished: dict | None = None
) -> _RecordingClient:
    """Build a client double; both responses default to a finished execution."""
    return _RecordingClient(
        _RecordingExecutions(
            created=created or _completed_dto(),
            finished=finished,
        )
    )


def test_run_asks_for_a_blocking_create() -> None:
    """run() posts sync=true; the platform decides whether it returns at once."""
    client = _recording_client()
    _search(client).run()
    assert client.executions.create_calls[0]["data"]["sync"] is True


def test_start_asks_for_a_persisted_create_without_a_spend_cap() -> None:
    """start() posts sync=false and sets no spend cap unless asked."""
    client = _recording_client()
    _search(client).start()
    data = client.executions.create_calls[0]["data"]
    assert data["sync"] is False
    assert "approveAmount" not in data


def test_start_forwards_the_spend_cap() -> None:
    """start(approve_amount=N) reaches the platform as approveAmount."""
    client = _recording_client()
    _search(client).start(approve_amount=25)
    assert client.executions.create_calls[0]["data"]["approveAmount"] == 25


@pytest.mark.parametrize("amount", [-1, -50, -0.01])
def test_start_quote_is_refused_before_anything_is_submitted(amount: float) -> None:
    """Ligand search has no quote step, so a quote request fails fast.

    The platform runs a ligand search as soon as it is submitted, so a quote
    request cannot be honoured. Refusing keeps ``start(quote=True)`` from
    silently running the search.
    """
    client = _recording_client()
    search = _search(client)
    with pytest.raises(ValueError, match="no quote"):
        search.start(approve_amount=amount)
    assert client.executions.create_calls == []
    assert search.status is None


def test_start_quote_shorthand_is_refused_too() -> None:
    """``quote=True`` is the same request as ``approve_amount=-1``."""
    client = _recording_client()
    with pytest.raises(ValueError, match="no quote"):
        _search(client).start(quote=True)
    assert client.executions.create_calls == []


def test_the_tool_version_argument_is_what_gets_posted() -> None:
    """A pinned tool_version reaches the create call, and the default is the SDK's."""
    pinned = _recording_client()
    _search(pinned, tool_version="2").start()
    assert pinned.executions.create_calls[0]["tool_version"] == "2"
    assert pinned.executions.create_calls[0]["tool_key"] == "deeporigin.ligand-search"

    default = _recording_client()
    _search(default).start()
    assert default.executions.create_calls[0]["tool_version"] == "3"


def test_run_defaults_are_a_fifteen_minute_wait_polled_every_five_seconds() -> None:
    """The documented wait defaults are what run() is declared with."""
    params = inspect.signature(LigandSearch.run).parameters
    assert params["timeout"].default == 900.0
    assert params["poll_interval"].default == 5.0


def test_run_waits_with_the_default_timeout_and_poll_interval() -> None:
    """A queued run waits with the defaults, not with no timeout."""
    running = {**_dto(), "status": "Running"}
    client = _recording_client(created=running, finished=_completed_dto())
    _search(client).run()
    assert client.executions.wait_calls == [{"poll_interval": 5.0, "timeout": 900.0}]


def test_run_forwards_its_timeout_and_poll_interval_to_the_wait() -> None:
    """The caller's timeout and poll interval, ints included, reach the wait."""
    running = {**_dto(), "status": "Running"}
    client = _recording_client(created=running, finished=_completed_dto())
    _search(client).run(timeout=600, poll_interval=1)
    (call,) = client.executions.wait_calls
    assert call == {"poll_interval": 1.0, "timeout": 600.0}
    assert isinstance(call["poll_interval"], float)
    assert isinstance(call["timeout"], float)


def test_run_can_wait_without_a_timeout() -> None:
    """timeout=None waits indefinitely."""
    running = {**_dto(), "status": "Running"}
    client = _recording_client(created=running, finished=_completed_dto())
    _search(client).run(timeout=None)
    assert client.executions.wait_calls[0]["timeout"] is None


@pytest.mark.parametrize("poll_interval", [0, 0.0, -1, -0.5])
def test_run_rejects_a_non_positive_poll_interval_before_submitting(
    poll_interval: float,
) -> None:
    """A bad poll interval raises before any execution is created."""
    running = {**_dto(), "status": "Running"}
    client = _recording_client(created=running, finished=_completed_dto())
    with pytest.raises(ValueError, match="poll_interval"):
        _search(client).run(poll_interval=poll_interval)
    assert client.executions.create_calls == []
    assert client.executions.wait_calls == []


@pytest.mark.parametrize("timeout", [0, 0.0, -1, -0.5])
def test_run_rejects_a_non_positive_timeout_before_submitting(
    timeout: float,
) -> None:
    """A bad timeout raises before any execution is created."""
    running = {**_dto(), "status": "Running"}
    client = _recording_client(created=running, finished=_completed_dto())
    with pytest.raises(ValueError, match="timeout"):
        _search(client).run(timeout=timeout)
    assert client.executions.create_calls == []
    assert client.executions.wait_calls == []


@pytest.mark.parametrize(
    "poll_interval",
    [math.nan, math.inf, True, False, 86400.5, 1e10, 1e300, sys.maxsize],
    ids=[
        "nan",
        "inf",
        "true",
        "false",
        "just-over-a-day",
        "1e10",
        "1e300",
        "maxsize",
    ],
)
def test_run_rejects_a_nan_infinite_huge_or_boolean_poll_interval_before_submitting(
    poll_interval: float,
) -> None:
    """A poll interval that is not a usable positive number raises up front.

    ``NaN`` passes a ``<= 0`` check, and a finite value of about 9.2e9 seconds
    or more passes a finite check, but both fail in ``time.sleep`` after the
    execution has been submitted and leave it running. They are refused before
    anything is created, and the message names the bound.
    """
    running = {**_dto(), "status": "Running"}
    client = _recording_client(created=running, finished=_completed_dto())
    with pytest.raises(ValueError, match="poll_interval.*86400"):
        _search(client).run(poll_interval=poll_interval)
    assert client.executions.create_calls == []
    assert client.executions.wait_calls == []


@pytest.mark.parametrize("poll_interval", [86400, 86400.0, 0.001])
def test_run_accepts_a_poll_interval_up_to_a_day(poll_interval: float) -> None:
    """The bound is inclusive and does not reject a small interval."""
    running = {**_dto(), "status": "Running"}
    client = _recording_client(created=running, finished=_completed_dto())
    _search(client).run(poll_interval=poll_interval)
    assert client.executions.wait_calls[0]["poll_interval"] == poll_interval


@pytest.mark.parametrize("timeout", [math.nan, True, False])
def test_run_rejects_a_nan_or_boolean_timeout_before_submitting(
    timeout: float,
) -> None:
    """A timeout that is not a real positive number raises up front.

    With ``NaN`` the wait never sees its deadline pass, so ``run()`` would block
    for as long as the search takes instead of timing out.
    """
    running = {**_dto(), "status": "Running"}
    client = _recording_client(created=running, finished=_completed_dto())
    with pytest.raises(ValueError, match="timeout"):
        _search(client).run(timeout=timeout)
    assert client.executions.create_calls == []
    assert client.executions.wait_calls == []


def test_run_still_accepts_an_infinite_timeout() -> None:
    """``inf`` is a valid way to say no limit and keeps working."""
    running = {**_dto(), "status": "Running"}
    client = _recording_client(created=running, finished=_completed_dto())
    _search(client).run(timeout=math.inf)
    assert client.executions.wait_calls[0]["timeout"] == math.inf


def test_run_validation_does_not_depend_on_the_route() -> None:
    """An execution that finishes within the create call is validated too."""
    client = _recording_client()
    with pytest.raises(ValueError, match="poll_interval"):
        _search(client).run(poll_interval=0)
    assert client.executions.create_calls == []


# -- platform restrictions and failure reasons -------------------------------


def _restricted_dto(status: str) -> dict:
    """An execution the platform stopped under a usage limit."""
    return {
        **_dto(),
        "status": status,
        "statusReason": {"code": _RESTRICTION_CODE, "message": "Search limit reached."},
    }


@pytest.mark.parametrize("status", ["Failed", "InsufficientFunds"])
def test_get_results_raises_a_platform_restriction_for_a_restricted_run(
    status: str,
) -> None:
    """A licensing or billing stop is reported as a restriction, not a generic failure."""
    dto = _restricted_dto(status)
    search = LigandSearch.from_dto(dto, client=_recording_client())  # ty:ignore[invalid-argument-type]
    with pytest.raises(PlatformRestrictionError, match="Search limit reached"):
        search.get_results(dto)


@pytest.mark.parametrize("status", ["Failed", "InsufficientFunds"])
def test_run_raises_a_platform_restriction_for_a_restricted_create(
    status: str,
) -> None:
    """run() surfaces a restriction the create call already reports."""
    client = _recording_client(created=_restricted_dto(status))
    with pytest.raises(PlatformRestrictionError):
        _search(client).run()


def test_a_structured_status_reason_reports_its_message() -> None:
    """The reason's message is shown, not the dict it arrived in."""
    dto = {
        **_dto(),
        "status": "Failed",
        "statusReason": {"message": "index volume unavailable", "code": "X.Y"},
    }
    search = LigandSearch.from_dto(dto, client=_recording_client())  # ty:ignore[invalid-argument-type]
    with pytest.raises(DeepOriginException) as caught:
        search.get_results(dto)
    assert not isinstance(caught.value, PlatformRestrictionError)
    assert "index volume unavailable" in str(caught.value)
    assert "{" not in str(caught.value)


def test_the_unfinished_message_names_the_search_when_the_payload_has_no_id() -> None:
    """A payload with a status only is read as this search's own, so the error still says which one."""
    search = LigandSearch.from_dto(_dto())
    assert search.id == "exec-1"

    with pytest.raises(DeepOriginException, match="exec-1") as caught:
        search.get_results({"status": "Running"})

    assert "Running" in str(caught.value)


def test_the_unfinished_message_points_at_wait_first() -> None:
    """The unfinished-run error names the call that works in a script."""
    dto = {**_dto(), "status": "Running"}
    search = LigandSearch.from_dto(dto, client=_recording_client())  # ty:ignore[invalid-argument-type]
    with pytest.raises(DeepOriginException) as caught:
        search.get_results(dto)
    message = str(caught.value)
    assert message.index("wait()") < message.index("watch(")
    assert "await" in message


def test_the_module_example_waits_before_reading_results() -> None:
    """The asynchronous example in the module docstring does not read too early."""
    from deeporigin.drug_discovery import ligand_search

    doc = ligand_search.__doc__ or ""
    example = doc[doc.index("# Asynchronous") :]
    example = example[: example.index("\n\n")]
    lines = [line.strip() for line in example.splitlines()]
    assert "search.watch()" not in lines
    assert (
        lines.index("search.start()")
        < lines.index("search.wait()")
        < lines.index("hits = search.get_results()")
    )


def _constant_doc(module: object, name: str) -> str:
    """Return the string literal that documents the module constant ``name``."""
    nodes = ast.parse(inspect.getsource(module)).body  # ty:ignore[invalid-argument-type]
    for node, following in zip(nodes, nodes[1:], strict=False):
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == name
            and isinstance(following, ast.Expr)
            and isinstance(following.value, ast.Constant)
        ):
            return str(following.value.value)
    raise AssertionError(f"{name} has no docstring literal")


def test_the_query_docs_say_the_id_is_sent_not_echoed_in_the_results() -> None:
    """The query ``id`` goes out as ``ligand_id``; no results column carries it."""
    from deeporigin.utils.constants import LIGAND_SEARCH_RESULTS_CSV_COLUMNS

    doc = inspect.getdoc(LigandSearch) or ""
    attribute = " ".join(doc[doc.index("query:") : doc.index("libraries:")].split())

    assert "echoed" not in attribute
    assert "query_ligand_id" not in attribute
    assert "sent as the query's ``ligand_id``" in attribute
    # The claims above only hold if the results really have no such column.
    assert "query_ligand_id" not in LIGAND_SEARCH_RESULTS_CSV_COLUMNS
    sent = LigandSearch(query=_query(ligand_id="lig-xyz"))._make_payload()
    assert sent["inputs"]["query"]["ligand_id"] == "lig-xyz"


def test_the_real_library_docs_do_not_describe_how_the_query_is_cut() -> None:
    """Only ``MCS`` cuts the query; the docs claim neither method nor a mechanism.

    ``ECFP4`` assembles products without cutting, so a description of cutting at
    breakable bonds, or of reconstructing from synthons, is true of one
    ``fingerprint`` only.
    """
    from deeporigin.drug_discovery import ligand_search
    from deeporigin.utils import constants

    docs = {
        "module": ligand_search.__doc__ or "",
        "constant": _constant_doc(constants, "LIGAND_SEARCH_LIBRARIES"),
    }
    for where, doc in docs.items():
        text = " ".join(doc.split()).lower()
        assert "enamine_real_synthons" in text, where
        for phrase in ("breakable", "cutting", "reconstruct"):
            assert phrase not in text, (where, phrase)


# -- rehydrating unparseable stored SMILES -----------------------------------


def test_from_dto_with_an_unparseable_stored_smiles_rehydrates_without_a_query() -> (
    None
):
    """A stored SMILES RDKit cannot read does not stop the run being inspected."""
    dto = _dto(query={"smiles": "C1CC", "ligand_id": "lig-7"})
    search = LigandSearch.from_dto(dto, client=_recording_client())  # ty:ignore[invalid-argument-type]
    assert search.query is None
    assert search.id == "exec-1"
    assert search.libraries == ["enamine_real_synthons", "onepot"]
    assert search.limit == 300


# -- queued route: result rows that have not been ingested yet ----------------


class _IngestionExecutions:
    """Executions double for a queued search whose ingestion wait can misbehave."""

    def __init__(self, *, ingestion: object) -> None:
        self.ingestion = ingestion

    def get(self, execution_id: str) -> dict:
        return {**_dto(), "status": "Completed"}

    def wait_for_ingestion(self, execution_id: str, *, timeout: float) -> dict:
        if isinstance(self.ingestion, Exception):
            raise self.ingestion
        return self.ingestion  # ty:ignore[invalid-return-type]


class _Results:
    """Results double returning a fixed list of result rows."""

    def __init__(self, rows: list[dict]) -> None:
        self.rows = rows

    def get(self, **kwargs) -> dict:
        return {"data": self.rows}


class _QueuedClient:
    project_id = "p"

    def __init__(self, *, ingestion: object, rows: list[dict]) -> None:
        self.executions = _IngestionExecutions(ingestion=ingestion)
        self.results = _Results(rows)
        self.files = _CsvFiles()


def _queued_search(*, ingestion: object, rows: list[dict]) -> LigandSearch:
    client = _QueuedClient(ingestion=ingestion, rows=rows)
    return LigandSearch.from_dto(_dto(), client=client)  # ty:ignore[invalid-argument-type]


@pytest.mark.parametrize(
    "ingestion",
    [
        TimeoutError("slow"),
        DeepOriginException(title="Stream refused", message="gateway said no"),
    ],
    ids=["timeout", "wait-failed"],
)
def test_unconfirmed_ingestion_with_no_row_does_not_claim_nothing_was_published(
    ingestion: object,
) -> None:
    """If ingestion was not confirmed, say results may not be there yet."""
    search = _queued_search(ingestion=ingestion, rows=[])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(DeepOriginException) as caught:
            search.get_results()

    message = str(caught.value)
    assert "no results file" not in message
    assert "ingest" in message
    assert "get_results()" in message
    # An unconfirmed wait is worth repeating; the terminal wording is not used.
    assert "again in a moment" in message, "an unconfirmed ingestion invites a retry"
    assert "will not change" not in message, "and is not reported as failed"


def test_confirmed_ingestion_with_no_row_says_no_results_file() -> None:
    """Once ingestion finished, a missing row means nothing was published."""
    search = _queued_search(ingestion={"status": "Completed"}, rows=[])

    with pytest.raises(DeepOriginException, match="published no results file"):
        search.get_results()


def test_unconfirmed_ingestion_still_reads_a_row_that_is_already_there() -> None:
    """A timed-out wait only warns; a row that exists is still used."""
    search = _queued_search(
        ingestion=TimeoutError("slow"), rows=[{"data": _result_row()}]
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df = search.get_results()

    assert len(df) == 1


# -- parameter docs agree with what the tool does -----------------------------


_ONEPOT_EXEMPT = re.compile(
    r"\bnot (applied|filtered)\b|\bnever (applied|filtered)\b|\bunaffected\b",
    re.IGNORECASE,
)


def _says_onepot_is_not_filtered(section: str) -> bool:
    """Return True if every sentence naming onepot says the threshold skips it."""
    text = re.sub(r"\s+", " ", section.replace("`", ""))
    sentences = [s for s in re.split(r"(?<=[.;])\s+", text) if "onepot" in s]
    return bool(sentences) and all(_ONEPOT_EXEMPT.search(s) for s in sentences)


def _threshold_section(text: str, *, until: str | None) -> str:
    """Return the part of ``text`` that documents the threshold."""
    if until is None:
        return text
    start = text.index("threshold:")
    return text[start : text.index(f"{until}:", start)]


@pytest.mark.parametrize(
    ("section", "expected"),
    [
        ("Not applied to ``onepot`` hits.", True),
        ("Applies to real only; onepot hits are not filtered by it.", True),
        ("Applies to onepot hits too.", False),
        ("onepot hits are filtered by it.", False),
        ("Not applied to onepot hits. It is applied to onepot hits as well.", False),
        ("Minimum score for real hits.", False),
    ],
)
def test_the_threshold_docs_checker_tells_the_claim_from_its_opposite(
    section: str, expected: bool
) -> None:
    """The checker accepts the exemption and rejects its opposite."""
    assert _says_onepot_is_not_filtered(section) is expected


def test_threshold_docs_say_it_does_not_filter_onepot() -> None:
    """The tool does not apply the threshold to onepot; each doc must say so."""
    docs = {
        "property": (inspect.getdoc(LigandSearch.threshold), None),
        "init": (inspect.getdoc(LigandSearch.__init__), "limit"),
        "class": (inspect.getdoc(LigandSearch), "limit"),
    }
    for where, (text, until) in docs.items():
        section = _threshold_section(text, until=until)
        assert _says_onepot_is_not_filtered(section), (where, section)


def test_a_threshold_is_forwarded_unchanged_alongside_onepot() -> None:
    """The SDK does not drop the threshold for onepot; the tool decides."""
    search = LigandSearch(
        query=_query(), libraries=["onepot", "enamine_real_synthons"], threshold=0.7
    )
    assert search._make_payload()["inputs"]["threshold"] == 0.7


# -- large results ------------------------------------------------------------


class _TailTextFiles:
    """Files API double for a large CSV whose text columns only fill in late.

    Rows are numeric-looking until the final ones. pandas' default chunked
    parsing infers each column's type per chunk, so such a file warns and mixes
    types unless it is read in one pass.
    """

    columns = 21
    rows = 60_000
    text_from = 59_900

    def download(self, *, remote_path: str, local_path: str) -> str:
        header = ",".join(f"c{i}" for i in range(self.columns))
        lines = [header]
        for row in range(self.rows):
            late = row >= self.text_from
            cells = [str(row)] * (self.columns - 2)
            cells.append("rule-a" if late else "")
            cells.append("high" if late else str(row))
            lines.append(",".join(cells))
        Path(local_path).write_text("\n".join(lines) + "\n")
        return local_path


def test_get_results_reads_a_large_csv_in_one_pass() -> None:
    """Past the chunk size a late-filled column does not warn or mix types."""
    client = _recording_client()
    client.files = _TailTextFiles()  # ty:ignore[invalid-assignment]
    search = _search(client)
    search.update_from_dto(_completed_dto())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        df = search.get_results(_completed_dto())

    assert len(df) == _TailTextFiles.rows
    for column in df.columns:
        types = {type(value) for value in df[column].dropna()}
        assert len(types) == 1, f"{column} mixes {types}"


# -- get_results applies the documented column order --------------------------


class _ShuffledCsvFiles:
    """Files API double: every documented column reversed, plus two unknown ones."""

    def download(self, *, remote_path: str, local_path: str) -> str:
        columns = ["zz_new", *reversed(LIGAND_SEARCH_RESULTS_CSV_COLUMNS), "aa_new"]
        header = ",".join(columns)
        cells = ",".join(str(i) for i in range(len(columns)))
        Path(local_path).write_text(f"{header}\n{cells}\n")
        return local_path


def test_get_results_returns_the_documented_column_order() -> None:
    """get_results orders known columns and keeps unknown ones at the end."""
    client = _recording_client()
    client.files = _ShuffledCsvFiles()  # ty:ignore[invalid-assignment]
    search = _search(client)
    search.update_from_dto(_completed_dto())

    df = search.get_results(_completed_dto())

    assert list(df.columns) == [
        *LIGAND_SEARCH_RESULTS_CSV_COLUMNS,
        "zz_new",
        "aa_new",
    ]


# -- queued route: which result row names the CSV -----------------------------


class _RecordingResults(_Results):
    """Results double that also records how it was queried."""

    def __init__(self, rows: list[dict]) -> None:
        super().__init__(rows)
        self.calls: list[dict] = []

    def get(self, **kwargs) -> dict:
        self.calls.append(kwargs)
        return super().get(**kwargs)


def test_the_queued_route_takes_the_first_row_that_names_a_csv() -> None:
    """Leading rows that name no CSV, or are malformed, are skipped."""
    rows = [
        "not a record",
        {"data": None},
        {"data": "not a dict"},
        {"data": {"search_mode": "MCS"}},
        {"data": _result_row(csv_file_path="tool-runs/wanted.csv", row_count=3)},
        {"data": _result_row(csv_file_path="tool-runs/later.csv", row_count=9)},
    ]
    search = _queued_search(ingestion={"status": "Completed"}, rows=rows)
    results = _RecordingResults(rows)
    search.client.results = results  # ty:ignore[invalid-assignment]

    search.get_results()

    assert search.results_csv_path == "tool-runs/wanted.csv"
    assert search.row_count == 3
    assert len(results.calls) == 1
    assert results.calls[0]["limit"] == LIGAND_SEARCH_RESULT_ROWS_LIMIT


def test_the_queued_route_with_no_row_naming_a_csv_says_none_was_published() -> None:
    """Rows that name no CSV leave the pointer unset."""
    rows = [{"data": {"search_mode": "MCS"}}, {"data": None}]
    search = _queued_search(ingestion={"status": "Completed"}, rows=rows)

    with pytest.raises(DeepOriginException, match="published no results file"):
        search.get_results()


# -- run() refuses to submit a second execution over a live one ---------------


@pytest.mark.parametrize("status", ["Created", "Queued", "Running"])
def test_run_refuses_to_resubmit_over_a_live_execution(status: str) -> None:
    """A search that is still going is never submitted a second time."""
    client = _recording_client()
    search = _search(client)
    search.update_from_dto({**_dto(), "status": status})

    with pytest.raises(ValueError, match="already"):
        search.run()

    assert client.executions.create_calls == []
    assert search.id == "exec-1"


def test_the_resubmission_refusal_points_at_the_live_execution() -> None:
    """The refusal names the execution and says what to call instead."""
    client = _recording_client()
    search = _search(client)
    search.update_from_dto({**_dto(), "status": "Running"})

    with pytest.raises(ValueError) as caught:
        search.run()

    message = str(caught.value)
    assert "exec-1" in message
    assert "wait()" in message
    assert "duplicate()" in message


@pytest.mark.parametrize("status", ["Completed", "Failed", "Cancelled"])
def test_run_again_after_a_terminal_status_submits_once_more(status: str) -> None:
    """A finished search may be re-run: only a live one is refused."""
    client = _recording_client()
    search = _search(client)
    search.update_from_dto({**_dto(), "status": status})

    search.run()

    assert len(client.executions.create_calls) == 1


def test_a_duplicate_of_a_live_search_can_still_be_run() -> None:
    """The refusal is per instance: duplicate() gives a runnable copy."""
    client = _recording_client()
    search = _search(client)
    search.update_from_dto({**_dto(), "status": "Running"})

    copy = search.duplicate()
    copy.client = client  # ty:ignore[invalid-assignment]
    copy.run()

    assert len(client.executions.create_calls) == 1
    assert search.id == "exec-1"


# -- the query leaving Deep Origin is announced at submission -----------------


def test_run_warns_that_a_third_party_library_sees_the_query() -> None:
    """Submitting a onepot search says so in the session, not only in a property."""
    client = _recording_client()
    search = _search(client, libraries=["onepot"], limit=100)

    with pytest.warns(UserWarning, match="onepot"):
        search.run()


def test_start_warns_that_a_third_party_library_sees_the_query() -> None:
    """The asynchronous route announces the egress too."""
    client = _recording_client()
    search = _search(client, libraries=["onepot"], limit=100)

    with pytest.warns(UserWarning, match="onepot"):
        search.start()


def test_the_egress_warning_says_the_query_leaves_deep_origin() -> None:
    """The warning names what leaves and where it goes."""
    client = _recording_client()
    search = _search(client, libraries=["enamine_real_synthons", "onepot"])

    with pytest.warns(UserWarning) as caught:
        search.run()

    text = " ".join(str(w.message) for w in caught)
    assert "onepot" in text
    assert "enamine_real_synthons" not in text
    assert "Deep Origin" in text


def test_the_egress_warning_points_at_the_line_that_submitted_the_search() -> None:
    """The warning is attributed to the caller's own file, whichever way the search is submitted."""
    client = _recording_client()

    with pytest.warns(UserWarning, match="onepot") as caught:
        _search(client, libraries=["onepot"], limit=100).run()
        _search(client, libraries=["onepot"], limit=100).start()

    # Other warnings can come in the same call, such as one from the token library.
    egress = [w for w in caught if "outside Deep Origin" in str(w.message)]
    assert [Path(warning.filename) for warning in egress] == [Path(__file__)] * 2


def test_the_egress_warning_is_shown_once_for_each_line_that_submits_a_search() -> None:
    """Under the default filter a warning is shown once per line it points at, so a second line shows it again."""
    client = _recording_client()

    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("default")
        for _ in range(3):
            _search(client, libraries=["onepot"], limit=100).run()
        _search(client, libraries=["onepot"], limit=100).run()

    assert len([w for w in shown if "outside Deep Origin" in str(w.message)]) == 2


def test_a_search_without_a_third_party_library_does_not_warn() -> None:
    """The default search stays silent."""
    client = _recording_client()
    search = _search(client)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        search.run()


# -- get_results() only reads this execution's payload ------------------------


def test_get_results_refuses_another_executions_payload() -> None:
    """A DTO that describes a different execution is refused, not trusted."""
    client = _recording_client()
    search = _search(client)
    search.update_from_dto(_dto())
    other = {**_completed_dto(), "executionId": "exec-2"}

    with pytest.raises(ValueError, match="exec-2"):
        search.get_results(other)

    assert search.results_csv_path is None
    assert search.row_count is None


def test_get_results_accepts_this_executions_own_payload() -> None:
    """The documented shortcut still works."""
    client = _recording_client()
    search = _search(client)
    search.update_from_dto(_dto())

    df = search.get_results(_completed_dto())

    assert len(df) == 1
    assert search.row_count == 42


def test_get_results_accepts_a_payload_that_names_no_execution() -> None:
    """A payload without an executionId cannot contradict this instance."""
    client = _recording_client()
    search = _search(client)
    search.update_from_dto(_dto())
    anonymous = {k: v for k, v in _completed_dto().items() if k != "executionId"}

    assert len(search.get_results(anonymous)) == 1


# -- duplicate() leaves no trace of the source run ----------------------------


# Every instance field a source execution's payload sets, with the value the
# payload below carries, so an assertion on the copy cannot pass vacuously.
_SOURCE_RUN_FIELDS = {
    "progress": {"percent": 100},
    "app": "some-app",
    "approve_amount": 25,
    "created_at": "2026-01-02T03:04:05Z",
    "created_by": "user-7",
    "started_at": "2026-01-02T03:04:06Z",
    "completed_at": "2026-01-02T03:09:06Z",
    "session": "session-9",
}


def _populated_dto() -> dict:
    """A finished execution payload carrying every lifecycle field the SDK reads."""
    return {
        **_completed_dto(),
        "progressReport": _SOURCE_RUN_FIELDS["progress"],
        "app": _SOURCE_RUN_FIELDS["app"],
        "approveAmount": _SOURCE_RUN_FIELDS["approve_amount"],
        "createdAt": _SOURCE_RUN_FIELDS["created_at"],
        "createdBy": _SOURCE_RUN_FIELDS["created_by"],
        "startedAt": _SOURCE_RUN_FIELDS["started_at"],
        "completedAt": _SOURCE_RUN_FIELDS["completed_at"],
        "session": _SOURCE_RUN_FIELDS["session"],
    }


def test_duplicate_of_a_finished_search_has_no_execution_data() -> None:
    """Reading lifecycle fields on a copy reports no data instead of raising."""
    client = _recording_client(created=_populated_dto())
    search = _search(client)
    search.run()
    assert search.dto is not None
    assert search.runtime == 300.0

    copy = search.duplicate()

    assert copy.dto is None
    assert copy.runtime is None


@pytest.mark.parametrize("field", sorted(_SOURCE_RUN_FIELDS))
def test_duplicate_keeps_no_field_of_the_source_run(field: str) -> None:
    """Every value the source execution left on the instance is cleared on the copy."""
    client = _recording_client(created=_populated_dto())
    search = _search(client)
    search.run()
    assert getattr(search, field) == _SOURCE_RUN_FIELDS[field]

    assert getattr(search.duplicate(), field) is None


def test_duplicate_does_not_share_the_sources_watch_task() -> None:
    """A copy must not be able to cancel a watch running on the source."""
    client = _recording_client()
    search = _search(client)
    search.run()
    search._watch_task = object()  # ty:ignore[invalid-assignment]

    assert search.duplicate()._watch_task is None


# -- rehydrating a stored execution cannot raise on odd stored values ---------


def test_from_dto_keeps_only_string_libraries() -> None:
    """A stored library list of objects still rehydrates into usable strings."""
    search = LigandSearch.from_dto(_dto(libraries=[{"id": "onepot"}]))

    assert all(isinstance(name, str) for name in search.libraries)
    assert search.sends_query_to_third_party is False


@pytest.mark.parametrize(
    "libraries",
    [[{"id": "onepot"}], [["onepot"]], [1], [None]],
    ids=["dict", "list", "int", "none"],
)
def test_a_search_rehydrated_with_odd_libraries_is_refused_on_rerun(
    libraries: list,
) -> None:
    """Re-running such a record fails validation rather than raising TypeError."""
    search = LigandSearch.from_dto(_dto(libraries=libraries))

    assert search.sends_query_to_third_party is False
    with pytest.raises(ValueError, match="Unknown libraries"):
        search._make_payload()


def test_from_dto_does_not_parse_an_absurdly_long_stored_smiles(monkeypatch) -> None:
    """A stored SMILES far longer than any real molecule is read as absent.

    It is never handed to the structure parser, which is native code and can
    fail in ways Python cannot catch.
    """

    def never(*args, **kwargs):
        raise AssertionError("the stored SMILES must not reach the parser")

    monkeypatch.setattr(Ligand, "from_smiles", staticmethod(never))

    search = LigandSearch.from_dto(_dto(query={"smiles": "C" * 100_000}))

    assert search.query is None


def test_from_dto_still_parses_a_stored_smiles_at_the_length_bound(
    monkeypatch,
) -> None:
    """The bound is above any real molecule: a long but bounded SMILES is parsed."""
    seen: list[str] = []
    real = Ligand.from_smiles

    def record(value: str) -> Ligand:
        seen.append(value)
        return real(_QUERY_SMILES)

    monkeypatch.setattr(Ligand, "from_smiles", staticmethod(record))
    smiles = "C" * ligand_search._MAX_STORED_SMILES_LENGTH

    search = LigandSearch.from_dto(_dto(query={"smiles": smiles}))

    assert seen == [smiles]
    assert search.query is not None


# -- a malformed results summary is read defensively --------------------------


@pytest.mark.parametrize(
    "row_count", ["oops", None, [], {}], ids=["text", "absent", "list", "dict"]
)
def test_a_row_count_that_is_not_a_number_is_read_as_absent(row_count: object) -> None:
    """A row count the tool did not fill in correctly does not raise out of get_results."""
    pointer = LigandSearch._pointer_from_summary(
        {"results_csv": "a/b.csv", "row_count": row_count}
    )

    assert pointer is not None
    assert pointer["row_count"] is None


def test_a_row_count_sent_as_text_is_read_as_an_int() -> None:
    """A numeric string is converted, so row_count is always an int or None."""
    pointer = LigandSearch._pointer_from_summary(
        {"results_csv": "a/b.csv", "row_count": "7"}
    )

    assert pointer["row_count"] == 7
    assert type(pointer["row_count"]) is int


@pytest.mark.parametrize(
    "csv_path", [["a/b.csv"], {"path": "a/b.csv"}, 7], ids=["list", "dict", "int"]
)
def test_a_results_path_that_is_not_text_names_no_results_file(
    csv_path: object,
) -> None:
    """A non-string path is no pointer at all, rather than its repr."""
    assert LigandSearch._pointer_from_summary({"results_csv": csv_path}) is None


def test_a_null_truncated_falls_through_to_cap_hit() -> None:
    """An explicit null ``truncated`` must not mask the ``cap_hit`` beside it."""
    pointer = LigandSearch._pointer_from_summary(
        {"csv_file_path": "a/b.csv", "truncated": None, "cap_hit": True}
    )

    assert pointer["cap_hit"] is True


def test_truncated_still_wins_when_it_is_set() -> None:
    """The create-call summary field is still preferred when it carries a value."""
    pointer = LigandSearch._pointer_from_summary(
        {"results_csv": "a/b.csv", "truncated": True, "cap_hit": False}
    )

    assert pointer["cap_hit"] is True


# -- an ingestion that ended without success is terminal, not retryable -------


def test_a_failed_ingestion_is_not_reported_as_try_again_later() -> None:
    """Retrying would return the same error forever, so do not invite it."""
    search = _queued_search(ingestion={"status": "Failed"}, rows=[])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(DeepOriginException) as caught:
            search.get_results()

    message = str(caught.value)
    assert "again in a moment" not in message
    assert "exec-1" in message
    assert "ingest" in message
    assert "no results file" not in message


def test_a_failed_ingestion_that_still_published_a_row_is_read() -> None:
    """A row that is there is used, whatever the ingestion status said."""
    search = _queued_search(
        ingestion={"status": "Failed"}, rows=[{"data": _result_row()}]
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df = search.get_results()

    assert len(df) == 1


# -- run() waits only when it has to ------------------------------------------


def test_run_does_not_wait_when_the_create_already_finished() -> None:
    """A search that returns in the create call costs no extra poll."""
    client = _recording_client()

    _search(client).run()

    assert client.executions.wait_calls == []


def test_run_falls_back_to_the_create_payload_when_the_wait_returns_nothing() -> None:
    """A wait that reports no payload must not lose the one the create returned.

    Without the fallback the run hands the results step nothing, and it fetches
    the execution again to learn what the create call had already said.
    """

    class _EmptyWait(_RecordingExecutions):
        """Executions double whose wait returns no payload, and that counts gets."""

        def __init__(self, *, created: dict, finished: dict | None = None) -> None:
            super().__init__(created=created, finished=finished)
            self.get_calls: list[str] = []

        def wait(self, executions: str, *, poll_interval: float, timeout) -> list[dict]:
            self.wait_calls.append({"poll_interval": poll_interval, "timeout": timeout})
            return []

        def get(self, execution_id: str) -> dict:
            self.get_calls.append(execution_id)
            return self.finished

    created = {**_completed_dto(), "status": "Running"}
    client = _RecordingClient(_EmptyWait(created=created))

    with pytest.raises(DeepOriginException, match="has not finished") as caught:
        _search(client).run()

    assert client.executions.wait_calls != []
    assert client.executions.get_calls == []
    assert "exec-1" in str(caught.value)


# -- a rejected input points at the tool version that accepts it --------------


class _RejectingExecutions(_RecordingExecutions):
    """Executions double whose create is refused by the platform."""

    def __init__(self, *, error: Exception) -> None:
        super().__init__(created=_completed_dto())
        self.error = error

    def create(self, *, tool_key: str, tool_version: str, data: dict) -> dict:
        self.create_calls.append(
            {"tool_key": tool_key, "tool_version": tool_version, "data": data}
        )
        raise self.error


def _rejecting(error: Exception) -> _RecordingClient:
    """Build a client double whose create raises ``error``."""
    return _RecordingClient(_RejectingExecutions(error=error))


_PLATFORM_REJECTION = "limit: 50000 is greater than the maximum of 1000"
_PLATFORM_REJECTION_DATA = {"message": _PLATFORM_REJECTION, "code": "BAD_REQUEST"}


def _bad_request() -> DeepOriginException:
    """The platform's own rejection of a limit the registered tool will not take."""
    return DeepOriginException(
        title="Bad request",
        message=_PLATFORM_REJECTION,
        http_status=400,
        response_data=_PLATFORM_REJECTION_DATA,
    )


def test_a_rejected_large_limit_names_the_version_that_accepts_it() -> None:
    """The opaque platform message is kept and the prerequisite spelled out."""
    error = _bad_request()
    client = _rejecting(error)
    search = _search(client, limit=50_000)

    with pytest.raises(DeepOriginException) as caught:
        search.run()

    message = str(caught.value)
    assert LIGAND_SEARCH_LARGE_LIMIT_MIN_VERSION in message
    assert "50000" in message
    # The platform's own words and its machine-readable evidence survive the
    # rewrite, so a caller that parsed either still can.
    assert _PLATFORM_REJECTION in caught.value.user_message
    assert caught.value.http_status == 400
    assert caught.value.response_data == _PLATFORM_REJECTION_DATA
    assert caught.value.__cause__ is error


@pytest.mark.parametrize("tool_version", ["3", "3.0.3"])
def test_the_note_on_the_version_fits_the_way_the_version_is_pinned(
    tool_version: str,
) -> None:
    """A bare major is said to resolve to the newest release; a full version is not, because nothing resolves it."""
    client = _rejecting(_bad_request())
    search = _search(client, limit=50_000)
    search.tool_version = tool_version

    with pytest.raises(DeepOriginException) as caught:
        search.run()

    message = str(caught.value)
    footer = caught.value.footer
    assert f"tool_version={tool_version!r}" in message
    assert f"ligand-search {LIGAND_SEARCH_LARGE_LIMIT_MIN_VERSION} or newer" in message
    if "." in tool_version:
        assert "resolves to" not in message
        assert "was pinned by the caller" in message
        assert f"pin ligand-search {LIGAND_SEARCH_LARGE_LIMIT_MIN_VERSION}" in footer
        assert "registered" not in footer
    else:
        assert "resolves to the newest registered release" in message
        assert "ask for the newer tool version to be registered" in footer
        assert "was pinned by the caller" not in message


def test_a_rejection_about_another_input_is_not_blamed_on_the_limit() -> None:
    """The platform refuses a name that is too long with the same status, so the limit is named as a possibility, after the platform's own words."""
    error = DeepOriginException(
        title="Bad request",
        message="name must be at most 255 characters",
        http_status=400,
        response_data={"message": "name must be at most 255 characters"},
    )
    client = _rejecting(error)
    search = _search(client, limit=50_000)

    with pytest.raises(DeepOriginException) as caught:
        search.run()

    message = str(caught.value)
    assert message.index("name must be at most 255 characters") < message.index(
        "limit=50000"
    )
    assert "which needs" not in message
    assert caught.value.footer.startswith("If the message above is about limit")
    assert "something else" in caught.value.footer
    assert caught.value.response_data == {
        "message": "name must be at most 255 characters"
    }


def test_start_names_the_version_that_accepts_a_large_limit_too() -> None:
    """The asynchronous route gives the same hint."""
    client = _rejecting(_bad_request())
    search = _search(client, limit=50_000)

    with pytest.raises(DeepOriginException) as caught:
        search.start()

    assert LIGAND_SEARCH_LARGE_LIMIT_MIN_VERSION in str(caught.value)


def test_a_rejection_of_a_limit_the_oldest_tool_takes_is_passed_through() -> None:
    """At the ceiling every registered release accepts, the hint would be wrong."""
    error = _bad_request()
    client = _rejecting(error)
    search = _search(client, limit=LIGAND_SEARCH_CAPPED_LIMIT_MAX)

    with pytest.raises(DeepOriginException) as caught:
        search.run()

    assert caught.value is error


def test_the_first_limit_above_the_old_ceiling_gets_the_hint() -> None:
    """One above that ceiling is the first value an older release refuses."""
    client = _rejecting(_bad_request())
    search = _search(client, limit=LIGAND_SEARCH_CAPPED_LIMIT_MAX + 1)

    with pytest.raises(DeepOriginException) as caught:
        search.run()

    assert LIGAND_SEARCH_LARGE_LIMIT_MIN_VERSION in str(caught.value)


def test_the_ceiling_of_a_search_on_one_capped_library_is_written_as_the_code_holds_it() -> (
    None
):
    """The page and the docstrings write the ceiling out as a number, so it has to move with the constant."""
    ceiling = f"{LIGAND_SEARCH_CAPPED_LIMIT_MAX:,}"
    page = (
        Path(__file__).resolve().parents[1]
        / "docs"
        / "dd"
        / "tools"
        / "ligand-search.md"
    )
    texts = {
        "the page": page.read_text(encoding="utf-8"),
        "the class docstring": inspect.getdoc(LigandSearch) or "",
        "the cap_hit docstring": inspect.getdoc(LigandSearch.cap_hit) or "",
    }
    flat = {where: " ".join(text.split()) for where, text in texts.items()}

    for where, text in flat.items():
        assert (
            f"more than the {ceiling} hits it can contribute to one search" in text
        ), where
    assert f"held to a lower ceiling of {ceiling}." in flat["the page"]


def test_a_restriction_is_not_rewritten_as_a_tool_version_problem() -> None:
    """A licensing or billing rejection keeps its own type and message.

    Restrictions arrive as HTTP 400, the same status a refused limit has, so
    only the type tells them apart.
    """
    error = PlatformRestrictionError(
        "This organization may not run this tool",
        action="Ask an administrator",
        http_status=400,
    )
    client = _rejecting(error)
    search = _search(client, limit=50_000)

    with pytest.raises(PlatformRestrictionError) as caught:
        search.run()

    assert caught.value is error


def test_a_server_error_is_not_rewritten_as_a_tool_version_problem() -> None:
    """Only the platform's input rejection can be about the registered version."""
    error = DeepOriginException(title="Server error", message="boom", http_status=500)
    client = _rejecting(error)
    search = _search(client, limit=50_000)

    with pytest.raises(DeepOriginException) as caught:
        search.run()

    assert caught.value is error


# -- the documented wait behaviour matches the code ---------------------------


def test_the_run_docs_describe_what_infinity_does_to_each_wait() -> None:
    """Infinity is refused for one argument and accepted for the other."""
    doc = re.sub(r"\s+", " ", LigandSearch.run.__doc__ or "").replace("`", "")
    sentences = [s for s in re.split(r"(?<=[.;])\s+", doc) if "infinity" in s]

    assert sentences
    for sentence in sentences:
        assert "poll_interval" in sentence
        assert "timeout" in sentence


def test_the_run_docs_say_reading_results_can_outlast_the_timeout() -> None:
    """The queued route can spend the ingestion wait on top of ``timeout``."""
    doc = LigandSearch.run.__doc__ or ""

    assert "ingest" in doc
    assert f"{SYNC_RUN_INGESTION_TIMEOUT_SECONDS:.0f}" in doc


def test_the_limit_docs_name_the_tool_version_a_large_limit_needs() -> None:
    """A caller reading the signature learns the prerequisite before running."""
    doc = LigandSearch.__init__.__doc__ or ""

    assert LIGAND_SEARCH_LARGE_LIMIT_MIN_VERSION in doc


def test_the_limit_docs_point_a_large_search_at_the_asynchronous_route() -> None:
    """The documented ceiling is what the tool accepts, not a promised runtime."""
    doc = re.sub(r"\s+", " ", LigandSearch.__init__.__doc__ or "").replace("`", "")
    section = doc[doc.index("limit:") : doc.index("tool_version:")]

    assert "start" in section
    assert "wait" in section


# -- the edges of the checks above -------------------------------------------------


def test_more_libraries_than_a_search_takes_are_refused_for_their_number() -> None:
    """The number is checked before duplicates, so a list of three is refused for its length."""
    with pytest.raises(ValueError, match="At most 2 libraries"):
        LigandSearch(
            query=_query(), libraries=["onepot", "enamine_real_synthons", "onepot"]
        )


def test_repr_names_the_status_once_it_is_known() -> None:
    """A search read back from the platform shows where it stands."""
    search = LigandSearch.from_dto({**_dto(), "status": "Running"})

    text = repr(search)
    assert "status='Running'" in text
    assert " id='exec-1'" in text


def test_an_answer_that_is_not_an_execution_is_read_as_a_search_that_has_not_finished() -> (
    None
):
    """Whatever the platform answers to a fetch, reading results does not fail on its shape.

    An answer that holds no execution says nothing about the search, so it is
    treated like one that has not finished.
    """

    class _Executions:
        def get(self, execution_id: str) -> None:
            return None

    class _Client:
        executions = _Executions()
        project_id = "p"

    search = LigandSearch.from_dto({**_dto(), "status": "Running"})
    search.client = _Client()  # ty:ignore[invalid-assignment]

    with pytest.raises(DeepOriginException, match="has not finished") as caught:
        search.get_results()

    assert "exec-1" in str(caught.value)
