"""Unit tests for LigandSearch (no platform client)."""

from __future__ import annotations

import pandas as pd
import pytest

from deeporigin.drug_discovery.ligand_search import LigandSearch
from deeporigin.drug_discovery.structures.ligand import Ligand
from deeporigin.exceptions import DeepOriginException
from deeporigin.platform.constants import TOOL_KEYS_AND_VERSIONS
from deeporigin.utils.constants import (
    LIGAND_SEARCH_DEFAULT_FINGERPRINT,
    LIGAND_SEARCH_DEFAULT_LIBRARIES,
    LIGAND_SEARCH_DEFAULT_LIMIT,
    LIGAND_SEARCH_DEFAULT_THRESHOLD,
    LIGAND_SEARCH_RESULTS_CSV_COLUMNS,
)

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

    This is the key set of the tool's own ``LigandSearchSummary`` model, which
    the platform stores verbatim as ``jobOutputs``.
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


def test_defaults_match_the_tool_defaults() -> None:
    """An unconfigured search uses the tool's own defaults."""
    search = LigandSearch(query=_query())
    assert search.libraries == list(LIGAND_SEARCH_DEFAULT_LIBRARIES)
    assert search.fingerprint == LIGAND_SEARCH_DEFAULT_FINGERPRINT
    assert search.threshold == LIGAND_SEARCH_DEFAULT_THRESHOLD
    assert search.limit == LIGAND_SEARCH_DEFAULT_LIMIT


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
    assert search._make_payload(approve_amount=-1)["approveAmount"] == -1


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


def test_repr_names_the_libraries() -> None:
    """repr is useful in a notebook without being noisy."""
    text = repr(LigandSearch(query=_query(ligand_id="lig-7")))
    assert "LigandSearch" in text
    assert "enamine_real_synthons" in text
    assert "lig-7" in text
