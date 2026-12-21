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
    LIGAND_SEARCH_LIMIT_MAX,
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


def _pointer_outputs(**overrides) -> dict:
    """Build a ``jobOutputs`` dict carrying one results pointer row."""
    row = {
        "search_mode": "MCS",
        "csv_file_path": "ufa://results/abc/results.csv",
        "row_count": 42,
        "cap_hit": False,
        "libraries": "enamine_real_synthons",
    }
    row.update(overrides)
    return {"similarity_search_results": [row]}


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


@pytest.mark.parametrize("limit", [0, LIGAND_SEARCH_LIMIT_MAX + 1])
def test_limit_outside_bounds_is_rejected(limit: int) -> None:
    """The result limit is bounded by the tool's own maximum."""
    with pytest.raises(ValueError, match="limit must be between"):
        LigandSearch(query=_query(), limit=limit)


def test_limit_at_the_maximum_is_accepted() -> None:
    """The documented maximum is itself a legal limit."""
    search = LigandSearch(query=_query(), limit=LIGAND_SEARCH_LIMIT_MAX)
    assert search.limit == LIGAND_SEARCH_LIMIT_MAX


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


# -- results pointer ----------------------------------------------------------


def test_results_pointer_reads_the_single_row() -> None:
    """The tool publishes one pointer row naming the CSV."""
    search = LigandSearch(query=_query())
    pointer = search._results_pointer(_pointer_outputs())
    assert pointer["row_count"] == 42
    assert search.results_csv_path == "ufa://results/abc/results.csv"


def test_missing_results_raises() -> None:
    """An execution with no pointer row is an error, not an empty frame."""
    search = LigandSearch(query=_query())
    with pytest.raises(DeepOriginException, match="No ligand search results"):
        search._results_pointer({"similarity_search_results": []})


def test_pointer_without_csv_path_raises() -> None:
    """A pointer row that names no CSV cannot be followed."""
    search = LigandSearch(query=_query())
    outputs = _pointer_outputs()
    del outputs["similarity_search_results"][0]["csv_file_path"]
    with pytest.raises(DeepOriginException, match="No results CSV"):
        search._results_pointer(outputs)


def test_non_dict_rows_are_ignored() -> None:
    """Malformed rows do not crash the pointer read."""
    search = LigandSearch(query=_query())
    outputs = _pointer_outputs()
    outputs["similarity_search_results"].insert(0, "not-a-row")
    assert search._results_pointer(outputs)["row_count"] == 42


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


def test_from_dto_without_query_smiles_raises() -> None:
    """A payload with no query molecule cannot be rehydrated."""
    with pytest.raises(ValueError, match="no query SMILES"):
        LigandSearch.from_dto(
            {"executionId": "e", "tool": _TOOL_BLOCK, "userInputs": {"query": {}}}
        )


def test_from_dto_reads_legacy_inputs_key() -> None:
    """Older payloads stored inputs under ``inputs``."""
    search = LigandSearch.from_dto(
        {
            "executionId": "e",
            "tool": _TOOL_BLOCK,
            "inputs": {"query": {"smiles": _QUERY_SMILES}},
        }
    )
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
