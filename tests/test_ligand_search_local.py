"""Local mock-server tests for :class:`~deeporigin.drug_discovery.ligand_search.LigandSearch`."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd
import pytest

from deeporigin.drug_discovery import Ligand, LigandSearch
from deeporigin.exceptions import DeepOriginException
from deeporigin.platform.constants import TOOL_KEYS_AND_VERSIONS
from deeporigin.utils.constants import LIGAND_SEARCH_RESULTS_CSV_COLUMNS
from tests.conftest import check_tool_exists
from tests.mock_server.routers.tools import (
    MOCK_LIGAND_SEARCH_FAIL_LIGAND_ID,
    MOCK_LIGAND_SEARCH_HITS_PER_LIBRARY,
    MOCK_LIGAND_SEARCH_NO_POINTER_LIGAND_ID,
)

if TYPE_CHECKING:
    from deeporigin.platform.client import DeepOriginClient

_QUERY_SMILES = "CC(=O)Nc1ccc(O)cc1"


def _assert_tool_available(client: DeepOriginClient) -> None:
    """Skip-safe check that the ligand-search tool is registered."""
    cfg = TOOL_KEYS_AND_VERSIONS["ligand_search"]
    assert check_tool_exists(client, cfg["tool_key"], cfg["tool_version"])


def _query(ligand_id: str | None = None) -> Ligand:
    """Build a query ligand, optionally with an entity id."""
    lig = Ligand.from_smiles(_QUERY_SMILES)
    if ligand_id is not None:
        lig.id = ligand_id
    return lig


# -- run() (sync) -------------------------------------------------------------


def test_ligand_search_run_returns_dataframe(client: DeepOriginClient) -> None:
    """A sync run returns the documented columns and populates result metadata."""
    _assert_tool_available(client)
    search = LigandSearch(query=_query(), client=client)

    df = search.run()

    assert isinstance(df, pd.DataFrame)
    assert not df.empty
    assert list(df.columns) == list(LIGAND_SEARCH_RESULTS_CSV_COLUMNS)
    assert search.status == "Completed"
    assert search.id is not None
    assert search.search_mode == "MCS"
    assert search.cap_hit is False
    assert search.row_count == len(df) == MOCK_LIGAND_SEARCH_HITS_PER_LIBRARY
    assert search.results_csv_path == f"tool-runs/{search.id}/results.csv"
    assert set(df["library"]) == {"enamine_real_synthons"}
    assert df["score"].is_monotonic_decreasing


def test_ligand_search_run_reports_chosen_fingerprint(
    client: DeepOriginClient,
) -> None:
    """search_mode reflects the fingerprint chosen for the REAL library."""
    _assert_tool_available(client)
    search = LigandSearch(query=_query(), fingerprint="ECFP4", client=client)

    search.run()

    assert search.search_mode == "ECFP4"


def test_ligand_search_limit_sets_cap_hit(client: DeepOriginClient) -> None:
    """A limit below the available hits truncates the CSV and sets cap_hit."""
    _assert_tool_available(client)
    search = LigandSearch(query=_query(), limit=5, client=client)

    df = search.run()

    assert len(df) == 5
    assert search.row_count == 5
    assert search.cap_hit is True


def test_ligand_search_limit_equal_to_hits_does_not_set_cap_hit(
    client: DeepOriginClient,
) -> None:
    """A limit that exactly fits every hit is not a truncation."""
    _assert_tool_available(client)
    search = LigandSearch(
        query=_query(), limit=MOCK_LIGAND_SEARCH_HITS_PER_LIBRARY, client=client
    )

    df = search.run()

    assert len(df) == MOCK_LIGAND_SEARCH_HITS_PER_LIBRARY
    assert search.cap_hit is False


def test_ligand_search_threshold_filters_hits(client: DeepOriginClient) -> None:
    """A higher threshold returns fewer hits, all at or above it."""
    _assert_tool_available(client)
    search = LigandSearch(query=_query(), threshold=0.9, client=client)

    df = search.run()

    assert 0 < len(df) < MOCK_LIGAND_SEARCH_HITS_PER_LIBRARY
    assert (df["score"] >= 0.9).all()


def test_ligand_search_respects_libraries(client: DeepOriginClient) -> None:
    """Only the requested libraries appear, and onepot alone reports ONEPOT."""
    _assert_tool_available(client)

    onepot = LigandSearch(query=_query(), libraries=["onepot"], client=client)
    df = onepot.run()
    assert set(df["library"]) == {"onepot"}
    assert onepot.search_mode == "ONEPOT"

    both = LigandSearch(
        query=_query(),
        libraries=["enamine_real_synthons", "onepot"],
        client=client,
    )
    df = both.run()
    assert set(df["library"]) == {"enamine_real_synthons", "onepot"}
    assert len(df) == 2 * MOCK_LIGAND_SEARCH_HITS_PER_LIBRARY
    assert both.search_mode == "MCS"


def test_ligand_search_limit_applies_after_merging_libraries(
    client: DeepOriginClient,
) -> None:
    """The limit is applied once across the merged, ranked hits."""
    _assert_tool_available(client)
    search = LigandSearch(
        query=_query(),
        libraries=["enamine_real_synthons", "onepot"],
        limit=10,
        client=client,
    )

    df = search.run()

    assert len(df) == 10
    assert search.cap_hit is True
    assert df["score"].is_monotonic_decreasing
    # Ranking happens across libraries: the capped result interleaves both,
    # (library 1 scores are 0.001 lower than library 0 at each rank).
    assert set(df["library"]) == {"enamine_real_synthons", "onepot"}
    assert df["score"].round(3).tolist() == [
        0.98,
        0.979,
        0.97,
        0.969,
        0.96,
        0.959,
        0.95,
        0.949,
        0.94,
        0.939,
    ]


# -- start() + wait + get_results() (async) -----------------------------------


def test_ligand_search_start_wait_get_results(client: DeepOriginClient) -> None:
    """An async search is retrievable once the execution has completed."""
    _assert_tool_available(client)
    search = LigandSearch(query=_query(), limit=7, client=client)
    assert search.cap_hit is None

    search.start()
    assert search.id is not None
    search.wait(timeout=30.0, poll_interval=0.1)
    df = search.get_results()

    assert search.status == "Completed"
    assert len(df) == 7
    assert list(df.columns) == list(LIGAND_SEARCH_RESULTS_CSV_COLUMNS)
    assert search.cap_hit is True
    assert search.row_count == 7
    assert search.search_mode == "MCS"
    assert search.results_csv_path == f"tool-runs/{search.id}/results.csv"


def test_ligand_search_get_results_before_completion_has_no_pointer(
    client: DeepOriginClient,
) -> None:
    """Results are not published while the async execution is still running."""
    _assert_tool_available(client)
    search = LigandSearch(query=_query(), client=client)
    search.start()

    with pytest.raises(DeepOriginException, match="no similarity_search_results"):
        search.get_results()


# -- download_results() -------------------------------------------------------


def test_ligand_search_download_results_writes_csv(
    client: DeepOriginClient, tmp_path: Path
) -> None:
    """download_results saves the raw CSV and populates result metadata."""
    _assert_tool_available(client)
    search = LigandSearch(query=_query(), limit=4, client=client)
    search.run()
    fresh = LigandSearch.from_id(search.id, client=client)
    assert fresh.row_count is None

    target = tmp_path / "hits.csv"
    returned = fresh.download_results(str(target))

    assert returned == str(target)
    saved = pd.read_csv(target)
    assert list(saved.columns) == list(LIGAND_SEARCH_RESULTS_CSV_COLUMNS)
    assert len(saved) == 4
    assert fresh.row_count == 4
    assert fresh.cap_hit is True
    assert fresh.search_mode == "MCS"
    assert fresh.results_csv_path == f"tool-runs/{search.id}/results.csv"


# -- failure modes ------------------------------------------------------------


def test_ligand_search_failed_execution_raises(client: DeepOriginClient) -> None:
    """A failed execution raises DeepOriginException from run()."""
    _assert_tool_available(client)
    search = LigandSearch(
        query=_query(MOCK_LIGAND_SEARCH_FAIL_LIGAND_ID), client=client
    )

    with pytest.raises(DeepOriginException, match="did not complete"):
        search.run()

    assert search.status == "Failed"
    assert search.cap_hit is None


def test_ligand_search_missing_pointer_row_raises(client: DeepOriginClient) -> None:
    """A completed execution with no pointer row raises DeepOriginException."""
    _assert_tool_available(client)
    search = LigandSearch(
        query=_query(MOCK_LIGAND_SEARCH_NO_POINTER_LIGAND_ID), client=client
    )

    with pytest.raises(DeepOriginException, match="no similarity_search_results"):
        search.run()

    assert search.status == "Completed"
    assert search.cap_hit is None


def test_ligand_search_download_results_missing_pointer_raises(
    client: DeepOriginClient, tmp_path: Path
) -> None:
    """download_results raises when the execution has no pointer row."""
    _assert_tool_available(client)
    search = LigandSearch(
        query=_query(MOCK_LIGAND_SEARCH_NO_POINTER_LIGAND_ID), client=client
    )
    with pytest.raises(DeepOriginException):
        search.run()

    with pytest.raises(DeepOriginException, match="no similarity_search_results"):
        search.download_results(str(tmp_path / "hits.csv"))


# -- rehydration --------------------------------------------------------------


def test_ligand_search_from_id_then_get_results(client: DeepOriginClient) -> None:
    """from_id restores the inputs, and get_results fetches the stored outputs."""
    _assert_tool_available(client)
    original = LigandSearch(
        query=_query("lig-123"),
        libraries=["enamine_real_synthons", "onepot"],
        fingerprint="ECFP4",
        threshold=0.5,
        limit=12,
        client=client,
    )
    original.run()

    restored = LigandSearch.from_id(original.id, client=client)

    assert restored.query.smiles == _QUERY_SMILES
    assert restored.query.id == "lig-123"
    assert restored.libraries == ["enamine_real_synthons", "onepot"]
    assert restored.fingerprint == "ECFP4"
    assert restored.threshold == 0.5
    assert restored.limit == 12
    assert restored.cap_hit is None

    df = restored.get_results()

    assert len(df) == 12
    assert restored.row_count == 12
    assert restored.cap_hit is True
    assert restored.search_mode == "ECFP4"


def test_ligand_search_from_dto_then_get_results(client: DeepOriginClient) -> None:
    """from_dto rehydrates from a DTO, and get_results reads the same hits."""
    _assert_tool_available(client)
    original = LigandSearch(query=_query(), limit=6, client=client)
    expected = original.run()

    restored = LigandSearch.from_dto(original.dto, client=client)
    df = restored.get_results(original.dto)

    assert restored.id == original.id
    pd.testing.assert_frame_equal(df, expected)
    assert restored.row_count == 6
