"""Local mock-server tests for :class:`~deeporigin.drug_discovery.ligand_search.LigandSearch`."""

from __future__ import annotations

import asyncio
from pathlib import Path
import textwrap
import threading
from typing import TYPE_CHECKING

import httpx
import pandas as pd
import pytest

from deeporigin.drug_discovery import Ligand, LigandSearch, ligand_search
from deeporigin.exceptions import DeepOriginException
from deeporigin.platform.constants import TOOL_KEYS_AND_VERSIONS
from deeporigin.utils.constants import LIGAND_SEARCH_RESULTS_CSV_COLUMNS
from tests.conftest import check_tool_exists
from tests.mock_server.faults import MockFaults
from tests.mock_server.routers.tools import (
    MOCK_LIGAND_SEARCH_FAIL_LIGAND_ID,
    MOCK_LIGAND_SEARCH_FAIL_REASON,
    MOCK_LIGAND_SEARCH_HITS_PER_LIBRARY,
    MOCK_LIGAND_SEARCH_NO_POINTER_LIGAND_ID,
    MOCK_LIGAND_SEARCH_STALL_LIGAND_ID,
)
from tests.mock_server.server import MockServer

if TYPE_CHECKING:
    from deeporigin.platform.client import DeepOriginClient

_QUERY_SMILES = "CC(=O)Nc1ccc(O)cc1"
_POLL = 0.05
"""Seconds between status checks in a blocking ``run()``; the mock finishes in 0.1."""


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


def _run_with_deadline(search: LigandSearch, *, seconds: float, **kwargs) -> None:
    """Call ``search.run(**kwargs)``, failing instead of hanging if it never returns.

    Used where a regression would leave ``run()`` waiting forever. The worker is
    a daemon thread, so a stuck call cannot keep the test process alive.
    """
    outcome: list[BaseException | None] = []

    def target() -> None:
        try:
            search.run(**kwargs)
            outcome.append(None)
        except BaseException as error:  # noqa: BLE001 - handed to the caller below
            outcome.append(error)

    worker = threading.Thread(target=target, daemon=True)
    worker.start()
    worker.join(seconds)
    assert not worker.is_alive(), f"run() did not return within {seconds}s"
    if outcome[0] is not None:
        raise outcome[0]


# -- run() --------------------------------------------------------------------


def test_ligand_search_run_returns_dataframe(client: DeepOriginClient) -> None:
    """A sync run returns the documented columns and populates result metadata."""
    _assert_tool_available(client)
    search = LigandSearch(query=_query(), client=client)

    df = search.run(poll_interval=_POLL)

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

    search.run(poll_interval=_POLL)

    assert search.search_mode == "ECFP4"


def test_ligand_search_limit_sets_cap_hit(client: DeepOriginClient) -> None:
    """A limit below the available hits truncates the CSV and sets cap_hit."""
    _assert_tool_available(client)
    search = LigandSearch(query=_query(), limit=5, client=client)

    df = search.run(poll_interval=_POLL)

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

    df = search.run(poll_interval=_POLL)

    assert len(df) == MOCK_LIGAND_SEARCH_HITS_PER_LIBRARY
    assert search.cap_hit is False


def test_ligand_search_threshold_filters_hits(client: DeepOriginClient) -> None:
    """A higher threshold returns fewer hits, all at or above it."""
    _assert_tool_available(client)
    search = LigandSearch(query=_query(), threshold=0.9, client=client)

    df = search.run(poll_interval=_POLL)

    assert 0 < len(df) < MOCK_LIGAND_SEARCH_HITS_PER_LIBRARY
    assert (df["score"] >= 0.9).all()


def test_ligand_search_threshold_does_not_filter_onepot(
    client: DeepOriginClient,
) -> None:
    """The tool applies the threshold to REAL only; onepot hits are kept."""
    _assert_tool_available(client)
    search = LigandSearch(
        query=_query(), libraries=["onepot"], threshold=1.0, client=client
    )

    df = search.run(poll_interval=_POLL)

    assert len(df) == MOCK_LIGAND_SEARCH_HITS_PER_LIBRARY
    assert (df["score"] < 1.0).all()


def test_ligand_search_threshold_still_filters_real_beside_onepot(
    client: DeepOriginClient,
) -> None:
    """With both libraries, the threshold drops REAL hits but not onepot's."""
    _assert_tool_available(client)
    search = LigandSearch(
        query=_query(),
        libraries=["enamine_real_synthons", "onepot"],
        threshold=0.95,
        client=client,
    )

    df = search.run(poll_interval=_POLL)

    by_library = df.groupby("library")["score"].agg(["count", "min"])
    assert by_library.loc["onepot", "count"] == MOCK_LIGAND_SEARCH_HITS_PER_LIBRARY
    assert (
        0
        < by_library.loc["enamine_real_synthons", "count"]
        < (MOCK_LIGAND_SEARCH_HITS_PER_LIBRARY)
    )
    assert by_library.loc["enamine_real_synthons", "min"] >= 0.95


def test_ligand_search_catalog_columns_are_blank_for_every_row(
    client: DeepOriginClient,
) -> None:
    """The tool returns no catalog id or url for either library."""
    _assert_tool_available(client)
    search = LigandSearch(
        query=_query(),
        libraries=["enamine_real_synthons", "onepot"],
        limit=100,
        client=client,
    )

    df = search.run(poll_interval=_POLL)

    assert set(df["library"]) == {"enamine_real_synthons", "onepot"}
    assert df["vendor_catalog_id"].isna().all()
    assert df["vendor_url"].isna().all()


def test_ligand_search_price_and_supplier_risk_are_populated_for_onepot_only(
    client: DeepOriginClient,
) -> None:
    """The documented split between the two libraries is checked, not assumed.

    ``LIGAND_SEARCH_RESULTS_CSV_COLUMNS`` says these two columns are filled in
    for catalog hits only; a reconstructed hit has no supplier to price.
    """
    _assert_tool_available(client)
    search = LigandSearch(
        query=_query(),
        libraries=["enamine_real_synthons", "onepot"],
        limit=100,
        client=client,
    )

    df = search.run(poll_interval=_POLL)

    onepot = df[df["library"] == "onepot"]
    real = df[df["library"] == "enamine_real_synthons"]
    assert not onepot.empty
    assert not real.empty
    assert onepot["price_usd"].notna().all()
    assert onepot["supplier_risk"].notna().all()
    assert real["price_usd"].isna().all()
    assert real["supplier_risk"].isna().all()


def test_ligand_search_respects_libraries(client: DeepOriginClient) -> None:
    """Only the requested libraries appear, and onepot alone reports ONEPOT."""
    _assert_tool_available(client)

    onepot = LigandSearch(query=_query(), libraries=["onepot"], client=client)
    df = onepot.run(poll_interval=_POLL)
    assert set(df["library"]) == {"onepot"}
    assert onepot.search_mode == "ONEPOT"

    both = LigandSearch(
        query=_query(),
        libraries=["enamine_real_synthons", "onepot"],
        client=client,
    )
    df = both.run(poll_interval=_POLL)
    assert set(df["library"]) == {"enamine_real_synthons", "onepot"}
    assert len(df) == 2 * MOCK_LIGAND_SEARCH_HITS_PER_LIBRARY
    assert both.search_mode == "MCS"


def _mock_hits(
    client: DeepOriginClient, fingerprint: str, limit: int = 100
) -> pd.DataFrame:
    """Return the hits of one similarity mode over both libraries."""
    search = LigandSearch(
        query=_query(),
        libraries=["enamine_real_synthons", "onepot"],
        fingerprint=fingerprint,
        limit=limit,
        client=client,
    )
    return search.run(poll_interval=_POLL)


def _structures(hits: pd.DataFrame, library: str) -> list[str]:
    """Return the structures one library contributed, in the order they came back."""
    return hits[hits["library"] == library]["smiles"].tolist()


def test_the_two_similarity_modes_of_the_mock_overlap_in_part(
    client: DeepOriginClient,
) -> None:
    """Each mode finds structures the other does not, and ranks the shared ones differently.

    A pool built from several modes has something to merge and something to
    keep only if the modes differ, so the mock must not answer both the same.
    """
    _assert_tool_available(client)
    real = "enamine_real_synthons"

    mcs = _structures(_mock_hits(client, "MCS"), real)
    ecfp4 = _structures(_mock_hits(client, "ECFP4"), real)

    assert len(mcs) == len(ecfp4) == MOCK_LIGAND_SEARCH_HITS_PER_LIBRARY
    assert len(set(mcs)) == len(mcs)
    shared = set(mcs) & set(ecfp4)
    assert len(shared) == 20
    assert set(mcs) - shared and set(ecfp4) - shared
    assert [smiles for smiles in mcs if smiles in shared] != [
        smiles for smiles in ecfp4 if smiles in shared
    ], "the shared structures must come back in another order"


def test_the_catalog_library_of_the_mock_answers_the_same_whatever_the_mode(
    client: DeepOriginClient,
) -> None:
    """A catalog library runs its own search and is given no mode, so the mode must not change its hits."""
    _assert_tool_available(client)

    mcs = _mock_hits(client, "MCS")
    ecfp4 = _mock_hits(client, "ECFP4")

    assert _structures(mcs, "onepot") == _structures(ecfp4, "onepot")
    assert _structures(mcs, "onepot")
    assert _structures(mcs, "enamine_real_synthons") != _structures(
        ecfp4, "enamine_real_synthons"
    )


def test_a_structure_the_mock_returns_carries_the_same_key_in_every_mode(
    client: DeepOriginClient,
) -> None:
    """A caller that merges hits on the key must see the same overlap as one that merges on the structure."""
    _assert_tool_available(client)
    mcs = _mock_hits(client, "MCS")
    ecfp4 = _mock_hits(client, "ECFP4")

    keys = dict(zip(mcs["smiles"], mcs["inchikey"], strict=True))
    keys_again = dict(zip(ecfp4["smiles"], ecfp4["inchikey"], strict=True))

    assert len(set(keys.values())) == len(keys)
    for smiles, key in keys_again.items():
        assert keys.get(smiles, key) == key
    shared = set(keys) & set(keys_again)
    assert {keys[smiles] for smiles in shared} == {
        keys_again[smiles] for smiles in shared
    }


def test_an_empty_search_mode_leaves_a_catalog_library_alone(
    client: DeepOriginClient, mock_faults: MockFaults
) -> None:
    """The fault empties the library the mode belongs to: a library that searches by its own method still answers."""
    _assert_tool_available(client)
    mock_faults.search_empty_modes = {"ECFP4"}

    hits = _mock_hits(client, "ECFP4")

    assert set(hits["library"]) == {"onepot"}
    assert len(hits) == MOCK_LIGAND_SEARCH_HITS_PER_LIBRARY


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

    df = search.run(poll_interval=_POLL)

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


def test_ligand_search_get_results_before_completion_says_unfinished(
    client: DeepOriginClient,
) -> None:
    """Results are not read from an execution that is still running."""
    _assert_tool_available(client)
    search = LigandSearch(
        query=_query(MOCK_LIGAND_SEARCH_STALL_LIGAND_ID), client=client
    )
    search.start()

    with pytest.raises(DeepOriginException, match="has not finished"):
        search.get_results()


def test_ligand_search_start_keeps_the_execution_dto(
    client: DeepOriginClient,
) -> None:
    """start() records the whole create response, not just the id and status."""
    _assert_tool_available(client)
    search = LigandSearch(query=_query(), client=client)

    search.start()

    assert search.dto is not None
    assert search.dto["executionId"] == search.id
    assert search.tool_version == search.dto["tool"]["version"]


# -- result shapes the tool really returns ------------------------------------


def test_ligand_search_direct_run_reads_the_summary_body(
    client: DeepOriginClient,
) -> None:
    """A search over Onepot alone returns in the create call.

    The platform stores the tool's returned summary verbatim as ``jobOutputs``;
    there is no ``similarity_search_results`` key to read.
    """
    _assert_tool_available(client)
    search = LigandSearch(query=_query(), libraries=["onepot"], limit=5, client=client)

    df = search.run(poll_interval=_POLL)

    outputs = search.dto["jobOutputs"]
    assert "similarity_search_results" not in outputs
    assert set(outputs) == {
        "results_csv",
        "results_meta",
        "row_count",
        "truncated",
        "search_mode",
        "libraries",
        "query_ligand_id",
    }
    assert len(df) == 5
    assert search.row_count == 5
    assert search.cap_hit is True
    assert search.search_mode == "ONEPOT"
    assert search.results_csv_path == outputs["results_csv"]


def test_ligand_search_real_run_is_queued_and_read_from_result_rows(
    client: DeepOriginClient,
) -> None:
    """A search over REAL runs as a queued job and publishes no ``jobOutputs``.

    ``run()`` must wait for it and then read its one result row from the data
    platform, since the create response is not terminal and has no outputs.
    """
    _assert_tool_available(client)
    search = LigandSearch(query=_query(), limit=5, client=client)

    df = search.run(poll_interval=_POLL)

    assert not client.executions.get(search.id).get("jobOutputs")
    assert search.status == "Completed"
    assert len(df) == 5
    assert search.row_count == 5
    assert search.cap_hit is True
    assert search.search_mode == "MCS"
    assert search.results_csv_path == f"tool-runs/{search.id}/results.csv"


def test_ligand_search_run_that_outlasts_its_timeout_keeps_running(
    client: DeepOriginClient,
) -> None:
    """A wait that runs out says the search is still going, and leaves its id."""
    _assert_tool_available(client)
    search = LigandSearch(
        query=_query(MOCK_LIGAND_SEARCH_STALL_LIGAND_ID), client=client
    )

    with pytest.raises(DeepOriginException, match="still running"):
        _run_with_deadline(search, seconds=20, timeout=0.3, poll_interval=_POLL)

    assert search.id is not None
    assert search.status == "Running"


def test_ligand_search_run_after_a_timeout_does_not_submit_a_second_search(
    client: DeepOriginClient,
) -> None:
    """A second run() on a search that is still going is refused, not submitted.

    Submitting again would orphan the first execution: the instance would point
    at the new one while the old one kept running.
    """
    _assert_tool_available(client)
    cfg = TOOL_KEYS_AND_VERSIONS["ligand_search"]

    def stored() -> set[str]:
        listed = client.executions.list(tool_key=cfg["tool_key"], fetch_all_pages=True)
        return {dto["executionId"] for dto in listed["data"]}

    search = LigandSearch(
        query=_query(MOCK_LIGAND_SEARCH_STALL_LIGAND_ID), client=client
    )
    with pytest.raises(DeepOriginException, match="still running"):
        _run_with_deadline(search, seconds=20, timeout=0.3, poll_interval=_POLL)
    first = search.id
    after_first = stored()

    with pytest.raises(ValueError, match="already"):
        search.run(timeout=0.3, poll_interval=_POLL)

    assert search.id == first
    assert stored() == after_first
    # start() refuses the same way, and a duplicate is the documented way out.
    with pytest.raises(ValueError, match="Cannot start"):
        search.start()
    copy = search.duplicate()
    assert copy.id is None


@pytest.mark.parametrize("onepot_only", [False, True], ids=["queued", "direct"])
@pytest.mark.parametrize("bad", ["poll_interval", "timeout"])
def test_ligand_search_run_with_a_bad_wait_argument_creates_nothing(
    client: DeepOriginClient, onepot_only: bool, bad: str
) -> None:
    """An invalid timeout or poll interval raises before an execution exists."""
    _assert_tool_available(client)
    cfg = TOOL_KEYS_AND_VERSIONS["ligand_search"]

    def stored() -> set[str]:
        listed = client.executions.list(tool_key=cfg["tool_key"], fetch_all_pages=True)
        return {dto["executionId"] for dto in listed["data"]}

    before = stored()
    search = LigandSearch(
        query=_query(),
        libraries=["onepot"] if onepot_only else ["enamine_real_synthons"],
        client=client,
    )

    with pytest.raises(ValueError, match=bad):
        search.run(**{bad: 0})

    assert search.id is None
    assert stored() == before


def test_ligand_search_name_reaches_the_stored_execution(
    client: DeepOriginClient,
) -> None:
    """A label set before run() is stored with the execution and read back."""
    _assert_tool_available(client)
    search = LigandSearch(query=_query(), limit=3, client=client)
    search.name = "my hit search"

    search.run(poll_interval=_POLL)

    assert client.executions.get(search.id).get("name") == "my hit search"
    assert LigandSearch.from_id(search.id, client=client).name == "my hit search"


# -- limits the tool enforces --------------------------------------------------


def test_ligand_search_real_limit_above_one_thousand_is_accepted(
    client: DeepOriginClient,
) -> None:
    """The ceiling the SDK enforces is one the mock's modelled tool accepts."""
    _assert_tool_available(client)
    search = LigandSearch(query=_query(), limit=100000, client=client)

    df = search.run(poll_interval=_POLL)

    assert len(df) == MOCK_LIGAND_SEARCH_HITS_PER_LIBRARY
    assert search.cap_hit is False


@pytest.mark.parametrize(
    ("libraries", "limit"),
    [
        (["enamine_real_synthons"], 1000),
        (["enamine_real_synthons"], 1001),
        (["enamine_real_synthons"], 100000),
        (["enamine_real_synthons"], 100001),
        (["onepot"], 1000),
        (["onepot"], 1001),
        (["enamine_real_synthons", "onepot"], 100000),
        (["enamine_real_synthons", "onepot"], 100001),
    ],
)
def test_ligand_search_validation_agrees_with_what_the_tool_accepts(
    client: DeepOriginClient, libraries: list[str], limit: int
) -> None:
    """The SDK rejects a limit before any request exactly when the mock does.

    The mock models a ceiling of 100,000 (1,000 when only onepot is searched);
    it is not checked against a deployed tool, so this test cannot detect
    drift.
    """
    _assert_tool_available(client)
    cfg = TOOL_KEYS_AND_VERSIONS["ligand_search"]
    body = {
        "inputs": {
            "query": {"smiles": _QUERY_SMILES},
            "libraries": libraries,
            "limit": limit,
        },
        "outputs": {},
        "metadata": {},
        "sync": True,
    }
    try:
        client.executions.create(
            tool_key=cfg["tool_key"], tool_version=cfg["tool_version"], data=body
        )
        tool_accepts = True
    except DeepOriginException:
        tool_accepts = False

    try:
        LigandSearch(query=_query(), libraries=libraries, limit=limit)
        sdk_accepts = True
    except ValueError:
        sdk_accepts = False

    assert sdk_accepts == tool_accepts


@pytest.mark.parametrize("approve_amount", [-1, 0, 25])
def test_ligand_search_create_runs_whatever_the_spend_cap(
    client: DeepOriginClient, approve_amount: int
) -> None:
    """A ligand search never parks as Quoted: it has no quote step.

    The platform runs a ligand search as soon as it is submitted, whatever
    ``approveAmount`` says. The SDK refuses a quote request itself; this pins
    that the mock agrees for callers that post the body directly.
    """
    _assert_tool_available(client)
    cfg = TOOL_KEYS_AND_VERSIONS["ligand_search"]
    dto = client.executions.create(
        tool_key=cfg["tool_key"],
        tool_version=cfg["tool_version"],
        data={
            "inputs": {
                "query": {"smiles": _QUERY_SMILES},
                "libraries": ["onepot"],
                "limit": 5,
            },
            "outputs": {},
            "metadata": {},
            "sync": True,
            "approveAmount": approve_amount,
        },
    )

    assert dto["status"] != "Quoted"
    assert dto.get("quotationResult") is None
    assert dto["jobOutputs"]["results_csv"]


def test_ligand_search_start_refuses_a_quote_request(
    client: DeepOriginClient,
) -> None:
    """start(quote=True) raises instead of running a search nobody confirmed."""
    _assert_tool_available(client)
    search = LigandSearch(query=_query(), client=client)

    with pytest.raises(ValueError, match="no quote"):
        search.start(quote=True)

    assert search.id is None


# -- download_results() -------------------------------------------------------


def test_ligand_search_download_results_writes_csv(
    client: DeepOriginClient, tmp_path: Path
) -> None:
    """download_results saves the raw CSV and populates result metadata."""
    _assert_tool_available(client)
    search = LigandSearch(query=_query(), limit=4, client=client)
    search.run(poll_interval=_POLL)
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

    with pytest.raises(DeepOriginException, match="did not complete") as caught:
        search.run(poll_interval=_POLL)

    assert MOCK_LIGAND_SEARCH_FAIL_REASON in str(caught.value)
    assert search.status == "Failed"
    assert search.cap_hit is None


def test_ligand_search_get_results_after_failure_names_the_failure(
    client: DeepOriginClient,
) -> None:
    """Reading results of a failed run reports the failure and its reason."""
    _assert_tool_available(client)
    search = LigandSearch(
        query=_query(MOCK_LIGAND_SEARCH_FAIL_LIGAND_ID), client=client
    )
    search.start()

    with pytest.raises(DeepOriginException, match="did not complete") as caught:
        search.get_results()

    assert MOCK_LIGAND_SEARCH_FAIL_REASON in str(caught.value)
    assert "no results file" not in str(caught.value)


def test_ligand_search_missing_pointer_row_raises(client: DeepOriginClient) -> None:
    """A completed execution with no pointer row raises DeepOriginException."""
    _assert_tool_available(client)
    search = LigandSearch(
        query=_query(MOCK_LIGAND_SEARCH_NO_POINTER_LIGAND_ID), client=client
    )

    with pytest.raises(DeepOriginException, match="published no results file"):
        search.run(poll_interval=_POLL)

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
        search.run(poll_interval=_POLL)

    with pytest.raises(DeepOriginException, match="published no results file"):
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
    original.run(poll_interval=_POLL)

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
    expected = original.run(poll_interval=_POLL)

    restored = LigandSearch.from_dto(original.dto, client=client)
    df = restored.get_results(original.dto)

    assert restored.id == original.id
    pd.testing.assert_frame_equal(df, expected)
    assert restored.row_count == 6


def _create_stored_execution(client: DeepOriginClient, inputs: dict) -> str:
    """Create a ligand search straight through the API and return its id."""
    cfg = TOOL_KEYS_AND_VERSIONS["ligand_search"]
    dto = client.executions.create(
        tool_key=cfg["tool_key"],
        tool_version=cfg["tool_version"],
        data={"inputs": inputs, "outputs": {}, "metadata": {}, "sync": False},
    )
    return dto["executionId"]


def test_ligand_search_list_survives_executions_without_a_query_smiles(
    client: DeepOriginClient,
) -> None:
    """One molblock-only or self-test execution does not break listing.

    The tool's input schema allows both, so other clients can create them.
    """
    _assert_tool_available(client)
    ordinary = LigandSearch(query=_query(), client=client)
    ordinary.start()
    molblock_id = _create_stored_execution(
        client, {"query": {"molblock": "\n  mock\n\n  0  0  0  0  0  0\nM  END\n"}}
    )
    self_test_id = _create_stored_execution(client, {"self_test": True})

    listed = {s.id: s for s in LigandSearch.list(client=client)}

    assert {ordinary.id, molblock_id, self_test_id} <= set(listed)
    assert listed[ordinary.id].query is not None
    assert listed[molblock_id].query is None
    assert listed[self_test_id].query is None
    assert LigandSearch.from_id(self_test_id, client=client).query is None
    # from_last_run reads a single execution and must not raise on either kind.
    assert LigandSearch.from_last_run(client=client).id in listed


# -- argument types callers naturally write ----------------------------------


def test_ligand_search_run_accepts_whole_second_timeout_and_poll_interval(
    client: DeepOriginClient,
) -> None:
    """``run(timeout=600, poll_interval=1)`` is valid; ints are seconds too."""
    _assert_tool_available(client)
    search = LigandSearch(query=_query(), libraries=["onepot"], limit=3, client=client)

    df = search.run(timeout=600, poll_interval=1)

    assert len(df) == 3


def test_ligand_search_download_results_accepts_a_path(
    client: DeepOriginClient, tmp_path: Path
) -> None:
    """A ``pathlib.Path`` is as good as a string for the destination."""
    _assert_tool_available(client)
    search = LigandSearch(query=_query(), libraries=["onepot"], limit=4, client=client)
    search.run()

    target = tmp_path / "hits.csv"
    returned = search.download_results(target)

    assert returned == str(target)
    assert len(pd.read_csv(target)) == 4


# -- the documented asynchronous flow ----------------------------------------


def _documented_async_example() -> str:
    """Return the asynchronous example from the module docstring, dedented."""
    doc = ligand_search.__doc__ or ""
    start = doc.rindex("\n", 0, doc.index("# Asynchronous")) + 1
    block = doc[start:]
    return textwrap.dedent(block[: block.index("\n\n")])


def test_ligand_search_documented_async_example_returns_hits(
    client: DeepOriginClient,
) -> None:
    """The module docstring's asynchronous example runs as written."""
    _assert_tool_available(client)

    class _FastPoll(LigandSearch):
        """Polls quickly, so the example does not sit out the default interval."""

        def wait(self, **kwargs):
            kwargs.setdefault("poll_interval", _POLL)
            return super().wait(**kwargs)

    query = _query()
    namespace = {
        "query": query,
        "LigandSearch": lambda **kwargs: _FastPoll(client=client, **kwargs),
    }
    exec(_documented_async_example(), namespace)  # noqa: S102 - our own docstring

    hits = namespace["hits"]
    assert isinstance(hits, pd.DataFrame)
    assert not hits.empty


def test_ligand_search_blocking_watch_then_get_results(
    client: DeepOriginClient,
) -> None:
    """In a notebook, ``await search.watch(blocking=True)`` replaces ``wait()``."""
    _assert_tool_available(client)
    search = LigandSearch(query=_query(), limit=3, client=client)
    search.start()

    asyncio.run(search.watch(interval=_POLL, blocking=True))

    assert len(search.get_results()) == 3


# -- unparseable stored SMILES ------------------------------------------------


def test_ligand_search_list_and_from_id_survive_an_unparseable_stored_smiles(
    client: DeepOriginClient,
) -> None:
    """A stored SMILES RDKit cannot read does not break listing or rehydration.

    Another client, or another RDKit version, can store one; it is just the
    failed run a user would want to look at.
    """
    _assert_tool_available(client)
    ordinary = LigandSearch(query=_query(), client=client)
    ordinary.start()
    odd_id = _create_stored_execution(client, {"query": {"smiles": "C1CC"}})

    listed = {s.id: s for s in LigandSearch.list(client=client)}

    assert {ordinary.id, odd_id} <= set(listed)
    assert listed[ordinary.id].query is not None
    assert listed[odd_id].query is None
    assert LigandSearch.from_id(odd_id, client=client).query is None
    assert LigandSearch.from_last_run(client=client).id in listed


# -- duplicate() and wait() ----------------------------------------------------


def test_ligand_search_duplicate_clears_result_metadata_and_can_start(
    client: DeepOriginClient,
) -> None:
    """A duplicate carries the configuration only, and is ready for start()."""
    _assert_tool_available(client)
    search = LigandSearch(query=_query(), limit=5, client=client)
    search.run(poll_interval=_POLL)
    assert search.cap_hit is True

    copy = search.duplicate()

    assert copy.id is None
    assert copy.status is None
    assert copy.cap_hit is None
    assert copy.row_count is None
    assert copy.search_mode is None
    assert copy.results_csv_path is None
    assert copy.limit == 5
    assert copy.libraries == search.libraries
    # The source is untouched.
    assert search.row_count == 5
    assert search.results_csv_path is not None

    copy.start()
    assert copy.id is not None
    assert copy.id != search.id
    copy.wait(timeout=30.0, poll_interval=0.1)
    assert len(copy.get_results()) == 5
    assert copy.row_count == 5


def test_ligand_search_duplicate_keeps_no_execution_data_of_the_source(
    client: DeepOriginClient,
) -> None:
    """Lifecycle reads on a copy report no data rather than raising."""
    _assert_tool_available(client)
    search = LigandSearch(query=_query(), limit=3, client=client)
    search.run(poll_interval=_POLL)
    assert search.dto is not None

    copy = search.duplicate()

    assert copy.dto is None
    assert copy.progress is None
    assert copy.runtime is None
    assert copy.created_at is None
    assert copy.completed_at is None
    assert copy.session is None
    # The source keeps everything.
    assert search.created_at is not None
    assert search.dto is not None


def test_ligand_search_wait_accepts_whole_second_timeout_and_poll_interval(
    client: DeepOriginClient,
) -> None:
    """``wait(timeout=30)`` is valid; the run() timeout message points callers here."""
    _assert_tool_available(client)
    search = LigandSearch(query=_query(), limit=4, client=client)
    search.start()

    search.wait(timeout=30, poll_interval=1)

    assert search.status == "Completed"
    assert len(search.get_results()) == 4


# -- the mock server itself ---------------------------------------------------


def test_the_mock_result_search_survives_an_execution_with_no_tool_block() -> None:
    """A stored execution whose ``tool`` is null is not a server error.

    The result search looks up the execution's tool key to decide whether a
    missing row is a real absence (a ligand search) or a fixture-id mismatch. A
    null ``tool`` must read as an unknown tool, not raise.
    """
    server = MockServer()
    server._executions["exec-no-tool"] = {
        "executionId": "exec-no-tool",
        "status": "Completed",
        "tool": None,
    }

    async def post() -> httpx.Response:
        # Not starlette's TestClient: it warns, and may stop importing, when
        # the optional httpx2 package is absent.
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=server.app), base_url="http://mock"
        ) as http:
            return await http.post(
                "/data-platform/mock-org/result-explorer/search",
                json={"filter": {"compute_job_id": {"eq": "exec-no-tool"}}},
            )

    assert asyncio.run(post()).status_code == 200
