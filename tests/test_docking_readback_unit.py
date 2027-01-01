"""Unit tests for the docking settings, the shard planner, the read-back and the cost ledger."""

from __future__ import annotations

import copy
import dataclasses
import json
import logging
import math
import re
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from deeporigin.drug_discovery import sharded_docking
from deeporigin.drug_discovery.docking import Docking
from deeporigin.drug_discovery.docking_common import load_poses_from_result_explorer
from deeporigin.drug_discovery.run_identity import (
    EXECUTION_STEP_DOCK,
    EXECUTION_STEP_ENUM,
    execution_name,
    list_run_executions,
    list_runs,
)
from deeporigin.drug_discovery.sharded_docking import (
    MIN_SHARD_SIZE,
    CostLedger,
    DockingSettings,
    plan_shards,
    read_scores,
)
from deeporigin.drug_discovery.structures.ligand import Ligand, LigandSet
from deeporigin.exceptions import (
    DeepOriginException,
    PlatformRestrictionError,
    StageError,
)
from deeporigin.platform.results import Results
from deeporigin.utils.constants import (
    DOCKING_COST_TOLERANCE,
    EXECUTION_ID_QUERY_BATCH_SIZE,
)
from tests.mock_server.faults import MockFaults

PROTEIN = "protein-1"
RUN = "exec-run-1"
FOREIGN = "exec-foreign"
OUTPUT_COLUMNS = [
    "ligand_id",
    "pose_score",
    "binding_energy",
    "pose_id",
    "constrained",
    "compute_job_id",
    "tool_version",
    "measured_at",
]
_ABSENT = object()
_EARLIER = "2026-01-01T10:00:00.000Z"
_LATER = "2026-01-01T11:00:00.000Z"


# -- fakes -------------------------------------------------------------------


def pose_row(
    ligand: str,
    score: Any = _ABSENT,
    *,
    execution: str = RUN,
    energy: Any = _ABSENT,
    best: bool | None = True,
    constrained: Any = _ABSENT,
    measured: Any = _EARLIER,
    row_id: str | None = None,
    protein: str | None = PROTEIN,
    top_level_ligand: bool = True,
    version: str = "3.6.0",
) -> dict[str, Any]:
    """Return a result-explorer row in the shape the platform answers with."""
    data: dict[str, Any] = {"ligand_id": ligand}
    if protein is not None:
        data["protein_id"] = protein
    if best is not None:
        data["best_pose"] = best
    if score is not _ABSENT:
        data["pose_score"] = score
    if energy is not _ABSENT:
        data["binding_energy"] = energy
    if constrained is not _ABSENT:
        data["constrained"] = constrained
    row: dict[str, Any] = {
        "id": row_id or f"{ligand}-{execution}-{score}-{energy}",
        "compute_job_id": execution,
        "tool_version": version,
        "measured_at": measured,
        "data": data,
    }
    if top_level_ligand:
        row["ligand_id"] = ligand
    return row


def _value(row: dict[str, Any], key: str) -> Any:
    """Return a field of a row from its top level, else from its ``data``."""
    if key in row:
        return row[key]
    return row["data"].get(key)


class FakeResults:
    """Stands in for ``client.results``: records the calls, answers from scripted rows.

    It applies the ``eq`` and ``in`` conditions of the filter as the platform does,
    unless ``apply_filters`` is false.
    """

    def __init__(
        self,
        rows: list[dict[str, Any]],
        *,
        refuse_in: BaseException | None = None,
        apply_filters: bool = True,
        response: Any = None,
    ) -> None:
        self.rows = rows
        self.refuse_in = refuse_in
        self.apply_filters = apply_filters
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def get(
        self,
        *,
        filter_dict: dict[str, Any] | None = None,
        result_type: str | None = None,
        compute_job_id: str | None = None,
        limit: int | None = 1000,
        page_size: int | None = None,
        select: list[str] | None = None,
        sort: dict[str, str] | None = None,
    ) -> Any:
        """Record the call and return the rows that match its filter."""
        filter_dict = copy.deepcopy(filter_dict or {})
        self.calls.append(
            {
                "filter": filter_dict,
                "result_type": result_type,
                "compute_job_id": compute_job_id,
                "limit": limit,
                "page_size": page_size,
                "select": select,
            }
        )
        if self.response is not None:
            return self.response
        if self.refuse_in is not None and "in" in filter_dict.get("compute_job_id", {}):
            raise self.refuse_in
        rows = self.rows
        if self.apply_filters:
            rows = [row for row in rows if self._matches(row, filter_dict)]
        return {"data": copy.deepcopy(rows), "meta": {}}

    @staticmethod
    def _matches(row: dict[str, Any], filter_dict: dict[str, Any]) -> bool:
        """Return whether a row satisfies every ``eq``/``in`` condition."""
        for key, condition in filter_dict.items():
            actual = _value(row, key)
            if "eq" in condition and actual != condition["eq"]:
                return False
            if "in" in condition and actual not in condition["in"]:
                return False
        return True


def client_with(rows: list[dict[str, Any]], **kwargs: Any) -> SimpleNamespace:
    """Return a client whose ``results`` is a :class:`FakeResults` over ``rows``."""
    return SimpleNamespace(results=FakeResults(rows, **kwargs))


def read(client: SimpleNamespace, ligands: list[str], **kwargs: Any) -> pd.DataFrame:
    """Call :func:`read_scores` for the run's own execution and the test protein."""
    kwargs.setdefault("execution_ids", [RUN])
    return read_scores(client, ligand_ids=ligands, protein_id=PROTEIN, **kwargs)


def scores_by_ligand(frame: pd.DataFrame) -> dict[str, float]:
    """Return ``{ligand_id: pose_score}`` of a read-back frame."""
    return dict(zip(frame["ligand_id"], frame["pose_score"], strict=True))


def test_mock_docking_faults_default_to_nothing_and_reset_to_it(
    mock_faults: MockFaults,
) -> None:
    """Every docking fault is off by default, and a reset turns the ones a test set back off."""
    assert mock_faults.docking_fail_ligands == set()
    assert mock_faults.docking_fail_execution_after is None
    assert mock_faults.docking_free_dock_ligands == set()
    assert mock_faults.docking_price_per_ligand is None

    mock_faults.docking_fail_ligands = {"a"}
    mock_faults.docking_fail_execution_after = 0
    mock_faults.docking_free_dock_ligands = {"b"}
    mock_faults.docking_price_per_ligand = 0.0
    mock_faults.reset()

    assert mock_faults.docking_fail_ligands == set()
    assert mock_faults.docking_fail_execution_after is None
    assert mock_faults.docking_free_dock_ligands == set()
    assert mock_faults.docking_price_per_ligand is None


# -- DockingSettings -----------------------------------------------------------


def test_docking_settings_defaults_are_frozen_and_keyword_only() -> None:
    """The defaults are the documented ones; the object cannot change or be built positionally."""
    settings = DockingSettings()

    assert settings.effort is None
    assert settings.constraint_energy is None
    assert settings.batch_size is None
    assert settings.tool_version is None
    assert settings.mcs_smarts is None
    assert settings.mcs_smiles is None
    assert settings.shard_size == 500
    assert settings.max_parallel_shards == 2
    assert settings.max_gap_rounds == 2
    assert settings.shard_timeout_seconds == 21_600.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        settings.shard_size = 10  # type: ignore[misc]
    with pytest.raises(TypeError):
        DockingSettings(1)  # type: ignore[misc]


@pytest.mark.parametrize(
    ("kwargs", "field"),
    [
        ({"shard_size": 3}, "shard_size"),
        ({"shard_size": 0}, "shard_size"),
        ({"shard_size": True}, "shard_size"),
        ({"shard_size": 10.0}, "shard_size"),
        ({"shard_size": "10"}, "shard_size"),
        ({"shard_size": np.timedelta64(10, "ns")}, "shard_size"),
        ({"shard_size": np.timedelta64(10, "s")}, "shard_size"),
        ({"max_parallel_shards": 0}, "max_parallel_shards"),
        ({"max_parallel_shards": True}, "max_parallel_shards"),
        ({"max_parallel_shards": 1.5}, "max_parallel_shards"),
        ({"max_gap_rounds": -1}, "max_gap_rounds"),
        ({"max_gap_rounds": True}, "max_gap_rounds"),
        ({"shard_timeout_seconds": 0}, "shard_timeout_seconds"),
        ({"shard_timeout_seconds": -5.0}, "shard_timeout_seconds"),
        ({"shard_timeout_seconds": math.nan}, "shard_timeout_seconds"),
        ({"shard_timeout_seconds": math.inf}, "shard_timeout_seconds"),
        ({"shard_timeout_seconds": True}, "shard_timeout_seconds"),
        ({"shard_timeout_seconds": np.timedelta64(30, "ns")}, "shard_timeout_seconds"),
        ({"shard_timeout_seconds": np.timedelta64(30, "s")}, "shard_timeout_seconds"),
        ({"effort": True}, "effort"),
        ({"effort": 0}, "effort"),
        ({"effort": 6}, "effort"),
        ({"effort": 2.0}, "effort"),
        ({"batch_size": True}, "batch_size"),
        ({"batch_size": 0}, "batch_size"),
        ({"constraint_energy": True}, "constraint_energy"),
        ({"constraint_energy": 10**400}, "constraint_energy"),
        ({"constraint_energy": -(10**400)}, "constraint_energy"),
        ({"shard_timeout_seconds": 10**400}, "shard_timeout_seconds"),
        ({"constraint_energy": math.nan}, "constraint_energy"),
        ({"constraint_energy": "5"}, "constraint_energy"),
        ({"constraint_energy": np.timedelta64(5, "ns")}, "constraint_energy"),
        ({"constraint_energy": np.timedelta64(5, "D")}, "constraint_energy"),
        ({"tool_version": 3}, "tool_version"),
        ({"mcs_smarts": 1}, "mcs_smarts"),
        ({"mcs_smiles": 1}, "mcs_smiles"),
        ({"mcs_smarts": "[#6]", "mcs_smiles": "CC"}, "mcs_smarts"),
    ],
)
def test_docking_settings_validation(kwargs: dict[str, Any], field: str) -> None:
    """Every invalid value raises a ValueError that names its field."""
    with pytest.raises(ValueError, match=field):
        DockingSettings(**kwargs)


def test_docking_settings_accepts_the_boundary_values() -> None:
    """The smallest legal values are accepted, and a single MCS override is fine."""
    settings = DockingSettings(
        effort=1,
        batch_size=1,
        constraint_energy=0.0,
        shard_size=MIN_SHARD_SIZE,
        max_parallel_shards=1,
        max_gap_rounds=0,
        shard_timeout_seconds=0.5,
        mcs_smarts="[#6]",
    )

    assert settings.shard_size == 4
    assert settings.max_gap_rounds == 0
    assert DockingSettings(effort=5, mcs_smiles="CC").mcs_smiles == "CC"


def test_docking_settings_store_numpy_integers_as_plain_ints() -> None:
    """A NumPy integer is accepted and kept as an ``int``, so later calls that check types accept it."""
    settings = DockingSettings(
        effort=np.int64(3),
        batch_size=np.int32(8),
        shard_size=np.int64(100),
        max_parallel_shards=np.int64(2),
        max_gap_rounds=np.int64(0),
    )

    for name in (
        "effort",
        "batch_size",
        "shard_size",
        "max_parallel_shards",
        "max_gap_rounds",
    ):
        assert type(getattr(settings, name)) is int, name
    assert settings.shard_size == 100
    with pytest.raises(ValueError, match="shard_size"):
        DockingSettings(shard_size=np.bool_(True))


def test_docking_settings_store_numpy_floats_as_plain_floats() -> None:
    """A NumPy float is kept as a ``float``, so a request body built from it can be serialised."""
    settings = DockingSettings(
        constraint_energy=np.float32(5.0), shard_timeout_seconds=np.float64(30.0)
    )

    assert type(settings.constraint_energy) is float
    assert type(settings.shard_timeout_seconds) is float
    assert json.dumps(
        {
            "constraint_energy": settings.constraint_energy,
            "shard_timeout_seconds": settings.shard_timeout_seconds,
        }
    )


# -- plan_shards ---------------------------------------------------------------


def test_plan_shards_sizes_and_order() -> None:
    """Shards are balanced, contiguous and in order; none holds a single ligand."""
    for shard_size in range(MIN_SHARD_SIZE, 61):
        for n in range(2, 301):
            ids = [f"l{i}" for i in range(n)]
            shards = plan_shards(ids, shard_size)
            sizes = [len(shard) for shard in shards]
            context = (n, shard_size, sizes)
            assert min(sizes) >= 2, context
            assert max(sizes) <= shard_size, context
            assert max(sizes) - min(sizes) <= 1, context
            assert sizes == sorted(sizes, reverse=True), context
            assert len(shards) == -(-n // shard_size), context
            assert [ligand for shard in shards for ligand in shard] == ids, context


def test_plan_shards_puts_the_larger_shards_first() -> None:
    """With a remainder, the first shards take the extra ligands."""
    shards = plan_shards([f"l{i}" for i in range(10)], 4)

    assert [len(shard) for shard in shards] == [4, 3, 3]
    assert shards[0] == ["l0", "l1", "l2", "l3"]


@pytest.mark.parametrize("shard_size", [3, 2, 0, -4, True, 4.0, "4", None])
def test_plan_shards_rejects_small_shard_size(shard_size: Any) -> None:
    """A shard size below the minimum (or not an integer) is refused, whatever the ligands."""
    with pytest.raises(ValueError, match="shard_size"):
        plan_shards(["a", "b", "c", "d", "e"], shard_size)
    with pytest.raises(ValueError, match="shard_size"):
        plan_shards([], shard_size)


def test_plan_shards_single_and_empty() -> None:
    """No ligands make no shards; one ligand makes one shard of one."""
    assert plan_shards([], 500) == []
    assert plan_shards(["only"], 500) == [["only"]]
    assert plan_shards(["a", "b"], 500) == [["a", "b"]]


def test_plan_shards_plans_a_repeated_ligand_once() -> None:
    """A ligand id that appears twice is docked, and billed, once per round."""
    shards = plan_shards(["a", "b", "a", "c", "b", "d"], 4)

    assert shards == [["a", "b", "c", "d"]]
    assert plan_shards(["a", "a", "a"], 4) == [["a"]]


@pytest.mark.parametrize("bad", [None, "", 5, float("nan")])
def test_plan_shards_rejects_ids_that_are_not_text(bad: Any) -> None:
    """An id that is not a non-empty string would be sent to a billed tool: refused."""
    with pytest.raises(ValueError, match=r"ligand_ids\[1\]"):
        plan_shards(["a", bad, "c"], 4)
    with pytest.raises(ValueError, match="ligand_ids"):
        plan_shards("abcdef", 4)  # type: ignore[arg-type]


def test_plan_shards_accepts_a_numpy_shard_size() -> None:
    """A NumPy integer shard size plans like the same plain integer."""
    ids = [f"l{i}" for i in range(9)]

    assert plan_shards(ids, np.int64(4)) == plan_shards(ids, 4)


def test_plan_shards_accepts_a_series_without_changing_the_input() -> None:
    """Any sequence of ids works, and the input is left as it was."""
    ids = pd.Series([f"l{i}" for i in range(9)])

    shards = plan_shards(ids, 4)

    assert [len(shard) for shard in shards] == [3, 3, 3]
    assert len(ids) == 9


# -- read_scores: choosing the score ---------------------------------------------


def test_read_scores_picks_highest_pose_score_per_ligand() -> None:
    """Of several scored rows of one ligand, the highest pose_score wins; higher is better."""
    rows = [
        pose_row("a", 7.0, row_id="a1"),
        pose_row("b", 3.0, row_id="b1"),
        pose_row("a", 9.5, row_id="a2"),
        pose_row("a", 8.0, row_id="a3"),
    ]

    frame = read(client_with(rows), ["a", "b"])

    assert list(frame.columns) == OUTPUT_COLUMNS
    assert scores_by_ligand(frame) == {"a": 9.5, "b": 3.0}
    assert frame.set_index("ligand_id").loc["a", "pose_id"] == "a2"
    assert len(frame) == 2


def test_read_scores_returns_the_ligands_in_the_order_asked() -> None:
    """The order of the result follows the ligand ids, not the order the server answered in."""
    rows = [pose_row("c", 1.0), pose_row("a", 2.0), pose_row("b", 3.0)]

    frame = read(client_with(rows), ["b", "c", "a", "missing"])

    assert list(frame["ligand_id"]) == ["b", "c", "a"]


def test_read_scores_has_the_documented_dtypes() -> None:
    """Scores are floats, the constraint flag is the nullable boolean, the rest is text."""
    frame = read(
        client_with([pose_row("a", 5.0, energy=-4.0, constrained=True)]), ["a"]
    )

    assert str(frame["ligand_id"].dtype) == "object"
    assert str(frame["pose_score"].dtype) == "float64"
    assert str(frame["binding_energy"].dtype) == "float64"
    assert str(frame["pose_id"].dtype) == "object"
    assert str(frame["constrained"].dtype) == "boolean"
    assert str(frame["compute_job_id"].dtype) == "object"
    assert str(frame["tool_version"].dtype) == "object"
    assert str(frame["measured_at"].dtype) == "object"
    row = frame.iloc[0]
    assert row["binding_energy"] == -4.0
    assert row["compute_job_id"] == RUN
    assert row["tool_version"] == "3.6.0"
    assert row["measured_at"] == _EARLIER


def test_read_scores_breaks_ties_by_binding_energy_then_recency() -> None:
    """Equal scores: lowest energy, then the newest measurement, then the smallest id."""
    rows = [
        # a: the lower energy wins over the newer row
        pose_row("a", 9.0, energy=-7.0, measured=_LATER, row_id="a-high-energy"),
        pose_row("a", 9.0, energy=-9.0, measured=_EARLIER, row_id="a-low-energy"),
        # b: a row with an energy comes before one without
        pose_row("b", 9.0, measured=_LATER, row_id="b-no-energy"),
        pose_row("b", 9.0, energy=-1.0, measured=_EARLIER, row_id="b-energy"),
        # c: equal energies, the newest wins
        pose_row("c", 9.0, energy=-5.0, measured=_EARLIER, row_id="c-old"),
        pose_row("c", 9.0, energy=-5.0, measured=_LATER, row_id="c-new"),
        # d: equal energies and times, the smallest id wins
        pose_row("d", 9.0, energy=-5.0, row_id="d-2"),
        pose_row("d", 9.0, energy=-5.0, row_id="d-1"),
        # e: no energy anywhere, the newest wins
        pose_row("e", 9.0, measured=_EARLIER, row_id="e-old"),
        pose_row("e", 9.0, measured=_LATER, row_id="e-new"),
        # f: a lower score never wins, whatever its energy
        pose_row("f", 9.0, energy=-1.0, row_id="f-score"),
        pose_row("f", 8.9, energy=-99.0, row_id="f-energy"),
    ]

    frame = read(client_with(rows), list("abcdef")).set_index("ligand_id")

    assert frame["pose_id"].to_dict() == {
        "a": "a-low-energy",
        "b": "b-energy",
        "c": "c-new",
        "d": "d-1",
        "e": "e-new",
        "f": "f-score",
    }


def test_read_scores_compares_times_as_times() -> None:
    """Timestamps in different notations are compared as instants, not as text."""
    rows = [
        pose_row("a", 9.0, measured="2026-01-01T09:30:00+00:00", row_id="a-early"),
        pose_row("a", 9.0, measured="2026-01-01T10:00:00.000Z", row_id="a-late"),
        pose_row("b", 9.0, measured=None, row_id="b-unknown"),
        pose_row("b", 9.0, measured="garbage", row_id="b-garbage"),
        pose_row("b", 9.0, measured=_EARLIER, row_id="b-known"),
    ]

    frame = read(client_with(rows), ["a", "b"]).set_index("ligand_id")

    assert frame.loc["a", "pose_id"] == "a-late"
    assert frame.loc["b", "pose_id"] == "b-known"


def test_pose_row_without_score_is_not_scored() -> None:
    """A row with no finite pose_score (such as a reference pose) is not a score."""
    unscored = [
        pose_row("a", row_id="reference"),
        pose_row("b", None),
        pose_row("c", math.nan),
        pose_row("d", math.inf),
        pose_row("e", "7.5"),
        pose_row("f", True),
        pose_row("g", [1.0]),
        pose_row("i", 10**400),
        pose_row("j", -(10**400)),
    ]
    rows = [*unscored, pose_row("h", 4.0)]
    client = client_with(rows)

    frame = read(client, list("abcdefghij"))

    assert scores_by_ligand(frame) == {"h": 4.0}


def test_zero_pose_score_is_a_score() -> None:
    """A pose_score of 0.0 (and a negative one) is a score, not a missing value."""
    client = client_with([pose_row("a", 0.0), pose_row("b", -2.5), pose_row("c", 0)])

    frame = read(client, ["a", "b", "c"])

    assert scores_by_ligand(frame) == {"a": 0.0, "b": -2.5, "c": 0.0}
    assert len(client.results.calls) == 1, "a zero score is found in the first pass"


def test_zero_beats_a_negative_score_and_loses_to_a_positive_one() -> None:
    """Zero takes its place in the order of numbers."""
    rows = [
        pose_row("a", -1.0),
        pose_row("a", 0.0),
        pose_row("b", 0.0),
        pose_row("b", 0.5),
    ]

    frame = read(client_with(rows), ["a", "b"])

    assert scores_by_ligand(frame) == {"a": 0.0, "b": 0.5}


def test_binding_energy_that_is_not_a_finite_number_reads_as_nan() -> None:
    """An absent, null, text or infinite energy is NaN; a real one is kept."""
    rows = [
        pose_row("a", 5.0),
        pose_row("b", 5.0, energy=None),
        pose_row("c", 5.0, energy="low"),
        pose_row("d", 5.0, energy=math.inf),
        pose_row("e", 5.0, energy=0.0),
        pose_row("f", 5.0, energy=10**400),
    ]

    frame = read(client_with(rows), list("abcdef")).set_index("ligand_id")

    assert frame["binding_energy"].isna().to_dict() == {
        "a": True,
        "b": True,
        "c": True,
        "d": True,
        "e": False,
        "f": True,
    }
    assert frame.loc["e", "binding_energy"] == 0.0


def test_read_scores_copes_with_rows_that_have_no_id_or_time() -> None:
    """Rows without an id or a measurement time still tie-break without an error."""
    rows = [
        {**pose_row("a", 9.0, measured=None), "id": None},
        {**pose_row("a", 9.0, measured=None), "id": None},
        {**pose_row("b", 9.0, measured=None), "id": None},
        pose_row("b", 9.0, measured=None, row_id="b-with-id"),
    ]

    frame = read(client_with(rows), ["a", "b"]).set_index("ligand_id")

    assert scores_by_ligand(frame.reset_index()) == {"a": 9.0, "b": 9.0}
    assert frame.loc["b", "pose_id"] == "b-with-id"
    assert pd.isna(frame.loc["a", "pose_id"])


def test_read_scores_reads_the_ligand_id_from_the_data_when_not_a_column() -> None:
    """Rows that carry the ligand only inside their data are read as well."""
    rows = [pose_row("a", 5.0, top_level_ligand=False)]

    frame = read(client_with(rows), ["a"])

    assert scores_by_ligand(frame) == {"a": 5.0}


# -- read_scores: the constraint flag ---------------------------------------------


def test_read_scores_carries_the_constrained_flag() -> None:
    """The flag is the pose's own bool; anything else reads as unknown."""
    rows = [
        pose_row("yes", 5.0, constrained=True),
        pose_row("no", 5.0, constrained=False),
        pose_row("absent", 5.0),
        pose_row("null", 5.0, constrained=None),
        pose_row("text", 5.0, constrained="true"),
        pose_row("one", 5.0, constrained=1),
        pose_row("zero", 5.0, constrained=0),
    ]
    ligands = ["yes", "no", "absent", "null", "text", "one", "zero"]

    flags = read(client_with(rows), ligands).set_index("ligand_id")["constrained"]

    assert bool(flags["yes"]) is True
    assert bool(flags["no"]) is False
    assert not pd.isna(flags["no"]), "a false flag is a value, not an unknown"
    for ligand in ("absent", "null", "text", "one", "zero"):
        assert pd.isna(flags[ligand]), ligand
    assert int(flags.isna().sum()) == 5


def test_constrained_flag_comes_from_the_chosen_pose() -> None:
    """The flag is read from the pose that was chosen, not from any other pose of the ligand."""
    rows = [
        pose_row("a", 9.0, constrained=False, row_id="a-best"),
        pose_row("a", 7.0, constrained=True, row_id="a-other"),
        pose_row("b", 9.0, constrained=True, row_id="b-best"),
        pose_row("b", 7.0, constrained=False, row_id="b-other"),
        pose_row("c", 9.0, row_id="c-best"),
        pose_row("c", 7.0, constrained=True, row_id="c-other"),
    ]

    frame = read(client_with(rows), ["a", "b", "c"]).set_index("ligand_id")

    assert bool(frame.loc["a", "constrained"]) is False
    assert bool(frame.loc["b", "constrained"]) is True
    assert pd.isna(frame.loc["c", "constrained"])


# -- read_scores: which rows are read ---------------------------------------------


def test_read_scores_filters_by_run_executions_protein_and_best_pose() -> None:
    """Both passes name the run's executions and the protein; only the first asks for best poses."""
    client = client_with([pose_row("a", 5.0, best=None)])

    read(client, ["a"], execution_ids=["e1", "e2"])

    first, second = (call["filter"] for call in client.results.calls)
    assert first == {
        "ligand_id": {"in": ["a"]},
        "compute_job_id": {"in": ["e1", "e2"]},
        "protein_id": {"eq": PROTEIN},
        "best_pose": {"eq": True},
    }
    assert second == {
        "ligand_id": {"in": ["a"]},
        "compute_job_id": {"in": ["e1", "e2"]},
        "protein_id": {"eq": PROTEIN},
    }


def test_read_scores_ignores_other_executions() -> None:
    """A row of the same ligand from an execution that is not the run's never counts."""
    rows = [
        pose_row("a", 5.0, execution=RUN, row_id="own"),
        pose_row("a", 99.0, execution=FOREIGN, row_id="foreign"),
        pose_row("b", 99.0, execution=FOREIGN, row_id="foreign-only"),
    ]

    client = client_with(rows)

    frame = read(client, ["a", "b"])

    assert scores_by_ligand(frame) == {"a": 5.0}
    assert list(frame["compute_job_id"]) == [RUN]
    assert [call["filter"]["compute_job_id"] for call in client.results.calls] == [
        {"in": [RUN]}
    ] * len(client.results.calls), "every request names the run's own executions"


def test_read_scores_drops_rows_the_server_did_not_filter_out() -> None:
    """Even a server that ignores the filter cannot bring in another run's or protein's rows."""
    rows = [
        pose_row("a", 5.0, row_id="own"),
        pose_row("a", 99.0, execution=FOREIGN, row_id="foreign"),
        pose_row("a", 98.0, protein="protein-2", row_id="other-protein"),
        pose_row("zz", 97.0, row_id="other-ligand"),
        pose_row("a", 96.0, execution=None, row_id="no-execution"),  # type: ignore[arg-type]
    ]

    frame = read(client_with(rows, apply_filters=False), ["a"])

    assert scores_by_ligand(frame) == {"a": 5.0}
    assert list(frame["pose_id"]) == ["own"]


def test_read_scores_keeps_a_row_that_does_not_name_its_protein() -> None:
    """A row whose data has no protein id was selected by the server's protein filter: kept."""
    frame = read(
        client_with([pose_row("a", 5.0, protein=None)], apply_filters=False), ["a"]
    )

    assert scores_by_ligand(frame) == {"a": 5.0}


def test_read_scores_second_pass_finds_poses_without_best_flag() -> None:
    """Ligands with no scored best pose are asked for again without the flag, and only they."""
    rows = [
        pose_row("flagged", 5.0, best=True),
        pose_row("unflagged", 6.0, best=False, row_id="u1"),
        pose_row("unflagged", 7.0, best=None, row_id="u2"),
        pose_row("reference-only", best=True, row_id="ref"),
    ]
    client = client_with(rows)

    frame = read(client, ["flagged", "unflagged", "reference-only", "absent"])

    assert scores_by_ligand(frame) == {"flagged": 5.0, "unflagged": 7.0}
    first, second = client.results.calls
    assert "best_pose" in first["filter"]
    assert "best_pose" not in second["filter"]
    assert second["filter"]["ligand_id"] == {
        "in": ["unflagged", "reference-only", "absent"]
    }


def test_read_scores_scores_a_flagged_ligand_from_its_flagged_poses_alone() -> None:
    """A ligand with a flagged pose is never asked again, so an unflagged higher pose is not read."""
    rows = [
        pose_row("a", 5.0, execution="e1", best=True),
        pose_row("a", 9.0, execution="e2", best=False),
        pose_row("b", 6.0, execution="e2", best=False),
    ]
    client = client_with(rows)

    frame = read(client, ["a", "b"], execution_ids=["e1", "e2"])

    assert scores_by_ligand(frame) == {"a": 5.0, "b": 6.0}
    second = client.results.calls[1]
    assert second["filter"]["ligand_id"] == {"in": ["b"]}, (
        "only the ligands with no flagged pose are asked again"
    )


def test_read_scores_makes_no_second_pass_when_every_ligand_has_a_best_pose() -> None:
    """When the first answer scores every ligand, there is exactly one request."""
    client = client_with([pose_row("a", 5.0), pose_row("b", 6.0)])

    read(client, ["a", "b"])

    assert len(client.results.calls) == 1


def test_read_scores_batches_ligand_ids_by_500() -> None:
    """Ligands are asked for 500 at a time, each batch with its own request."""
    ligands = [f"l{i}" for i in range(1201)]
    client = client_with(
        [pose_row(ligand, float(i)) for i, ligand in enumerate(ligands)]
    )

    frame = read(client, ligands)

    batches = [call["filter"]["ligand_id"]["in"] for call in client.results.calls]
    assert [len(batch) for batch in batches] == [500, 500, 201]
    assert [ligand for batch in batches for ligand in batch] == ligands
    assert len(frame) == 1201


def test_read_scores_second_pass_is_per_batch() -> None:
    """A missing ligand is asked again with its own batch, not with the others."""
    ligands = [f"l{i}" for i in range(600)]
    rows = [pose_row(ligand, 1.0) for ligand in ligands if ligand != "l550"]
    client = client_with(rows)

    frame = read(client, ligands)

    sizes = [len(call["filter"]["ligand_id"]["in"]) for call in client.results.calls]
    assert sizes == [500, 100, 1]
    assert client.results.calls[-1]["filter"]["ligand_id"] == {"in": ["l550"]}
    assert len(frame) == 599


def test_read_scores_reads_a_repeated_ligand_once() -> None:
    """A ligand id given twice is asked for once and appears once."""
    client = client_with([pose_row("a", 5.0)])

    frame = read(client, ["a", "a", "a"])

    assert client.results.calls[0]["filter"]["ligand_id"] == {"in": ["a"]}
    assert len(frame) == 1


def test_read_scores_uses_unlimited_paging() -> None:
    """Every request pages without a limit, asks for poses only and never uses the keyword id."""
    client = client_with([pose_row("a", 5.0, best=None)])

    read(client, ["a"])

    assert len(client.results.calls) == 2
    for call in client.results.calls:
        assert call["limit"] is None
        assert call["page_size"] == 1000
        assert call["result_type"] == "pose"
        assert call["compute_job_id"] is None
        assert call["select"] == [
            "id",
            "compute_job_id",
            "tool_version",
            "measured_at",
            "data",
        ], "the ligand id is read from data, which every recorded row carries"


# -- read_scores: the fallback for a refused operator -------------------------------


def _refused(status: int = 400) -> DeepOriginException:
    """Return the error the client raises when the platform refuses a request."""
    return DeepOriginException(
        title="Request to platform API failed.",
        message="Unsupported operator 'in' for compute_job_id",
        http_status=status,
    )


def test_read_scores_falls_back_when_in_operator_is_refused() -> None:
    """A refused ``in`` becomes one search per execution, with the same result."""
    rows = [
        pose_row("a", 5.0, execution="e1"),
        pose_row("b", 6.0, execution="e2"),
        pose_row("a", 99.0, execution=FOREIGN),
    ]
    client = client_with(rows, refuse_in=_refused())

    frame = read(client, ["a", "b"], execution_ids=["e1", "e2"])

    assert scores_by_ligand(frame) == {"a": 5.0, "b": 6.0}
    filters = [call["filter"]["compute_job_id"] for call in client.results.calls]
    assert filters == [{"in": ["e1", "e2"]}, {"eq": "e1"}, {"eq": "e2"}]
    assert all(call["compute_job_id"] is None for call in client.results.calls)


def test_read_scores_remembers_that_the_in_operator_is_refused() -> None:
    """After the first refusal, later batches never try the operator again."""
    ligands = [f"l{i}" for i in range(501)]
    client = client_with(
        [pose_row(ligand, 1.0, execution="e1") for ligand in ligands],
        refuse_in=_refused(422),
    )

    frame = read(client, ligands, execution_ids=["e1", "e2"])

    operators = [
        next(iter(call["filter"]["compute_job_id"])) for call in client.results.calls
    ]
    assert operators == ["in", "eq", "eq"], "the operator is tried once, not per batch"
    assert len(frame) == 501


def test_read_scores_batches_the_execution_ids_it_asks_for() -> None:
    """The execution ids are chunked like the ligand ids, so one filter cannot grow without bound."""
    executions_asked = [f"e{i}" for i in range(EXECUTION_ID_QUERY_BATCH_SIZE + 1)]
    client = client_with([pose_row("a", 5.0, execution="e0")])

    frame = read(client, ["a"], execution_ids=executions_asked)

    chunks = [call["filter"]["compute_job_id"]["in"] for call in client.results.calls]
    assert [len(chunk) for chunk in chunks] == [EXECUTION_ID_QUERY_BATCH_SIZE, 1]
    assert [identifier for chunk in chunks for identifier in chunk] == executions_asked
    assert scores_by_ligand(frame) == {"a": 5.0}


def test_read_scores_joins_what_the_execution_chunks_found() -> None:
    """A ligand scored in a later chunk of executions is read as well as one in the first."""
    executions_asked = [f"e{i}" for i in range(EXECUTION_ID_QUERY_BATCH_SIZE + 1)]
    last = executions_asked[-1]
    client = client_with(
        [
            pose_row("a", 5.0, execution="e0"),
            pose_row("b", 6.0, execution=last),
        ]
    )

    frame = read(client, ["a", "b"], execution_ids=executions_asked)

    assert scores_by_ligand(frame) == {"a": 5.0, "b": 6.0}


def test_read_scores_reads_each_execution_once_when_the_in_operator_is_refused() -> (
    None
):
    """The fallback does not multiply the ligand batches by the executions."""
    ligands = [f"l{i}" for i in range(501)]
    client = client_with(
        [pose_row(ligand, 1.0, execution="e1") for ligand in ligands],
        refuse_in=_refused(422),
    )

    frame = read(client, ligands, execution_ids=["e1", "e2"])

    operators = [
        next(iter(call["filter"]["compute_job_id"])) for call in client.results.calls
    ]
    assert operators == ["in", "eq", "eq"], "one request per execution, for the call"
    assert all(
        "ligand_id" not in call["filter"] for call in client.results.calls[1:]
    ), "the fallback reads the execution whole and keeps the ligands it wants"
    assert len(frame) == 501


def test_read_scores_keeps_the_flagged_and_the_unflagged_whole_reads_apart() -> None:
    """After a refusal, a ligand with no flagged pose is read again from every execution, without the flag.

    The rows kept for the call belong to the flag they were asked with: the
    flagged answer holds no row of a ligand whose poses are all unflagged.
    """
    client = client_with(
        [
            pose_row("a", 5.0, execution="e1"),
            pose_row("b", 3.0, execution="e2", best=False),
        ],
        refuse_in=_refused(422),
    )

    frame = read(client, ["a", "b"], execution_ids=["e1", "e2"])

    calls = client.results.calls
    assert [next(iter(call["filter"]["compute_job_id"])) for call in calls] == [
        "in",
        "eq",
        "eq",
        "eq",
        "eq",
    ]
    assert ["best_pose" in call["filter"] for call in calls[1:]] == [
        True,
        True,
        False,
        False,
    ], "the unflagged pass asks every execution again, without the flag"
    assert scores_by_ligand(frame) == {"a": 5.0, "b": 3.0}


def test_read_scores_names_no_filter_it_cannot_know_was_refused(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A refusal is reported as what it is, with the platform's own words, and only once it is worked around."""
    client = client_with([pose_row("a", 5.0)], refuse_in=_refused())

    with caplog.at_level("WARNING", logger="deeporigin.drug_discovery.sharded_docking"):
        read(client, ["a"])

    assert len(caplog.records) == 1
    message = caplog.records[0].getMessage()
    assert "Unsupported operator 'in' for compute_job_id" in message
    assert "refused the 'in' operator on compute_job_id" not in message


def test_read_scores_does_not_remember_a_refusal_it_could_not_work_around() -> None:
    """When the fallback is refused too, nothing is recorded about the filter."""
    client = client_with([], refuse_in=_refused())
    original = client.results.get

    def refuse_everything(**kwargs: Any) -> Any:
        original(**kwargs)
        raise _refused()

    client.results.get = refuse_everything  # type: ignore[method-assign]

    with pytest.raises(DeepOriginException):
        read(client, ["a"])

    assert [
        next(iter(call["filter"]["compute_job_id"])) for call in client.results.calls
    ] == [
        "in",
        "eq",
    ]


@pytest.mark.parametrize(
    "error",
    [
        _refused(500),
        _refused(401),
        PlatformRestrictionError("limit reached", http_status=400),
        TimeoutError("timed out"),
    ],
)
def test_read_scores_does_not_fall_back_on_other_errors(error: BaseException) -> None:
    """Only a refused filter is worked around; any other failure reaches the caller."""
    client = client_with([pose_row("a", 5.0)], refuse_in=error)

    with pytest.raises(type(error)):
        read(client, ["a"])

    assert len(client.results.calls) == 1


def test_read_scores_raises_when_the_one_execution_search_is_refused_too() -> None:
    """If the fallback is refused as well, the error is not swallowed."""
    client = client_with([], refuse_in=_refused())
    original = client.results.get

    def refuse_everything(**kwargs: Any) -> Any:
        original(**kwargs)
        raise _refused()

    client.results.get = refuse_everything  # type: ignore[method-assign]

    with pytest.raises(DeepOriginException):
        read(client, ["a"])


def test_read_scores_does_not_read_a_malformed_answer_as_no_results() -> None:
    """An answer without a list of rows stops with a stage error, never with 'no scores'."""
    for response in ({"data": None}, {"meta": {}}, ["x"], "oops"):
        client = client_with([], response=response)
        with pytest.raises(StageError):
            read(client, ["a"])


def test_read_scores_skips_rows_that_are_not_records() -> None:
    """A stray non-mapping row or a row without data is ignored."""
    rows: list[Any] = [
        "stray",
        None,
        {"id": "x", "ligand_id": "a", "compute_job_id": RUN, "data": "text"},
        pose_row("a", 5.0),
    ]

    frame = read(client_with(rows, apply_filters=False), ["a"])

    assert scores_by_ligand(frame) == {"a": 5.0}


# -- read_scores: a malformed answer from the real result wrapper ------------------


class ScriptedSearch:
    """A platform client whose result-explorer search answers from a script.

    It is what :class:`~deeporigin.platform.results.Results` is built on, so a
    test can drive the real wrapper instead of a fake that already answers in
    the normalised shape.
    """

    org_key = "test-org"
    project_id = None

    def __init__(self, bodies: list[Any]) -> None:
        self.bodies = list(bodies)
        self.calls: list[dict[str, Any]] = []

    def post_json(self, url: str, *, body: dict[str, Any]) -> Any:
        """Record the call and answer with the next scripted body."""
        self.calls.append({"url": url, "body": copy.deepcopy(body)})
        return self.bodies.pop(0) if self.bodies else {"data": [], "meta": {}}


def real_results_client(bodies: list[Any]) -> SimpleNamespace:
    """Return a client whose ``results`` is the real wrapper over a scripted search."""
    search = ScriptedSearch(bodies)
    client = SimpleNamespace(results=Results(search))
    client.search = search
    return client


@pytest.mark.parametrize(
    "body",
    [
        {"items": [pose_row("a", 5.0)], "total": 1},
        {"error": "boom", "statusCode": 500},
        {"meta": {}},
        {"data": None},
        {"data": "oops"},
        ["x"],
    ],
    ids=["other-key", "error-envelope", "meta-only", "null-data", "text-data", "list"],
)
def test_read_scores_stops_when_the_platform_answers_without_rows(body: Any) -> None:
    """An answer that is not a listing of rows stops the read instead of reading as no scores."""
    client = real_results_client([body])

    with pytest.raises(StageError):
        read(client, ["a"])


def test_read_scores_reads_a_healthy_answer_through_the_result_wrapper() -> None:
    """The guard lets a normal answer through: the same read returns the score it carries."""
    client = real_results_client([{"data": [pose_row("a", 5.0)], "meta": {}}])

    frame = read(client, ["a"])

    assert scores_by_ligand(frame) == {"a": 5.0}


def test_read_scores_reads_an_empty_listing_as_no_scores() -> None:
    """An empty listing is an answer, not a malformed one: no error, no scores, both passes made."""
    client = real_results_client([{"data": [], "meta": {}}, {"data": [], "meta": {}}])

    frame = read(client, ["a"])

    assert frame.empty
    assert list(frame.columns) == OUTPUT_COLUMNS
    assert len(client.search.calls) == 2


def test_read_scores_stops_when_a_later_page_is_not_a_listing() -> None:
    """A search that breaks after its first page is not read as the rows of that page."""
    client = real_results_client(
        [
            {"data": [pose_row("a", 5.0)], "meta": {"nextCursor": "next"}},
            {"items": [pose_row("b", 9.0)]},
        ]
    )

    with pytest.raises(StageError):
        read(client, ["a", "b"])

    assert len(client.search.calls) == 2


# -- read_scores: empty and invalid input ------------------------------------------


def test_read_scores_empty_inputs_make_no_calls() -> None:
    """With no ligands or no executions there is nothing to ask, and nothing is asked."""
    client = client_with([pose_row("a", 5.0)])

    no_ligands = read(client, [])
    no_executions = read(client, ["a"], execution_ids=[])

    for frame in (no_ligands, no_executions):
        assert frame.empty
        assert list(frame.columns) == OUTPUT_COLUMNS
        assert str(frame["pose_score"].dtype) == "float64"
        assert str(frame["constrained"].dtype) == "boolean"
    assert client.results.calls == []


def test_read_scores_with_nothing_found_is_an_empty_frame() -> None:
    """Ligands without any row give an empty frame with the columns, not an error."""
    frame = read(client_with([]), ["a", "b"])

    assert frame.empty
    assert list(frame.columns) == OUTPUT_COLUMNS


@pytest.mark.parametrize("protein", ["", None, 5])
def test_read_scores_requires_a_protein(protein: Any) -> None:
    """Reading without a protein would mix proteins: refused even before looking at the ids."""
    client = client_with([])

    with pytest.raises(ValueError, match="protein_id"):
        read_scores(client, ligand_ids=[], execution_ids=[], protein_id=protein)

    assert client.results.calls == []


@pytest.mark.parametrize(
    ("ligands", "executions", "name"),
    [
        (["a", None], [RUN], "ligand_ids"),
        (["a", ""], [RUN], "ligand_ids"),
        ("abc", [RUN], "ligand_ids"),
        (["a"], [None], "execution_ids"),
        (["a"], RUN, "execution_ids"),
    ],
)
def test_read_scores_rejects_ids_that_are_not_text(
    ligands: Any, executions: Any, name: str
) -> None:
    """An id that is not a non-empty string is refused before any request."""
    client = client_with([])

    with pytest.raises(ValueError, match=name):
        read_scores(
            client, ligand_ids=ligands, execution_ids=executions, protein_id=PROTEIN
        )

    assert client.results.calls == []


# -- CostLedger ------------------------------------------------------------------------


def executions(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Build the frame ``list_run_executions`` returns, from short row descriptions.

    Each row needs ``status`` and may give ``quote``, ``step``, ``started_at``,
    ``started_known``, ``confirmed`` and ``status_reason`` (defaults: a docking
    row whose ``startedAt`` is known, that carries no billing transaction and
    that has no status reason).
    """
    full = []
    for i, row in enumerate(rows):
        started_at = row.get("started_at")
        full.append(
            {
                "name": f"cw:abcdefgh:dock:{i}:000000",
                "execution_id": f"e{i}",
                "status": row["status"],
                "created_at": f"2026-01-01T10:00:0{i % 10}.000Z",
                "started_at": started_at,
                "started_known": row.get("started_known", True),
                "confirmed": row.get("confirmed", False),
                "quote": row.get("quote", math.nan),
                "step": row.get("step", EXECUTION_STEP_DOCK),
                "index": str(i),
                "hash": "000000",
                "status_reason": row.get("status_reason"),
                "tool_key": "deeporigin.constrained-docking",
            }
        )
    frame = pd.DataFrame(full)
    frame["quote"] = frame["quote"].astype("float64")
    frame["started_known"] = frame["started_known"].astype("bool")
    frame["confirmed"] = frame["confirmed"].astype("bool")
    return frame


def test_ledger_reserve_release_and_remaining() -> None:
    """Reserving sets an amount aside, refuses what does not fit, and release gives one back."""
    ledger = CostLedger(100.0)

    assert ledger.cap == 100.0
    assert ledger.committed == 0.0
    assert ledger.remaining == 100.0
    for name in ("cap", "committed", "reserved", "remaining"):
        with pytest.raises(AttributeError):
            setattr(
                ledger, name, 1.0
            )  # read-only: only reserve, release and rederive change it
    assert ledger.reserve(40.0) is True
    assert (ledger.reserved, ledger.remaining) == (40.0, 60.0)
    assert ledger.reserve(60.5) is False
    assert (ledger.reserved, ledger.remaining) == (40.0, 60.0)
    assert ledger.reserve(60.0) is True, "an amount that fits exactly is allowed"
    assert (ledger.reserved, ledger.remaining) == (100.0, 0.0)
    assert ledger.reserve(0.0) is True, "nothing needs no room"
    assert ledger.reserve(0.01) is False
    ledger.release(40.0)
    assert (ledger.reserved, ledger.remaining) == (60.0, 40.0)
    ledger.release(1000.0)
    assert ledger.reserved == 60.0, "what was never set aside cannot be given back"
    ledger.release(60.0)
    assert (ledger.reserved, ledger.remaining) == (0.0, 100.0)
    assert ledger.committed == 0.0


def test_ledger_remaining_is_zero_at_the_cap_despite_rounding() -> None:
    """Quotes that reach the cap with a rounding error leave no room, and no negative room."""
    ledger = CostLedger(0.3)
    ledger.reserve(0.1)
    ledger.confirm(0.1)
    ledger.reserve(0.2)
    ledger.confirm(0.2)

    assert ledger.committed > 0.3, "the sum of the quotes is just over the cap"
    assert ledger.remaining == 0.0
    assert ledger.reserve(0.0) is True, "the tolerance is read the same way here"
    assert ledger.reserve(0.01) is False


def test_ledger_remaining_still_shows_a_real_overspend() -> None:
    """A run resumed with a cap below what it already spent shows the shortfall."""
    ledger = CostLedger(10.0)

    ledger.rederive(executions([{"status": "Completed", "quote": 12.0}]))

    assert ledger.remaining == -2.0


def test_ledger_without_a_cap_always_reserves() -> None:
    """With no cap every reservation succeeds and nothing is left to report."""
    ledger = CostLedger()

    assert ledger.cap is None
    assert ledger.remaining is None
    assert ledger.reserve(1e12) is True
    assert ledger.reserved == 1e12
    assert ledger.remaining is None


def test_ledger_reserve_counts_the_committed_total() -> None:
    """What was confirmed counts against the cap together with what is reserved."""
    ledger = CostLedger.from_executions(
        executions([{"status": "Completed", "quote": 60.0}]), cap=100.0
    )

    assert ledger.committed == 60.0
    assert ledger.remaining == 40.0
    assert ledger.reserve(41.0) is False
    assert ledger.reserve(40.0) is True
    assert ledger.remaining == 0.0


def test_ledger_ignores_rounding_noise_at_the_cap() -> None:
    """Decimal prices that add up to the cap fit, although their float sum is a hair over."""
    ledger = CostLedger(0.3)

    assert ledger.reserve(0.1) is True
    assert ledger.reserve(0.2) is True
    assert ledger.reserve(0.001) is False
    ledger.release(0.1)
    ledger.release(0.2)
    assert ledger.reserved == 0.0


def test_the_cost_tolerance_covers_the_float_sum_of_twelve_prices() -> None:
    """The shared tolerance is wider than the noise in a sum of decimal prices and far below any price."""
    prices = [0.23] * 12
    running = 0.0
    for price in prices:
        running += price

    assert running != 2.76, "a float sum of decimal prices is not exact"
    assert sum(prices) != 2.76, "and compensating the sum does not make it exact"
    assert running - 2.76 <= DOCKING_COST_TOLERANCE
    assert DOCKING_COST_TOLERANCE < 1e-6


def test_ledger_remaining_can_be_negative_when_the_cap_is_lower_than_what_was_spent() -> (
    None
):
    """A resumed run with a lower cap shows a negative remainder and reserves nothing."""
    ledger = CostLedger.from_executions(
        executions([{"status": "Completed", "quote": 80.0}]), cap=50.0
    )

    assert ledger.remaining == -30.0
    assert ledger.reserve(0.5) is False


def test_ledger_rederive_counts_confirmed_and_ignores_quoted() -> None:
    """Only quotes that were confirmed are committed; parked and refused ones are not."""
    rows = executions(
        [
            {"status": "Running", "quote": 10.0},
            {"status": "Completed", "quote": 5.0},
            {"status": "Quoted", "quote": 7.0},
            {"status": "FailedQuotation", "quote": 3.0},
            {"status": "InsufficientFunds", "quote": 2.0},
            {"status": "Completed", "quote": 99.0, "step": EXECUTION_STEP_ENUM},
            {"status": "Completed"},
        ]
    )
    ledger = CostLedger(1000.0)

    assert ledger.rederive(rows) == 15.0
    assert ledger.committed == 15.0


def test_ledger_counts_failed_and_completed_quotes() -> None:
    """A confirmed shard costs what it was quoted whether it finished or failed."""
    rows = executions(
        [
            {"status": "Failed", "quote": 4.0},
            {"status": "Completed", "quote": 6.0},
            {"status": "Running", "quote": 1.0},
            {"status": "Created", "quote": 2.0},
        ]
    )

    assert CostLedger.from_executions(rows, cap=None).committed == 13.0


def test_ledger_ignores_cancelled_never_started_quote() -> None:
    """A quote cancelled before it started (a startedAt that is present and null) is free."""
    rows = executions(
        [
            {
                "status": "Cancelled",
                "quote": 50.0,
                "started_known": True,
                "started_at": None,
            }
        ]
    )

    assert CostLedger.from_executions(rows, cap=None).committed == 0.0


def test_ledger_counts_a_cancelled_execution_that_ran_or_was_confirmed() -> None:
    """A cancelled execution counts once it started or was confirmed, never before."""
    rows = executions(
        [
            {"status": "Cancelled", "quote": 5.0, "started_at": "2026-01-01T10:00:00Z"},
            {"status": "Cancelled", "quote": 7.0, "started_known": False},
            {"status": "Cancelled", "quote": 9.0, "confirmed": True},
        ]
    )

    assert CostLedger.from_executions(rows, cap=None).committed == 14.0


def test_cap_stop_then_raised_cap_does_not_double_count() -> None:
    """After a stop on the cap the cancelled quotes cost nothing, so a raised cap pays only once."""
    rows = executions(
        [
            {"status": "Cancelled", "quote": 100.0, "started_known": True},
            {"status": "Cancelled", "quote": 100.0, "started_known": True},
            {"status": "Running", "quote": 100.0, "started_at": "2026-01-01T10:00:00Z"},
        ]
    )

    stopped = CostLedger.from_executions(rows, cap=100.0)
    raised = CostLedger.from_executions(rows, cap=250.0)

    assert stopped.committed == 100.0
    assert stopped.reserve(100.0) is False, (
        "the cap that stopped the run still stops it"
    )
    assert raised.committed == 100.0, "only the confirmed shard is held"
    assert raised.reserve(100.0) is True, "the next shard fits the raised cap"
    assert raised.reserve(100.0) is False, "a third full shard does not fit"
    assert raised.remaining == 50.0


def test_ledger_rederive_clears_reservations() -> None:
    """A re-derivation takes the platform's total and drops every reservation."""
    ledger = CostLedger(100.0)
    ledger.reserve(30.0)

    first = ledger.rederive(executions([{"status": "Completed", "quote": 10.0}]))
    ledger.reserve(20.0)
    second = ledger.rederive(executions([{"status": "Completed", "quote": 4.0}]))

    assert first == 10.0
    assert second == 4.0
    assert ledger.committed == 4.0, "the total is replaced, not added to"
    assert ledger.reserved == 0.0
    assert ledger.remaining == 96.0


def no_executions() -> pd.DataFrame:
    """Return a listing that shows nothing, with the columns of a real one."""
    return executions([{"status": "Completed"}]).iloc[0:0]


def test_ledger_confirm_moves_a_reserved_quote_to_committed_without_changing_the_room() -> (
    None
):
    """A confirmed quote counts as committed at once, and what is left under the cap stays."""
    ledger = CostLedger(100.0)
    assert ledger.reserve(30.0) is True
    assert ledger.reserve(20.0) is True

    ledger.confirm(30.0)

    assert (ledger.committed, ledger.reserved, ledger.remaining) == (30.0, 20.0, 50.0)
    assert ledger.reserve(51.0) is False
    assert ledger.reserve(50.0) is True


def test_ledger_rederive_never_goes_below_what_the_owner_confirmed() -> None:
    """A listing that shows nothing, or too little, cannot free the room of a confirmed quote."""
    ledger = CostLedger(100.0)
    ledger.reserve(40.0)
    ledger.confirm(40.0)

    assert ledger.rederive(no_executions()) == 40.0
    assert ledger.committed == 40.0
    assert ledger.rederive(executions([{"status": "Quoted", "quote": 40.0}])) == 40.0
    assert ledger.reserve(61.0) is False, "the cap counts the confirmed quote"
    assert ledger.reserve(60.0) is True


def test_ledger_rederive_takes_the_listing_when_it_shows_more_than_was_confirmed() -> (
    None
):
    """The floor is a floor: earlier spending the listing shows is counted, nothing is added twice."""
    ledger = CostLedger(100.0)
    ledger.reserve(10.0)
    ledger.confirm(10.0)
    earlier = {"status": "Completed", "quote": 25.0}
    this_one = {"status": "Running", "quote": 10.0}

    assert ledger.rederive(executions([earlier, this_one])) == 35.0
    assert ledger.rederive(executions([this_one])) == 10.0, "the floor, not the sum"
    assert ledger.rederive(executions([earlier])) == 25.0


def test_ledger_without_a_confirm_is_replaced_by_the_listing_as_before() -> None:
    """A ledger that was never given a listing or a confirm follows the listings down."""
    ledger = CostLedger(100.0)

    assert ledger.rederive(executions([{"status": "Completed", "quote": 80.0}])) == 80.0
    assert ledger.rederive(no_executions()) == 0.0


def test_ledger_derived_from_a_listing_keeps_what_that_listing_showed() -> None:
    """The committed total of the first listing is the floor: a blind later listing cannot lower it."""
    ledger = CostLedger.from_executions(
        executions([{"status": "Completed", "quote": 80.0}]), cap=100.0
    )

    assert ledger.rederive(no_executions()) == 80.0
    assert ledger.committed == 80.0


def test_ledger_derived_from_a_listing_still_follows_a_listing_that_shows_more() -> (
    None
):
    """The floor does not stop the total from rising with what the platform shows."""
    ledger = CostLedger.from_executions(
        executions([{"status": "Completed", "quote": 80.0}]), cap=100.0
    )

    shown = executions(
        [
            {"status": "Completed", "quote": 80.0},
            {"status": "Running", "quote": 5.0},
        ]
    )

    assert ledger.rederive(shown) == 85.0


def test_ledger_confirms_add_up_and_never_free_reservations_below_zero() -> None:
    """Several confirms add to the floor; confirming more than was reserved leaves reserved at zero."""
    ledger = CostLedger(100.0)
    ledger.reserve(5.0)

    ledger.confirm(5.0)
    ledger.confirm(7.0)

    assert (ledger.committed, ledger.reserved) == (12.0, 0.0)
    assert ledger.rederive(no_executions()) == 12.0


_LEDGER_LOGGER = "deeporigin.drug_discovery.sharded_docking"


def test_ledger_release_of_an_amount_never_set_aside_keeps_the_other_reservations(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An unmatched release frees nothing, so it cannot spend another shard's room."""
    ledger = CostLedger(100.0)
    assert ledger.reserve(60.0) is True
    assert ledger.reserve(30.0) is True

    with caplog.at_level("ERROR", logger=_LEDGER_LOGGER):
        ledger.release(60.0)
        ledger.release(60.0)

    assert ledger.reserved == 30.0, "the second release frees nothing"
    assert ledger.reserve(80.0) is False, "the live reservation still holds its room"
    assert ledger.reserve(70.0) is True
    assert len(caplog.records) == 1


def test_ledger_release_of_each_reservation_frees_exactly_its_own_room() -> None:
    """Two reservations of the same amount are given back one by one, not both at once."""
    ledger = CostLedger(100.0)
    ledger.reserve(40.0)
    ledger.reserve(40.0)

    ledger.release(40.0)

    assert ledger.reserved == 40.0
    ledger.release(40.0)
    assert ledger.reserved == 0.0


def test_ledger_release_of_a_keyed_reservation_frees_only_that_shard(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Two shards quoted the same amount keep their own room when one is given back twice."""
    ledger = CostLedger(100.0)
    assert ledger.reserve(40.0, key="shard-a") is True
    assert ledger.reserve(40.0, key="shard-b") is True

    with caplog.at_level("ERROR", logger=_LEDGER_LOGGER):
        ledger.release(40.0, key="shard-a")
        ledger.release(40.0, key="shard-a")

    assert ledger.reserved == 40.0, "the second release cannot free the live shard"
    assert ledger.reserve(100.0) is False, "the live shard still holds its room"
    assert len(caplog.records) == 1
    ledger.confirm(40.0, key="shard-b")
    assert (ledger.reserved, ledger.committed) == (0.0, 40.0)


def test_ledger_confirm_of_a_key_that_was_never_set_aside_keeps_the_other_shards(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A confirm naming an unknown shard is still spending and frees no other shard's room."""
    ledger = CostLedger(100.0)
    ledger.reserve(40.0, key="shard-a")
    ledger.reserve(40.0, key="shard-b")

    with caplog.at_level("ERROR", logger=_LEDGER_LOGGER):
        ledger.confirm(40.0, key="shard-c")

    assert (ledger.committed, ledger.reserved) == (40.0, 80.0)
    assert len(caplog.records) == 1


def test_ledger_does_not_set_the_same_shard_aside_twice(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A key that is already set aside is refused, so one shard cannot hold two rooms."""
    ledger = CostLedger(100.0)
    assert ledger.reserve(40.0, key="shard-a") is True

    with caplog.at_level("ERROR", logger=_LEDGER_LOGGER):
        assert ledger.reserve(40.0, key="shard-a") is False

    assert ledger.reserved == 40.0
    assert len(caplog.records) == 1
    ledger.release(40.0, key="shard-a")
    assert ledger.reserve(40.0, key="shard-a") is True, "it can be set aside again"
    assert ledger.reserved == 40.0


def test_ledger_release_without_a_key_leaves_the_keyed_reservations_alone() -> None:
    """An unkeyed release takes an unkeyed reservation and never a shard that named itself."""
    ledger = CostLedger(100.0)
    ledger.reserve(40.0, key="shard-a")
    ledger.reserve(40.0)

    ledger.release(40.0)
    assert ledger.reserved == 40.0, "the unkeyed reservation is the one given back"

    ledger.release(40.0)
    assert ledger.reserved == 40.0, "the keyed shard keeps its room"
    ledger.release(40.0, key="shard-a")
    assert ledger.reserved == 0.0


def test_ledger_confirm_of_an_amount_never_set_aside_keeps_the_other_reservations(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A confirm that no reservation matches is still spending, and frees nobody else's room."""
    ledger = CostLedger(100.0)
    ledger.reserve(60.0)
    ledger.reserve(30.0)

    with caplog.at_level("ERROR", logger=_LEDGER_LOGGER):
        ledger.confirm(45.0)

    assert (ledger.committed, ledger.reserved) == (45.0, 90.0)
    assert ledger.reserve(0.5) is False
    assert len(caplog.records) == 1


def test_ledger_rederive_reports_the_reservations_it_clears(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Re-deriving in the middle of a wave throws live reservations away, and says so."""
    ledger = CostLedger(100.0)
    ledger.reserve(60.0)

    with caplog.at_level("WARNING", logger=_LEDGER_LOGGER):
        committed = ledger.rederive(
            executions([{"status": "Completed", "quote": 20.0}])
        )

    assert (committed, ledger.reserved) == (20.0, 0.0)
    assert len(caplog.records) == 1
    assert "reservation" in caplog.records[0].getMessage()


def test_ledger_rederive_is_quiet_when_nothing_is_outstanding(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A re-derivation between waves has nothing to throw away and says nothing."""
    ledger = CostLedger(100.0)
    ledger.reserve(60.0)
    ledger.confirm(60.0)

    with caplog.at_level("WARNING", logger=_LEDGER_LOGGER):
        ledger.rederive(executions([{"status": "Completed", "quote": 60.0}]))

    assert caplog.records == []


@pytest.mark.parametrize("amount", [-1.0, math.nan, math.inf, True, "5", None])
def test_ledger_confirm_rejects_bad_amounts(amount: Any) -> None:
    """A bad amount changes nothing."""
    ledger = CostLedger(100.0)
    ledger.reserve(10.0)

    with pytest.raises(ValueError, match="amount"):
        ledger.confirm(amount)

    assert (ledger.committed, ledger.reserved) == (0.0, 10.0)
    assert ledger.rederive(no_executions()) == 0.0


def test_ledger_of_no_executions_is_zero() -> None:
    """An empty listing, with or without columns, commits nothing."""
    empty_with_columns = executions([{"status": "Completed"}]).iloc[0:0]

    assert CostLedger.from_executions(empty_with_columns, cap=1.0).committed == 0.0
    assert CostLedger.from_executions(pd.DataFrame(), cap=1.0).committed == 0.0


def test_ledger_warns_about_a_confirmed_execution_without_a_quote(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A confirmed shard whose quote cannot be read adds nothing, and the log says so."""
    rows = executions(
        [
            {"status": "Completed", "quote": 6.0},
            {"status": "Running"},
            {"status": "Quoted"},
            {"status": "Cancelled", "started_known": True},
            {"status": "Completed", "step": EXECUTION_STEP_ENUM},
        ]
    )

    with caplog.at_level("WARNING", logger="deeporigin.drug_discovery.sharded_docking"):
        committed = CostLedger.from_executions(rows, cap=None).committed

    assert committed == 6.0
    messages = [record.getMessage() for record in caplog.records]
    assert len(messages) == 1
    assert messages[0].startswith("1 confirmed docking execution")


def test_ledger_does_not_warn_when_every_confirmed_execution_has_a_quote(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """No warning when nothing is missing."""
    rows = executions([{"status": "Completed", "quote": 6.0}, {"status": "Quoted"}])

    with caplog.at_level("WARNING", logger="deeporigin.drug_discovery.sharded_docking"):
        CostLedger.from_executions(rows, cap=None)

    assert caplog.records == []


_REJECTED_AT_CREATE = {
    "code": "SubmissionFailed",
    "detail": [{"check_name": "element_check"}],
}


def test_ledger_does_not_warn_about_an_execution_that_was_never_quoted(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A shard rejected at create time, and one not yet quoted, hide no spending."""
    rows = executions(
        [
            {"status": "Failed", "status_reason": _REJECTED_AT_CREATE},
            {"status": "Created"},
            {"status": "Completed", "quote": 6.0},
        ]
    )

    with caplog.at_level("WARNING", logger="deeporigin.drug_discovery.sharded_docking"):
        committed = CostLedger.from_executions(rows, cap=None).committed

    assert committed == 6.0
    assert caplog.records == []


def test_ledger_still_warns_about_a_failed_shard_that_was_not_a_rejection(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Only the create-time rejection is exempt: any other failed shard without a quote is reported."""
    rows = executions(
        [
            {"status": "Failed", "status_reason": _REJECTED_AT_CREATE},
            {"status": "Failed", "status_reason": "the engine stopped"},
            {
                "status": "Failed",
                "status_reason": {"code": "OtherCode", "detail": ["a problem"]},
            },
            {"status": "Completed", "quote": 6.0},
        ]
    )

    with caplog.at_level("WARNING", logger="deeporigin.drug_discovery.sharded_docking"):
        CostLedger.from_executions(rows, cap=None)

    messages = [record.getMessage() for record in caplog.records]
    assert len(messages) == 1
    assert messages[0].startswith("2 confirmed docking execution")


def test_ledger_warns_about_an_execution_that_was_quoted_but_reads_no_quote(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A shard that is running, or that the listing shows as confirmed, is still reported."""
    rows = executions(
        [
            {"status": "Running"},
            {"status": "Created", "confirmed": True},
            {"status": "Failed", "status_reason": "the engine stopped"},
            {"status": "Completed", "quote": 6.0},
        ]
    )

    with caplog.at_level("WARNING", logger="deeporigin.drug_discovery.sharded_docking"):
        CostLedger.from_executions(rows, cap=None)

    messages = [record.getMessage() for record in caplog.records]
    assert len(messages) == 1
    assert messages[0].startswith("3 confirmed docking execution")


def test_ledger_counts_a_rejection_reason_that_a_finished_execution_carries(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The exemption is for a row that is Failed without a quote: the reason alone does not grant it."""
    rows = executions(
        [
            {"status": "Failed", "status_reason": _REJECTED_AT_CREATE},
            {"status": "Completed", "status_reason": _REJECTED_AT_CREATE},
            {"status": "Completed", "quote": 6.0},
        ]
    )

    with caplog.at_level("WARNING", logger="deeporigin.drug_discovery.sharded_docking"):
        committed = CostLedger.from_executions(rows, cap=None).committed

    assert committed == 6.0
    messages = [record.getMessage() for record in caplog.records]
    assert len(messages) == 1
    assert messages[0].startswith("1 confirmed docking execution")


def test_ledger_reads_rows_that_have_no_status_reason_column(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The ledger does not need the status reason: without it every unquoted shard is reported."""
    rows = executions(
        [{"status": "Completed", "quote": 6.0}, {"status": "Failed"}]
    ).drop(columns=["status_reason"])

    with caplog.at_level("WARNING", logger="deeporigin.drug_discovery.sharded_docking"):
        committed = CostLedger.from_executions(rows, cap=None).committed

    assert committed == 6.0
    messages = [record.getMessage() for record in caplog.records]
    assert len(messages) == 1
    assert messages[0].startswith("1 confirmed docking execution")


@pytest.mark.parametrize("cap", [10**400, -(10**400)])
def test_ledger_refuses_a_cap_too_large_for_a_float(cap: Any) -> None:
    """A whole number no float can hold is refused as a cap, with the field named."""
    with pytest.raises(ValueError, match="cap"):
        CostLedger(cap)

    with pytest.raises(ValueError, match="amount"):
        CostLedger(100.0).reserve(10**400)


def test_ledger_names_a_missing_column() -> None:
    """Rows that lack a column the total needs are refused with the column named."""
    rows = executions([{"status": "Completed", "quote": 1.0}]).drop(
        columns=["started_known"]
    )

    with pytest.raises(ValueError, match="started_known"):
        CostLedger(None).rederive(rows)


def test_ledger_total_equals_the_run_listing_total() -> None:
    """The ledger and the listing of runs agree on what a run has committed."""
    run_id = "abcdefgh-0000-0000-0000-000000000000"
    dtos = [
        _dto(run_id, "0", "Completed", 10.0),
        _dto(run_id, "1", "Quoted", 20.0),
        _dto(run_id, "2", "Cancelled", 30.0, started_at=None),
        _dto(run_id, "3", "Cancelled", 40.0, started_at="2026-01-01T10:00:00.000Z"),
        _dto(run_id, "4", "Failed", 50.0, started_at="2026-01-01T10:00:00.000Z"),
    ]
    client = SimpleNamespace(
        executions=SimpleNamespace(list=lambda **_: {"data": dtos})
    )

    rows = list_run_executions(client, run_id=run_id, project_id="project-1")
    ledger = CostLedger.from_executions(rows, cap=None)
    runs = list_runs(client, project_id="project-1")

    assert ledger.committed == 100.0
    assert runs.loc[0, "committed_cost"] == ledger.committed


_UNSET = object()


def _dto(
    run_id: str,
    index: str,
    status: str,
    quote: float,
    *,
    started_at: Any = _UNSET,
) -> dict[str, Any]:
    """Return an execution as the platform lists it, with a quote."""
    dto: dict[str, Any] = {
        "executionId": f"id-{index}",
        "name": execution_name(run_id, EXECUTION_STEP_DOCK, index, {"shard": index}),
        "status": status,
        "session": run_id,
        "projectId": "project-1",
        "createdAt": f"2026-01-01T10:00:0{index}.000Z",
        "quotationResult": {"successfulQuotations": [{"priceTotal": quote}]},
        "tool": {"key": "deeporigin.constrained-docking"},
    }
    if started_at is not _UNSET:
        dto["startedAt"] = started_at
    return dto


@pytest.mark.parametrize(
    "amount", [-1.0, -0.01, math.nan, math.inf, -math.inf, True, "5", None]
)
def test_ledger_rejects_bad_amounts(amount: Any) -> None:
    """An amount must be a finite number of at least zero; a bad one changes nothing."""
    ledger = CostLedger(100.0)
    ledger.reserve(10.0)

    with pytest.raises(ValueError, match="amount"):
        ledger.reserve(amount)
    with pytest.raises(ValueError, match="amount"):
        ledger.release(amount)

    assert (ledger.committed, ledger.reserved) == (0.0, 10.0)


@pytest.mark.parametrize("cap", [-1.0, math.nan, math.inf, True, "100"])
def test_ledger_rejects_a_bad_cap(cap: Any) -> None:
    """A cap that is not a finite number of at least zero is refused; NaN would never stop anything."""
    with pytest.raises(ValueError, match="cap"):
        CostLedger(cap)
    with pytest.raises(ValueError, match="cap"):
        CostLedger.from_executions(pd.DataFrame(), cap=cap)


def test_ledger_with_a_zero_cap_reserves_nothing_but_zero() -> None:
    """A cap of zero is a cap: only an amount of zero fits."""
    ledger = CostLedger(0.0)

    assert ledger.reserve(0.0) is True
    assert ledger.reserve(0.5) is False


_THREAD_WAIT = 60.0
"""Seconds a test waits for its threads: far above what they need, so a slow runner cannot trip it."""


def _run_threads(threads: list[threading.Thread]) -> None:
    """Start the threads and wait for all of them, failing instead of hanging if one never ends."""
    for thread in threads:
        thread.daemon = True
        thread.start()
    for thread in threads:
        thread.join(timeout=_THREAD_WAIT)
    assert not any(thread.is_alive() for thread in threads), "a thread did not finish"


def _reserve_from_many_threads(ledger: CostLedger, n_threads: int) -> list[bool]:
    """Have ``n_threads`` threads each reserve 1.0 at the same moment; return the answers."""
    start = threading.Barrier(n_threads, timeout=_THREAD_WAIT)
    outcomes: list[bool] = []
    guard = threading.Lock()

    def reserve_once() -> None:
        start.wait()
        result = ledger.reserve(1.0)
        with guard:
            outcomes.append(result)

    _run_threads([threading.Thread(target=reserve_once) for _ in range(n_threads)])
    return outcomes


def test_ledger_is_thread_safe() -> None:
    """Many threads reserving and releasing leave consistent totals, and the cap holds."""
    previous = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)  # make the threads interleave as often as possible
    try:
        for _ in range(30):
            ledger = CostLedger(10.0)
            outcomes = _reserve_from_many_threads(ledger, 64)

            assert sum(outcomes) == 10, "exactly the amounts that fit were reserved"
            assert ledger.reserved == 10.0
            assert ledger.remaining == 0.0

        churn = CostLedger(None)

        def reserve_and_release() -> None:
            for _ in range(500):
                churn.reserve(2.0)
                churn.release(2.0)

        _run_threads([threading.Thread(target=reserve_and_release) for _ in range(16)])
    finally:
        sys.setswitchinterval(previous)

    assert churn.reserved == 0.0


class _SlowCap(float):
    """A cap whose arithmetic is slow, which widens the window between a check and its update."""

    def __add__(self, other: Any) -> float:
        time.sleep(0.002)
        return float.__add__(self, other)


def test_ledger_reserve_checks_and_updates_as_one_step() -> None:
    """Even when the check is slow, two threads never both fit into the last of the cap."""
    ledger = CostLedger(10.0)
    ledger._cap = _SlowCap(10.0)  # make the check slow; the lock must still cover it

    outcomes = _reserve_from_many_threads(ledger, 32)

    assert sum(outcomes) == 10
    assert ledger.reserved == 10.0


def test_ledger_rederive_is_safe_beside_reservations() -> None:
    """Re-deriving while other threads reserve never raises and leaves a consistent state."""
    ledger = CostLedger(None)
    rows = executions([{"status": "Completed", "quote": 3.0}])
    errors: list[BaseException] = []

    def churn() -> None:
        try:
            for _ in range(300):
                ledger.reserve(1.0)
                ledger.release(1.0)
        except BaseException as error:  # noqa: BLE001
            errors.append(error)

    def rederive() -> None:
        try:
            for _ in range(300):
                assert ledger.rederive(rows) == 3.0
        except BaseException as error:  # noqa: BLE001
            errors.append(error)

    _run_threads(
        [threading.Thread(target=churn) for _ in range(4)]
        + [threading.Thread(target=rederive)]
    )

    assert errors == []
    assert ledger.committed == 3.0
    assert ledger.reserved == 0.0


def test_the_room_under_the_cap_includes_the_tolerance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A quote that reaches the cap plus the tolerance is allowed; one beyond it is not."""
    monkeypatch.setattr(sharded_docking, "DOCKING_COST_TOLERANCE", 0.125)
    ledger = CostLedger(1.0)

    assert ledger.reserve(1.125) is True
    assert ledger.remaining == 0.0
    assert CostLedger(1.0).reserve(1.25) is False


def test_what_is_left_within_the_tolerance_is_none_and_beyond_it_is_something(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The room left is snapped to nothing only when it is no more than the tolerance."""
    monkeypatch.setattr(sharded_docking, "DOCKING_COST_TOLERANCE", 0.125)
    inside = CostLedger(1.0)
    beyond = CostLedger(1.0)
    inside.reserve(0.875)
    beyond.reserve(0.75)

    assert inside.remaining == 0.0
    assert beyond.remaining == 0.25


def test_giving_back_what_was_not_reserved_is_logged_and_changes_nothing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A release that matches no reservation is a mistake of the caller: it is reported, not applied."""
    ledger = CostLedger(10.0)
    ledger.reserve(4.0)

    with caplog.at_level(logging.ERROR, logger=sharded_docking.logger.name):
        ledger.release(4.0)

    assert caplog.records == []

    with caplog.at_level(logging.ERROR, logger=sharded_docking.logger.name):
        ledger.release(4.0)

    assert any(
        "no such reservation is outstanding" in record.getMessage()
        for record in caplog.records
    )
    assert ledger.reserved == 0.0


@pytest.mark.parametrize("method", ["release", "confirm"])
def test_a_call_without_a_key_matches_an_amount_within_the_tolerance_and_no_other(
    method: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Without a key the amount is all there is to go by, and amounts a hair apart are equal."""
    monkeypatch.setattr(sharded_docking, "DOCKING_COST_TOLERANCE", 0.125)
    ledger = CostLedger(100.0)
    ledger.reserve(4.0)

    with caplog.at_level(logging.ERROR, logger=sharded_docking.logger.name):
        getattr(ledger, method)(4.0 + 0.1)

    assert ledger.reserved == 0.0, "an amount within the tolerance matches"
    assert caplog.records == []

    ledger.reserve(4.0)
    with caplog.at_level(logging.ERROR, logger=sharded_docking.logger.name):
        getattr(ledger, method)(4.0 + 0.2)

    assert ledger.reserved == 4.0, "an amount beyond the tolerance matches nothing"
    assert len(caplog.records) == 1


@pytest.mark.parametrize("method", ["release", "confirm"])
def test_a_call_under_a_key_that_is_not_outstanding_names_the_key_in_the_log(
    method: str, caplog: pytest.LogCaptureFixture
) -> None:
    """The error says which shard asked, and the room of the shard that did hold some is kept."""
    ledger = CostLedger(100.0)
    ledger.reserve(4.0, key="shard-a")

    with caplog.at_level(logging.ERROR, logger=sharded_docking.logger.name):
        getattr(ledger, method)(4.0, key="shard-b")

    assert [
        record.getMessage()
        for record in caplog.records
        if "'shard-b'" in record.getMessage()
    ]
    assert ledger.reserved == 4.0, "the room of shard-a is kept"


class _NoPlatform:
    """A client that fails the test when anything on it is used."""

    def __getattr__(self, name: str) -> Any:
        """Refuse every attribute."""
        raise AssertionError(f"the platform was used: {name}")


@pytest.mark.parametrize(
    ("ligands", "executions"),
    [([], ["exec-1"]), (["L1"], []), ([], [])],
)
def test_nothing_to_read_costs_no_platform_call(
    ligands: list[str], executions: list[str]
) -> None:
    """With no ligand or no execution to read from there is nothing to ask the platform."""
    got = read_scores(
        _NoPlatform(),  # type: ignore[arg-type]
        ligand_ids=ligands,
        execution_ids=executions,
        protein_id=PROTEIN,
    )

    assert got.empty


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"effort": 0}, "effort must be 1 to 5, got 0"),
        ({"effort": 6}, "effort must be 1 to 5, got 6"),
        ({"batch_size": 0}, "batch_size must be at least 1, got 0"),
        ({"shard_size": 0}, f"shard_size must be at least {MIN_SHARD_SIZE}, got 0"),
        ({"max_parallel_shards": 0}, "max_parallel_shards must be at least 1, got 0"),
        ({"max_gap_rounds": -1}, "max_gap_rounds must be at least 0, got -1"),
    ],
)
def test_an_integer_setting_out_of_range_names_the_range_it_must_be_in(
    kwargs: dict[str, int], message: str
) -> None:
    """A setting with an upper bound says "from to", one without says "at least", and both say what was given."""
    with pytest.raises(ValueError, match=re.escape(message)):
        DockingSettings(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"effort": 1},
        {"effort": 5},
        {"batch_size": 1},
        {"max_gap_rounds": 0},
    ],
)
def test_an_integer_setting_at_the_edge_of_its_range_is_accepted(
    kwargs: dict[str, int],
) -> None:
    """The bounds are inclusive."""
    settings = DockingSettings(**kwargs)

    for name, value in kwargs.items():
        assert getattr(settings, name) == value


# -- a result search that does not answer with a page -------------------------------

NOT_A_PAGE = [
    pytest.param({"error": "backend unavailable"}, id="error-envelope"),
    pytest.param({"data": None, "meta": {}}, id="data-null"),
    pytest.param({"data": "oops"}, id="data-not-a-list"),
    pytest.param(None, id="no-body"),
]


def _client_answering(answer: Any) -> SimpleNamespace:
    """Build a client whose result search answers ``answer`` to a pose search."""
    return SimpleNamespace(results=SimpleNamespace(get_poses=lambda **_: answer))


def _ligand(ligand_id: str) -> Ligand:
    """Build a ligand that has the id ``ligand_id``."""
    ligand = Ligand.from_smiles("C")
    ligand.id = ligand_id
    return ligand


@pytest.mark.parametrize("answer", NOT_A_PAGE)
def test_the_undocked_ligands_are_not_guessed_from_an_answer_that_is_not_a_page(
    answer: Any,
) -> None:
    """Without a list of rows every ligand would look undocked, so the read says it could not be made."""
    docking = SimpleNamespace(
        client=_client_answering(answer),
        id="exec-1",
        ligands=[_ligand("L1"), _ligand("L2")],
    )

    with pytest.raises(DeepOriginException) as caught:
        Docking.get_undocked_ligands(docking)

    assert "exec-1" in str(caught.value)
    assert "did not answer with a list of rows" in str(caught.value)


def test_the_undocked_ligands_are_the_ones_without_a_row() -> None:
    """A list of rows, even an empty one, is an answer: the ligands it holds no row for did not dock."""
    ligands = [_ligand("L1"), _ligand("L2"), _ligand("L3")]
    rows = [{"data": {"ligand_id": "L1"}}, {"data": {"ligand_id": "L3"}}]
    docking = SimpleNamespace(
        client=_client_answering({"data": rows}), id="exec-1", ligands=ligands
    )

    undocked = Docking.get_undocked_ligands(docking)

    assert isinstance(undocked, LigandSet)
    assert [ligand.id for ligand in undocked] == ["L2"]
    docking.client = _client_answering({"data": []})
    assert [ligand.id for ligand in Docking.get_undocked_ligands(docking)] == [
        "L1",
        "L2",
        "L3",
    ]


@pytest.mark.parametrize("answer", NOT_A_PAGE[:3])
def test_the_poses_of_an_answer_that_is_not_a_page_are_reported_as_no_rows(
    answer: Any,
) -> None:
    """A body with no list of rows is the same as no rows for the loader: its own error, not a TypeError."""
    with pytest.raises(ValueError, match="No pose results found"):
        load_poses_from_result_explorer("exec-1", client=_client_answering(answer))
