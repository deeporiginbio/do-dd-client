"""Local mock-server tests for :class:`~deeporigin.drug_discovery.admet.Admet`."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd
import pytest

from deeporigin.drug_discovery import Admet, Ligand
from deeporigin.exceptions import DeepOriginException
from deeporigin.platform.constants import TOOL_KEYS_AND_VERSIONS
from deeporigin.utils.constants import (
    ADMET_WORKFLOW_LIGAND_THRESHOLD,
    INLINE_LIGAND_CAP,
)
from tests.conftest import assert_quote_only_execution, check_tool_exists
from tests.mock_server.routers.tools import (
    MOCK_ADMET_ENDPOINTS,
    MOCK_ADMET_FAILURE_SMILES,
    _synthesize_admet_prediction_row,
)

if TYPE_CHECKING:
    from deeporigin.platform.client import DeepOriginClient

_ADMET_PROPERTIES = ["hERG_classification", "AMES_classification"]


def _assert_tool_available(client: DeepOriginClient) -> None:
    """Require the mock admet-properties definition."""
    cfg = TOOL_KEYS_AND_VERSIONS["admet"]
    assert check_tool_exists(client, cfg["tool_key"], cfg["tool_version"])


def _definition_enum(client: DeepOriginClient) -> list[str]:
    """Endpoint enum from the mock tool definition (independent of Admet)."""
    cfg = TOOL_KEYS_AND_VERSIONS["admet"]
    definition = client.tools.get(
        tool_key=cfg["tool_key"],
        tool_version=cfg["tool_version"],
    )
    return definition["inputs"]["properties"]["properties"]["items"]["enum"]


def test_admet_construct_copies_definition_enum(client: DeepOriginClient) -> None:
    """``Admet(...)`` fills ``properties`` from the live tool definition."""
    _assert_tool_available(client)
    ligand = Ligand.from_smiles("CCO")
    job = Admet(ligands=[ligand], client=client)

    enum = _definition_enum(client)
    assert enum == list(MOCK_ADMET_ENDPOINTS)
    assert job.properties == enum
    assert isinstance(job.properties, list)
    assert "Fu_regression" in job.properties
    assert job.tool_version == "2"


def test_admet_constructor_rejects_properties_kwarg(
    client: DeepOriginClient,
) -> None:
    """The constructor does not take ``properties=``."""
    ligand = Ligand.from_smiles("CCO")
    with pytest.raises(TypeError):
        Admet(  # ty:ignore[unexpected-keyword]
            ligands=[ligand],
            properties=_ADMET_PROPERTIES,
            client=client,
        )


def test_admet_properties_assign_and_inplace_trim(client: DeepOriginClient) -> None:
    """Draft ``properties`` can be replaced or trimmed in place."""
    _assert_tool_available(client)
    ligand = Ligand.from_smiles("CCO")
    job = Admet(ligands=[ligand], client=client)

    job.properties = list(_ADMET_PROPERTIES)
    assert job.properties == _ADMET_PROPERTIES

    job.properties.remove("AMES_classification")
    assert job.properties == ["hERG_classification"]

    with pytest.raises(ValueError, match="Unknown"):
        job.properties = ["not_an_endpoint"]
    with pytest.raises(ValueError, match="non-empty"):
        job.properties = []
    with pytest.raises(ValueError, match="duplicates"):
        job.properties = ["hERG_classification", "hERG_classification"]


def test_admet_run_sends_full_enum_when_untrimmed(
    client: DeepOriginClient,
) -> None:
    """Untrimmed ``run()`` sends the definition enum, not an omitted field."""
    _assert_tool_available(client)
    ligand = Ligand.from_smiles("CCO")
    job = Admet(ligands=[ligand], client=client)
    enum = list(job.properties)

    inputs = job._make_inputs()
    assert inputs["properties"] == enum

    df = job.run()

    assert isinstance(job.properties, tuple)
    assert list(job.properties) == enum
    for prop in enum:
        assert prop in df.columns
    with pytest.raises(AttributeError, match="execution id"):
        job.properties = ["hERG_classification"]


def test_admet_run_returns_dataframe(client: DeepOriginClient) -> None:
    """Normal ``run()`` returns a DataFrame with deterministic mock predictions."""
    _assert_tool_available(client)

    lig1 = Ligand.from_smiles("CCO")
    lig2 = Ligand.from_smiles("CCN")
    job = Admet(ligands=[lig1, lig2], client=client)
    job.properties = list(_ADMET_PROPERTIES)

    df = job.run()

    assert isinstance(df, pd.DataFrame)
    assert len(df) == 2
    for prop in _ADMET_PROPERTIES:
        assert prop in df.columns
    assert job.status == "Completed"
    assert job.id is not None
    assert isinstance(job.properties, tuple)

    lid1 = lig1.id or "0"
    expected_lig1 = _synthesize_admet_prediction_row(
        smiles="CCO",
        ligand_id=str(lid1),
        requested=_ADMET_PROPERTIES,
    )
    row1 = df[df["ligand_id"].astype(str) == str(lid1)].iloc[0]
    for prop in _ADMET_PROPERTIES:
        assert row1[prop] == expected_lig1[prop]


def test_admet_run_quote_true(client: DeepOriginClient) -> None:
    """``run(quote=True)`` returns the job with estimate; no prediction DataFrame."""
    _assert_tool_available(client)

    ligand = Ligand.from_smiles("CCO")
    job = Admet(ligands=[ligand], client=client)
    job.properties = list(_ADMET_PROPERTIES)
    result = job.run(quote=True)

    assert result is job
    assert ligand.id is None
    assert_quote_only_execution(job)
    assert isinstance(job.properties, tuple)


def test_admet_run_rejects_cleared_properties(client: DeepOriginClient) -> None:
    """In-place empty ``properties`` fails at ``run()``."""
    _assert_tool_available(client)
    ligand = Ligand.from_smiles("CCO")
    job = Admet(ligands=[ligand], client=client)
    job.properties.clear()
    with pytest.raises(ValueError, match="non-empty"):
        job.run()


def test_admet_make_inputs_defaults_method_to_togo(client: DeepOriginClient) -> None:
    """Default ``method`` is Togo and is omitted from inputs (tool default)."""
    _assert_tool_available(client)

    ligand = Ligand.from_smiles("CCO")
    job = Admet(ligands=[ligand], client=client)
    job.properties = list(_ADMET_PROPERTIES)
    inputs = job._make_inputs()

    assert job.method == "togo"
    assert "method" not in inputs
    assert inputs["properties"] == _ADMET_PROPERTIES


def test_admet_make_inputs_includes_method(client: DeepOriginClient) -> None:
    """``method`` is forwarded to the tool inputs payload."""
    _assert_tool_available(client)

    ligand = Ligand.from_smiles("CCO")
    job = Admet(
        ligands=[ligand],
        method="maplight",
        client=client,
    )
    job.properties = list(_ADMET_PROPERTIES)
    inputs = job._make_inputs()

    assert inputs["method"] == "maplight"
    assert inputs["properties"] == _ADMET_PROPERTIES


def test_admet_from_dto_restores_recorded_properties(
    client: DeepOriginClient,
) -> None:
    """``from_dto`` restores the subset that ran; it does not refetch latest."""
    _assert_tool_available(client)
    ligand = Ligand.from_smiles("CCO")
    job = Admet(ligands=[ligand], client=client)
    job.properties = list(_ADMET_PROPERTIES)
    job.run()
    assert job.dto is not None

    restored = Admet.from_dto(job.dto, client=client)
    assert restored.id == job.id
    assert restored.properties == tuple(_ADMET_PROPERTIES)
    assert isinstance(restored.properties, tuple)
    with pytest.raises(AttributeError, match="execution id"):
        restored.properties = ["hERG_classification"]


def _historical_omit_dto() -> dict:
    """Completed Admet DTO whose stored inputs omitted properties."""
    return {
        "executionId": "admet-historical-omit",
        "status": "Completed",
        "tool": {
            "key": TOOL_KEYS_AND_VERSIONS["admet"]["tool_key"],
            "version": "0.8.4",
        },
        "userInputs": {
            "ligands": [{"smiles": "CCO", "id": "0"}],
        },
        "jobOutputs": {
            "admet_properties": [
                {
                    "smiles": "CCO",
                    "ligand_id": "0",
                    "hERG_classification": 0.1,
                }
            ]
        },
    }


def test_admet_from_dto_omitted_properties_stays_none(
    client: DeepOriginClient,
) -> None:
    """A historical payload that omitted properties keeps ``properties is None``."""
    restored = Admet.from_dto(_historical_omit_dto(), client=client)
    assert restored.properties is None
    assert restored.ligands[0].smiles == "CCO"
    assert restored.method == "togo"


def test_admet_duplicate_makes_properties_writable(
    client: DeepOriginClient,
) -> None:
    """``duplicate()`` clears ``id`` and returns a mutable properties list."""
    _assert_tool_available(client)
    ligand = Ligand.from_smiles("CCO")
    job = Admet(ligands=[ligand], client=client)
    job.properties = list(_ADMET_PROPERTIES)
    job.run()

    copy = job.duplicate()
    assert copy.id is None
    assert isinstance(copy.properties, list)
    copy.properties = ["hERG_classification"]
    assert copy.properties == ["hERG_classification"]


def test_admet_from_dto_duplicate_can_assign_properties(
    client: DeepOriginClient,
) -> None:
    """``from_dto`` then ``duplicate()`` fetches the enum so assignment works."""
    _assert_tool_available(client)
    ligand = Ligand.from_smiles("CCO")
    job = Admet(ligands=[ligand], client=client)
    job.properties = list(_ADMET_PROPERTIES)
    job.run()
    assert job.dto is not None

    restored = Admet.from_dto(job.dto, client=client)
    copy = restored.duplicate()
    assert copy.id is None
    copy.properties = ["hERG_classification"]
    assert copy.properties == ["hERG_classification"]


def test_admet_from_dto_duplicate_fills_omitted_properties(
    client: DeepOriginClient,
) -> None:
    """``duplicate()`` of an omitted-properties DTO fills the live enum."""
    _assert_tool_available(client)
    restored = Admet.from_dto(_historical_omit_dto(), client=client)
    assert restored.properties is None

    copy = restored.duplicate()
    enum = _definition_enum(client)
    assert copy.id is None
    assert copy.properties == enum
    assert isinstance(copy.properties, list)
    copy.properties.remove("AMES_classification")
    assert "AMES_classification" not in copy.properties


def test_admet_run_quoted_parks_without_dataframe(client: DeepOriginClient) -> None:
    """When cost requires confirmation, ``run()`` returns ``None`` (Docking parity)."""

    _assert_tool_available(client)
    ligand = Ligand.from_smiles("CCO")
    job = Admet(ligands=[ligand], client=client)
    job.properties = list(_ADMET_PROPERTIES)
    # Force a Quoted response without using quote=True (approve cap below estimate).
    result = job.run(approve_amount=0)
    assert result is None
    assert job.status == "Quoted"


def test_admet_start_above_inline_cap_uses_ligands_file(
    client: DeepOriginClient,
) -> None:
    """Batches above the inline cap submit ``ligands_file`` and ``ligands_count``."""

    _assert_tool_available(client)
    n = INLINE_LIGAND_CAP + 1
    ligands = [Ligand.from_smiles("CCO")] * n
    job = Admet(ligands=ligands, client=client)
    inputs = job._make_inputs()
    assert "ligands" not in inputs
    assert inputs["ligands_count"] == n
    remote = inputs["ligands_file"]
    assert remote.startswith("admet-properties/ligand-lists/")

    job.properties = list(_ADMET_PROPERTIES)
    job.start()
    dto = job._dto or {}
    stored = dto.get("userInputs") or {}
    assert stored.get("ligands_file") == remote
    assert stored.get("ligands_count") == n

    job.wait(timeout=30.0, poll_interval=0.1)
    assert job.status == "Completed"
    df = job.get_results()
    assert len(df) == n
    for prop in _ADMET_PROPERTIES:
        assert prop in df.columns


def test_admet_batch_size_sent_on_workflow_paths_only(
    client: DeepOriginClient,
) -> None:
    """``batch_size`` becomes ``batchSize`` on file/project runs, not inline ones."""

    _assert_tool_available(client)
    many = [Ligand.from_smiles("CCO")] * (INLINE_LIGAND_CAP + 1)
    assert Admet(ligands=many, client=client)._make_inputs().get("batchSize") is None

    file_job = Admet(ligands=many, batch_size=50, client=client)
    assert file_job.batch_size == 50
    assert file_job._make_inputs()["batchSize"] == 50
    project_inputs = Admet(ligands=[], batch_size=60, client=client)._make_inputs()
    assert project_inputs["batchSize"] == 60
    inline = Admet(ligands=[Ligand.from_smiles("CCO")], batch_size=50, client=client)
    assert "batchSize" not in inline._make_inputs()

    with pytest.raises(ValueError, match="batch_size must be at least 50"):
        Admet(ligands=many, batch_size=49, client=client)

    file_job.properties = list(_ADMET_PROPERTIES)
    file_job.start()
    restored = Admet.from_dto(file_job._dto or {}, client=client)
    assert restored.batch_size == 50


def test_admet_recompute_sends_recompute(client: DeepOriginClient) -> None:
    """``recompute=True`` on run()/start() becomes the tool's ``recompute`` input."""
    _assert_tool_available(client)

    default = Admet(ligands=[Ligand.from_smiles("CCO")], client=client)
    default.properties = list(_ADMET_PROPERTIES)
    default.run()
    assert "recompute" not in (default._dto or {}).get("userInputs", {})

    inline = Admet(ligands=[Ligand.from_smiles("CCO")], client=client)
    inline.properties = list(_ADMET_PROPERTIES)
    inline.run(recompute=True)
    assert (inline._dto or {})["userInputs"]["recompute"] is True

    many = [Ligand.from_smiles("CCO")] * (INLINE_LIGAND_CAP + 1)
    file_job = Admet(ligands=many, client=client)
    file_job.properties = list(_ADMET_PROPERTIES)
    file_job.start(recompute=True)
    assert (file_job._dto or {})["userInputs"]["recompute"] is True
    assert Admet.from_dto(file_job._dto or {}, client=client)._recompute is True


def test_admet_run_rejects_workflow_scale_batch(client: DeepOriginClient) -> None:
    """``run()`` refuses 101+ ligands."""

    n = ADMET_WORKFLOW_LIGAND_THRESHOLD
    job = Admet(ligands=[Ligand.from_smiles("CCO")] * n, client=client)
    with pytest.raises(ValueError, match="run\\(\\) supports at most"):
        job.run()


def test_admet_project_wide_start(client: DeepOriginClient) -> None:
    """``ligands=[]`` submits ``project.id`` from ``client.project_id``."""

    _assert_tool_available(client)
    job = Admet(ligands=[], client=client)
    job.properties = list(_ADMET_PROPERTIES)
    inputs = job._make_inputs()
    assert inputs["project"]["id"] == client.project_id
    assert "ligands" not in inputs
    job.start()
    assert job.id is not None
    job.wait(timeout=30.0, poll_interval=0.1)
    assert job.status == "Completed"
    df = job.get_results()
    assert len(df) >= 1
    for prop in _ADMET_PROPERTIES:
        assert prop in df.columns


def test_admet_fetch_results_across_executions(client: DeepOriginClient) -> None:
    """``fetch_results`` merges predictions stored by earlier executions."""
    _assert_tool_available(client)

    ligand = Ligand.from_smiles("CC(C)CO")
    first = Admet(ligands=[ligand], client=client)
    first.properties = ["hERG_classification"]
    first.run()
    second = Admet(ligands=[ligand], client=client)
    second.properties = ["AMES_classification"]
    second.run()

    df = Admet.fetch_results(ligand, properties=_ADMET_PROPERTIES, client=client)

    assert list(df["ligand_id"]) == [ligand.id]
    assert df[_ADMET_PROPERTIES].notna().all().all()


def test_admet_fetch_results_warns_on_missing_property(
    client: DeepOriginClient,
) -> None:
    """Requested endpoints with no stored value warn and come back as NaN."""
    _assert_tool_available(client)

    ligand = Ligand.from_smiles("OCC(O)CO")
    job = Admet(ligands=[ligand], client=client)
    job.properties = ["hERG_classification"]
    job.run()

    with pytest.warns(UserWarning, match="AMES_classification"):
        df = Admet.fetch_results(ligand, properties=_ADMET_PROPERTIES, client=client)

    assert df["AMES_classification"].isna().all()


def test_admet_fetch_results_raises_when_nothing_stored(
    client: DeepOriginClient,
) -> None:
    """Ligands without stored predictions raise instead of returning empty."""
    _assert_tool_available(client)

    with pytest.raises(DeepOriginException, match="No stored ADMET predictions"):
        Admet.fetch_results(Ligand.from_smiles("OCCCCCCCCCO"), client=client)


def test_admet_get_results_points_skipped_ligands_to_fetch_results(
    client: DeepOriginClient,
) -> None:
    """An execution that skipped every ligand names ``fetch_results`` in its error."""
    _assert_tool_available(client)
    dto = {
        **_historical_omit_dto(),
        "executionId": "__no_result_rows__",
        "jobOutputs": {"admet_properties": []},
        "progressReport": {"toolProgress": {"skipped_ligands": 1, "processed": 0}},
    }
    job = Admet.from_dto(dto, client=client)

    with pytest.raises(DeepOriginException, match="fetch_results"):
        job.get_results(dto)


def test_admet_get_results_skip_hint_without_job_ligands(
    client: DeepOriginClient,
) -> None:
    """Project runs have no job.ligands, so the hint does not suggest it."""
    _assert_tool_available(client)
    dto = {
        **_historical_omit_dto(),
        "executionId": "__no_result_rows__",
        "userInputs": {"project": {"id": client.project_id}},
        "jobOutputs": {"admet_properties": []},
        "progressReport": {"toolProgress": {"skipped_ligands": 1, "processed": 0}},
    }
    job = Admet.from_dto(dto, client=client)

    with pytest.raises(DeepOriginException, match="<the ligands you ran>"):
        job.get_results(dto)


def test_admet_fetch_results_names_failed_ligands(client: DeepOriginClient) -> None:
    """Ligands whose last attempt failed get a ``recompute=True`` hint, not "never run"."""
    _assert_tool_available(client)
    good = Ligand.from_smiles("CCCO")
    bad = Ligand.from_smiles(MOCK_ADMET_FAILURE_SMILES[0])
    job = Admet(ligands=[good, bad], client=client)
    job.properties = list(_ADMET_PROPERTIES)
    job.run()

    with pytest.warns(UserWarning, match="recompute=True") as record:
        df = Admet.fetch_results(
            [good, bad], properties=_ADMET_PROPERTIES, client=client
        )

    assert list(df["ligand_id"]) == [good.id]
    message = str(record[0].message)
    assert bad.id in message
    assert "no stored predictions" not in message


def test_admet_get_results_points_failed_skips_to_recompute(
    client: DeepOriginClient,
) -> None:
    """Ligands skipped after a failed attempt get a recompute=True hint, not fetch_results."""
    _assert_tool_available(client)
    dto = {
        **_historical_omit_dto(),
        "executionId": "__no_result_rows__",
        "jobOutputs": {"admet_properties": []},
        "progressReport": {"toolProgress": {"skipped_ligands": 0, "known_failures": 1}},
    }
    job = Admet.from_dto(dto, client=client)

    with pytest.raises(DeepOriginException, match="recompute=True") as excinfo:
        job.get_results(dto)
    assert "fetch_results" not in str(excinfo.value)


def test_admet_fetch_results_failure_on_subset_reports_other_properties(
    client: DeepOriginClient,
) -> None:
    """A failure for one property does not hide properties that were never run."""
    _assert_tool_available(client)
    good = Ligand.from_smiles("CCCCO")
    bad = Ligand.from_smiles(MOCK_ADMET_FAILURE_SMILES[1])
    job = Admet(ligands=[good, bad], client=client)
    job.properties = ["hERG_classification"]
    job.run()

    with pytest.warns(UserWarning) as record:
        Admet.fetch_results([good, bad], properties=_ADMET_PROPERTIES, client=client)

    message = str(record[0].message)
    assert "no stored predictions" in message
    assert "recompute=True" in message


def test_admet_fetch_results_warns_on_ligand_without_predictions(
    client: DeepOriginClient,
) -> None:
    """Ligands with no stored predictions warn and are left out of the table."""
    _assert_tool_available(client)

    scored = Ligand.from_smiles("CCOCCO")
    Admet(ligands=[scored], client=client).run()
    unscored = Ligand.from_smiles("CCOCCOCCO")
    unscored.id = "lig-never-scored"

    with pytest.warns(UserWarning, match="1 ligand\\(s\\) have no stored predictions"):
        df = Admet.fetch_results([scored, unscored], client=client)

    assert list(df["ligand_id"]) == [scored.id]


def test_admet_fetch_results_rejects_unknown_property(
    client: DeepOriginClient,
) -> None:
    """Endpoint names are checked against the tool definition before querying."""
    _assert_tool_available(client)
    ligand = Ligand.from_smiles("CCO")
    ligand.id = "lig-any"

    with pytest.raises(ValueError, match="Did you mean.*'hERG_classification'"):
        Admet.fetch_results(ligand, properties=["herg_classification"], client=client)


def test_admet_get_results_warns_on_partial_skip(client: DeepOriginClient) -> None:
    """Rows this execution computed are returned with a warning about skips."""
    _assert_tool_available(client)
    dto = {
        **_historical_omit_dto(),
        "executionId": "__no_result_rows__",
        "progressReport": {"toolProgress": {"skipped_ligands": 2, "processed": 1}},
    }
    job = Admet.from_dto(dto, client=client)

    with pytest.warns(UserWarning, match="2 ligand\\(s\\) were skipped"):
        df = job.get_results(dto)

    assert list(df["ligand_id"]) == ["0"]


def test_admet_force_is_a_deprecated_alias_of_recompute(
    client: DeepOriginClient,
) -> None:
    """``force=True`` still recomputes, and says to use ``recompute=``."""
    job = Admet(ligands=[Ligand.from_smiles("CCO")], client=client)
    with pytest.warns(FutureWarning, match="recompute=") as ran:
        job.run(force=True)
    assert job._recompute is True
    assert ran[0].filename == __file__

    many = [Ligand.from_smiles("CCO")] * (INLINE_LIGAND_CAP + 1)
    started = Admet(ligands=many, client=client)
    started.properties = list(_ADMET_PROPERTIES)
    with pytest.warns(FutureWarning, match="recompute=") as begun:
        started.start(force=True)
    assert started._recompute is True
    assert begun[0].filename == __file__
