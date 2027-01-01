"""Unit tests for Enumerator payload construction, validation and rehydration.

Nothing here talks to a platform: the payload is built and read back, and the
constructor creates its client from the environment without a request.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path
import re
from typing import Any

from beartype.roar import BeartypeCallHintParamViolation
import pytest

from deeporigin.drug_discovery import Enumerator, Ligand
from deeporigin.exceptions import DeepOriginException, PlatformRestrictionError
from deeporigin.platform.constants import TOOL_KEYS_AND_VERSIONS
from deeporigin.utils.constants import (
    ENUMERATOR_JOB_TYPES,
    ENUMERATOR_SAMPLING_INPUTS_MIN_VERSION,
    ENUMERATOR_SEED_MAX,
    ENUMERATOR_SEED_MIN,
    ENUMERATOR_TARGET_COUNT_MAX,
    ENUMERATOR_TARGET_COUNT_MIN,
)

_SMILES = "CCO"
_TOOL = TOOL_KEYS_AND_VERSIONS["enumerator"]
_SUZUKI_SITE = {
    "reaction_id": "suzuki",
    "reactant_role": "core_halide",
    "atom_indices": [0, 1],
}

# Argument values that are valid for each job type, so a test can vary one input.
_JOB_ARGS: dict[str, dict[str, Any]] = {
    "SCAFFOLD": {"replace_ix": 0},
    "ANALOGUE": {"replace_ix": [0, 1]},
    "REACTION": {"reaction_sites": [_SUZUKI_SITE]},
    "AVAILABLE_REACTIONS": {},
}
_SAMPLED_JOB_TYPES = sorted(ENUMERATOR_JOB_TYPES - {"AVAILABLE_REACTIONS"})
_DOCS_PAGE = (
    Path(__file__).resolve().parents[1] / "docs" / "dd" / "tools" / "enumerator.md"
)


def _rejecting(enumerator: Enumerator, error: Exception) -> None:
    """Make the enumerator's create raise ``error``, as the platform's answer would."""

    def refuse(*, data: dict[str, Any]) -> dict[str, Any]:
        raise error

    enumerator._create_execution = refuse  # type: ignore[method-assign]


def _bad_request(message: str = "Input validation failed") -> DeepOriginException:
    """The platform's rejection of a request, as the client raises it."""
    return DeepOriginException(
        title="Bad request",
        message=message,
        http_status=400,
        response_data={"message": message},
    )


@pytest.mark.parametrize(
    ("kwargs", "asked"),
    [
        ({"target_count": 500}, "target_count=500"),
        ({"seed": 7}, "seed=7"),
        ({"target_count": 500, "seed": 7}, "target_count=500 and seed=7"),
    ],
)
def test_a_rejected_count_or_seed_names_the_release_that_accepts_them(
    kwargs: dict[str, Any], asked: str
) -> None:
    """The platform's words come first, then what was asked and which release takes it."""
    error = _bad_request()
    enumerator = _enumerator(**kwargs)
    _rejecting(enumerator, error)

    with pytest.raises(DeepOriginException) as caught:
        enumerator.run()

    message = str(caught.value)
    assert message.index("Input validation failed") < message.index(asked)
    assert ENUMERATOR_SAMPLING_INPUTS_MIN_VERSION in message
    assert caught.value.footer.startswith("If the message above is about target_count")
    assert "something else" in caught.value.footer
    assert caught.value.http_status == 400
    assert caught.value.response_data == {"message": "Input validation failed"}
    assert caught.value.__cause__ is error


@pytest.mark.parametrize("tool_version", ["1", "1.1.20"])
def test_the_note_on_the_version_fits_the_way_the_version_is_pinned(
    tool_version: str,
) -> None:
    """A bare major is said to resolve to the newest release; a full version is not, because nothing resolves it."""
    enumerator = _enumerator(target_count=500, seed=7, tool_version=tool_version)
    _rejecting(enumerator, _bad_request())

    with pytest.raises(DeepOriginException) as caught:
        enumerator.run()

    message = str(caught.value)
    footer = caught.value.footer
    assert f"tool_version={tool_version!r}" in message
    assert f"enumerator {ENUMERATOR_SAMPLING_INPUTS_MIN_VERSION} or newer" in message
    if "." in tool_version:
        assert "resolves to" not in message
        assert "was pinned by the caller" in message
        assert f"pin enumerator {ENUMERATOR_SAMPLING_INPUTS_MIN_VERSION}" in footer
        assert "registered" not in footer
    else:
        assert "resolves to the newest registered release" in message
        assert "ask for the newer tool version to be registered" in footer
        assert "was pinned by the caller" not in message


@pytest.mark.parametrize(
    "error",
    [
        _bad_request(),
        DeepOriginException(title="Server error", message="boom", http_status=500),
        PlatformRestrictionError("over the limit", action="raise the limit"),
    ],
)
def test_a_refusal_is_left_as_it_is_when_the_count_and_seed_cannot_be_the_cause(
    error: Exception,
) -> None:
    """A request without them, a refusal by the platform's rules, and another status are not reworded."""
    enumerator = _enumerator()
    _rejecting(enumerator, error)

    with pytest.raises(DeepOriginException) as caught:
        enumerator.run()

    assert caught.value is error


@pytest.mark.parametrize(
    "error",
    [
        DeepOriginException(title="Server error", message="boom", http_status=500),
        PlatformRestrictionError("over the limit", action="raise the limit"),
        PlatformRestrictionError(
            "over the limit", action="raise the limit", http_status=400
        ),
    ],
)
def test_a_count_and_seed_do_not_change_the_words_of_other_refusals(
    error: Exception,
) -> None:
    """Only a bad request can be explained by the tool release."""
    enumerator = _enumerator(target_count=500, seed=7)
    _rejecting(enumerator, error)

    with pytest.raises(DeepOriginException) as caught:
        enumerator.run()

    assert caught.value is error


def test_every_job_type_is_exercised_here() -> None:
    """A job type added to the tool must be given arguments, or these tests miss it."""
    assert set(_JOB_ARGS) == set(ENUMERATOR_JOB_TYPES)
    assert set(_SAMPLED_JOB_TYPES) == set(ENUMERATOR_JOB_TYPES) - {
        "AVAILABLE_REACTIONS"
    }


def _enumerator(job_type: str = "ANALOGUE", **kwargs: Any) -> Enumerator:
    """Build an enumerator for ``job_type`` with valid mode inputs plus ``kwargs``."""
    params: dict[str, Any] = {
        "ligand": Ligand.from_smiles(_SMILES),
        "job_type": job_type,
        **_JOB_ARGS[job_type],
    }
    params.update(kwargs)
    return Enumerator(**params)


def _inputs(enumerator: Enumerator) -> dict[str, Any]:
    """Return the ``inputs`` block of the enumerator's synchronous payload."""
    return enumerator._make_payload(sync=True)["inputs"]


def _dto(inputs: dict[str, Any], *, name: str | None = None) -> dict[str, Any]:
    """Build the smallest execution DTO ``Enumerator.from_dto`` accepts."""
    return {
        "executionId": "exec-1",
        "status": "Completed",
        "tool": {"key": _TOOL["tool_key"], "version": _TOOL["tool_version"]},
        "userInputs": inputs,
        "name": name,
    }


# -- payload -------------------------------------------------------------------


def test_payload_without_new_inputs_is_unchanged() -> None:
    """A default enumerator sends exactly the body it sent before the new inputs."""
    payload = _enumerator()._make_payload(sync=True)

    assert payload == {
        "inputs": {
            "ligand": {"smiles": _SMILES},
            "job_type": "ANALOGUE",
            "replace_ix": [0, 1],
            "radius": 1,
            "max_fragment_size": 10,
        },
        "outputs": {},
        "metadata": {},
        "sync": True,
    }
    assert json.dumps(payload) == (
        '{"inputs": {"ligand": {"smiles": "CCO"}, "job_type": "ANALOGUE", '
        '"replace_ix": [0, 1], "radius": 1, "max_fragment_size": 10}, '
        '"outputs": {}, "metadata": {}, "sync": true}'
    )


@pytest.mark.parametrize("job_type", sorted(_JOB_ARGS))
def test_default_payload_has_no_new_keys_for_any_job_type(job_type: str) -> None:
    """With nothing set, no job type sends ``target_count``, ``seed`` or ``name``."""
    payload = _enumerator(job_type)._make_payload(sync=True)

    assert "name" not in payload
    assert "target_count" not in payload["inputs"]
    assert "seed" not in payload["inputs"]


def test_payload_includes_target_count_and_seed_when_set() -> None:
    """Both inputs reach ``inputs`` (not the top level) with their values."""
    payload = _enumerator(target_count=500, seed=7)._make_payload(sync=True)

    assert payload["inputs"]["target_count"] == 500
    assert payload["inputs"]["seed"] == 7
    assert "target_count" not in payload
    assert "seed" not in payload


@pytest.mark.parametrize("job_type", _SAMPLED_JOB_TYPES)
def test_sampling_inputs_are_sent_for_every_mode_that_uses_them(job_type: str) -> None:
    """SCAFFOLD, ANALOGUE and REACTION all forward the cap and the seed."""
    inputs = _inputs(_enumerator(job_type, target_count=2000, seed=11))

    assert inputs["target_count"] == 2000
    assert inputs["seed"] == 11


def test_payload_omits_each_input_independently() -> None:
    """Setting one input does not send the other."""
    only_cap = _inputs(_enumerator(target_count=10))
    only_seed = _inputs(_enumerator(seed=10))

    assert only_cap["target_count"] == 10
    assert "seed" not in only_cap
    assert only_seed["seed"] == 10
    assert "target_count" not in only_seed


def test_seed_zero_is_sent() -> None:
    """A seed of 0 is a real value: it is sent, not treated as unset."""
    assert _inputs(_enumerator(seed=0))["seed"] == 0


def test_payload_includes_name_only_when_set() -> None:
    """``name`` is a top-level field, present only once the caller sets it."""
    enumerator = _enumerator()
    assert "name" not in enumerator._make_payload(sync=True)

    enumerator.name = "run-a:site-1"
    payload = enumerator._make_payload(sync=True)
    assert payload["name"] == "run-a:site-1"
    assert "name" not in payload["inputs"]

    enumerator.name = None
    assert "name" not in enumerator._make_payload(sync=True)


def test_an_empty_name_is_sent_as_an_empty_name() -> None:
    """The payload carries the name whenever one was set, the empty string included."""
    enumerator = _enumerator()
    enumerator.name = ""

    payload = enumerator._make_payload(sync=True)

    assert "name" in payload
    assert payload["name"] == ""


def test_name_does_not_displace_approve_amount() -> None:
    """``approveAmount`` is still forwarded next to ``name``."""
    enumerator = _enumerator()
    enumerator.name = "n"
    payload = enumerator._make_payload(approve_amount=0, sync=True)

    assert payload["name"] == "n"
    assert payload["approveAmount"] == 0


def _bodies_sent(
    monkeypatch: pytest.MonkeyPatch, enumerator: Enumerator
) -> list[dict[str, Any]]:
    """Record the create body of ``enumerator`` and stop the create there."""
    sent: list[dict[str, Any]] = []

    def record(*, data: dict[str, Any]) -> dict[str, Any]:
        sent.append(data)
        raise RuntimeError("the body is all this test wants")

    monkeypatch.setattr(enumerator, "_create_execution", record)
    return sent


@pytest.mark.parametrize("cap", [0, 5])
def test_run_sends_the_spend_cap_it_was_given(
    monkeypatch: pytest.MonkeyPatch, cap: int
) -> None:
    """A cap given to ``run`` goes on the create body as ``approveAmount``, a cap of zero included."""
    enumerator = _enumerator()
    sent = _bodies_sent(monkeypatch, enumerator)

    with pytest.raises(RuntimeError, match="all this test wants"):
        enumerator.run(approve_amount=cap)

    assert len(sent) == 1
    assert sent[0]["approveAmount"] == cap
    assert sent[0]["sync"] is True


def test_run_sends_no_spend_cap_unless_it_is_given(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A default call is unchanged: the body carries no ``approveAmount``."""
    enumerator = _enumerator()
    sent = _bodies_sent(monkeypatch, enumerator)

    with pytest.raises(RuntimeError, match="all this test wants"):
        enumerator.run()

    assert len(sent) == 1
    assert "approveAmount" not in sent[0]


def test_the_spend_cap_of_a_run_is_given_by_keyword() -> None:
    """The cap is keyword-only, so a stray positional argument cannot be taken for one."""
    parameter = inspect.signature(Enumerator.run).parameters["approve_amount"]

    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    assert parameter.default is None


# -- validation ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "valid"),
    [
        (0, False),
        (1, True),
        (10000, True),
        (10001, False),
        (-5, False),
        (True, False),
        (False, False),
    ],
)
def test_target_count_bounds(value: int, valid: bool) -> None:
    """Only integers from 1 to 10,000 are accepted; a bool is refused."""
    if valid:
        assert _enumerator(target_count=value).target_count == value
        return
    with pytest.raises(ValueError, match="target_count must be an integer between 1"):
        _enumerator(target_count=value)


@pytest.mark.parametrize(
    ("value", "valid"),
    [
        (-1, False),
        (0, True),
        (4294967295, True),
        (4294967296, False),
        (True, False),
        (False, False),
    ],
)
def test_seed_bounds(value: int, valid: bool) -> None:
    """Only integers from 0 to 4,294,967,295 are accepted; a bool is refused."""
    if valid:
        assert _enumerator(seed=value).seed == value
        return
    with pytest.raises(ValueError, match="seed must be an integer between 0"):
        _enumerator(seed=value)


def test_bound_messages_state_the_range() -> None:
    """The message names the argument, the accepted range and the value."""
    with pytest.raises(ValueError, match="between 1 and 10000, got 10001"):
        _enumerator(target_count=10001)
    with pytest.raises(ValueError, match="between 0 and 4294967295, got -1"):
        _enumerator(seed=-1)


@pytest.mark.parametrize(
    ("argument", "value"),
    [("target_count", 1.5), ("target_count", "5"), ("seed", 2.0)],
)
def test_wrong_types_are_refused_by_beartype(argument: str, value: Any) -> None:
    """A float or a string is refused by the type check before validation runs."""
    with pytest.raises(BeartypeCallHintParamViolation):
        _enumerator(**{argument: value})


@pytest.mark.parametrize("argument", ["target_count", "seed"])
def test_target_count_and_seed_rejected_for_available_reactions(argument: str) -> None:
    """Site discovery uses neither input, so setting one is an error."""
    with pytest.raises(
        ValueError, match=f"{argument} is not used by AVAILABLE_REACTIONS"
    ):
        _enumerator("AVAILABLE_REACTIONS", **{argument: 1})


def test_zero_seed_is_still_refused_for_available_reactions() -> None:
    """A seed of 0 is "set", so site discovery refuses it like any other value."""
    with pytest.raises(ValueError, match="seed is not used by AVAILABLE_REACTIONS"):
        _enumerator("AVAILABLE_REACTIONS", seed=0)


@pytest.mark.parametrize("job_type", _SAMPLED_JOB_TYPES)
def test_target_count_and_seed_allowed_for_every_sampling_mode(job_type: str) -> None:
    """Every mode that samples its products accepts both inputs."""
    enumerator = _enumerator(job_type, target_count=100, seed=3)

    assert enumerator.target_count == 100
    assert enumerator.seed == 3


@pytest.mark.parametrize("job_type", _SAMPLED_JOB_TYPES)
def test_sampling_inputs_are_range_checked_for_every_mode(job_type: str) -> None:
    """The range check is not specific to the MMP modes."""
    with pytest.raises(ValueError, match="target_count must be"):
        _enumerator(job_type, target_count=0)
    with pytest.raises(ValueError, match="seed must be"):
        _enumerator(job_type, seed=-1)


# -- constructor surface -------------------------------------------------------


def test_new_inputs_default_to_none() -> None:
    """The properties read ``None`` when nothing was set."""
    enumerator = _enumerator()

    assert enumerator.target_count is None
    assert enumerator.seed is None


def test_constructor_takes_the_new_inputs_as_optional_keywords() -> None:
    """The two inputs join the existing keyword-only surface and default to None."""
    parameters = inspect.signature(Enumerator.__init__).parameters
    names = {name for name in parameters if name != "self"}

    assert names == {
        "ligand",
        "job_type",
        "replace_ix",
        "reaction_sites",
        "radius",
        "max_fragment_size",
        "target_count",
        "seed",
        "tool_version",
        "client",
    }
    assert parameters["target_count"].default is None
    assert parameters["seed"].default is None
    assert all(
        p.kind is inspect.Parameter.KEYWORD_ONLY
        for p in parameters.values()
        if p.name != "self"
    )


def _documented_range(input_name: str) -> tuple[int, int]:
    """Return the range the published page states for ``input_name``."""
    for line in _DOCS_PAGE.read_text().splitlines():
        cells = [cell.strip() for cell in line.split("|")]
        if len(cells) > 2 and cells[1] == f"`{input_name}`":
            numbers = [
                int(number.replace(",", ""))
                for number in re.findall(r"\d[\d,]*", cells[2])
            ]
            return numbers[0], numbers[-1]
    raise AssertionError(f"{input_name} has no row in the published input table.")


def test_limit_constants_match_the_ranges_the_published_page_states() -> None:
    """The constants and the page a user reads cannot drift apart silently."""
    assert _documented_range("target_count") == (
        ENUMERATOR_TARGET_COUNT_MIN,
        ENUMERATOR_TARGET_COUNT_MAX,
    )
    assert _documented_range("seed") == (ENUMERATOR_SEED_MIN, ENUMERATOR_SEED_MAX)


def test_the_release_the_error_names_is_the_one_the_published_page_states() -> None:
    """The release an error names for the count and the seed is the one the page says they need."""
    page = " ".join(_DOCS_PAGE.read_text().split())

    assert f"enumerator {ENUMERATOR_SAMPLING_INPUTS_MIN_VERSION} or newer" in page, (
        "the page and the constant name different releases"
    )


def test_repr_is_unchanged_by_the_new_inputs() -> None:
    """The summary line does not mention the cap or the seed."""
    plain = repr(_enumerator())
    sampled = repr(_enumerator(target_count=5, seed=1))

    assert plain == sampled == "<Enumerator job_type='ANALOGUE'>"


# -- rehydration ---------------------------------------------------------------


def test_from_dto_restores_target_count_seed_and_name() -> None:
    """A recorded cap, seed and execution name are restored."""
    dto = _dto(
        {
            "ligand": {"smiles": _SMILES},
            "job_type": "ANALOGUE",
            "replace_ix": [0, 1],
            "radius": 2,
            "max_fragment_size": 8,
            "target_count": 250,
            "seed": 42,
        },
        name="run-a:site-1",
    )

    restored = Enumerator.from_dto(dto)

    assert restored.target_count == 250
    assert restored.seed == 42
    assert restored.name == "run-a:site-1"
    assert restored.radius == 2
    assert restored.max_fragment_size == 8


def test_from_dto_restores_a_zero_seed() -> None:
    """A recorded seed of 0 stays 0 rather than reading as unset."""
    dto = _dto(
        {
            "ligand": {"smiles": _SMILES},
            "job_type": "SCAFFOLD",
            "replace_ix": [0],
            "seed": 0,
        }
    )

    assert Enumerator.from_dto(dto).seed == 0


def test_from_dto_without_new_inputs_leaves_them_none() -> None:
    """An execution recorded before the new inputs existed rehydrates with ``None``."""
    dto = _dto(
        {"ligand": {"smiles": _SMILES}, "job_type": "SCAFFOLD", "replace_ix": [0]}
    )

    restored = Enumerator.from_dto(dto)

    assert restored.target_count is None
    assert restored.seed is None
    assert restored.name is None


def test_from_dto_reads_inputs_when_user_inputs_are_absent() -> None:
    """The older ``inputs`` key is honoured for the new fields as for the old ones."""
    dto = _dto({})
    dto.pop("userInputs")
    dto["inputs"] = {
        "ligand": {"smiles": _SMILES},
        "job_type": "SCAFFOLD",
        "replace_ix": [0],
        "target_count": 9,
        "seed": 5,
    }

    restored = Enumerator.from_dto(dto)

    assert (restored.target_count, restored.seed) == (9, 5)


def test_rehydrated_sampling_inputs_are_not_sent_for_available_reactions() -> None:
    """A rehydrated site-discovery run never puts the sampling inputs in a payload."""
    dto = _dto(
        {
            "ligand": {"smiles": _SMILES},
            "job_type": "AVAILABLE_REACTIONS",
            "target_count": 5,
            "seed": 1,
        }
    )

    restored = Enumerator.from_dto(dto)

    assert (restored.target_count, restored.seed) == (5, 1)
    assert set(_inputs(restored)) == {"ligand", "job_type"}


# -- rehydration refuses what the constructor refuses --------------------------


def _scaffold_dto(**sampling: Any) -> dict[str, Any]:
    """Build a SCAFFOLD execution DTO carrying ``sampling`` as stored inputs."""
    return _dto(
        {
            "ligand": {"smiles": _SMILES},
            "job_type": "SCAFFOLD",
            "replace_ix": [0],
            **sampling,
        }
    )


@pytest.mark.parametrize(
    ("argument", "stored", "restored"),
    [
        ("target_count", "250", 250),
        ("seed", "0", 0),
        ("target_count", 10000, 10000),
        ("seed", 4294967295, 4294967295),
    ],
)
def test_from_dto_restores_integers_and_numeric_strings(
    argument: str, stored: Any, restored: int
) -> None:
    """A value stored as a string is a number too, and the range ends are accepted."""
    assert getattr(
        Enumerator.from_dto(_scaffold_dto(**{argument: stored})), argument
    ) == (restored)


@pytest.mark.parametrize(
    ("argument", "stored"),
    [
        ("target_count", "abc"),
        ("target_count", True),
        ("target_count", False),
        ("target_count", 3.9),
        ("seed", "abc"),
        ("seed", True),
        ("seed", 2.5),
        ("seed", [1]),
    ],
)
def test_from_dto_refuses_a_stored_value_that_is_not_an_integer(
    argument: str, stored: Any
) -> None:
    """A stored value the constructor would refuse does not slip in through rehydration."""
    with pytest.raises(ValueError, match="Cannot rehydrate Enumerator: stored"):
        Enumerator.from_dto(_scaffold_dto(**{argument: stored}))


@pytest.mark.parametrize(
    ("argument", "stored"),
    [
        ("target_count", 0),
        ("target_count", ENUMERATOR_TARGET_COUNT_MAX + 1),
        ("target_count", 1_000_000_000),
        ("seed", -5),
        ("seed", ENUMERATOR_SEED_MAX + 1),
    ],
)
def test_from_dto_refuses_a_stored_value_outside_the_accepted_range(
    argument: str, stored: int
) -> None:
    """An out-of-range stored value is refused rather than restored and re-sent."""
    with pytest.raises(ValueError, match="outside the accepted range"):
        Enumerator.from_dto(_scaffold_dto(**{argument: stored}))


def test_rehydration_error_names_the_input_the_value_and_the_execution() -> None:
    """The message says which input, which value and which execution, not just "int()"."""
    with pytest.raises(ValueError) as excinfo:
        Enumerator.from_dto(_scaffold_dto(seed="abc"))

    message = str(excinfo.value)
    assert "seed" in message
    assert "'abc'" in message
    assert "exec-1" in message


def test_from_dto_keeps_the_range_ends_of_both_inputs() -> None:
    """The boundary values themselves rehydrate: only what is past them is refused."""
    restored = Enumerator.from_dto(
        _scaffold_dto(
            target_count=ENUMERATOR_TARGET_COUNT_MIN, seed=ENUMERATOR_SEED_MIN
        )
    )

    assert restored.target_count == ENUMERATOR_TARGET_COUNT_MIN
    assert restored.seed == ENUMERATOR_SEED_MIN


def test_a_site_discovery_run_rehydrates_with_a_resolved_default() -> None:
    """A recorded default on a job type that ignores it does not block rehydration."""
    dto = _dto(
        {
            "ligand": {"smiles": _SMILES},
            "job_type": "AVAILABLE_REACTIONS",
            "target_count": 7500,
        }
    )

    restored = Enumerator.from_dto(dto)

    assert restored.target_count == 7500
    assert set(_inputs(restored)) == {"ligand", "job_type"}
