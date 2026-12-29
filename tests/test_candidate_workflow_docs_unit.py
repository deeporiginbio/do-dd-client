"""Check that the settings tables of the candidate workflow page match the code."""

import dataclasses
from pathlib import Path
import re

import pytest

from deeporigin.drug_discovery.candidate_workflow import (
    DockingSettings,
    EnumerationSettings,
    RunLimits,
    SearchSettings,
)

PAGE = (
    Path(__file__).resolve().parent.parent
    / "docs"
    / "dd"
    / "tools"
    / "candidate-workflow.md"
)
ROW = re.compile(r"^\| (`[^|]+`) \| `([^|]*)` \|")
CODE_SPAN = re.compile(r"`([^`]+)`")


def _documented_defaults(name: str) -> dict[str, str]:
    """Read the field names and defaults of one settings table of the page.

    Args:
        name: The class the table documents. Its heading is ``### `name```.

    Returns:
        Field name to the default as the page writes it.
    """
    text = PAGE.read_text(encoding="utf-8")
    section = text.split(f"### `{name}`\n", 1)[1]
    section = re.split(r"^#{2,3} ", section, maxsplit=1, flags=re.MULTILINE)[0]
    defaults = {}
    for line in section.splitlines():
        match = ROW.match(line)
        if match is None:
            continue
        for field in CODE_SPAN.findall(match.group(1)):
            defaults[field] = match.group(2)
    return defaults


@pytest.mark.parametrize(
    "settings",
    [SearchSettings, EnumerationSettings, DockingSettings, RunLimits],
)
def test_settings_tables_list_every_field_with_its_default(settings):
    """Each settings table names every field of its class, with the right default."""
    expected = {
        field.name: repr(field.default) for field in dataclasses.fields(settings)
    }

    assert _documented_defaults(settings.__name__) == expected
