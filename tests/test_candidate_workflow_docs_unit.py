"""Check that the settings tables of the candidate workflow page match the code."""

import ast
import builtins
import dataclasses
import json
from pathlib import Path
import re

import pytest

from deeporigin.drug_discovery.candidate_workflow import (
    DockingSettings,
    EnumerationSettings,
    RunLimits,
    SearchSettings,
)
from deeporigin.utils.constants import (
    DOCKING_REJECTED_TOLERATED,
    LIGAND_REGISTRATION_FIRST_CHUNK_ROWS,
    LIGAND_REGISTRATION_UNRESOLVED_TOLERATED,
)

PAGE = (
    Path(__file__).resolve().parent.parent
    / "docs"
    / "dd"
    / "tools"
    / "candidate-workflow.md"
)
NOTEBOOK = (
    Path(__file__).resolve().parent.parent
    / "docs"
    / "notebooks"
    / "clean"
    / "candidate-workflow.ipynb"
)
FENCED_PYTHON = re.compile(r"```python\n(.*?)```", re.DOTALL)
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


def test_the_page_names_the_tolerances_and_the_first_chunk_the_code_applies():
    """The sentences about how many rejections, unresolved candidates and rows start a stop match the constants."""
    text = PAGE.read_text(encoding="utf-8")

    assert DOCKING_REJECTED_TOLERATED == 2
    assert "At least two rejected ligands in a round never stop it" in text
    assert LIGAND_REGISTRATION_UNRESOLVED_TOLERATED == 2
    assert "two never do and 0 allows none" in text
    assert LIGAND_REGISTRATION_FIRST_CHUNK_ROWS == 1
    assert "the first chunk is a single row" in text


def _names_stored(tree: ast.AST) -> set[str]:
    """Collect the names that a piece of code defines: assignments, imports, functions and classes."""
    stored: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            stored.add(node.id)
        elif isinstance(node, ast.FunctionDef | ast.ClassDef):
            stored.add(node.name)
        elif isinstance(node, ast.Import | ast.ImportFrom):
            stored.update((a.asname or a.name).split(".")[0] for a in node.names)
    return stored


def test_the_fenced_examples_of_the_notebook_only_use_names_that_are_defined():
    """A reader who copies the platform example finds every name it uses defined in it or in a cell above."""
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    defined = set(dir(builtins))
    for cell in cells:
        if cell["cell_type"] == "code":
            defined |= _names_stored(ast.parse("".join(cell["source"])))
    blocks = [
        block
        for cell in cells
        if cell["cell_type"] == "markdown"
        for block in FENCED_PYTHON.findall("".join(cell["source"]))
    ]

    assert blocks, "the notebook has an example of the platform half"
    for block in blocks:
        tree = ast.parse(block)
        used = {
            node.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
        }
        assert used <= defined | _names_stored(tree), sorted(
            used - defined - _names_stored(tree)
        )
