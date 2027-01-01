"""The page about the mock server lists every switch the mock offers."""

from dataclasses import fields
import inspect
from pathlib import Path
import re

from tests.mock_server.faults import MockFaults

PAGE = Path(__file__).resolve().parents[1] / "docs/dev/mock-server.md"

# A switch name may hold digits, as `docking_create_413_above` does.
_TABLE_ROW = re.compile(r"^\| `([a-z0-9_]+)` \|", re.MULTILINE)
_DOCSTRING_LINE = re.compile(r"^ {4}([a-z0-9_]+):", re.MULTILINE)


def _switches_in_the_fault_table() -> set[str]:
    """Return the field names in the first column of the page's fault table."""
    text = PAGE.read_text(encoding="utf-8")
    section = text.split("### Faults", 1)[1].split("\n### ", 1)[0]
    return set(_TABLE_ROW.findall(section))


def test_the_fault_table_lists_every_switch_of_the_mock() -> None:
    """A switch added to the mock without a row on the page fails here."""
    assert _switches_in_the_fault_table() == {
        field.name for field in fields(MockFaults)
    }


def test_every_switch_is_described_in_the_class_docstring() -> None:
    """The docstring and the page describe the same set of switches."""
    # Python 3.13 strips the indentation of a docstring when it compiles it and
    # earlier versions do not, so the text is dedented the same way for all.
    doc = inspect.cleandoc(MockFaults.__doc__ or "")
    documented = set(_DOCSTRING_LINE.findall(doc))

    assert documented == {field.name for field in fields(MockFaults)}


def test_a_switch_with_digits_in_its_name_is_read_from_both_places() -> None:
    """The readers of the table and the docstring do not stop at a digit."""
    assert _TABLE_ROW.findall("| `docking_create_413_above` | text |") == [
        "docking_create_413_above"
    ]
    assert _DOCSTRING_LINE.findall("    docking_create_413_above: text") == [
        "docking_create_413_above"
    ]


def test_the_deleted_ligand_behaviour_is_on_the_page() -> None:
    """The batch create list says what happens to a structure whose ligand was deleted."""
    text = " ".join(PAGE.read_text(encoding="utf-8").split())

    assert "A ligand that was deleted is matched like any other" in text
    assert "soft_delete_ligands" in text
