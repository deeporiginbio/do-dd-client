"""Unit tests for the local screen of candidates against the docking tool's input checks.

Nothing here touches the platform: the screen reads structure text with RDKit.
"""

from __future__ import annotations

import dataclasses
from fractions import Fraction
import json

import numpy as np
import pandas as pd
import pytest

from deeporigin.drug_discovery import docking_prescreen
from deeporigin.drug_discovery.docking_prescreen import (
    SCREEN_CHECKS,
    ScreenResult,
    screen_for_docking,
)
from deeporigin.drug_discovery.sharded_docking import DockingSettings
from deeporigin.utils.constants import (
    DOCKING_METAL_ELEMENTS,
    DOCKING_PER_LIGAND_CHECKS,
    DOCKING_SUPPORTED_ELEMENTS,
)

REJECTED = "dock_preflight_rejected"
BORONIC_ACID = "OB(O)c1ccccc1"
TIN_COMPOUND = "C[Sn](C)(C)Cl"
BORATE_SALT = "[B-](F)(F)(F)F.CC"
TWO_RINGS = "c1ccccc1.c1ccncc1"
SODIUM_CHLORIDE = "[Na+].[Cl-]"
ZINC_ION = "[Zn+2]"
NOT_A_STRUCTURE = "this is not a structure"
OVER_VALENT = "CC(C)(C)(C)(C)C"
NO_KEKULE_FORM = "c1cccc1"
STRAINED_ALKYNE = "C1#CCCCC1"
DRUG_LIKE = [
    "CC(=O)Oc1ccccc1C(=O)O",
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "CC(=O)Nc1ccc(O)cc1",
    "c1ccc2c(c1)[nH]c1ccccc12",
    "CCN(CC)CCNC(=O)c1ccc(N)cc1",
    "OC(=O)CCCc1ccc(cc1)N(CCCl)CCCl",
    "Cc1ccc(cc1)S(=O)(=O)N",
    "C1CCNCC1",
    "FC(F)(F)c1ccc(Br)cc1I",
    "O=C(O)c1ccccc1P(=O)(O)O",
    "CC(C)(C)c1ccc(O)cc1",
]


def frame_of(structures: list, **extra) -> pd.DataFrame:
    """Return a candidate table with the given structures and an id and source per row."""
    count = len(structures)
    return pd.DataFrame(
        {
            "candidate_id": [f"c{i:03d}" for i in range(count)],
            "structure_key": structures,
            "source": ["search:ecfp4"] * count,
            **extra,
        }
    )


def details_of(result: ScreenResult) -> list[str]:
    """Return the failing check of every removed row, in order."""
    return result.dropped["detail"].tolist()


# -- what is rejected ----------------------------------------------------------


def test_prescreen_rejects_unsupported_elements_fragments_metal_only_and_embedding_failures() -> (
    None
):
    """Each kind of structure the tool would reject is removed with the first check it fails."""
    cases = [
        (BORONIC_ACID, "unsupported_element"),
        (TIN_COMPOUND, "unsupported_element"),
        (BORATE_SALT, "unsupported_element"),
        (TWO_RINGS, "multiple_fragments"),
        (SODIUM_CHLORIDE, "multiple_fragments"),
        (ZINC_ION, "metal_only"),
        (NOT_A_STRUCTURE, "ascii_parse"),
        (OVER_VALENT, "ascii_parse"),
        (NO_KEKULE_FORM, "kekulize"),
        (STRAINED_ALKYNE, "embed"),
        ("", "ascii_parse"),
        ("   ", "ascii_parse"),
        ("CCO\u00e9", "ascii_parse"),
        (None, "ascii_parse"),
        (float("nan"), "ascii_parse"),
        (42, "ascii_parse"),
    ]

    result = screen_for_docking(frame_of([structure for structure, _ in cases]))

    assert details_of(result) == [check for _, check in cases]
    assert result.candidates.empty
    assert (result.dropped["reason"] == REJECTED).all()
    assert (result.dropped["stage"] == "prescreen").all()
    assert (result.dropped["source"] == "search:ecfp4").all()


def test_every_name_a_row_can_be_dropped_with_is_a_documented_check() -> None:
    """The detail of a dropped row is always one of the published check names."""
    structures = [BORONIC_ACID, TWO_RINGS, ZINC_ION, NOT_A_STRUCTURE, NO_KEKULE_FORM]
    structures.append(STRAINED_ALKYNE)

    result = screen_for_docking(frame_of(structures))

    assert set(details_of(result)) == set(SCREEN_CHECKS)
    assert SCREEN_CHECKS == (
        "ascii_parse",
        "unsupported_element",
        "metal_only",
        "multiple_fragments",
        "kekulize",
        "embed",
    )


def test_a_molecule_with_no_heavy_atom_is_not_taken_for_a_metal() -> None:
    """A metal-only molecule has heavy atoms and all of them metals: hydrogen alone has none, so it is not one."""
    hydrogen_only = ["[H][H]", "[H]", "[2H][2H]"]

    result = screen_for_docking(frame_of([*hydrogen_only, ZINC_ION]))

    assert details_of(result) == ["metal_only"], "only the zinc ion is metal-only"
    assert result.dropped["smiles"].tolist() == [ZINC_ION]
    assert result.candidates["structure_key"].tolist() == hydrogen_only


def test_prescreen_passes_drug_like_molecules() -> None:
    """Ordinary drug-like structures pass every check, including the embedding."""
    result = screen_for_docking(frame_of(DRUG_LIKE))

    assert result.dropped.empty
    assert result.candidates["structure_key"].tolist() == DRUG_LIKE
    assert result.stages[0].n_out == len(DRUG_LIKE)
    assert result.stages[0].notes == ()


def test_prescreen_strips_the_text_the_way_the_tool_does() -> None:
    """The tool strips a structure before it reads it, so padding of any width passes the screen as well."""
    plain = ["CC(=O)Nc1ccc(O)cc1", "C1CCNCC1"]
    padded_ascii = [" CC(=O)Nc1ccc(O)cc1", "C1CCNCC1\n"]
    padded_wide = ["CC(=O)Nc1ccc(O)cc1\u00a0", "\u3000C1CCNCC1"]
    blank = ["   ", "", "\u00a0"]

    result = screen_for_docking(frame_of([*plain, *padded_ascii, *padded_wide, *blank]))

    assert result.candidates["structure_key"].tolist() == [
        *plain,
        *padded_ascii,
        *padded_wide,
    ], "the structure is kept as it was given, padding and all"
    assert details_of(result) == [docking_prescreen._ASCII_PARSE] * len(blank)


def test_prescreen_still_rejects_text_that_is_not_ascii_once_it_is_stripped() -> None:
    """Stripping removes the padding, not a character of the structure itself."""
    result = screen_for_docking(frame_of([" CC(=O)N\u2013c1ccccc1 ", " CCO "]))

    assert result.candidates["structure_key"].tolist() == [" CCO "]
    assert details_of(result) == [docking_prescreen._ASCII_PARSE]


def test_prescreen_accepts_elements_the_ligand_class_does_not_know() -> None:
    """Silicon and selenium are on the tool's list, so they pass: the list is the tool's, not the ligand class's."""
    structures = ["C[Si](C)(C)c1ccccc1", "C[Se]CC", "O=C(O)c1ccccc1[As]"]

    result = screen_for_docking(frame_of(structures))

    assert result.dropped.empty
    assert result.candidates["structure_key"].tolist() == structures


def test_prescreen_first_failing_check_wins() -> None:
    """A structure that fails several checks is reported with the earliest one."""
    cases = [
        (BORATE_SALT, "unsupported_element"),
        ("[Zn+2].[Zn+2]", "metal_only"),
        ("c1cccc1.CC", "multiple_fragments"),
        ("[Sn].[Sn]", "unsupported_element"),
        ("c1cccc1[Sn]", "unsupported_element"),
    ]

    result = screen_for_docking(frame_of([structure for structure, _ in cases]))

    assert details_of(result) == [check for _, check in cases]


def test_prescreen_reads_the_structure_column_it_is_told_to() -> None:
    """Another column can be screened, and the removed rows show that column's text."""
    frame = pd.DataFrame(
        {
            "structure_key": ["CCO", "CCN"],
            "smiles": [BORONIC_ACID, "CCC"],
            "source": ["a", "b"],
        }
    )

    result = screen_for_docking(frame, structure_column="smiles")

    assert result.candidates["smiles"].tolist() == ["CCC"]
    assert result.dropped["smiles"].tolist() == [BORONIC_ACID]


# -- counts ----------------------------------------------------------------------


def test_prescreen_counts_per_check_and_keeps_the_invariant() -> None:
    """Every removed row is counted as dropped under one reason, with a note per check."""
    structures = DRUG_LIKE[:4] + [
        BORONIC_ACID,
        TIN_COMPOUND,
        TWO_RINGS,
        ZINC_ION,
        NOT_A_STRUCTURE,
        STRAINED_ALKYNE,
    ]

    result = screen_for_docking(frame_of(structures))

    stage = result.stages[0]
    assert len(result.stages) == 1
    assert stage.stage == "prescreen"
    assert (stage.n_in, stage.n_out, stage.n_dropped) == (10, 4, 6)
    assert (stage.n_failed, stage.n_skipped) == (0, 0)
    assert stage.reasons == {REJECTED: 6}
    assert (
        stage.n_in == stage.n_out + stage.n_dropped + stage.n_failed + stage.n_skipped
    )
    assert sum(stage.reasons.values()) == stage.n_dropped
    assert stage.notes == (
        "check:ascii_parse=1",
        "check:unsupported_element=2",
        "check:metal_only=1",
        "check:multiple_fragments=1",
        "check:embed=1",
    )
    assert len(result.dropped) == stage.n_dropped
    assert len(result.candidates) == stage.n_out


def test_prescreen_with_nothing_removed_has_no_reason_and_no_notes() -> None:
    """A screen that removes nothing leaves the reasons and the notes empty."""
    stage = screen_for_docking(frame_of(DRUG_LIKE[:3])).stages[0]

    assert stage.reasons == {}
    assert stage.notes == ()
    assert (stage.n_in, stage.n_out, stage.n_dropped) == (3, 3, 0)


def test_prescreen_without_embedding_skips_the_embed_check() -> None:
    """With the embedding off a structure that cannot be embedded passes, and no embed count is made."""
    frame = frame_of([STRAINED_ALKYNE, "CCO"])

    skipped = screen_for_docking(frame, embedding=False)
    tried = screen_for_docking(frame, embedding=True)

    assert skipped.dropped.empty
    assert skipped.candidates["structure_key"].tolist() == [STRAINED_ALKYNE, "CCO"]
    assert details_of(tried) == ["embed"]
    assert tried.candidates["structure_key"].tolist() == ["CCO"]


def test_prescreen_allowed_elements_parameter() -> None:
    """The element list is a parameter: a longer one lets boron through, a shorter one removes more."""
    frame = frame_of([BORONIC_ACID, "CCN", "CCO"])

    wider = screen_for_docking(
        frame, allowed_elements=DOCKING_SUPPORTED_ELEMENTS | {"B"}
    )
    narrower = screen_for_docking(frame, allowed_elements={"C", "H", "O"})
    none_allowed = screen_for_docking(frame, allowed_elements=[])

    assert wider.dropped.empty
    assert details_of(narrower) == ["unsupported_element"] * 2
    assert narrower.candidates["structure_key"].tolist() == ["CCO"]
    assert none_allowed.candidates.empty
    assert set(details_of(none_allowed)) == {"unsupported_element"}


def test_prescreen_refuses_a_string_for_the_element_list() -> None:
    """A bare string would be read as its letters, so it is refused."""
    with pytest.raises(ValueError, match="collection of element symbols"):
        screen_for_docking(frame_of(["CCO"]), allowed_elements="CHON")


@pytest.mark.parametrize("bad", ["CNO", 7, ["C", ""], ["C", 6], [None], [6, 7, 8]])
def test_the_screen_refuses_the_element_lists_the_settings_refuse(bad: object) -> None:
    """A malformed element list is a configuration error on both entry points, not a reason to remove every structure."""
    with pytest.raises(ValueError, match="allowed_elements"):
        DockingSettings(allowed_elements=bad)

    with pytest.raises(ValueError, match="allowed_elements"):
        screen_for_docking(frame_of(["CCO"]), allowed_elements=bad)


@pytest.mark.parametrize("not_a_table", [None, ["CCO"], {"structure_key": ["CCO"]}])
def test_prescreen_needs_a_table(not_a_table) -> None:
    """Something that is not a table is refused with a message naming the column."""
    with pytest.raises(ValueError, match="structure_key"):
        screen_for_docking(not_a_table)


def test_prescreen_needs_the_structure_column() -> None:
    """A table without the column is refused."""
    with pytest.raises(ValueError, match="'structure_key'"):
        screen_for_docking(pd.DataFrame({"smiles": ["CCO"]}))


# -- errors and edges ---------------------------------------------------------------


def test_prescreen_rdkit_error_counts_as_pass_and_is_noted(monkeypatch) -> None:
    """An exception from RDKit on one row lets the row through, is noted, and never raises."""
    real_embed = docking_prescreen.AllChem.EmbedMolecule

    def fail_on_four_heavy_atoms(mol, params):
        if mol.GetNumHeavyAtoms() == 4:
            raise RuntimeError("the embedding library failed")
        return real_embed(mol, params)

    monkeypatch.setattr(
        docking_prescreen.AllChem, "EmbedMolecule", fail_on_four_heavy_atoms
    )

    result = screen_for_docking(frame_of(["CCCO", "CCO", BORONIC_ACID]))

    assert result.candidates["structure_key"].tolist() == ["CCCO", "CCO"]
    assert details_of(result) == ["unsupported_element"]
    stage = result.stages[0]
    assert stage.notes == ("check:unsupported_element=1", "prescreen_error:1")
    assert stage.n_in == stage.n_out + stage.n_dropped


def test_prescreen_empty_input_and_input_not_modified() -> None:
    """An empty table gives empty tables with the same columns, and no input is changed."""
    empty = frame_of([])
    result = screen_for_docking(empty)

    assert result.candidates.empty
    assert list(result.candidates.columns) == list(empty.columns)
    assert result.dropped.empty
    assert list(result.dropped.columns) == [
        "smiles",
        "source",
        "stage",
        "reason",
        "detail",
    ]
    stage = result.stages[0]
    assert (stage.n_in, stage.n_out, stage.n_dropped, stage.reasons) == (0, 0, 0, {})

    mixed = frame_of(DRUG_LIKE[:2] + [BORONIC_ACID], weight=[1.0, 2.0, 3.0])
    before = mixed.copy(deep=True)
    screen_for_docking(mixed)
    pd.testing.assert_frame_equal(mixed, before)


def test_prescreen_keeps_row_order_and_columns() -> None:
    """The kept rows keep their columns and their order, with a fresh index; dropped rows are of object dtype."""
    structures = [DRUG_LIKE[0], BORONIC_ACID, DRUG_LIKE[1], ZINC_ION, DRUG_LIKE[2]]
    frame = frame_of(structures, weight=[1.0, 2.0, 3.0, 4.0, 5.0])
    frame.index = [40, 30, 20, 10, 0]

    result = screen_for_docking(frame)

    assert list(result.candidates.columns) == list(frame.columns)
    assert result.candidates["candidate_id"].tolist() == ["c000", "c002", "c004"]
    assert result.candidates["weight"].tolist() == [1.0, 3.0, 5.0]
    assert result.candidates.index.tolist() == [0, 1, 2]
    assert result.dropped["smiles"].tolist() == [BORONIC_ACID, ZINC_ION]
    assert result.dropped.dtypes.astype(str).eq("object").all()


def test_prescreen_is_repeatable() -> None:
    """The same input always gives the same result, the embedding included."""
    frame = frame_of(DRUG_LIKE + [BORONIC_ACID, STRAINED_ALKYNE])

    first = screen_for_docking(frame)
    second = screen_for_docking(frame)

    pd.testing.assert_frame_equal(first.candidates, second.candidates)
    pd.testing.assert_frame_equal(first.dropped, second.dropped)
    assert first.stages == second.stages


def test_prescreen_logs_what_it_did(caplog) -> None:
    """The elapsed time and the counts are logged at info level."""
    with caplog.at_level("INFO", logger=docking_prescreen.logger.name):
        screen_for_docking(frame_of([BORONIC_ACID, "CCO"]))

    assert any(
        "1 of 2 candidates rejected" in message and " s " in message
        for message in caplog.messages
    )


# -- the lists the screen reads ------------------------------------------------------


def test_the_element_list_has_the_tools_thirty_symbols() -> None:
    """The copy of the tool's element list has thirty symbols, and boron, tin and platinum are not among them."""
    assert len(DOCKING_SUPPORTED_ELEMENTS) == 30
    assert {"Si", "Se", "At", "Cl", "Br", "Fe"} <= DOCKING_SUPPORTED_ELEMENTS
    assert not {"B", "Sn", "Pt"} & DOCKING_SUPPORTED_ELEMENTS
    assert len(DOCKING_METAL_ELEMENTS) == 17
    assert DOCKING_METAL_ELEMENTS < DOCKING_SUPPORTED_ELEMENTS


def test_the_per_ligand_checks_are_the_eleven_the_isolation_may_split_on() -> None:
    """The set of checks that can fail for one ligand is fixed and holds eleven names."""
    assert DOCKING_PER_LIGAND_CHECKS == {
        "ligand_smiles_parseable",
        "ligand_pdbqt_unsupported_elements",
        "ligand_pdbqt_metal_only",
        "ligand_smiles_kekulize",
        "ligand_smiles_embed",
        "ligand_input_required",
        "ligand_disconnected",
        "constrained_ligand_structure_3d",
        "input_entity_resolution",
        "input_file_download",
        "unsafe_file_path",
    }


def test_the_screens_fragment_check_has_a_tool_check_the_isolation_knows() -> None:
    """The screen removes a disconnected structure, and the check the tool names for it can be isolated."""
    assert "multiple_fragments" in SCREEN_CHECKS
    assert "ligand_disconnected" in DOCKING_PER_LIGAND_CHECKS


# -- the settings that go with it -------------------------------------------------------


def test_docking_settings_isolation_fields_validate() -> None:
    """The three new settings have defaults, take numpy integers, and refuse what is out of range."""
    defaults = DockingSettings()
    assert defaults.max_isolation_creates == 400
    assert defaults.max_rejected_fraction == 0.05
    assert defaults.prescreen is True

    chosen = DockingSettings(
        max_isolation_creates=np.int64(0), max_rejected_fraction=1, prescreen=False
    )
    assert chosen.max_isolation_creates == 0
    assert type(chosen.max_isolation_creates) is int
    assert chosen.max_rejected_fraction == 1
    assert chosen.prescreen is False
    assert DockingSettings(max_rejected_fraction=0.0).max_rejected_fraction == 0.0

    for bad in (-1, 1.5, True, "400", None):
        with pytest.raises(ValueError, match="max_isolation_creates"):
            DockingSettings(max_isolation_creates=bad)
    for bad in (-0.01, 1.01, float("nan"), float("inf"), True, "0.05", None):
        with pytest.raises(ValueError, match="max_rejected_fraction"):
            DockingSettings(max_rejected_fraction=bad)
    for bad in (1, 0, "yes", None):
        with pytest.raises(ValueError, match="prescreen"):
            DockingSettings(prescreen=bad)


@pytest.mark.parametrize(
    "given",
    [np.float32(0.05), np.float64(0.5), 1, Fraction(1, 20)],
    ids=["numpy float32", "numpy float64", "int", "fraction"],
)
def test_the_rejected_fraction_is_stored_as_a_plain_float(given: object) -> None:
    """Like the other number fields, so that the settings are saved as JSON as they are."""
    settings = DockingSettings(max_rejected_fraction=given)

    assert type(settings.max_rejected_fraction) is float
    assert settings.max_rejected_fraction == float(given)
    saved = json.loads(json.dumps(dataclasses.asdict(settings)))
    assert saved["max_rejected_fraction"] == float(given)


def test_docking_settings_allowed_elements_default_and_validation() -> None:
    """The screen's element list is the tool's own unless the settings carry another, as sorted distinct symbols."""
    assert DockingSettings().allowed_elements is None

    chosen = DockingSettings(allowed_elements=["N", "C", "Se", "C"])
    assert chosen.allowed_elements == ("C", "N", "Se")
    assert DockingSettings(allowed_elements=["O"]).allowed_elements == ("O",)
    assert DockingSettings(allowed_elements=()).allowed_elements == ()

    for bad in ("CNO", 7, ["C", ""], ["C", 6], [None]):
        with pytest.raises(ValueError, match="allowed_elements"):
            DockingSettings(allowed_elements=bad)


def test_the_screen_takes_the_elements_of_the_settings() -> None:
    """An element that the settings add is accepted, and one that they leave out is rejected."""
    frame = pd.DataFrame({"structure_key": ["CC[Ge]C", "CCO"]})

    default = screen_for_docking(frame)
    widened = screen_for_docking(
        frame,
        allowed_elements=DockingSettings(
            allowed_elements=["C", "O", "Ge"]
        ).allowed_elements,
    )
    narrowed = screen_for_docking(
        frame,
        allowed_elements=DockingSettings(allowed_elements=["C"]).allowed_elements,
    )

    assert list(default.candidates["structure_key"]) == ["CCO"]
    assert list(widened.candidates["structure_key"]) == ["CC[Ge]C", "CCO"]
    assert narrowed.candidates.empty


def test_screen_results_compare_by_identity_and_can_be_hashed() -> None:
    """A result holds tables, so comparing or hashing one must not look inside them."""
    first = screen_for_docking(frame_of(DRUG_LIKE))
    second = screen_for_docking(frame_of(DRUG_LIKE))

    assert first == first
    assert first != second
    assert second in [first, second]
    assert len({first, second}) == 2
    assert dataclasses.is_dataclass(first)
