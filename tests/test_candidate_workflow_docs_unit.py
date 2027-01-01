"""Check that the settings tables of the candidate workflow page match the code."""

import ast
import builtins
import dataclasses
import importlib
import inspect
import json
from pathlib import Path
import re

import pandas as pd
import pytest

from deeporigin.drug_discovery import (
    candidate_workflow,
    ligand_registration,
    sharded_docking,
)
from deeporigin.drug_discovery.candidate_pool import (
    assemble_candidates,
    attachment_sites,
    enumeration_to_candidates,
    search_hits_to_candidates,
)
from deeporigin.drug_discovery.candidate_selection import normalize_structure
from deeporigin.drug_discovery.candidate_workflow import (
    CandidateWorkflow,
    DockingSettings,
    EnumerationSettings,
    RunLimits,
    SearchSettings,
)
from deeporigin.drug_discovery.run_identity import execution_name
from deeporigin.exceptions import StageError
from deeporigin.utils.constants import (
    CANDIDATE_BUDGET_MAX,
    CANDIDATE_DOCK_TABLE_DTYPES,
    CANDIDATE_MAX_ATOMS,
    CANDIDATE_MAX_SMILES_CHARS,
    CANDIDATE_PROPERTY_REASON_PREFIX,
    CANDIDATE_REASONS,
    CANDIDATE_TABLE_DTYPES,
    DOCKING_REJECTED_TOLERATED,
    ENUMERATOR_SAMPLING_INPUTS_MIN_VERSION,
    LIGAND_LOOKUP_KEY_MAX_CHARS,
    LIGAND_NAME_MAX_CHARS,
    LIGAND_REGISTRATION_FIRST_CHUNK_ROWS,
    LIGAND_REGISTRATION_PROBE_ROWS,
    LIGAND_REGISTRATION_UNRESOLVED_TOLERATED,
    LIGAND_SEARCH_CAPPED_LIBRARIES,
    LIGAND_SEARCH_CAPPED_LIMIT_MAX,
    LIGAND_SEARCH_LIMIT_MAX,
)
from tests.test_candidate_workflow_unit import (
    UNFINISHED_CONFIRM,
    base_client,
    dock_dto,
    factory_of,
    make_workflow,
    status_of,
)

PAGE = (
    Path(__file__).resolve().parent.parent
    / "docs"
    / "dd"
    / "tools"
    / "candidate-workflow.md"
)
SELECTION_PAGE = (
    Path(__file__).resolve().parent.parent
    / "docs"
    / "dd"
    / "ref"
    / "candidate_selection.md"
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
    text = _unwrapped_page()

    assert DOCKING_REJECTED_TOLERATED == 2
    assert "Up to two rejected ligands in a round never stop it" in text
    assert LIGAND_REGISTRATION_UNRESOLVED_TOLERATED == 2
    assert "two never do and 0 allows none" in text
    assert LIGAND_REGISTRATION_FIRST_CHUNK_ROWS == 1
    assert "the first chunk is a single row" in text
    assert LIGAND_REGISTRATION_PROBE_ROWS == 3
    assert "three such rows in a row stop the call too" in text


def _table_row(table: str, field: str) -> str:
    """Return the row of one settings table of the page.

    Args:
        table: The class the table documents.
        field: The field the row is about.

    Returns:
        The whole row, as the page writes it.
    """
    text = PAGE.read_text(encoding="utf-8")
    section = text.split(f"### `{table}`\n", 1)[1]
    section = re.split(r"^#{2,3} ", section, maxsplit=1, flags=re.MULTILINE)[0]
    rows = [
        line
        for line in section.splitlines()
        if ROW.match(line) and field in CODE_SPAN.findall(ROW.match(line).group(1))
    ]

    assert len(rows) == 1, f"{table}.{field} is documented {len(rows)} times"
    return rows[0]


def test_the_page_gives_the_bound_on_the_budget_that_the_code_applies():
    """The budget the page offers is the one the constructor accepts."""
    text = PAGE.read_text(encoding="utf-8")

    assert CANDIDATE_BUDGET_MAX == 100_000
    assert "docked, from 1 to 100,000" in text


def test_the_search_limit_row_gives_both_bounds_the_code_enforces():
    """The limit row names the general maximum and the lower one of a catalogue library."""
    row = _table_row("SearchSettings", "limit")

    assert LIGAND_SEARCH_LIMIT_MAX == 100_000
    assert "100,000" in row
    assert LIGAND_SEARCH_CAPPED_LIMIT_MAX == 1_000
    assert "1,000" in row
    assert LIGAND_SEARCH_CAPPED_LIBRARIES == frozenset({"onepot"})
    assert "catalogue library" in row


def _third_party_section() -> str:
    """Return the section of the page that tells a reader how to add a catalogue library.

    Returns:
        The text of that section, up to the next heading.
    """
    text = PAGE.read_text(encoding="utf-8")
    section = text.split("## Third-party library\n", 1)[1]
    return re.split(r"^#{2,3} ", section, maxsplit=1, flags=re.MULTILINE)[0]


def test_a_limit_above_the_catalogue_bound_is_held_to_it_rather_than_refused():
    """A catalogue-only search asked for more than the bound is built and held to it, and both places that give the bound say so."""
    settings = SearchSettings(
        libraries=("onepot",), limit=5 * LIGAND_SEARCH_CAPPED_LIMIT_MAX
    )
    text = PAGE.read_text(encoding="utf-8")

    make_workflow(search=settings)  # the build holds the limit; it does not refuse it
    factory = factory_of(base_client(), search=settings)

    assert factory.search_modes() == [None]
    assert factory.make_search(None).limit == LIGAND_SEARCH_CAPPED_LIMIT_MAX
    assert "fails when the workflow is built" not in text
    assert "refused when the workflow is built" not in text
    assert "at most 1,000 hits" in _table_row("SearchSettings", "limit")
    assert "at most 1,000 hits" in _third_party_section()


def test_the_search_timeout_row_says_what_it_bounds_of_an_enumeration():
    """The only wait of a free step is the search timeout: it does not bound the request that creates an enumeration, and the row says so."""
    names = {field.name for field in dataclasses.fields(EnumerationSettings)}
    row = _table_row("SearchSettings", "timeout_seconds")

    assert "timeout_seconds" not in names, "an enumeration has no wait of its own"
    assert "an enumeration that is already running" in row
    assert "which this setting does not bound" in row
    assert "600 seconds" in row
    assert "enumerations included" not in row


def test_the_page_says_an_interrupt_leaves_the_request_that_creates_an_enumeration_running():
    """The Ctrl-C paragraph says that a request in flight is not cancelled, and how long a script may wait for it when it exits."""
    text = _unwrapped_page()
    paragraph = text.split("**Ctrl-C.**", 1)[1].split("**A lost connection.**", 1)[0]

    assert "A request that is already in flight is not cancelled" in paragraph
    assert "a new enumeration is created with one request" in paragraph
    assert "for up to 600 seconds" in paragraph
    assert "for up to twice that when the answer is lost" in paragraph
    assert "a confirmation that was being sent when the call stopped" in paragraph
    assert "the platform may have accepted it" in paragraph


def test_the_mode_and_threshold_rows_say_what_a_catalogue_library_ignores():
    """A catalogue library takes neither a fingerprint nor a cutoff, and the page says so."""
    settings = SearchSettings(libraries=("enamine_real_synthons", "onepot"))

    assert settings.threshold_for("ECFP4") == settings.threshold
    assert "searched once" in _table_row("SearchSettings", "modes")
    assert "catalogue library" in _table_row("SearchSettings", "threshold")


HIT = "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1"
CORE = "c1ccc(NC(=O)c2ccccc2)cc1"


def _unwrapped_page() -> str:
    """Return the page as one line, so a sentence is found however it is wrapped.

    Returns:
        The text of the page with every run of whitespace as a single space.
    """
    return " ".join(PAGE.read_text(encoding="utf-8").split())


@pytest.mark.parametrize(
    ("hit", "core", "message", "bullet"),
    [
        (
            HIT,
            "c1ccncc1",
            "does not match the hit",
            "a core that does not match the hit",
        ),
        (
            "Cc1ccc(NC(=O)c2ccc(NC(=O)c3ccc(C)cc3)cc2)cc1",
            CORE,
            "more than one place",
            "a core that matches the hit in more than one place",
        ),
        (
            f"{HIT}.c1ccccc1",
            CORE,
            "single component",
            "a hit of more than one component",
        ),
        (
            CORE,
            CORE,
            "no substituents outside the core",
            "a hit with no group outside the core",
        ),
    ],
)
def test_the_page_lists_every_way_the_core_and_the_hit_are_refused(
    hit, core, message, bullet
):
    """Every check the workflow makes on its core and its hit is on the page."""
    with pytest.raises(ValueError, match=message):
        attachment_sites(hit, core)

    assert bullet in _unwrapped_page()


def test_the_page_does_not_send_the_reader_to_an_argument_the_workflow_lacks():
    """The advice in the ambiguity message is for the helper, and the page says so."""
    text = _unwrapped_page()
    accepted = inspect.signature(CandidateWorkflow.__init__).parameters

    assert "allow_multiple_matches" not in accepted
    assert "allow_multiple_matches" in inspect.signature(attachment_sites).parameters
    assert "more than one place" in text, "the ambiguous core is on the page"
    sentence = text.split("more than one place", 1)[1].split("; - ", 1)[0]
    assert "the workflow does not" in sentence
    assert "make the core more specific" in sentence
    assert "yourself with `allow_multiple_matches=True`" in sentence


def test_the_page_says_which_arguments_building_the_workflow_does_not_check() -> None:
    """The constructor leaves three inputs unchecked for their type, and the page says which and where they are checked."""
    text = _unwrapped_page()
    doc = " ".join((CandidateWorkflow.__init__.__doc__ or "").split())

    assert "The protein, the pocket and the reference pose are the exceptions" in text
    assert (
        "are not type-checked here, and `run()` checks them before it does anything"
        in text
    )
    assert "one of the wrong kind fails when the run first uses it" not in text
    assert "protein" in doc
    assert (
        "not type-checked here, and ``run`` checks them before it does anything" in doc
    )


def test_the_page_says_what_run_checks_about_the_protein_and_the_pocket() -> None:
    """The early check of the inputs the docking step reads is described the way the code makes it."""
    text = _unwrapped_page()
    source = inspect.getsource(
        CandidateWorkflow._require_dockable_inputs
    ) + inspect.getsource(CandidateWorkflow._require_usable_pocket)

    assert (
        "`run()` checks the hit, the protein, the pocket and the reference pose "
        "before it does anything" in text
    )
    assert (
        "The protein needs an id on the platform or a way to be registered, and "
        "the pocket needs a center and a box size or a volume." in text
    )
    assert "neither an id nor a way to be registered" in source
    assert "a center and a box size or a volume" in source


def test_the_page_says_a_lost_connection_keeps_the_execution_and_how_to_go_on() -> None:
    """The paragraph says what happens to a confirmed execution, what to call, and that registration stops the same way."""
    text = _unwrapped_page()
    paragraph = text.split("**A lost connection.**", 1)[1].split(
        "**Closing a workflow.**", 1
    )[0]

    assert "names the run id" in paragraph
    assert "keeps running and is billed" in paragraph
    assert "Call `run()` again with the same run id" in paragraph
    assert "nothing is paid for twice" in paragraph
    assert "stay in the project and are found again" in paragraph


def test_the_page_says_how_a_workflow_is_closed_and_what_it_shares() -> None:
    """Closing is described with the two ways to do it, what stays readable, and the shared connection."""
    text = _unwrapped_page()
    paragraph = text.split("**Closing a workflow.**", 1)[1].split(
        "**A listing that lags.**", 1
    )[0]
    doc = " ".join((CandidateWorkflow.close.__doc__ or "").split())

    assert "`workflow.close()`" in paragraph
    assert "`with` block" in paragraph
    assert "stay readable" in paragraph
    assert "shares that connection" in paragraph
    assert "the last workflow built for a run id decides them" in paragraph
    assert "changes nothing" in paragraph
    assert hasattr(CandidateWorkflow, "__enter__")
    assert hasattr(CandidateWorkflow, "__exit__")
    assert "stay readable" in doc
    assert "shares this client" in doc


def test_the_page_says_an_execution_cancelled_after_an_unfinished_confirm_counts_as_committed() -> (
    None
):
    """The paragraph says what the workflow does with such an execution, in the words of the note the status carries."""
    text = _unwrapped_page()
    paragraph = text.split("**A confirmation that never finished.**", 1)[1].split(
        "**A look-up that cannot be trusted.**", 1
    )[0]
    (note,) = [
        n
        for n in status_of(
            [dock_dto("Cancelled", quote=7.0, started=None, reason=UNFINISHED_CONFIRM)]
        ).notes
        if "confirmation that never finished" in n
    ]

    assert "counts its quote as committed" in paragraph
    assert "cannot say whether the organization was charged" in paragraph
    assert "cannot say whether the organization was charged" in note
    assert "`status()` lists the execution id in its notes" in paragraph
    assert "raise `max_cost` and call again with the same run id" in paragraph
    assert "raise max_cost" in note
    assert "`ApprovalError` instead of confirming the same shard again" in paragraph
    assert (
        "an execution cancelled after a confirmation that never finished is not dead"
        in text
    )
    assert "together with the quotes of executions the platform cancelled after" in text


def test_the_page_names_the_enumerator_release_the_count_and_the_seed_need() -> None:
    """The release the page names is the one the error names."""
    text = _unwrapped_page()

    assert f"enumerator {ENUMERATOR_SAMPLING_INPUTS_MIN_VERSION} or newer" in text


def test_the_page_describes_the_confirmation_of_a_run_by_what_it_does() -> None:
    """The page says what the workflow confirms, not what the platform charges for at some time."""
    text = _unwrapped_page()

    assert (
        "The workflow confirms only docking executions, and only within `max_cost`."
        in text
    )
    assert "At the time of writing" not in text
    assert "No trained model is applied" not in text


def test_the_page_gives_the_width_of_the_rank_in_a_ligand_name() -> None:
    """The rank is padded to four digits and is longer from ten thousand."""
    text = _unwrapped_page()

    assert "padded with zeros to at least four digits" in text
    assert f"{9:04d}" == "0009" and f"{10000:04d}" == "10000"


def test_the_page_names_the_reference_pose_when_many_ligands_fail_a_shared_check() -> (
    None
):
    """Three checks run on the reference pose as well, and the page tells the reader to look there."""
    text = _unwrapped_page()
    sentence = text.split("Some of those checks", 1)[1].split("rejections it found", 1)[
        0
    ]

    assert "also run on the reference pose" in sentence
    assert "the tool's message does not say which input it is about" in sentence
    assert "call again with a new run id" in sentence


def test_the_page_says_a_resumed_run_with_shared_molecules_needs_the_merge_limit() -> (
    None
):
    """Raising the unmatched share alone stops the call at the first merge, and the page says both settings."""
    text = _unwrapped_page()
    paragraph = text.split("that is what it is.", 1)[1].split(
        "A smaller change is not caught", 1
    )[0]

    assert "`max_unresolved_fraction`" in paragraph
    assert "`RunLimits.allow_ligand_merges`" in paragraph
    assert "before anything is docked" in paragraph


HIT_WITHOUT_CORE = "CC(=O)Nc1ccc(CN2CCN(C)CC2)cc1"
PRODUCT_WITHOUT_CORE = "CCC(=O)Nc1ccc(CN2CCN(C)CC2)cc1"


def _assembled(scope: str):
    """Assemble two library hits and two enumerated products, one of each without the core.

    Args:
        scope: What the fixed core is applied to.

    Returns:
        The assembly result.
    """
    hits = pd.DataFrame(
        {
            "smiles": [
                HIT_WITHOUT_CORE,
                "Clc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1",
            ],
            "score": [0.8, 0.7],
            "library": ["enamine_real_synthons"] * 2,
        }
    )
    products = pd.DataFrame(
        {
            "row_id": [1, 2],
            "smiles": [
                PRODUCT_WITHOUT_CORE,
                "Fc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1",
            ],
        }
    )
    return assemble_candidates(
        {
            "search:ecfp4": search_hits_to_candidates(
                hits, mode="ECFP4", parent_smiles=HIT
            ),
            "enum:s1": enumeration_to_candidates(
                products, site="s1", parent_smiles=HIT
            ),
        },
        hit_smiles=HIT,
        budget=10,
        run_id="docsscope-fixed-core",
        fixed_core=CORE,
        fixed_core_scope=scope,
    )


def test_the_page_says_which_candidates_are_held_to_the_fixed_core():
    """By default only the enumerated rows must contain the core, and the page says so."""
    by_default = _assembled("enumeration")
    for_all = _assembled("all")
    text = PAGE.read_text(encoding="utf-8")

    assert by_default.stages[0].reasons == {"fixed_core_lost": 1}
    assert HIT_WITHOUT_CORE in set(by_default.candidates["smiles"])
    assert PRODUCT_WITHOUT_CORE not in set(by_default.candidates["smiles"])
    assert for_all.stages[0].reasons == {"fixed_core_lost": 2}
    assert HIT_WITHOUT_CORE not in set(for_all.candidates["smiles"])
    row = next(
        line for line in text.splitlines() if line.startswith("| `fixed_core_lost`")
    )
    assert "only the enumerated products" in row
    assert "`'all'` holds the library hits" in row
    assert "holds the enumerated products alone" in text


def _table_keys(after: str) -> set[str]:
    """Return the code spans in the first cell of every row of one table of the page.

    Args:
        after: Text just above the table, which says which table is meant.

    Returns:
        Every name the first column of that table names.
    """
    text = PAGE.read_text(encoding="utf-8")
    rest = text.split(after, 1)[1]
    keys: set[str] = set()
    started = False
    for line in rest.splitlines():
        if line.startswith("| --- "):
            started = True
            continue
        if not started:
            continue
        if not line.startswith("|"):
            break
        keys.update(CODE_SPAN.findall(line.split("|")[1]))
    return keys


def test_the_reason_table_names_every_reason_code_and_no_other():
    """The reason table of the page is the vocabulary the code writes."""
    documented = _table_keys("The reasons you will meet:")

    placeholder = f"{CANDIDATE_PROPERTY_REASON_PREFIX}<window>"
    assert placeholder in documented
    assert documented - {placeholder} == set(CANDIDATE_REASONS)


def test_the_result_table_names_real_columns_and_the_ones_the_text_uses():
    """Every column the result table lists exists, and every column the page uses is listed."""
    documented = _table_keys("## Reading the result")
    columns = (
        set(CANDIDATE_TABLE_DTYPES)
        | set(CANDIDATE_DOCK_TABLE_DTYPES)
        | {
            candidate_workflow._COL_LIGAND_ID,
            candidate_workflow._COL_REGISTRATION,
            candidate_workflow._COL_RANK,
            candidate_workflow._COL_FINAL,
        }
    )

    assert documented <= columns, sorted(documented - columns)
    assert {
        "dock_reason",
        "dock_tool_version",
        "binding_energy",
        "dock_order",
        "duplicate_count",
        "sources",
    } <= documented


NOTE_LITERALS = (
    ("capped", '"capped"'),
    ("truncated", '"truncated"'),
    ("below_target", 'f"below_target:'),
    ("empty_result", 'f"empty_result:'),
    ("no_rows", 'f"no_rows:'),
    ("adopted", 'f"adopted:'),
    ("check", 'f"check:'),
    ("retracted", 'f"retracted:'),
)
"""Each note the page gives as an example, and the literal the code writes it with."""
SOURCES = (
    PAGE.parent.parent.parent.parent
    / "src"
    / "drug_discovery"
    / "candidate_workflow.py",
    PAGE.parent.parent.parent.parent
    / "src"
    / "drug_discovery"
    / "docking_prescreen.py",
)


@pytest.mark.parametrize(("prefix", "literal"), NOTE_LITERALS)
def test_every_stage_note_the_page_names_is_one_the_code_writes(prefix, literal):
    """The examples of stage notes are the note names the run really records."""
    page = PAGE.read_text(encoding="utf-8")
    code = "".join(source.read_text(encoding="utf-8") for source in SOURCES)

    assert f"`{prefix}:" in page, "the page gives this note as an example"
    assert code.count(literal) == 1, "the code writes a note of this name, once"


REFERENCE_PAGES = (
    PAGE.parent.parent / "ref" / "candidate_helpers.md",
    PAGE.parent.parent / "ref" / "candidate_workflow.md",
    PAGE.parent.parent / "ref" / "ligand_search.md",
)
RENDERED = re.compile(r"^::: src\.(\S+)", re.MULTILINE)
SPHINX_ROLE = re.compile(r":(?:func|class|data|meth|mod|attr|exc|obj):`")


def test_the_module_overviews_of_the_reference_pages_are_written_in_markdown():
    """The paragraph each reference page renders first carries no markup the site would show as text."""
    rendered = [
        name
        for page in REFERENCE_PAGES
        for name in RENDERED.findall(page.read_text(encoding="utf-8"))
    ]

    assert len(rendered) == 7, rendered
    for name in rendered:
        module = importlib.import_module(f"deeporigin.{name}")
        assert module.__doc__ is not None, name
        assert not SPHINX_ROLE.search(module.__doc__), name


UUID_LITERAL = re.compile(
    r"\"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\""
)


def test_the_platform_examples_do_not_hand_out_one_run_id():
    """Only the offline example carries a run id literal, and it says why."""
    text = PAGE.read_text(encoding="utf-8")
    notebook = "".join(
        "".join(cell["source"])
        for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    )

    assert "run_id=RUN_ID,\n" in text, "the platform example takes the reader's own id"
    literals = [line for line in text.splitlines() if UUID_LITERAL.search(line)]
    assert len(literals) == 1, literals
    assert "offline" in literals[0]
    own = [line for line in notebook.splitlines() if UUID_LITERAL.search(line)]
    assert len(own) == 1 and "replace with an id of your own" in own[0], own
    assert "run_id=RUN_ID,  # your own id, not the one above" in notebook


def test_the_examples_say_how_a_smiles_core_is_read():
    """Every example that passes the page's SMILES core names the format it is in."""
    text = PAGE.read_text(encoding="utf-8")
    notebook = "".join(
        "".join(cell["source"])
        for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    )
    default = inspect.signature(attachment_sites).parameters["core_format"].default

    assert default == "smarts", "the page says the default is SMARTS"
    for source, where in ((text, "page"), (notebook, "notebook")):
        lines = source.splitlines()
        for number, line in enumerate(lines):
            if "core=" not in line and "attachment_sites(" not in line:
                continue
            if "fixed_core=" in line:
                continue
            near = "".join(lines[number : number + 3])
            assert 'core_format="smiles"' in near, f"{where}: {line}"


def _names_stored(tree: ast.Module) -> set[str]:
    """Collect the names one piece of code defines at the top level.

    A name bound inside a function, a class body or a comprehension is not
    collected: it is not there for the next cell.

    Args:
        tree: The parsed code.

    Returns:
        The names the code leaves behind.
    """
    stored: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import | ast.ImportFrom):
            stored.update((a.asname or a.name).split(".")[0] for a in node.names)
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            stored.add(node.name)
        else:
            stored.update(_bound_at(node))
    return stored


def _bound_at(node: ast.stmt) -> set[str]:
    """Collect the names one statement binds, ignoring the expressions it reads.

    Args:
        node: A statement that is not an import or a definition.

    Returns:
        The names it binds, the targets of a loop or a with statement included.
    """
    targets: list[ast.AST] = []
    if isinstance(node, ast.Assign):
        targets = list(node.targets)
    elif isinstance(node, ast.AnnAssign | ast.AugAssign):
        targets = [node.target]
    elif isinstance(node, ast.For | ast.AsyncFor):
        targets = [node.target]
    elif isinstance(node, ast.With | ast.AsyncWith):
        targets = [item.optional_vars for item in node.items if item.optional_vars]
    return {
        child.id
        for target in targets
        for child in ast.walk(target)
        if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store)
    }


def test_the_fenced_examples_of_the_notebook_only_use_names_that_are_defined():
    """A reader who copies the platform example finds every name it uses defined in it or in a cell above."""
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    defined = set(dir(builtins))
    blocks = 0
    for cell in cells:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code":
            defined |= _names_stored(ast.parse(source))
            continue
        for block in FENCED_PYTHON.findall(source):
            blocks += 1
            tree = ast.parse(block)
            used = {
                node.id
                for node in ast.walk(tree)
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
            }
            known = defined | _names_stored(tree)
            assert used <= known, sorted(used - known)

    assert blocks, "the notebook has an example of the platform half"


def test_the_page_says_the_plan_counts_the_first_round_of_shards_only():
    """The plan counts the first round, so the page says that rounds for gaps add to it and the cap bounds the spending."""
    text = _unwrapped_page()

    assert "how many docking executions the first round makes" in text
    assert (
        "`n_shards` and `estimated_cost` both count the first round of shards "
        "over the candidates"
    ) in text
    assert "`DockingSettings.max_gap_rounds`) add to them" in text
    assert "What bounds the spending is the cap you give `run()`" in text


def test_the_selection_page_states_the_limits_the_code_enforces() -> None:
    """The page gives the two size limits with their numbers; the numbers are the constants', so one cannot move without the other."""
    text = " ".join(SELECTION_PAGE.read_text(encoding="utf-8").split())

    assert f"`CANDIDATE_MAX_ATOMS` atoms ({CANDIDATE_MAX_ATOMS})" in text
    assert (
        f"`CANDIDATE_MAX_SMILES_CHARS` ({CANDIDATE_MAX_SMILES_CHARS:,} characters"
        in text
    )


def test_the_page_says_the_capped_note_also_covers_the_tools_own_limit():
    """An enumeration given no count is cut short by the tool's own limit, and the page says the note covers both."""
    text = _unwrapped_page()

    assert (
        "`capped:s1` (an enumeration reached its limit, which is the count it was "
        "asked for or, when none was set, the tool's own, and more products exist)"
    ) in text
    assert "`None` leaves the tool's own limit" in text
    assert EnumerationSettings().target_count is None


def test_the_page_says_run_ids_of_one_project_differ_within_their_first_eight_characters():
    """Only 8 characters of a run id reach the names, so two ids that share them build the same names, as the page says."""
    text = _unwrapped_page()

    assert (
        "Two run ids of one project must differ within their first 8 characters"
    ) in text
    assert "`experiment-1` and `experiment-2` build the same names" in text
    params = {"mode": "ECFP4"}
    assert execution_name("experiment-1", "search", "ECFP4", params) == (
        execution_name("experiment-2", "search", "ECFP4", params)
    )
    assert execution_name(
        "0b1f3c52-8d4e-4a6b-9c27-5e1a7d3f9b80", "search", "ECFP4", params
    ) != execution_name(
        "9c2d4e63-1a5f-4b7c-8d38-6f2b8e4a0c91", "search", "ECFP4", params
    )
    # a difference at the 8th character reaches the name, one at the 9th does not
    assert execution_name("abcdefg1-x1y2", "search", "ECFP4", params) != (
        execution_name("abcdefg2-x1y2", "search", "ECFP4", params)
    )
    assert execution_name("abcdefgh1xyz", "search", "ECFP4", params) == (
        execution_name("abcdefgh2xyz", "search", "ECFP4", params)
    )


def test_the_page_says_the_take_back_goes_by_the_run_name():
    """A changed run name leaves the old names on the ligands that left the batch, and the page says so."""
    text = _unwrapped_page()

    assert "The take-back goes by the run name of the call" in text
    assert "if you change `run_name` between calls of one run id" in text
    assert (
        "the ligands that left it keep the names and tags the old name gave them"
    ) in text


def test_the_page_says_a_structure_with_no_carbon_is_dropped_as_unparsable():
    """The table of reasons names the structure that RDKit reads but that has no carbon atom."""
    text = _unwrapped_page()
    frame = pd.DataFrame({"row_id": [1, 2], "smiles": ["O", "CCO"]})

    assert (
        "| `unparsable_structure` | The structure is missing, cannot be read, is "
        "too large, or has no carbon atom |"
    ) in text
    result = assemble_candidates(
        {"enum:s1": enumeration_to_candidates(frame, site="s1", parent_smiles="CCN")},
        hit_smiles="CCN",
        budget=10,
        run_id="abcdefgh",
        property_filters=[],
    )
    assert result.candidates["smiles"].tolist() == ["CCO"]
    assert result.stages[0].reasons == {"unparsable_structure": 1}


def test_the_page_says_how_a_core_is_matched_against_the_standardised_candidates():
    """A SMILES core is matched in two spellings and a SMARTS core as written; the page says so and the code does it."""
    text = _unwrapped_page()
    hit = "NC(=O)CS(=O)C(c1ccccc1)c1ccccc1"
    products = [
        "CNC(=O)CS(=O)C(c1ccccc1)c1ccccc1",
        "OC(=O)CS(=O)C(c1ccccc1)c1ccccc1",
    ]
    sources = {
        "enum:s1": enumeration_to_candidates(
            pd.DataFrame({"row_id": [1, 2], "smiles": products}),
            site="s1",
            parent_smiles=hit,
        )
    }

    def kept(core: str, core_format: str) -> list[str]:
        result = assemble_candidates(
            sources,
            hit_smiles=hit,
            budget=10,
            run_id="abcdefgh",
            property_filters=[],
            fixed_core=core,
            fixed_core_format=core_format,
        )
        return sorted(result.candidates["smiles"])

    assert (
        "The candidates are kept in a standardised form, in which a sulfoxide "
        "written `S=O` reads `[S+][O-]` and a charged group is neutral."
    ) in text
    assert normalize_structure(products[0]) == "CNC(=O)C[S+]([O-])C(c1ccccc1)c1ccccc1"
    assert (
        "A SMILES core is matched as written and in its own standardised form, "
        "so it can be written the usual way; a SMARTS core is matched as "
        "written, so write the bond of such a group as `~`."
    ) in text
    assert kept("O=S(C)C(c1ccccc1)c1ccccc1", "smiles") == sorted(products)
    assert kept("[#16](~[#8])C(c1ccccc1)c1ccccc1", "smarts") == sorted(products)
    with pytest.raises(StageError):
        kept("O=S(C)C(c1ccccc1)c1ccccc1", "smarts")
    assert (
        "The core is matched against the hit as written too, so write the two the "
        "same way (a sulfoxide as `S=O` in both, or as `[S+][O-]` in both)"
    ) in text
    assert attachment_sites(hit, "[*:1]S(=O)C(c1ccccc1)c1ccccc1", core_format="smiles")


def test_the_page_says_a_deleted_ligand_comes_back_when_its_structure_is_registered_again():
    """Deleting a ligand by hand is no clean undo, and the page says what registering it again does."""
    text = _unwrapped_page()

    assert (
        "deleting is not a clean undo: registering the same structure again brings "
        "the deleted ligand back, as a new version that is not deleted, under the "
        "new name and tags"
    ) in text
    assert (
        "A ligand that was deleted from the project is such a ligand: the look-up "
        "never returns a deleted ligand, but a create of the same structure matches "
        "it and brings it back, as a new version that is not deleted, under the new "
        "name and tags. The call stops as for any merge, and the next call finds the "
        "ligand as it is now."
    ) in text
    overview = " ".join(ligand_registration.__doc__.split())
    assert (
        "the create brings the deleted ligand back, as a new version that is not "
        "deleted, under the new name and tags"
    ) in overview


def test_the_page_says_which_structures_registration_does_not_send_and_how_it_matches_variants():
    """The length limit of the platform's look-up and the look-up by structure only are on the page."""
    text = _unwrapped_page()
    limit = f"{LIGAND_LOOKUP_KEY_MAX_CHARS:,}"

    assert (
        f"A candidate whose structure has more than {limit} characters, the most "
        "the platform's look-up accepts, is not looked up and not sent: it stays "
        "`unresolved`, and its detail says why."
    ) in text
    assert (
        f"A structure of more than {limit} characters is not registered: the "
        "platform's look-up refuses it, so the candidate stays `unresolved`."
    ) in text
    assert (
        "The look-up is by structure only: a ligand of the same structure that "
        "carries a variant tag is found and used as it is (`existing`), although a "
        "create would have made a ligand of its own."
    ) in text
    assert "under a variant tag is found and used as it is" in " ".join(
        ligand_registration.__doc__.split()
    )


def test_the_page_shows_where_the_errors_it_names_are_imported_from():
    """Each error type the page names is in ``deeporigin.exceptions``, and the page shows the import."""
    text = _unwrapped_page()
    exceptions = importlib.import_module("deeporigin.exceptions")
    named = set(re.findall(r"`([A-Za-z]+Error)`", text)) - {"ValueError"}

    assert named == {
        "ApprovalError",
        "RegistrationError",
        "RunMismatchError",
        "StageError",
        "TokenExpiryError",
    }
    assert all(name in exceptions.__all__ for name in named)
    assert (
        "The errors this page names are imported from `deeporigin.exceptions`: "
        "```python from deeporigin.exceptions import ( ApprovalError, "
        "RegistrationError, RunMismatchError, StageError, TokenExpiryError, ) ```"
    ) in text


def test_the_two_pages_point_to_the_notebooks_that_run_their_steps_offline():
    """Both notebooks exist, and the pages name them by path, as the other pages do."""
    root = PAGE.parent.parent.parent.parent
    for page, notebook in (
        (PAGE, "candidate-workflow.ipynb"),
        (SELECTION_PAGE, "candidate-selection.ipynb"),
    ):
        assert (root / "docs" / "notebooks" / "clean" / notebook).is_file()
        assert f"`docs/notebooks/clean/{notebook}`" in " ".join(
            page.read_text(encoding="utf-8").split()
        )


def test_the_page_says_a_merge_into_a_ligand_the_run_did_not_make_stops_the_call():
    """The stop is for a ligand the run did not make, even one a candidate adopted."""
    text = _unwrapped_page()

    assert (
        "If a create merges into a ligand the run did not make, even one that a "
        "candidate of the call had already adopted, registration stops after the "
        "chunk that did it (unless merges are allowed)"
    ) in text
    assert "a ligand this run had not made and" in " ".join(
        CandidateWorkflow.run.__doc__.split()
    )


def test_the_page_says_which_twin_proceeds_when_two_executions_share_a_name():
    """The page says the oldest confirmed twin proceeds, then the oldest quote, and that twins both callers confirmed are paid twice."""
    text = _unwrapped_page()

    assert (
        "The workflow settles duplicates it can see, keeping the oldest one whose "
        "quote was confirmed, or the oldest quote when none was, and cancelling its "
        "own other quotes, but two callers working on one run id at the same moment "
        "cannot be made fully safe: a twin that both of them confirmed is paid for "
        "twice. An execution the platform has not quoted yet is kept only when "
        "nothing else can go on, and a call that finds several executions of one "
        "name goes on with them in that order too. Keep one."
    ) in text


def test_the_page_and_the_docstrings_say_what_a_probe_and_a_run_need_of_the_pocket():
    """A price probe builds the docking inputs of one ligand, so it refuses a pocket without a box before any request, as a run does."""
    text = _unwrapped_page()

    assert (
        "A probe needs the hit, the protein and the reference pose to be on the "
        "platform already and the pocket to give a docking box"
    ) in text
    plan_doc = " ".join(CandidateWorkflow.plan.__doc__.split())
    assert "the pocket must give a docking box" in plan_doc
    assert "the pocket gives no usable docking box" in plan_doc
    run_doc = " ".join(CandidateWorkflow.run.__doc__.split())
    assert "if the protein has neither an id nor a way to be registered" in run_doc
    assert "or if the pocket gives no usable docking box" in run_doc


def test_the_page_says_what_becomes_of_an_execution_the_platform_has_not_quoted_yet():
    """The wait the page names is the one the driver makes, and the way out it gives is the one the error gives."""
    text = _unwrapped_page()

    assert sharded_docking._QUOTE_WAIT_SECONDS == 15 * 60
    assert (
        "**An execution the platform has not quoted yet.** A create whose answer "
        "was lost can leave an execution that is stored as created, with no quote. "
        "The next call waits for it, for up to 15 minutes, and then reads it as the "
        "answer to a create:"
    ) in text
    assert (
        "If it is never quoted, the call stops with a `StageError` that names it, "
        "and nothing was confirmed in that round (what the run committed before "
        "stands): cancel it with `client.executions.cancel` and the id in the "
        "message, then call again with the same run id, which makes a new "
        "execution for the shard. A new run id pays for every shard again, the "
        "ones the run has scored included."
    ) in text
    assert "A new run id pays for every shard again." in inspect.getsource(
        sharded_docking._Driver._await_quote
    )


def test_the_page_says_how_long_a_run_name_can_be():
    """The limit the page states is the one the constructor applies, and the name the annotation builds fits."""
    text = _unwrapped_page()
    room = LIGAND_NAME_MAX_CHARS - 1 - 4

    assert (
        f"The platform accepts at most {LIGAND_NAME_MAX_CHARS} characters in a "
        f"ligand name, so a `run_name` of more than {room} characters raises a "
        "`ValueError` when the workflow is built, and fewer fit when `final_size` "
        "has more than four digits."
    ) in text
    assert make_workflow(run_name="r" * room).run_name == "r" * room
    with pytest.raises(ValueError, match="run_name has"):
        make_workflow(run_name="r" * (room + 1))


def test_the_page_says_a_round_that_scored_nothing_is_not_docked_again():
    """Every execution completed and no ligand of the run has a score: the page says the rounds stop."""
    text = _unwrapped_page()

    assert (
        "A round whose executions all completed and which leaves not one ligand of "
        "the run with a score is not followed by another either: the results may be "
        "unreadable rather than missing, so look at them before docking again. The "
        "candidates end the same way, and their detail says so."
    ) in text
    assert "unreadable rather than missing" in sharded_docking._DETAIL_NONE_READ


def test_the_page_says_the_cap_stops_the_round_and_what_earlier_rounds_committed_stands():
    """A cap that stops a call leaves what was confirmed before it standing: the page and the text of run say so alike."""
    page = _unwrapped_page()
    run_doc = " ".join(CandidateWorkflow.run.__doc__.split())

    assert (
        "If it does not, nothing of that round is confirmed and `run()` raises "
        "`ApprovalError`; what earlier rounds and earlier calls committed stands."
    ) in page
    assert "nothing more is confirmed" in run_doc
    assert (
        "nothing of that round was, and what earlier rounds and earlier calls "
        "committed stands"
    ) in run_doc


def test_the_page_says_the_deep_status_notes_results_that_may_not_be_stored_yet():
    """The note the deep status adds is the one the page describes."""
    page = _unwrapped_page()

    assert (
        "so it counts that one too and says so in a note: a docking execution that "
        "finished a moment ago may not have its results stored yet, so call it "
        "again before treating those candidates as failed."
    ) in page
    assert "call status(deep=True) again before treating" in (
        inspect.getsource(CandidateWorkflow._deep)
    )


def test_the_page_says_what_a_failed_price_probe_leaves_behind():
    """The quote that a lost answer can leave is named as the code names it, and it costs nothing."""
    page = _unwrapped_page()

    assert (
        "If the probe fails, the call stops with a `StageError` that says nothing "
        "was spent; when the platform stored the quote before the answer was lost, "
        "one named `quote-probe-` followed by the first eight characters of the run "
        "id is parked and costs nothing, and `client.executions.cancel` cancels it."
    ) in page
    assert 'probe_name = f"quote-probe-{self._run_id[:8]}"' in inspect.getsource(
        CandidateWorkflow._probe_quote
    )


def test_the_page_says_how_sites_that_run_together_report_an_error():
    """Sites enumerated together are waited for like the two stages are."""
    page = _unwrapped_page()

    assert (
        "When sites do run together, the first error ends the wait without waiting "
        "for the sites that are still running, a platform restriction is raised "
        "ahead of any other error, and the errors that are not raised are logged."
    ) in page
    assert "self._collect(pending)" in inspect.getsource(
        CandidateWorkflow._enumeration_stage
    )


def test_the_page_says_when_a_ligand_is_the_runs_own_for_the_annotation():
    """The ownership rule of the annotation is the one the page and the text of run give."""
    page = _unwrapped_page()
    run_doc = " ".join(CandidateWorkflow.run.__doc__.split())

    assert (
        "A ligand counts as the run's own when any candidate on it is `created`. A "
        "ligand that every candidate on it reports as `existing` is never renamed or "
        "tagged, whatever its rank: it is one the project already had, or one that a "
        "create of the run merged into, which the registration has already given the "
        "name and tags of its candidate."
    ) in page
    assert (
        "A ligand is the run's own when a candidate bound to it is ``created``"
    ) in run_doc
    assert (
        "A ligand that the run made and that a second candidate of the run merged "
        "into is reported as `existing` by a later call unless an earlier call "
        "annotated it"
    ) in page
