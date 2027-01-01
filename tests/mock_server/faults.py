"""Switches that make the mock server misbehave in one chosen way.

The mock server runs in the same process as the tests (on a server thread), so
a test can change these fields and the routers see the change on their next
request. Every field defaults to a falsy value, and with all fields at their
defaults the routers behave exactly as they do without this module. The
``mock_faults`` fixture in ``tests/conftest.py`` hands the shared instance to a
test and resets it afterwards.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class MockFaults:
    """Faults the mock server can be told to simulate.

    Attributes:
        registration_drop_canonical: Input structures (as sent, or in their
            canonical form) that the batch create silently skips: they are not
            stored and not echoed, and the request still succeeds. This
            simulates a structure the database cannot parse.
        registration_unechoed: Number of records the batch create stores but
            leaves out of the response data. This simulates a response that is
            shorter than the number of rows that landed.
        registration_timeout_once: When true, the next batch create stores its
            rows and then answers with a gateway timeout (HTTP 504), once. This
            simulates a request that landed but whose answer was lost.
        registration_status_once: When set, the next batch create answers with
            this HTTP status without storing anything, once.
        registration_conflict_on_n_rows: When set, a batch create with at least
            this many rows answers HTTP 409 without storing anything. This
            simulates the rollback of a whole batch.
        canonicalizer_mismatch: Input structures for which the database stores
            and returns a different but valid spelling of the same molecule as
            its canonical form (for example written from another root atom).
            The stored input string is kept, and a search by canonical form
            matches only the stored spelling.
        soft_delete_ligands: When true, deleting a ligand keeps its record and
            marks it deleted, as a version of its own, as the platform does,
            instead of removing it. A batch create of the structure of a
            deleted ligand then matches it and brings it back as its next
            version (with the name and tags of the row), whatever this field
            is, and every search that filters on ``deleted: false`` no longer
            returns it.
        docking_fail_ligands: Ligand ids a constrained docking run publishes no
            pose rows for, although the run itself still completes. This
            simulates ligands the tool could not dock.
        docking_fail_execution_after: When set, a constrained docking run
            publishes pose rows for this many ligands (in input order, not
            counting the ones in ``docking_fail_ligands``) and then ends
            ``Failed``, with no rows for the remaining ligands. This simulates a
            run that stops part of the way through.
        docking_free_dock_ligands: Ligand ids whose published poses carry
            ``constrained: false``. This simulates ligands the tool docked
            without the constraint.
        docking_price_per_ligand: When set, the price of one ligand in the quote
            of a constrained docking run, in place of the default of the quote
            fixture. The quote total is this price times the number of ligands.
        docking_create_413_above: When set, creating a constrained docking
            execution with more ligands than this answers HTTP 413 and stores
            nothing. This simulates a request that is too large.
        docking_create_timeout_once: When true, the next constrained docking
            create stores its execution and then answers with a gateway timeout
            (HTTP 504), once. This simulates a request that landed whose answer
            was lost.
        docking_ingestion_delay_s: Seconds after which a constrained docking
            execution that has ended counts as ingested. Until then its data
            platform row reads ``DataIngesting`` and its pose rows are not
            readable. Zero (the default) means no delay.
        docking_confirm_status_once: When set, the next confirm of a constrained
            docking execution answers with this HTTP status without acting,
            once.
        docking_confirm_noop_once: When true, the next confirm of a constrained
            docking execution answers 200 with the execution still ``Quoted``,
            once. This simulates a confirm that did not take effect.
        docking_zero_pose_fail: The number of the next constrained docking
            creates whose executions end ``Failed`` with a status reason and no
            pose rows at all. This simulates a run that fails as a whole.
        docking_preflight_reject_ligands: Ligand ids or SMILES. A constrained
            docking create whose ligands include one of them is stored
            ``Failed`` before it is quoted, with a status reason that carries
            one problem per listed ligand, and is answered as an ordinary create
            response. This simulates the tool's input checks rejecting a whole
            request because of one ligand.
        docking_preflight_reject_pocket: When true, every constrained docking
            create is stored ``Failed`` before it is quoted, with a problem that
            is not about a ligand (the pocket cannot be resolved). This
            simulates a rejection that splitting the request cannot help.
        docking_preflight_skip_ligands: Ligand ids. A create of several ligands
            that includes one of them is accepted and the ligand gets no pose; a
            create that holds one of them alone is stored ``Failed`` before it
            is quoted, with a ``ligand_disconnected`` problem naming it. This
            simulates a check the tool only enforces on a request of one ligand.
        search_empty_modes: Similarity modes (``ECFP4``, ``MCS``) for which a
            ligand search of the REAL library returns no hit at all: a search that
            completes with an empty result.
        listing_hidden_name_parts: Texts that, when found in the name of an
            execution, leave it out of the tools execution list (a read of the
            execution by id, and the data-platform execution search, still find
            it): a listing that lags behind the executions that exist.
    """

    registration_drop_canonical: set[str] = field(default_factory=set)
    registration_unechoed: int = 0
    registration_timeout_once: bool = False
    registration_status_once: int | None = None
    registration_conflict_on_n_rows: int | None = None
    canonicalizer_mismatch: set[str] = field(default_factory=set)
    soft_delete_ligands: bool = False
    docking_fail_ligands: set[str] = field(default_factory=set)
    docking_fail_execution_after: int | None = None
    docking_free_dock_ligands: set[str] = field(default_factory=set)
    docking_price_per_ligand: float | None = None
    docking_create_413_above: int | None = None
    docking_create_timeout_once: bool = False
    docking_ingestion_delay_s: float = 0.0
    docking_confirm_status_once: int | None = None
    docking_confirm_noop_once: bool = False
    docking_zero_pose_fail: int = 0
    docking_preflight_reject_ligands: set[str] = field(default_factory=set)
    docking_preflight_reject_pocket: bool = False
    docking_preflight_skip_ligands: set[str] = field(default_factory=set)
    search_empty_modes: set[str] = field(default_factory=set)
    listing_hidden_name_parts: set[str] = field(default_factory=set)

    def reset(self) -> None:
        """Put every field back to its default."""
        self.registration_drop_canonical = set()
        self.registration_unechoed = 0
        self.registration_timeout_once = False
        self.registration_status_once = None
        self.registration_conflict_on_n_rows = None
        self.canonicalizer_mismatch = set()
        self.soft_delete_ligands = False
        self.docking_fail_ligands = set()
        self.docking_fail_execution_after = None
        self.docking_free_dock_ligands = set()
        self.docking_price_per_ligand = None
        self.docking_create_413_above = None
        self.docking_create_timeout_once = False
        self.docking_ingestion_delay_s = 0.0
        self.docking_confirm_status_once = None
        self.docking_confirm_noop_once = False
        self.docking_zero_pose_fail = 0
        self.docking_preflight_reject_ligands = set()
        self.docking_preflight_reject_pocket = False
        self.docking_preflight_skip_ligands = set()
        self.search_empty_modes = set()
        self.listing_hidden_name_parts = set()


MOCK_FAULTS = MockFaults()
"""The one instance the routers read and the ``mock_faults`` fixture hands out."""
