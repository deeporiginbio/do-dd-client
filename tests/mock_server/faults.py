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


MOCK_FAULTS = MockFaults()
"""The one instance the routers read and the ``mock_faults`` fixture hands out."""
