"""Unit tests for docking candidates in shards: the quote gate, confirm waves, read-back and gap rounds.

The platform is a scripted fake: it keeps executions, answers listings and
reads, and records every call in order, so a test can say exactly what was
created, confirmed and cancelled, and in which order. Nothing sleeps for
long: waits answer at once and the polling intervals are tiny.
"""

from __future__ import annotations

import _thread
import ast
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent import futures
import contextlib
import copy
import dataclasses
from dataclasses import dataclass, field
import itertools
import logging
from pathlib import Path
import signal
import threading
import time
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pytest

from deeporigin.drug_discovery import sharded_docking
from deeporigin.drug_discovery.run_identity import (
    EXECUTION_STEP_DOCK,
    RunMismatchError,
    execution_name,
    list_run_executions,
    parse_execution_name,
)
from deeporigin.drug_discovery.sharded_docking import (
    CostLedger,
    DockingSettings,
    DockOutcome,
    _settle_duplicates,
    _shared_input_advice,
    dock_in_shards,
)
from deeporigin.drug_discovery.structures.pocket import Pocket, PocketBox
from deeporigin.exceptions import (
    ApprovalError,
    DeepOriginException,
    PlatformRestrictionError,
    StageError,
)
from deeporigin.platform.constants import TERMINAL_STATES
from deeporigin.utils.constants import (
    DOCKING_COST_TOLERANCE,
    DOCKING_PER_LIGAND_CHECKS,
    DOCKING_SHARED_INPUT_CHECKS,
)
from tests.ligand_registration_helpers import alcohols
from tests.mock_server.faults import MockFaults
from tests.test_docking_readback_unit import _ABSENT, FakeResults, pose_row

PROTEIN_ID = "protein-1"
REFERENCE_ID = "reference-1"
RUN_ID = "0f6d1c2e-3b4a-4c5d-8e9f-a1b2c3d4e5f6"
PROJECT_ID = "project-1"
TOOL = {"key": "deeporigin.constrained-docking", "version": "3"}
BASE_TIME = pd.Timestamp("2026-01-01T10:00:00Z")
_WAIT = 30.0
"""Generous seconds that a test waits for an event it has arranged; it is a bound, never a delay."""
REJECTION = {
    "code": "SubmissionFailed",
    "message": "the tool rejected the inputs",
    "detail": [{"check_name": "valid_smiles", "title": "Valid SMILES"}],
}
FAILURE = {"code": "ExecutionFailed", "message": "the node ran out of memory"}
UNSUPPORTED_ELEMENT = (
    "ligand_pdbqt_unsupported_elements",
    "Ligand contains unsupported element B for PDBQT docking.",
)
POSE_WITHOUT_3D = (
    "constrained_ligand_structure_3d",
    "Structure file /work/reference/pose.sdf has no 3D coordinates (conformer required)",
)
"""What the tool says when the reference pose is flat: it does not say the input is the pose."""
LIGAND_EMBED = (
    "ligand_smiles_embed",
    "Could not generate 3D coordinates for the ligand.",
)
"""A check that only a ligand can fail, and that the reference pose never goes through."""
RESOLVE_LIGAND = (
    "input_entity_resolution",
    "Failed to resolve ligand L000: the platform did not answer.",
)
RESOLVE_POCKET = (
    "input_entity_resolution",
    "Failed to resolve pocket: it is not available.",
)
LIGAND_DISCONNECTED = (
    "ligand_disconnected",
    "Ligand has multiple disconnected fragments and was skipped.",
)
"""The check the tool makes per ligand and only blocks a request of one ligand with."""
FILE_DOWNLOAD_LIGAND = (
    "input_file_download",
    "Could not access the structure file for ligand L002 (ligands[2]); it may have been deleted.",
)
FILE_DOWNLOAD_PROTEIN = (
    "input_file_download",
    "Could not access the structure file for the protein (protein); it may have been deleted.",
)
UNSAFE_PATH_LIGAND = (
    "unsafe_file_path",
    "The workspace file for ligand L002 (ligands[2]) uses a path with unsupported character '*'.",
)
UNSAFE_PATH_REFERENCE = (
    "unsafe_file_path",
    "The workspace file for the reference pose uses a path with unsupported character '*'.",
)


def rejection_reason(*problems: tuple[str, str | None]) -> dict[str, Any]:
    """Build the status reason of a create-time rejection from ``(check name, message)`` pairs."""
    detail = []
    for check, text in problems:
        problem: dict[str, Any] = {
            "type": "about:blank",
            "title": check.replace("_", " ").title(),
            "status": 422,
            "check_name": check,
        }
        if text is not None:
            problem["detail"] = text
        detail.append(problem)
    return {
        "code": "SubmissionFailed",
        "message": " ".join(str(text) for _, text in problems),
        "detail": detail,
    }


SCRIPTED_REJECTIONS = {
    "reject_elements": rejection_reason(UNSUPPORTED_ELEMENT),
    "reject_resolve": rejection_reason(RESOLVE_LIGAND),
    "reject_pocket": rejection_reason(RESOLVE_POCKET),
    "reject_without_message": rejection_reason(("input_entity_resolution", None)),
    "reject_junk": {
        "code": "SubmissionFailed",
        "message": "the details are not problems",
        "detail": ["not a problem", 7],
    },
    "reject_unnamed": {
        "code": "SubmissionFailed",
        "message": "a problem without a check",
        "detail": [{"detail": "something is wrong"}],
    },
    "reject_mixed": rejection_reason(UNSUPPORTED_ELEMENT, RESOLVE_POCKET),
}


@dataclass
class Verdict:
    """How a confirmed execution ends: its status, and which ligands get a pose."""

    status: str = "Completed"
    scored: list[str] | None = None
    reason: dict[str, Any] | None = None
    free: frozenset[str] = frozenset()
    no_score: frozenset[str] = frozenset()


@dataclass
class Call:
    """One recorded call of the fake platform."""

    kind: str
    execution_id: str | None = None
    name: str | None = None
    approve_amount: Any = None
    ligands: tuple[str, ...] = ()
    pairs: tuple[tuple[str, str], ...] = ()
    retry: Any = None
    timeout: Any = None
    batch_size: Any = None


@dataclass
class Trigger:
    """A scripted event: ``action`` runs once, the ``nth`` time a listing finds ``when`` true.

    Attributes:
        action: What happens, for instance another driver confirming a shard.
        when: The condition on the platform's recorded calls, checked at every listing.
        nth: Which of the listings that find the condition true runs the action.
        seen: How many listings have found the condition true.
        fired: Whether the action has run. A test asserts it, so that a trigger
            that no listing ever reached cannot pass unnoticed.
    """

    action: Callable[[], None]
    when: Callable[[], bool]
    nth: int = 1
    seen: int = 0
    fired: bool = False


@dataclass
class FakePlatform:
    """A scripted stand-in for the platform that sharded docking talks to.

    Attributes:
        price: The quote of one ligand.
        verdict: Decides how each confirmed execution ends.
        create_script: Actions for the next creates, one per create, consumed in order.
        confirm_script: Actions for the next confirms, one per confirm.
        wait_script: Actions for the next waits (``"timeout"``, ``"lost"`` for a
            dropped connection, ``"server_error"``, ``"restriction"``).
        ingestion_script: Actions for the next ingestion waits (``"timeout"``,
            ``"lost"``, ``"server_error"``).
        slow_ingestion: Shard positions (such as ``"r0-s1"``) whose ingestion
            wait always times out, whatever ``ingestion_script`` holds.
        publish_at: When the pose rows become readable: ``"finish"`` or ``"ingestion"``.
        max_create_ligands: A create with more ligands answers HTTP 413.
        block: A name of a call (``"create"`` or ``"wait"``) that blocks until released.
        triggers: Events that run at a listing, see :class:`Trigger`.
        create_hooks: Actions for the next creates, one per create, consumed in order.
        rejections: Ligand ids the tool's input checks reject, each with the
            ``(check name, message)`` of its problem. A create that includes one
            is stored ``Failed`` before it is quoted, with a problem for each.
        soft_rejections: Ligand ids whose check the tool only enforces on a
            request of exactly one ligand, as it does for a disconnected ligand.
            A create of several ligands is accepted and the ligand is left
            without a pose; a create of that ligand alone is rejected.
        reject_all: A ``(check name, message)`` that rejects every create.
        wait_hooks: Actions for the next waits, one per wait, consumed in order.
        list_answer: Turns the rows of a listing, the number of the listing (from
            1) included, into the answer the platform gives; a test that needs a
            listing that is blind, short, stale or malformed sets it.
        checking_reads: How many reads of an execution it takes the platform to
            finish checking one that a create left without a quote (the create
            action ``"landed_504_checking"``).
        checked_as: What such an execution becomes when that is not what its
            ligands decide (a quote, or the rejection of the tool's checks), for
            instance ``"FailedQuotation"``.
    """

    run_id: str = RUN_ID
    project_id: str = PROJECT_ID
    price: float = 1.0
    verdict: Callable[[dict[str, Any], list[str]], Verdict] = field(
        default=lambda dto, ids: Verdict()
    )
    create_script: list[str] = field(default_factory=list)
    confirm_script: list[str] = field(default_factory=list)
    wait_script: list[str] = field(default_factory=list)
    ingestion_script: list[str] = field(default_factory=list)
    slow_ingestion: set[str] = field(default_factory=set)
    publish_at: str = "finish"
    max_create_ligands: int | None = None
    block: str | None = None
    triggers: list[Trigger] = field(default_factory=list)
    create_hooks: list[Callable[[], None] | None] = field(default_factory=list)
    rejections: dict[str, tuple[str, str]] = field(default_factory=dict)
    soft_rejections: dict[str, tuple[str, str]] = field(default_factory=dict)
    reject_all: tuple[str, str] | None = None
    wait_hooks: list[Callable[[], None] | None] = field(default_factory=list)
    list_answer: Callable[[list[dict[str, Any]], int], Any] | None = None
    checking_reads: int = 2
    checked_as: str | None = None

    def __post_init__(self) -> None:
        self.dtos: dict[str, dict[str, Any]] = {}
        self.rows: list[dict[str, Any]] = []
        self.calls: list[Call] = []
        self.lock = threading.RLock()
        self.entered = threading.Event()
        self.released = threading.Event()
        self.active = {"create": 0, "wait": 0}
        self.peak = {"create": 0, "wait": 0}
        self._clock = itertools.count()
        self._ids = itertools.count(1)
        self.results = FakeResults(self.rows)
        self.executions = FakeExecutions(self)
        self.client = SimpleNamespace(
            _session=self.run_id,
            project_id=self.project_id,
            executions=self.executions,
            results=self.results,
        )

    # -- scripting events ------------------------------------------------------

    def on_list(
        self, action: Callable[[], None], *, when: Callable[[], bool], nth: int = 1
    ) -> Trigger:
        """Run ``action`` at the ``nth`` listing that finds ``when`` true, and return the trigger."""
        trigger = Trigger(action, when, nth)
        self.triggers.append(trigger)
        return trigger

    def quoted(self, shards: int) -> Callable[[], bool]:
        """Return the condition: ``shards`` creates are recorded and no confirm was sent yet.

        The first listing that finds it true is the one that follows the
        creates; the second is the one just before the first wave.
        """
        return lambda: len(self.of("create")) >= shards and not self.of("confirm")

    def rejection_for(self, ligands: list[str]) -> dict[str, Any] | None:
        """Return the status reason the tool's input checks give a create, or ``None`` if they accept it."""
        problems = [self.reject_all] if self.reject_all else []
        problems += [self.rejections[x] for x in ligands if x in self.rejections]
        if len(ligands) == 1:
            problems += [
                self.soft_rejections[x] for x in ligands if x in self.soft_rejections
            ]
        return rejection_reason(*problems) if problems else None

    def run_triggers(self) -> None:
        """Run the triggers whose turn has come; called at every listing."""
        with self.lock:
            for trigger in self.triggers:
                if trigger.fired or not trigger.when():
                    continue
                trigger.seen += 1
                if trigger.seen == trigger.nth:
                    trigger.fired = True
                    trigger.action()

    # -- what the tests read ---------------------------------------------------

    def of(self, kind: str) -> list[Call]:
        """Return the recorded calls of one kind, in order."""
        return [call for call in self.calls if call.kind == kind]

    def confirms_of(self, execution_id: str) -> int:
        """Return how many confirms an execution received."""
        return sum(1 for c in self.of("confirm") if c.execution_id == execution_id)

    def exec_id(self, index: str, *, nth: int = 0) -> str:
        """Return the id of the execution at a position (such as ``r0-s1``), oldest first."""
        found = [
            dto["executionId"]
            for dto in self.dtos.values()
            if f":{index}:" in str(dto["name"])
        ]
        return sorted(found)[nth]

    def statuses(self) -> dict[str, str]:
        """Return the status of every execution, by id."""
        return {eid: dto["status"] for eid, dto in self.dtos.items()}

    # -- building executions ---------------------------------------------------

    def stamp(self) -> str:
        """Return the next creation time, one second after the one before."""
        moment = BASE_TIME + pd.Timedelta(seconds=next(self._clock))
        return moment.strftime("%Y-%m-%dT%H:%M:%S.000Z")

    def store(
        self,
        name: str,
        ligands: list[str],
        *,
        status: str = "Quoted",
        created_at: str | None = None,
        reason: Any = None,
        quote: float | None = None,
        started: bool = False,
    ) -> dict[str, Any]:
        """Add an execution to the platform and return it.

        An execution that is stored ``Failed`` with a reason was rejected when
        it was created, so it carries no quotation, as on the platform.
        """
        with self.lock:
            execution_id = f"exec-{next(self._ids):03d}"
            total = self.price * len(ligands) if quote is None else quote
            quotation = (
                None
                if status == "Failed" and reason is not None
                else {"successfulQuotations": [{"priceTotal": total}]}
            )
            dto = {
                "executionId": execution_id,
                "name": name,
                "status": status,
                "createdAt": created_at or self.stamp(),
                "startedAt": "2026-01-01T09:00:00.000Z" if started else None,
                "session": self.run_id,
                "projectId": self.project_id,
                "tool": dict(TOOL),
                "statusReason": reason,
                "approveAmount": -1,
                "userInputs": {"ligands": [{"id": ligand} for ligand in ligands]},
                "quotationResult": quotation,
            }
            self.dtos[execution_id] = dto
            return dto

    def clone(self, execution_id: str, **changes: Any) -> dict[str, Any]:
        """Store a twin of an execution: same name and ligands, another id and time."""
        source = self.dtos[execution_id]
        ligands = [row["id"] for row in source["userInputs"]["ligands"]]
        status = changes.pop("status", "Quoted")
        return self.store(source["name"], ligands, status=status, **changes)

    def ligands_of(self, dto: dict[str, Any]) -> list[str]:
        """Return the ligand ids an execution was made for."""
        return [row["id"] for row in dto["userInputs"]["ligands"]]

    def publish(self, dto: dict[str, Any], verdict: Verdict) -> None:
        """Make the pose rows of a finished execution readable.

        Every field a result column is read from gets a value of its own, so
        that a column filled from the wrong field holds the wrong value rather
        than a plausible one.
        """
        ids = self.ligands_of(dto)
        scored = ids if verdict.scored is None else verdict.scored
        for ligand in scored:
            if ligand in self.soft_rejections:
                continue
            score: Any = _ABSENT if ligand in verdict.no_score else score_of(ligand)
            self.rows.append(
                pose_row(
                    ligand,
                    score,
                    execution=dto["executionId"],
                    energy=energy_of(ligand),
                    row_id=pose_id_of(ligand, dto["executionId"]),
                    protein=PROTEIN_ID,
                    constrained=ligand not in verdict.free,
                    version="3",
                )
            )

    def finish(self, dto: dict[str, Any]) -> Verdict:
        """End a running execution as the verdict says."""
        verdict = self.verdict(dto, self.ligands_of(dto))
        dto["status"] = verdict.status
        dto["statusReason"] = verdict.reason
        if self.publish_at == "finish":
            self.publish(dto, verdict)
        else:
            dto["pending_verdict"] = verdict
        return verdict

    def check(self, dto: dict[str, Any]) -> None:
        """Let an execution that a create left unquoted move on, one read at a time."""
        reads = dto.get("_checks")
        if reads is None:
            return
        if reads > 1:
            dto["_checks"] = reads - 1
            return
        del dto["_checks"]
        status, reason = dto.pop("_after")
        if self.checked_as is not None:
            status, reason = self.checked_as, None
        dto["status"], dto["statusReason"] = status, reason
        if status == "Quoted":
            total = self.price * len(self.ligands_of(dto))
            dto["quotationResult"] = {"successfulQuotations": [{"priceTotal": total}]}

    def release(self) -> None:
        """Let calls that block on ``block`` go on."""
        self.released.set()

    def enter(self, kind: str) -> None:
        """Note that a call of this kind started, and how many are running at once."""
        with self.lock:
            self.active[kind] += 1
            self.peak[kind] = max(self.peak[kind], self.active[kind])
        time.sleep(0.01)

    def leave(self, kind: str) -> None:
        """Note that a call of this kind ended."""
        with self.lock:
            self.active[kind] -= 1

    def maybe_block(self, kind: str) -> None:
        """Block the calling thread until released, when the script says to."""
        if self.block == kind:
            self.entered.set()
            self.released.wait(_WAIT)


def score_of(ligand: str) -> float:
    """Return the score the fake gives a ligand: deterministic and above zero."""
    return 1.0 + (sum(map(ord, ligand)) % 50) / 10


def energy_of(ligand: str) -> float:
    """Return the binding energy the fake gives a ligand: deterministic and below zero.

    It is never the score and never the negated score, so a column filled from
    either field is told apart from one filled from this one.
    """
    return -10.0 - (sum(map(ord, ligand)) % 7) / 4


def pose_id_of(ligand: str, execution: str) -> str:
    """Return the id of the pose row the fake writes for a ligand of an execution."""
    return f"pose-{ligand}-{execution}"


class FakeExecutions:
    """Stands in for ``client.executions``: every method records a call and acts on the fake."""

    def __init__(self, platform: FakePlatform) -> None:
        self.p = platform

    def get(self, execution_id: str) -> dict[str, Any]:
        """Return the execution, as the platform answers a read."""
        with self.p.lock:
            self.p.calls.append(Call("get", execution_id))
            dto = self.p.dtos[execution_id]
            self.p.check(dto)
            return copy.deepcopy(dto)

    def list(self, **kwargs: Any) -> dict[str, Any]:
        """Return every execution, after running the triggers that are due."""
        self.p.run_triggers()
        with self.p.lock:
            self.p.calls.append(Call("list"))
            rows = copy.deepcopy(list(self.p.dtos.values()))
            number = len(self.p.of("list"))
        # The snapshot is taken; a scripted answer runs without the lock, so that
        # another worker of the call can still act while the read is in flight.
        if self.p.list_answer is not None:
            return self.p.list_answer(rows, number)
        return {"data": rows}

    def confirm(
        self, execution_id: str, *, retry: bool = True, timeout: float | None = None
    ) -> dict[str, Any]:
        """Confirm as the next scripted action says; by default it works."""
        with self.p.lock:
            self.p.calls.append(
                Call("confirm", execution_id, retry=retry, timeout=timeout)
            )
            action = self.p.confirm_script.pop(0) if self.p.confirm_script else "ok"
            dto = self.p.dtos[execution_id]
            return self._act(action, dto)

    def _act(self, action: str, dto: dict[str, Any]) -> dict[str, Any]:
        """Carry out one scripted confirm action."""
        if action == "transport":
            raise httpx.ReadTimeout("no answer")
        if action == "restriction":
            raise PlatformRestrictionError(
                "the account is over its limit", action="raise the limit"
            )
        if action == "noop":
            return copy.deepcopy(dto)
        if action == "no_status":
            return {}
        if action == "failed_quotation":
            dto["status"] = "FailedQuotation"
            return copy.deepcopy(dto)
        if dto["status"] != "Quoted":
            raise DeepOriginException(message="not quoted", http_status=403)
        dto["status"] = "Running"
        dto["startedAt"] = "2026-01-01T09:30:00.000Z"
        if action == "lost_response":
            raise httpx.ReadTimeout("the answer was lost")
        if action == "lost_race":
            raise DeepOriginException(message="already confirmed", http_status=403)
        return copy.deepcopy(dto)

    def cancel(self, execution_id: str) -> dict[str, Any]:
        """Cancel anything that is not already over, as the real client does.

        The real client returns early only for an execution in a terminal state
        other than ``Quoted``; everything else, a running and paid execution
        included, is asked to stop. The fake does the same, so that a cancel
        that should never have been sent shows up as a lost result and not only
        as an unexpected call.
        """
        with self.p.lock:
            self.p.calls.append(Call("cancel", execution_id))
            dto = self.p.dtos[execution_id]
            if dto["status"] not in TERMINAL_STATES - {"Quoted"}:
                dto["status"] = "Cancelled"
            return copy.deepcopy(dto)

    def wait(
        self, ids: list[str], *, poll_interval: float, timeout: float | None = None
    ) -> list[dict[str, Any]]:
        """Finish the running execution, or time out as scripted."""
        execution_id = ids[0]
        self.p.enter("wait")
        try:
            return self._wait(execution_id, timeout)
        finally:
            self.p.leave("wait")

    def _wait(self, execution_id: str, timeout: float | None) -> list[dict[str, Any]]:
        """Do the work of ``wait`` once it is counted."""
        with self.p.lock:
            self.p.calls.append(Call("wait", execution_id, timeout=timeout))
            action = self.p.wait_script.pop(0) if self.p.wait_script else "ok"
            hook = self.p.wait_hooks.pop(0) if self.p.wait_hooks else None
        if hook is not None:
            hook()
        self.p.maybe_block("wait")
        if action == "timeout":
            time.sleep(0.005)
            raise TimeoutError
        if action == "lost":
            raise httpx.ReadError("connection reset by peer")
        if action == "server_error":
            raise DeepOriginException(message="the platform failed", http_status=502)
        if action == "restriction":
            raise PlatformRestrictionError(
                "the account is over its limit", action="raise the limit"
            )
        with self.p.lock:
            dto = self.p.dtos[execution_id]
            if action == "quoted":
                return [{**copy.deepcopy(dto), "status": "Quoted"}]
            if dto["status"] == "Running":
                self.p.finish(dto)
            return [copy.deepcopy(dto)]

    def wait_for_ingestion(
        self, execution_id: str, *, project_id: str, timeout: float
    ) -> None:
        """Make the execution's rows readable, or time out as scripted."""
        with self.p.lock:
            self.p.calls.append(Call("ingestion", execution_id, timeout=timeout))
            name = str(self.p.dtos[execution_id]["name"])
            if any(f":{index}:" in name for index in self.p.slow_ingestion):
                action = "timeout"
            else:
                action = (
                    self.p.ingestion_script.pop(0) if self.p.ingestion_script else "ok"
                )
        if action == "timeout":
            time.sleep(0.005)
            raise TimeoutError
        if action == "lost":
            raise httpx.ReadError("connection reset by peer")
        if action == "server_error":
            raise DeepOriginException(message="the platform failed", http_status=502)
        with self.p.lock:
            dto = self.p.dtos[execution_id]
            verdict = dto.pop("pending_verdict", None)
            if verdict is not None:
                self.p.publish(dto, verdict)


class FakeDocking:
    """Stands in for ``ConstrainedDocking``: ``start`` creates an execution on the fake."""

    def __init__(self, platform: FakePlatform, **kwargs: Any) -> None:
        self.p = platform
        self.kwargs = kwargs
        self.id: str | None = None
        self.status: str | None = None

    def start(self, *, quote: bool = False, approve_amount: int | None = None) -> None:
        """Create the execution, with the approve amount the real class would send."""
        self.p.enter("create")
        try:
            self._start(quote, approve_amount)
        finally:
            self.p.leave("create")

    def _start(self, quote: bool, approve_amount: int | None) -> None:
        """Do the work of ``start`` once it is counted."""
        amount = -1 if quote else approve_amount
        sent = self.kwargs["ligands"].ligands
        ligands = tuple(ligand.id for ligand in sent)
        pairs = tuple((ligand.id, ligand.smiles) for ligand in sent)
        name = self.kwargs["name"]
        self.p.maybe_block("create")
        with self.p.lock:
            hook = self.p.create_hooks.pop(0) if self.p.create_hooks else None
        if hook is not None:
            hook()
        with self.p.lock:
            self.p.calls.append(
                Call(
                    "create",
                    name=name,
                    approve_amount=amount,
                    ligands=ligands,
                    pairs=pairs,
                    execution_id=None,
                    batch_size=self.kwargs.get("batch_size"),
                )
            )
            action = self.p.create_script.pop(0) if self.p.create_script else "ok"
            if (
                self.p.max_create_ligands is not None
                and len(ligands) > self.p.max_create_ligands
            ):
                action = "413"
            self._create(action, name, list(ligands))

    def _create(self, action: str, name: str, ligands: list[str]) -> None:
        """Carry out one scripted create action."""
        if action == "413":
            raise DeepOriginException(message="too large", http_status=413)
        if action == "timeout_504":
            raise DeepOriginException(message="gateway timeout", http_status=504)
        if action == "timeout_408":
            raise DeepOriginException(message="request timeout", http_status=408)
        if action == "timeout_lost":
            raise httpx.ReadTimeout("no answer")
        if action == "server_error":
            raise DeepOriginException(message="boom", http_status=500)
        if action == "restriction":
            raise PlatformRestrictionError(
                "the account is over its limit", action="raise the limit"
            )
        status, reason = "Quoted", None
        if action == "reject":
            status, reason = "Failed", REJECTION
        elif action in SCRIPTED_REJECTIONS:
            status, reason = "Failed", SCRIPTED_REJECTIONS[action]
        elif action == "reject_landed":
            status, reason = "Failed", SCRIPTED_REJECTIONS["reject_elements"]
        elif (found := self.p.rejection_for(ligands)) is not None:
            status, reason = "Failed", found
        if action == "insufficient_funds":
            status, reason = "InsufficientFunds", {"message": "no funds"}
        if action == "failed_quotation":
            status, reason = "FailedQuotation", {"message": "no quote"}
        if action == "failed_at_create":
            status, reason = "Failed", {"message": "the tool could not start"}
        dto = self.p.store(name, ligands, status=status, reason=reason)
        self.p.calls[-1].execution_id = dto["executionId"]
        if action == "no_quote" or (status == "Failed" and reason is not None):
            dto["quotationResult"] = None
        if action == "landed_504_checking":
            dto["_after"] = (dto["status"], dto["statusReason"])
            dto["status"], dto["statusReason"] = "Created", None
            dto["quotationResult"] = None
            dto["_checks"] = self.p.checking_reads
            raise DeepOriginException(message="gateway timeout", http_status=504)
        if action in ("landed_504", "reject_landed"):
            raise DeepOriginException(message="gateway timeout", http_status=504)
        if action == "landed_lost":
            raise httpx.ReadTimeout("the answer was lost")
        self.id, self.status = dto["executionId"], status


def factory_of(platform: FakePlatform) -> Callable[..., FakeDocking]:
    """Return the callable that builds a ``FakeDocking`` on the platform."""
    return lambda **kwargs: FakeDocking(platform, **kwargs)


# -- calling the function -------------------------------------------------------

POCKET = Pocket(
    center=[1.0, 2.0, 3.0], box_size_x=20.0, box_size_y=21.0, box_size_z=22.0
)


def moved_pocket() -> Pocket:
    """Return the test pocket with another centre."""
    return Pocket(
        center=[9.0, 2.0, 3.0], box_size_x=20.0, box_size_y=21.0, box_size_z=22.0
    )


def resized_pocket() -> Pocket:
    """Return the test pocket with a larger box and the same centre."""
    return Pocket(
        center=[1.0, 2.0, 3.0], box_size_x=25.0, box_size_y=21.0, box_size_z=22.0
    )


def entity(entity_id: str | None, **extra: Any) -> SimpleNamespace:
    """Return a stand-in for a synced protein or ligand."""
    return SimpleNamespace(
        id=entity_id, remote_path="files/x", sync=lambda **kwargs: None, **extra
    )


def candidates_of(n: int, *, first: int = 0) -> pd.DataFrame:
    """Return ``n`` candidates with distinct structures and ids ``L<first>``..."""
    frame = alcohols(n)
    frame["ligand_id"] = [f"L{first + i:03d}" for i in range(n)]
    return frame


def run_dock(
    platform: FakePlatform, candidates: pd.DataFrame, **kwargs: Any
) -> DockOutcome:
    """Call ``dock_in_shards`` against the fake, with test defaults."""
    settings = kwargs.pop("settings", None) or DockingSettings(shard_size=4)
    kwargs.setdefault("max_cost", 1000.0)
    kwargs.setdefault("poll_interval", 0.001)
    kwargs.setdefault("ingestion_timeout", 5.0)
    kwargs.setdefault("docking_factory", factory_of(platform))
    return dock_in_shards(
        platform.client,
        protein=kwargs.pop("protein", entity(PROTEIN_ID)),
        pocket=kwargs.pop("pocket", POCKET),
        reference_ligand=kwargs.pop("reference_ligand", entity(REFERENCE_ID)),
        reference_pose=kwargs.pop("reference_pose", entity(REFERENCE_ID)),
        candidates=candidates,
        run_id=platform.run_id,
        project_id=platform.project_id,
        settings=settings,
        **kwargs,
    )


def raises_approval(platform: FakePlatform, candidates, **kwargs) -> ApprovalError:
    """Run docking that is expected to stop on the cap and return the error."""
    with pytest.raises(ApprovalError) as info:
        run_dock(platform, candidates, **kwargs)
    return info.value


def statuses_of(outcome: DockOutcome) -> list[str]:
    """Return the ``dock_status`` of every row of the outcome's table."""
    return list(outcome.table["dock_status"])


def assert_stage_adds_up(outcome: DockOutcome) -> None:
    """Check the stage count against the table, row by row."""
    stage = outcome.stages[0]
    has_id = outcome.table["ligand_id"].map(lambda v: isinstance(v, str) and v != "")
    docked = outcome.table[has_id]
    counts = docked["dock_status"].value_counts()
    assert stage.stage == "dock"
    assert stage.n_in == len(docked)
    assert stage.n_out == counts.get("scored", 0)
    assert stage.n_dropped == 0
    assert stage.n_failed == counts.get("failed", 0)
    assert stage.n_skipped == counts.get("skipped", 0) + counts.get("pending", 0)
    assert stage.n_in == stage.n_out + stage.n_failed + stage.n_skipped
    assert sum(stage.reasons.values()) == stage.n_failed + stage.n_skipped
    assert len(outcome.dropped) == stage.n_failed + stage.n_skipped


# -- gate and spend ----------------------------------------------------------------


def test_every_shard_is_created_with_a_quote_never_auto_approve() -> None:
    """Every create asks for a quote: the approve amount is exactly -1, never 0, None or positive."""
    platform = FakePlatform()

    outcome = run_dock(platform, candidates_of(9))

    creates = platform.of("create")
    assert len(creates) == 3
    assert [call.approve_amount for call in creates] == [-1, -1, -1]
    assert all(type(call.approve_amount) is int for call in creates)
    assert statuses_of(outcome) == ["scored"] * 9


def test_lone_ligand_round_is_quoted_and_confirmed_like_any_shard() -> None:
    """One ligand is quoted first and confirmed afterwards, like a shard of many."""
    platform = FakePlatform()

    outcome = run_dock(platform, candidates_of(1))

    assert [call.approve_amount for call in platform.of("create")] == [-1]
    assert len(platform.of("confirm")) == 1
    assert [c.kind for c in platform.calls].index("confirm") > [
        c.kind for c in platform.calls
    ].index("create")
    assert statuses_of(outcome) == ["scored"]
    assert outcome.committed_cost == pytest.approx(1.0)


def test_total_quote_above_cap_confirms_nothing() -> None:
    """The quotes of all shards are summed first: above the cap, no confirm is ever sent."""
    platform = FakePlatform()  # 9 ligands in shards of 3 each, quotes of 3

    error = raises_approval(platform, candidates_of(9), max_cost=5.0)

    assert platform.of("confirm") == []
    assert error.quoted == pytest.approx(9.0)
    assert error.committed == 0.0
    assert error.cap == 5.0
    message = error.user_message
    assert "9.00" in message and "5.00" in message
    assert "nothing was confirmed" in message.lower()
    assert set(platform.statuses().values()) == {"Cancelled"}
    assert len(platform.of("cancel")) == 3


def test_total_quote_above_cap_keeps_the_quotes_when_asked() -> None:
    """With cancel_quoted_on_stop off, the quotes are left parked and nothing is cancelled."""
    platform = FakePlatform()

    raises_approval(
        platform, candidates_of(9), max_cost=5.0, cancel_quoted_on_stop=False
    )

    assert platform.of("cancel") == []
    assert platform.of("confirm") == []
    assert set(platform.statuses().values()) == {"Quoted"}


def test_cap_error_carries_the_partial_outcome_with_every_row_accounted_for() -> None:
    """The error holds the outcome so far: the stage count adds up and the rows are skipped."""
    platform = FakePlatform()

    error = raises_approval(platform, candidates_of(9), max_cost=5.0)

    outcome = error.outcome
    assert isinstance(outcome, DockOutcome)
    assert statuses_of(outcome) == ["skipped"] * 9
    assert set(outcome.table["dock_reason"]) == {"cost_cap"}
    assert outcome.has_gaps
    assert "9 not docked for the cap" in error.user_message
    counts = "At the point of the stop: 0 of 9 scored, 9 not docked for the cap"
    assert counts in str(error), "the counts are in the text a traceback shows"
    assert error.args == (error.body,) and counts in error.args[0], (
        "and in the arguments, which repr() shows, as in the body"
    )
    assert_stage_adds_up(outcome)


def test_a_refused_round_reports_the_ligands_that_are_already_paid_with_their_scores() -> (
    None
):
    """A shard that an earlier call paid for and finished keeps its scores when the cap refuses the rest.

    The first call docks four ligands for 4.0. The second adds eight more, whose
    quotes (8.0) do not fit under a cap of 10.0 with the 4.0 already committed,
    so it stops. The four finished ligands are scored in the partial table; the
    eight that were not docked are skipped for the cap.
    """
    platform = FakePlatform()
    run_dock(platform, candidates_of(4), max_cost=10.0)
    assert len(platform.of("confirm")) == 1

    error = raises_approval(platform, candidates_of(12), max_cost=10.0)

    outcome = error.outcome
    assert isinstance(outcome, DockOutcome)
    assert statuses_of(outcome) == ["scored"] * 4 + ["skipped"] * 8
    paid = outcome.table.iloc[:4]
    assert list(paid["pose_score"]) == [score_of(f"L{i:03d}") for i in range(4)]
    assert set(outcome.table["dock_reason"].iloc[4:]) == {"cost_cap"}
    assert outcome.table["pose_score"].iloc[4:].isna().all()
    assert "4 of 12 scored, 8 not docked for the cap" in str(error)
    assert len(platform.of("confirm")) == 1, "nothing more was confirmed"
    assert_stage_adds_up(outcome)


def test_a_refused_round_whose_paid_shard_cannot_be_read_keeps_its_ligands_pending() -> (
    None
):
    """A failure to read the paid shard does not hide the refusal: its ligands are pending, not skipped."""
    platform = FakePlatform()
    run_dock(platform, candidates_of(4), max_cost=10.0)

    def cannot_read(*args: Any, **kwargs: Any) -> Any:
        raise DeepOriginException(message="the results cannot be read", http_status=500)

    platform.results.get = cannot_read  # type: ignore[method-assign]

    error = raises_approval(platform, candidates_of(12), max_cost=10.0)

    assert statuses_of(error.outcome)[:4] == ["pending"] * 4
    assert statuses_of(error.outcome)[4:] == ["skipped"] * 8


def test_a_refused_round_waits_for_a_paid_shard_that_is_still_running() -> None:
    """A shard confirmed by a call that died is waited for and read, not reported as left undocked."""
    platform = FakePlatform()
    run_dock(platform, candidates_of(4), max_cost=10.0)
    (execution,) = platform.statuses()
    platform.dtos[execution]["status"] = "Running"
    platform.rows.clear()
    waits_before = len(platform.of("wait"))

    error = raises_approval(platform, candidates_of(12), max_cost=10.0)

    assert len(platform.of("wait")) == waits_before + 1, (
        "the running shard is waited for"
    )
    assert statuses_of(error.outcome) == ["scored"] * 4 + ["skipped"] * 8
    assert len(platform.of("confirm")) == 1, "nothing more was confirmed"
    assert_stage_adds_up(error.outcome)


def test_a_refused_round_leaves_a_paid_shard_that_does_not_finish_pending() -> None:
    """A paid shard that is still running when the wait ends keeps its ligands pending, and the refusal stands."""
    platform = FakePlatform()
    run_dock(platform, candidates_of(4), max_cost=10.0)
    (execution,) = platform.statuses()
    platform.dtos[execution]["status"] = "Running"
    platform.wait_script = ["timeout"] * 5

    error = raises_approval(
        platform,
        candidates_of(12),
        max_cost=10.0,
        settings=DockingSettings(shard_size=4, shard_timeout_seconds=0.05),
    )

    assert statuses_of(error.outcome) == ["pending"] * 4 + ["skipped"] * 8


def test_a_refused_round_never_cancels_a_paid_shard_that_is_still_running() -> None:
    """A cancel for a running, paid execution would throw away work that was paid for.

    The platform stops anything that is not over yet, a running execution
    included, so the stop may only ask it of the quotes this call parked. The
    shard an earlier call paid for is still Running and its wait times out, which
    is the moment the stop runs with that shard in hand.
    """
    platform = FakePlatform()
    run_dock(platform, candidates_of(4), max_cost=10.0)
    (paid,) = platform.statuses()
    platform.dtos[paid]["status"] = "Running"
    platform.wait_script = ["timeout"] * 5

    error = raises_approval(
        platform,
        candidates_of(12),
        max_cost=10.0,
        settings=DockingSettings(shard_size=4, shard_timeout_seconds=0.05),
    )

    assert statuses_of(error.outcome) == ["pending"] * 4 + ["skipped"] * 8
    cancelled = [call.execution_id for call in platform.of("cancel")]
    assert paid not in cancelled, "the paid shard was asked to stop"
    assert platform.statuses()[paid] == "Running", "and it is still running"


def test_a_refused_round_cancels_the_quotes_it_parked_and_nothing_else() -> None:
    """The stop asks the platform to drop exactly the two quotes of this round, not the finished shard."""
    platform = FakePlatform()
    run_dock(platform, candidates_of(4), max_cost=10.0)
    (paid,) = platform.statuses()

    raises_approval(platform, candidates_of(12), max_cost=10.0)

    parked = [platform.exec_id("r0-s1"), platform.exec_id("r0-s2")]
    assert [call.execution_id for call in platform.of("cancel")] == parked
    assert platform.statuses()[paid] == "Completed"
    assert [platform.statuses()[one] for one in parked] == ["Cancelled"] * 2


def test_a_refused_round_leaves_a_finished_shard_whose_results_are_not_in_yet_pending() -> (
    None
):
    """A paid shard that finished but is not readable yet is pending: nothing may read its silence as a failure."""
    platform = FakePlatform(publish_at="ingestion")
    run_dock(platform, candidates_of(4), max_cost=10.0)
    (paid,) = platform.statuses()
    platform.dtos[paid]["status"] = "Running"
    platform.rows.clear()
    platform.slow_ingestion = {"r0-s0"}

    error = raises_approval(
        platform, candidates_of(12), max_cost=10.0, ingestion_timeout=0.05
    )

    assert statuses_of(error.outcome) == ["pending"] * 4 + ["skipped"] * 8
    assert platform.statuses()[paid] == "Completed", "it ran and was not stopped"
    assert_stage_adds_up(error.outcome)


def test_a_refused_round_reads_a_shard_that_was_cancelled_after_it_started() -> None:
    """A shard stopped after it ran was paid for: the refusal reads its poses instead of hiding them."""
    platform = FakePlatform()
    platform.verdict = verdict_for(**{"r0-s0": Verdict("Cancelled")})
    run_dock(platform, candidates_of(4), max_cost=10.0)
    cancelled = platform.exec_id("r0-s0")
    assert platform.dtos[cancelled]["startedAt"] is not None

    error = raises_approval(platform, candidates_of(12), max_cost=10.0)

    assert statuses_of(error.outcome) == ["scored"] * 4 + ["skipped"] * 8
    assert set(error.outcome.table["dock_reason"].iloc[4:]) == {"cost_cap"}
    assert platform.confirms_of(cancelled) == 1, "it was not paid for twice"
    assert_stage_adds_up(error.outcome)


def test_a_refused_round_docks_again_a_quote_an_earlier_call_cancelled() -> None:
    """A quote dropped before it ran was never paid for, so the resume quotes it again and the cap skips it."""
    platform = FakePlatform()
    raises_approval(platform, candidates_of(4), max_cost=0.5)
    (cancelled,) = platform.statuses()
    assert platform.statuses()[cancelled] == "Cancelled"
    assert platform.dtos[cancelled]["startedAt"] is None

    error = raises_approval(platform, candidates_of(12), max_cost=0.5)

    assert statuses_of(error.outcome) == ["skipped"] * 12
    assert set(error.outcome.table["dock_reason"]) == {"cost_cap"}
    assert platform.of("confirm") == [], "nothing was ever paid for"
    assert_stage_adds_up(error.outcome)


def shard_with(status: str, *, started: bool = False) -> sharded_docking._Shard:
    """Return a shard that holds an execution in one status."""
    return sharded_docking._Shard(
        round=0,
        base="r0-s0",
        ligand_ids=["L000"],
        execution_id="exec-001",
        status=status,
        started=started,
    )


@pytest.mark.parametrize(
    ("index", "could_be_a_part"),
    [
        ("r0-s1-0", True),
        ("r0-s1-01", True),
        ("r0-s1", False),
        ("r0-s10-0", False),
        ("r0-s0-0", False),
        ("r1-s1-0", False),
        (None, False),
        (float("nan"), False),
        (7, False),
    ],
)
def test_a_position_could_be_a_part_of_a_shard_only_when_it_begins_like_the_shard(
    index: object, could_be_a_part: bool
) -> None:
    """The quick test accepts the shard's position plus a dash and more, and takes anything else, whatever its type, for another run's."""
    shard = sharded_docking._Shard(round=0, base="r0-s1", ligand_ids=["L000"])

    assert shard.could_be_a_part(index) is could_be_a_part


def test_a_position_could_be_a_part_of_a_split_shard_only_below_its_own_path() -> None:
    """A part of the first half begins with the path of that half, so the second half's parts are not it."""
    first_half = sharded_docking._Shard(
        round=0, base="r0-s1", ligand_ids=["L000"], path="0"
    )

    assert first_half.could_be_a_part("r0-s1-01") is True
    assert first_half.could_be_a_part("r0-s1-1") is False
    assert first_half.could_be_a_part("r0-s1-0") is False, "its own position"


@pytest.mark.parametrize(
    ("row", "never_quoted"),
    [
        ({"status": "Created"}, True),
        ({"status": "Created", "confirmed": False}, True),
        ({"status": "Created", "confirmed": float("nan")}, True),
        ({"status": "Created", "confirmed": True}, False),
        ({"status": "Quoted"}, False),
        ({"status": "Running", "confirmed": True}, False),
    ],
    ids=[
        "created-without-the-confirmed-column",
        "created-and-not-confirmed",
        "created-with-an-empty-confirmed",
        "created-and-confirmed",
        "quoted-without-the-confirmed-column",
        "running",
    ],
)
def test_an_execution_that_is_still_created_was_never_quoted_unless_it_was_confirmed(
    row: dict, never_quoted: bool
) -> None:
    """A row without the confirmed column is read as not confirmed, so a created one never had a quote."""
    assert sharded_docking._never_quoted(pd.Series(row)) is never_quoted


def test_a_cancelled_shard_counts_as_paid_for_only_once_it_started() -> None:
    """What was spent is read off the status and the start, so neither half may be dropped."""
    assert sharded_docking._is_paid(shard_with("Cancelled", started=True)) is True
    assert sharded_docking._is_paid(shard_with("Cancelled")) is False
    assert sharded_docking._is_paid(shard_with("Running")) is True
    assert sharded_docking._is_paid(shard_with("Completed")) is True
    assert sharded_docking._is_paid(shard_with("Failed", started=True)) is True
    assert sharded_docking._is_paid(shard_with("Quoted")) is False
    assert sharded_docking._is_paid(shard_with("FailedQuotation")) is False
    assert sharded_docking._is_paid(shard_with("InsufficientFunds")) is False
    assert (
        sharded_docking._is_paid(sharded_docking._Shard(0, "r0-s0", ["L000"])) is False
    )


def test_a_no_pose_ligand_of_a_paid_shard_in_a_refused_round_says_the_cap_stopped_it() -> (
    None
):
    """Only round 0 ran, so the detail must not say that every round left the ligand without a pose."""
    platform = FakePlatform()
    platform.verdict = never_scored("L001")
    run_dock(
        platform,
        candidates_of(4),
        settings=DockingSettings(shard_size=4),
        max_cost=100.0,
    )

    error = raises_approval(
        platform,
        candidates_of(8),
        settings=DockingSettings(shard_size=4),
        max_cost=5.0,
    )

    detail = [text for text in error.outcome.dropped["detail"] if "000001" in text]
    assert len(detail) == 1
    assert "after every round" not in detail[0]
    assert "spending cap was reached" in detail[0]
    assert "raise max_cost" in detail[0]


def test_the_advice_after_a_cap_stop_is_one_that_works() -> None:
    """The text says to raise the cap, which docks the same candidates, and other candidates are refused once a shard is paid."""
    platform = FakePlatform()
    error = raises_approval(platform, candidates_of(9), max_cost=5.0)

    assert "Raise max_cost" in error.footer
    assert "new run id" in error.footer
    assert "fewer" not in error.footer

    outcome = run_dock(platform, candidates_of(9), max_cost=100.0)
    assert statuses_of(outcome) == ["scored"] * 9

    with pytest.raises(RunMismatchError):
        run_dock(platform, candidates_of(8), max_cost=100.0)


def test_a_shard_quoted_at_exactly_zero_is_confirmed_like_any_other() -> None:
    """A quote of zero is a quote: it is neither a missing quote nor a reason to stop."""
    platform = FakePlatform(price=0.0)

    outcome = run_dock(platform, candidates_of(9), max_cost=1.0)

    assert len(platform.of("confirm")) == 3
    assert statuses_of(outcome) == ["scored"] * 9
    assert outcome.committed_cost == 0.0
    assert list(outcome.executions["quote"]) == [0.0, 0.0, 0.0]
    assert platform.of("cancel") == []


def test_total_quote_exactly_at_the_cap_is_confirmed() -> None:
    """A total equal to the cap fits: the cap is a limit, not an exclusive bound."""
    platform = FakePlatform()

    outcome = run_dock(platform, candidates_of(9), max_cost=9.0)

    assert len(platform.of("confirm")) == 3
    assert outcome.committed_cost == pytest.approx(9.0)


def test_cap_reached_midway_skips_remaining_shards() -> None:
    """When spending elsewhere leaves no room mid-run, that shard and the rest are skipped and cancelled."""
    platform = (
        FakePlatform()
    )  # three shards with quotes of 3: the total, 9, passes the gate

    # another call of the run confirms work that costs 4 just before the first
    # wave: the listing then is the second one after the creates
    spend = platform.on_list(
        spend_elsewhere(platform, 4.0), when=platform.quoted(3), nth=2
    )

    outcome = run_dock(platform, candidates_of(9), max_cost=9.0)

    assert spend.fired

    assert len(platform.of("confirm")) == 1, "only the first shard fit under the cap"
    assert statuses_of(outcome) == ["scored"] * 3 + ["skipped"] * 6
    assert set(outcome.table["dock_reason"].dropna()) == {"cost_cap"}
    assert outcome.stages[0].n_skipped == 6 and outcome.stages[0].n_out == 3
    assert outcome.has_gaps
    assert len(platform.of("create")) == 3, "no gap round is started after a cap skip"
    assert platform.statuses()[platform.exec_id("r0-s1")] == "Cancelled"
    assert platform.statuses()[platform.exec_id("r0-s2")] == "Cancelled"
    assert_stage_adds_up(outcome)


def spend_elsewhere(platform: FakePlatform, amount: float) -> Callable[[], None]:
    """Return an action that makes another call of the run confirm work worth ``amount``."""

    def spend() -> None:
        name = execution_name(RUN_ID, EXECUTION_STEP_DOCK, "r0-s9", {"other": 1})
        platform.store(name, ["X"], status="Running", quote=amount, started=True)

    return spend


def test_a_shard_that_no_longer_fits_skips_every_later_shard_even_a_smaller_one() -> (
    None
):
    """Once the cap is reached the rest of the round is left undocked, although a smaller shard would still fit."""
    platform = FakePlatform()  # 7 ligands in shards of 4 and 3: quotes of 4 and 3
    spend = platform.on_list(
        spend_elsewhere(platform, 4.0), when=platform.quoted(2), nth=2
    )

    outcome = run_dock(platform, candidates_of(7), max_cost=7.0)

    assert spend.fired
    assert platform.of("confirm") == [], "4 does not fit next to the 4 already spent"
    assert statuses_of(outcome) == ["skipped"] * 7, "and the 3 is skipped with it"
    assert [platform.statuses()[platform.exec_id(f"r0-s{n}")] for n in (0, 1)] == [
        "Cancelled",
        "Cancelled",
    ]
    assert outcome.committed_cost == pytest.approx(4.0)
    assert_stage_adds_up(outcome)


def test_a_shard_skipped_for_the_cap_keeps_its_quote_when_quotes_are_to_be_kept() -> (
    None
):
    """With cancel_quoted_on_stop off, the shards that the cap leaves undocked mid-run stay quoted: nothing is cancelled."""
    platform = FakePlatform()
    # three shards with quotes of 3: the total, 9, passes the gate, then 4 is spent elsewhere
    spend = platform.on_list(
        spend_elsewhere(platform, 4.0), when=platform.quoted(3), nth=2
    )

    outcome = run_dock(
        platform, candidates_of(9), max_cost=9.0, cancel_quoted_on_stop=False
    )

    assert spend.fired
    assert len(platform.of("confirm")) == 1, "only the first shard fit under the cap"
    assert statuses_of(outcome) == ["scored"] * 3 + ["skipped"] * 6
    assert set(outcome.table["dock_reason"].dropna()) == {"cost_cap"}
    assert platform.of("cancel") == []
    assert [platform.statuses()[platform.exec_id(f"r0-s{n}")] for n in (1, 2)] == [
        "Quoted",
        "Quoted",
    ]
    assert_stage_adds_up(outcome)


def test_a_quote_the_cap_left_out_is_not_cancelled_again_when_the_round_then_stops() -> (
    None
):
    """The stop that follows an error asks only for the quotes that are still parked.

    The cap has already cancelled the second shard's quote by then, so it is not
    asked about again and the error does not name it as left parked. The third
    shard was never reached, and its quote is the only one the stop cancels.
    """
    platform = FakePlatform()
    # three shards with quotes of 3, two to a wave: 4 is spent elsewhere, so the
    # second shard of the first wave does not fit
    spend = platform.on_list(
        spend_elsewhere(platform, 4.0), when=platform.quoted(3), nth=2
    )
    platform.wait_script[:] = ["timeout"] * 200

    with pytest.raises(StageError) as info:
        run_dock(
            platform,
            candidates_of(9),
            max_cost=9.0,
            settings=DockingSettings(shard_size=4, shard_timeout_seconds=0.05),
        )

    assert spend.fired
    assert [call.execution_id for call in platform.of("cancel")] == [
        platform.exec_id("r0-s1"),
        platform.exec_id("r0-s2"),
    ], "the cap cancelled the second quote and the stop the third, once each"
    assert "could not be cancelled" not in info.value.user_message


def test_a_quote_over_the_cap_by_exactly_the_tolerance_is_still_confirmed() -> None:
    """The gate keeps the room that the ledger gives: a total over the cap by no more than the tolerance goes through."""
    platform = FakePlatform(price=1.0 + DOCKING_COST_TOLERANCE)

    outcome = run_dock(platform, candidates_of(1), max_cost=1.0)

    assert len(platform.of("confirm")) == 1
    assert statuses_of(outcome) == ["scored"]


def test_the_confirms_of_one_wave_go_out_without_a_listing_between_them() -> None:
    """A confirm that the platform answered is not checked by listing the executions again: the ledger is derived once for the wave."""
    platform = FakePlatform()

    run_dock(platform, candidates_of(6), max_cost=10.0)

    kinds = [call.kind for call in platform.calls]
    first, second = [at for at, kind in enumerate(kinds) if kind == "confirm"][:2]
    assert "list" not in kinds[first:second]


def test_confirm_is_called_with_retry_false() -> None:
    """The confirm is a single attempt with the long timeout: the SDK's own retries are off."""
    platform = FakePlatform()

    run_dock(platform, candidates_of(5))

    confirms = platform.of("confirm")
    assert len(confirms) == 2
    assert all(call.retry is False for call in confirms)
    assert all(call.timeout == 600 for call in confirms)


def test_confirm_transport_error_rereads_status() -> None:
    """A confirm whose answer was lost is read back: a started execution is not confirmed twice."""
    platform = FakePlatform()
    platform.confirm_script[:] = ["lost_response"]
    ledger = CostLedger(1000.0)

    outcome = run_dock(platform, candidates_of(5), ledger=ledger)

    first = platform.exec_id("r0-s0")
    assert platform.confirms_of(first) == 1, (
        "the confirm had landed: it is not sent again"
    )
    assert len(platform.of("confirm")) == 2
    assert ledger.reserved == 0.0
    assert ledger.committed == pytest.approx(5.0), "its quote is counted once"
    assert statuses_of(outcome) == ["scored"] * 5


def test_confirm_transport_error_that_did_not_land_is_sent_once_more() -> None:
    """A confirm that raised before the platform acted is read, found quoted, and sent once more."""
    platform = FakePlatform()
    platform.confirm_script[:] = ["transport"]

    outcome = run_dock(platform, candidates_of(4))

    only = platform.exec_id("r0-s0")
    assert platform.confirms_of(only) == 2
    assert statuses_of(outcome) == ["scored"] * 4


def test_confirm_that_keeps_failing_is_sent_only_twice() -> None:
    """A second transport error ends the attempts: the shard stays quoted and the call stops."""
    platform = FakePlatform()
    platform.confirm_script[:] = ["transport", "transport"]
    ledger = CostLedger(1000.0)

    with pytest.raises(StageError) as info:
        run_dock(platform, candidates_of(4), ledger=ledger)

    only = platform.exec_id("r0-s0")
    assert platform.confirms_of(only) == 2
    assert platform.statuses()[only] == "Quoted"
    assert ledger.reserved == 0.0
    assert "did not take effect" in info.value.user_message


@pytest.mark.parametrize("action", ["noop", "no_status"])
def test_confirm_response_still_quoted_is_not_a_confirm(action: str) -> None:
    """A confirm whose answer is still Quoted (or shows no status) is not taken for a running shard."""
    platform = FakePlatform()
    platform.confirm_script[:] = [action]
    ledger = CostLedger(1000.0)

    with pytest.raises(StageError) as info:
        run_dock(platform, candidates_of(5), ledger=ledger)

    first = platform.exec_id("r0-s0")
    message = info.value.user_message
    assert "did not take effect" in message and first in message
    assert platform.statuses()[first] == "Quoted", (
        "it stays quoted for a resume to confirm"
    )
    assert platform.of("wait") == [] and platform.of("ingestion") == []
    assert ledger.reserved == 0.0
    assert platform.confirms_of(first) == 1, (
        "an answer that arrived is not repeated blindly"
    )


def test_confirm_lost_race_releases_the_reservation_and_counts_the_quote_once() -> None:
    """Another call confirmed the shard first: our reservation is released and its quote counts once."""
    platform = FakePlatform()
    platform.confirm_script[:] = ["lost_race"]
    ledger = CostLedger(1000.0)

    outcome = run_dock(platform, candidates_of(5), ledger=ledger)

    assert ledger.reserved == 0.0
    assert ledger.committed == pytest.approx(5.0)
    assert outcome.committed_cost == pytest.approx(5.0)
    assert len(platform.of("confirm")) == 2, "the lost race is not confirmed again"
    assert statuses_of(outcome) == ["scored"] * 5


def test_a_lost_race_makes_the_wave_see_what_was_spent_by_others_meanwhile() -> None:
    """After a confirm that landed elsewhere the ledger is read from the platform again, before the next shard of the wave."""
    platform = FakePlatform()  # two shards of 4 in one wave, quotes of 4 each
    platform.confirm_script[:] = ["lost_race"]
    # the first listing after the first confirm is the one that re-derives the ledger
    spend = platform.on_list(
        spend_elsewhere(platform, 3.0), when=lambda: len(platform.of("confirm")) >= 1
    )

    outcome = run_dock(
        platform,
        candidates_of(8),
        settings=DockingSettings(shard_size=4, max_parallel_shards=2),
        max_cost=10.0,
    )

    assert spend.fired
    first, second = platform.exec_id("r0-s0"), platform.exec_id("r0-s1")
    assert platform.confirms_of(first) == 1 and platform.confirms_of(second) == 0, (
        "4 quoted, 3 spent elsewhere and 4 more is over the cap of 10"
    )
    assert [c.execution_id for c in platform.of("cancel")] == [second]
    assert statuses_of(outcome) == ["scored"] * 4 + ["skipped"] * 4
    assert outcome.committed_cost == pytest.approx(7.0)
    assert_stage_adds_up(outcome)


def test_a_confirm_whose_outcome_cannot_be_read_back_is_never_cancelled() -> None:
    """A confirm that landed with a lost answer, then reads that fail: the shard may be running and paid, so it is not cancelled."""
    platform = FakePlatform()
    platform.confirm_script[:] = ["lost_response"]
    real_get = platform.executions.get

    def get(execution_id: str) -> dict[str, Any]:
        if platform.of("confirm"):
            raise httpx.ConnectError("the network is down")
        return real_get(execution_id)

    platform.executions.get = get  # type: ignore[method-assign]
    ledger = CostLedger(1000.0)

    with pytest.raises(StageError) as info:
        run_dock(platform, candidates_of(5), ledger=ledger)

    first, second = platform.exec_id("r0-s0"), platform.exec_id("r0-s1")
    message = info.value.user_message
    assert first in message and "could not be read back" in message
    assert "check" in (info.value.footer or "").lower()
    assert platform.statuses()[first] == "Running", "the confirm had landed"
    assert [c.execution_id for c in platform.of("cancel")] == [second], (
        "only the quote that was never confirmed is cancelled"
    )
    assert platform.confirms_of(first) == 1
    assert ledger.reserved == 0.0


def test_a_restriction_on_the_read_back_of_a_confirm_is_raised_as_it_is() -> None:
    """A platform restriction while reading back a confirm is not turned into a stage error, and the shard is still not cancelled."""
    platform = FakePlatform()
    platform.confirm_script[:] = ["lost_response"]
    real_get = platform.executions.get

    def get(execution_id: str) -> dict[str, Any]:
        if platform.of("confirm"):
            raise PlatformRestrictionError(
                "the account is over its limit", action="raise the limit"
            )
        return real_get(execution_id)

    platform.executions.get = get  # type: ignore[method-assign]

    with pytest.raises(PlatformRestrictionError):
        run_dock(platform, candidates_of(5))

    first = platform.exec_id("r0-s0")
    assert platform.statuses()[first] == "Running"
    assert first not in [c.execution_id for c in platform.of("cancel")]


def test_failed_quotation_answer_to_a_confirm_stops_the_round() -> None:
    """A confirm answered with a refused quotation is an error that names the shard."""
    platform = FakePlatform()
    platform.confirm_script[:] = ["failed_quotation"]
    ledger = CostLedger(1000.0)

    with pytest.raises(StageError) as info:
        run_dock(platform, candidates_of(5), ledger=ledger)

    assert "FailedQuotation" in info.value.user_message
    assert ledger.reserved == 0.0
    assert platform.of("wait") == []


class _LedgerThatNamesWhoAsked(CostLedger):
    """A ledger that lists the calls it was given with the key each one carried."""

    def __init__(self, cap: float | None = None) -> None:
        """Create the ledger with an empty list of calls."""
        super().__init__(cap)
        self.calls: list[tuple[str, Any]] = []

    def reserve(self, amount: float, *, key: Any = None) -> bool:
        """Note the call and set the room aside."""
        self.calls.append(("reserve", key))
        return super().reserve(amount, key=key)

    def release(self, amount: float, *, key: Any = None) -> None:
        """Note the call and give the room back."""
        self.calls.append(("release", key))
        super().release(amount, key=key)

    def confirm(self, amount: float, *, key: Any = None) -> None:
        """Note the call and record the confirmed quote."""
        self.calls.append(("confirm", key))
        super().confirm(amount, key=key)


def test_a_shard_is_set_aside_and_confirmed_under_its_execution_id() -> None:
    """Each shard names itself to the ledger, so another shard's room cannot be taken by mistake."""
    platform = FakePlatform()
    ledger = _LedgerThatNamesWhoAsked(1000.0)

    run_dock(platform, candidates_of(5), ledger=ledger)

    first, second = platform.exec_id("r0-s0"), platform.exec_id("r0-s1")
    assert ledger.calls == [
        ("reserve", first),
        ("confirm", first),
        ("reserve", second),
        ("confirm", second),
    ]


def test_a_refused_confirm_gives_the_room_back_under_the_id_it_was_set_aside_under() -> (
    None
):
    """The shard whose confirm is refused is the one whose room is given back."""
    platform = FakePlatform()
    platform.confirm_script[:] = ["failed_quotation"]
    ledger = _LedgerThatNamesWhoAsked(1000.0)

    with pytest.raises(StageError):
        run_dock(platform, candidates_of(5), ledger=ledger)

    first = platform.exec_id("r0-s0")
    assert ledger.calls == [("reserve", first), ("release", first)]
    assert ledger.reserved == 0.0


def test_platform_restriction_stops_the_run() -> None:
    """A restriction on the confirm is raised as it is; the reservation is released and quotes cancelled."""
    platform = FakePlatform()
    platform.confirm_script[:] = ["restriction"]
    ledger = CostLedger(1000.0)

    with pytest.raises(PlatformRestrictionError) as info:
        run_dock(platform, candidates_of(9), ledger=ledger)

    assert "over its limit" in str(info.value)
    assert ledger.reserved == 0.0
    assert len(platform.of("confirm")) == 1
    assert set(platform.statuses().values()) == {"Cancelled"}


def test_platform_restriction_at_create_stops_the_run() -> None:
    """A create answered with insufficient funds is a restriction, and nothing is confirmed."""
    platform = FakePlatform()
    platform.create_script[:] = ["insufficient_funds"]

    with pytest.raises(PlatformRestrictionError):
        run_dock(platform, candidates_of(4))

    assert platform.of("confirm") == []


def test_unquotable_shard_at_create_is_an_error_that_names_it() -> None:
    """A create answered with a refused quotation stops with an error that names the shard."""
    platform = FakePlatform()
    platform.create_script[:] = ["failed_quotation"]

    with pytest.raises(StageError) as info:
        run_dock(platform, candidates_of(4))

    assert "FailedQuotation" in info.value.user_message
    assert platform.of("confirm") == []


def test_a_created_execution_that_failed_without_a_rejection_is_an_error_not_a_split() -> (
    None
):
    """A Failed answer whose reason is not the platform's create-time rejection stops the call with that reason, and no ligand is looked for."""
    platform = FakePlatform()
    platform.create_script[:] = ["failed_at_create"]

    with pytest.raises(StageError) as info:
        run_dock(platform, candidates_of(4))

    message = info.value.user_message
    assert "reports it as Failed: the tool could not start." in message
    assert "Nothing was confirmed and nothing has been spent." in message
    assert [len(call.ligands) for call in platform.of("create")] == [4], (
        "the shard was not split to find ligands"
    )
    assert platform.of("confirm") == []


def test_shard_without_a_readable_quote_is_never_confirmed() -> None:
    """A quote that cannot be read cannot be checked against the cap, so nothing is confirmed."""
    platform = FakePlatform()
    platform.create_script[:] = ["no_quote"]

    with pytest.raises(StageError) as info:
        run_dock(platform, candidates_of(9))

    assert "No readable quote" in info.value.user_message
    assert "Nothing was confirmed in this round." in info.value.user_message
    assert platform.of("confirm") == []


def test_platform_restriction_from_a_create_is_raised_as_it_is() -> None:
    """A restriction raised by the create itself is not turned into another error."""
    platform = FakePlatform()
    platform.create_script[:] = ["restriction"]

    with pytest.raises(PlatformRestrictionError, match="over its limit"):
        run_dock(platform, candidates_of(4))

    assert platform.of("confirm") == []


def test_a_cancel_that_fails_does_not_hide_the_cap_error() -> None:
    """If a parked quote cannot be cancelled, the call still stops with the cap error and logs it."""
    platform = FakePlatform()

    def refuse(execution_id: str) -> None:
        raise DeepOriginException(message="cannot cancel", http_status=500)

    platform.executions.cancel = refuse  # type: ignore[method-assign]

    error = raises_approval(platform, candidates_of(9), max_cost=5.0)

    assert error.quoted == pytest.approx(9.0)
    assert set(platform.statuses().values()) == {"Quoted"}, (
        "the quotes were left parked"
    )


def test_a_quote_created_by_a_worker_still_in_flight_when_the_call_stops_is_cancelled() -> (
    None
):
    """A create that lands after another worker's error ends the call is waited for, and its quote is cancelled."""
    platform = FakePlatform()
    platform.create_script[:] = ["restriction", "ok"]

    def lands_after_the_first_create_failed() -> None:
        deadline = time.monotonic() + _WAIT
        while not platform.of("create") and time.monotonic() < deadline:
            time.sleep(0.005)
        time.sleep(0.1)

    platform.create_hooks[:] = [None, lands_after_the_first_create_failed]

    with pytest.raises(PlatformRestrictionError):
        run_dock(platform, candidates_of(8), settings=DockingSettings(shard_size=4))

    assert platform.of("confirm") == []
    assert len(platform.of("create")) == 2, "the second create landed"
    assert set(platform.statuses().values()) == {"Cancelled"}


def test_a_quote_that_cannot_be_cancelled_at_a_stop_is_named_in_the_error() -> None:
    """The text of the error says which quote stays parked, so nobody has to look for it."""
    platform = FakePlatform()

    def refuse(execution_id: str) -> None:
        raise DeepOriginException(message="cannot cancel", http_status=500)

    platform.executions.cancel = refuse  # type: ignore[method-assign]

    error = raises_approval(platform, candidates_of(4), max_cost=1.0)

    (execution,) = platform.statuses()
    assert "could not be cancelled" in error.user_message
    assert execution in error.user_message
    assert execution in str(error.args[0])
    assert "at no cost" not in error.user_message, "it is not known to be parked"
    assert "one that was is billed" in error.user_message


def test_quotes_kept_on_request_are_not_reported_as_left_over() -> None:
    """Quotes that the caller asked to keep are not an anomaly the error text needs to name."""
    platform = FakePlatform()

    error = raises_approval(
        platform, candidates_of(4), max_cost=1.0, cancel_quoted_on_stop=False
    )

    assert "still parked" not in error.user_message
    assert set(platform.statuses().values()) == {"Quoted"}


def test_a_shard_that_reads_as_quoted_after_its_confirm_is_an_error() -> None:
    """A wait that still shows a quote after a confirm is reported, not read as a finished shard."""
    platform = FakePlatform()
    platform.wait_script[:] = ["quoted"]

    with pytest.raises(StageError) as info:
        run_dock(platform, candidates_of(4))

    assert "reads as quoted" in info.value.user_message


def test_a_minimal_table_with_only_ids_and_smiles_is_docked() -> None:
    """A table with just ligand ids and SMILES is enough; the other columns are optional."""
    platform = FakePlatform()
    platform.verdict = never_scored("L001")
    frame = pd.DataFrame(
        {"ligand_id": ["L000", "L001", "L002"], "smiles": ["CCO", "CCCO", "CCCCO"]}
    )

    outcome = run_dock(platform, frame)

    assert statuses_of(outcome) == ["scored", "failed", "scored"]
    row = outcome.dropped.iloc[0]
    assert row["smiles"] == "CCCO" and row["source"] is None
    assert "L001" in row["detail"]


def test_insufficient_funds_shard_is_reported() -> None:
    """A confirmed shard that ends InsufficientFunds with no result is an error naming it."""
    platform = FakePlatform()
    platform.verdict = lambda dto, ids: Verdict("InsufficientFunds", scored=[])

    with pytest.raises(StageError) as info:
        run_dock(platform, candidates_of(4))

    message = info.value.user_message
    assert "InsufficientFunds" in message
    assert platform.of("create")[0].name in message


def test_token_check_runs_before_every_create_and_confirm() -> None:
    """The caller's check is called immediately before each create and each confirm."""
    platform = FakePlatform()

    def token_check() -> None:
        platform.calls.append(Call("token"))

    run_dock(
        platform,
        candidates_of(9),
        token_check=token_check,
        settings=DockingSettings(shard_size=4, max_parallel_shards=1),
    )

    kinds = [call.kind for call in platform.calls]
    guarded = [i for i, kind in enumerate(kinds) if kind in ("create", "confirm")]
    assert len(guarded) == 6
    assert all(kinds[i - 1] == "token" for i in guarded)


def test_token_check_that_raises_stops_before_any_confirm() -> None:
    """A token check that raises on the first confirm stops the call with the quotes cancelled."""
    platform = FakePlatform()

    def token_check() -> None:
        if platform.of("create") and len(platform.of("create")) == 3:
            raise RuntimeError("the token is no longer valid")

    with pytest.raises(RuntimeError, match="no longer valid"):
        run_dock(platform, candidates_of(9), token_check=token_check)

    assert platform.of("confirm") == []
    assert set(platform.statuses().values()) == {"Cancelled"}


# -- duplicates ----------------------------------------------------------------------

EARLIER = "2026-01-01T08:00:00.000Z"
LATER = "2026-01-01T12:00:00.000Z"


def listing_of(platform: FakePlatform) -> pd.DataFrame:
    """Return the platform's executions as the run's listing."""
    return list_run_executions(
        platform.client, run_id=platform.run_id, project_id=platform.project_id
    )


def test_the_docstring_of_the_dock_function_gives_the_three_reasons_the_rounds_stop_early() -> (
    None
):
    """The rule that sends unscored ligands to another round names what ends the rounds before the setting does."""
    text = " ".join((dock_in_shards.__doc__ or "").split())

    assert (
        "up to ``settings.max_gap_rounds`` times, unless the cost cap was reached, "
        "a shard of the round could not be read, or every execution of the round "
        "completed and not one ligand of the run has a score" in text
    )


def test_settle_duplicates_keeps_the_oldest_confirmed_twin_and_cancels_own_quotes() -> (
    None
):
    """Per name the oldest confirmed execution proceeds; only this driver's other quotes are cancelled."""
    platform = FakePlatform()
    name = execution_name(RUN_ID, EXECUTION_STEP_DOCK, "r0-s0", {"p": 1})
    other = execution_name(RUN_ID, EXECUTION_STEP_DOCK, "r0-s1", {"p": 1})
    oldest = platform.store(name, ["A"], created_at="2026-01-01T09:00:00.000Z")
    own_quote = platform.store(name, ["A"], created_at="2026-01-01T09:01:00.000Z")
    own_running = platform.store(
        name, ["A"], status="Running", created_at="2026-01-01T09:02:00.000Z"
    )
    foreign_quote = platform.store(name, ["A"], created_at="2026-01-01T09:03:00.000Z")
    alone = platform.store(other, ["B"], created_at="2026-01-01T09:04:00.000Z")

    keep, cancel = _settle_duplicates(
        listing_of(platform),
        {own_quote["executionId"], own_running["executionId"]},
    )

    assert keep == {name: own_running["executionId"], other: alone["executionId"]}
    assert cancel == [own_quote["executionId"]], (
        "a running twin and the foreign quotes stay"
    )
    assert foreign_quote["executionId"] not in cancel
    assert oldest["executionId"] not in cancel, "the older quote is not ours"


def test_settle_duplicates_keeps_the_oldest_quote_when_none_was_confirmed() -> None:
    """With no twin confirmed the oldest quote proceeds and our younger ones are cancelled."""
    platform = FakePlatform()
    name = execution_name(RUN_ID, EXECUTION_STEP_DOCK, "r0-s0", {"p": 1})
    first = platform.store(name, ["A"], created_at="2026-01-01T09:00:00.000Z")
    second = platform.store(name, ["A"], created_at="2026-01-01T09:01:00.000Z")
    third = platform.store(name, ["A"], created_at="2026-01-01T09:02:00.000Z")

    keep, cancel = _settle_duplicates(
        listing_of(platform), {second["executionId"], third["executionId"]}
    )

    assert keep == {name: first["executionId"]}
    assert cancel == [second["executionId"], third["executionId"]]


def test_settle_duplicates_cancels_an_older_quote_of_ours_beside_a_confirmed_twin() -> (
    None
):
    """Our quote is older than a twin that is already paid for: it is cancelled, not confirmed."""
    platform = FakePlatform()
    name = execution_name(RUN_ID, EXECUTION_STEP_DOCK, "r0-s0", {"p": 1})
    own_older = platform.store(name, ["A"], created_at="2026-01-01T09:00:00.000Z")
    paid = platform.store(
        name, ["A"], status="Running", created_at="2026-01-01T09:05:00.000Z"
    )
    paid_later = platform.store(
        name, ["A"], status="Running", created_at="2026-01-01T09:06:00.000Z"
    )

    keep, cancel = _settle_duplicates(
        listing_of(platform), {own_older["executionId"], paid_later["executionId"]}
    )

    assert keep == {name: paid["executionId"]}
    assert cancel == [own_older["executionId"]]
    assert paid_later["executionId"] not in cancel, (
        "a confirmed twin is never cancelled"
    )


def test_settle_duplicates_prefers_a_quote_to_an_execution_not_quoted_yet() -> None:
    """An execution with no quote cannot be confirmed: it does not take the place of a quote that can, however old."""
    platform = FakePlatform()
    name = execution_name(RUN_ID, EXECUTION_STEP_DOCK, "r0-s0", {"p": 1})
    unquoted = platform.store(name, ["A"], status="Created", created_at=EARLIER)
    unquoted["quotationResult"] = None
    own_quote = platform.store(name, ["A"], created_at=LATER)

    keep, cancel = _settle_duplicates(listing_of(platform), {own_quote["executionId"]})

    assert keep == {name: own_quote["executionId"]}
    assert cancel == [], "the execution still being checked is not ours to cancel"


def test_settle_duplicates_reads_a_created_execution_with_a_quote_as_paid_for() -> None:
    """``Created`` with a quote is where a confirmation passes through: it is paid for, so it proceeds."""
    platform = FakePlatform()
    name = execution_name(RUN_ID, EXECUTION_STEP_DOCK, "r0-s0", {"p": 1})
    claimed = platform.store(name, ["A"], status="Created", created_at=LATER)
    own_quote = platform.store(name, ["A"], created_at=EARLIER)

    keep, cancel = _settle_duplicates(listing_of(platform), {own_quote["executionId"]})

    assert keep == {name: claimed["executionId"]}
    assert cancel == [own_quote["executionId"]]


def test_settle_duplicates_keeps_the_oldest_of_several_executions_not_quoted_yet() -> (
    None
):
    """With nothing but executions still being checked the oldest proceeds, and none of them is cancelled."""
    platform = FakePlatform()
    name = execution_name(RUN_ID, EXECUTION_STEP_DOCK, "r0-s0", {"p": 1})
    first = platform.store(name, ["A"], status="Created", created_at=EARLIER)
    first["quotationResult"] = None
    second = platform.store(name, ["A"], status="Created", created_at=LATER)
    second["quotationResult"] = None

    keep, cancel = _settle_duplicates(listing_of(platform), {second["executionId"]})

    assert keep == {name: first["executionId"]}
    assert cancel == []


def test_a_twin_the_platform_has_not_quoted_yet_does_not_replace_our_quote() -> None:
    """Another call's create lands but is not quoted yet: this call still confirms its own quote and docks."""
    platform = FakePlatform()

    def add_unquoted_twin() -> None:
        ours = next(iter(platform.dtos))
        twin = platform.clone(ours, status="Created")
        twin["quotationResult"] = None

    platform.on_list(add_unquoted_twin, when=platform.quoted(1), nth=1)

    outcome = run_dock(
        platform,
        candidates_of(4),
        settings=DockingSettings(shard_size=4, max_gap_rounds=0),
    )

    assert statuses_of(outcome) == ["scored"] * 4
    assert [c.execution_id for c in platform.calls if c.kind == "confirm"] == [
        platform.exec_id("r0-s0", nth=0)
    ]
    assert [c.kind for c in platform.calls if c.kind == "cancel"] == [], (
        "neither our quote nor the twin is cancelled"
    )
    assert outcome.committed_cost == pytest.approx(4.0)


# How near each kind of twin is to being paid for: a confirmed execution (shown
# as created with its quote while the confirmation is carried out, running, or
# completed) first, then a quote, then an execution the platform has not quoted yet.
TWIN_RANK = {"claimed": 0, "running": 0, "completed": 0, "quote": 1, "unquoted": 2}


def store_twin(platform: FakePlatform, name: str, kind: str, created_at: str) -> str:
    """Store one execution of a kind of twin and return its id."""
    if kind == "quote":
        dto = platform.store(name, ["A"], created_at=created_at)
    elif kind in ("claimed", "unquoted"):
        dto = platform.store(name, ["A"], status="Created", created_at=created_at)
        if kind == "unquoted":
            dto["quotationResult"] = None
    else:
        dto = platform.store(
            name, ["A"], status=kind.capitalize(), created_at=created_at
        )
    return dto["executionId"]


@pytest.mark.parametrize(
    ("older", "younger"),
    [(older, younger) for older in TWIN_RANK for younger in TWIN_RANK],
    ids=[f"{older}-then-{younger}" for older in TWIN_RANK for younger in TWIN_RANK],
)
def test_settle_duplicates_lets_the_twin_nearest_to_being_paid_for_proceed(
    older: str, younger: str
) -> None:
    """Of two twins the one nearer to being paid for proceeds, the older when they are as near, and only a quote is cancelled."""
    platform = FakePlatform()
    name = execution_name(RUN_ID, EXECUTION_STEP_DOCK, "r0-s0", {"p": 1})
    first = store_twin(platform, name, older, EARLIER)
    second = store_twin(platform, name, younger, LATER)

    keep, cancel = _settle_duplicates(listing_of(platform), {first, second})

    winner = second if TWIN_RANK[younger] < TWIN_RANK[older] else first
    loser, loser_kind = (first, older) if winner == second else (second, younger)
    assert keep == {name: winner}
    assert cancel == ([loser] if loser_kind == "quote" else [])


def test_settle_duplicates_ignores_failed_and_cancelled_executions() -> None:
    """A failed or cancelled execution never holds a name: the live one proceeds, even if younger."""
    platform = FakePlatform()
    name = execution_name(RUN_ID, EXECUTION_STEP_DOCK, "r0-s0", {"p": 1})
    platform.store(name, ["A"], status="Failed", created_at=EARLIER)
    platform.store(name, ["A"], status="Cancelled", created_at=EARLIER)
    live = platform.store(name, ["A"], created_at=LATER)

    keep, cancel = _settle_duplicates(listing_of(platform), {live["executionId"]})

    assert keep == {name: live["executionId"]}
    assert cancel == []


def test_settle_duplicates_breaks_a_tie_on_the_execution_id() -> None:
    """Two executions created in the same millisecond: the smaller id is the older."""
    platform = FakePlatform()
    name = execution_name(RUN_ID, EXECUTION_STEP_DOCK, "r0-s0", {"p": 1})
    first = platform.store(name, ["A"], created_at=EARLIER)
    second = platform.store(name, ["A"], created_at=EARLIER)

    keep, cancel = _settle_duplicates(listing_of(platform), {second["executionId"]})

    assert keep == {name: first["executionId"]}
    assert cancel == [second["executionId"]]


def test_settle_duplicates_of_an_empty_listing_is_empty() -> None:
    """With no executions there is nothing to keep and nothing to cancel."""
    keep, cancel = _settle_duplicates(listing_of(FakePlatform()), set())

    assert keep == {} and cancel == []


def test_oldest_duplicate_wins_when_it_belongs_to_another_driver() -> None:
    """An older quote of another driver is adopted and confirmed; our younger twin is cancelled first."""
    platform = FakePlatform()

    def another_driver_quoted_first() -> None:
        platform.clone(platform.exec_id("r0-s0"), created_at=EARLIER)

    # the first listing after the creates precedes the duplicates being settled
    twin = platform.on_list(another_driver_quoted_first, when=platform.quoted(3))

    outcome = run_dock(platform, candidates_of(9))

    assert twin.fired

    ours = platform.exec_id("r0-s0", nth=0)
    theirs = platform.exec_id("r0-s0", nth=1)
    assert platform.dtos[ours]["createdAt"] > platform.dtos[theirs]["createdAt"]
    assert platform.statuses()[ours] == "Cancelled"
    assert platform.confirms_of(ours) == 0
    assert platform.confirms_of(theirs) == 1
    kinds = [(c.kind, c.execution_id) for c in platform.calls]
    assert kinds.index(("cancel", ours)) < kinds.index(("confirm", theirs))
    assert statuses_of(outcome) == ["scored"] * 9
    assert outcome.committed_cost == pytest.approx(9.0), "the quote is counted once"


def test_younger_duplicate_is_cancelled_before_confirm() -> None:
    """When the older twin is already confirmed, our younger quote is cancelled and never confirmed."""
    platform = FakePlatform()

    def another_driver_confirmed_first() -> None:
        platform.clone(platform.exec_id("r0-s1"), created_at=EARLIER, status="Running")

    twin = platform.on_list(another_driver_confirmed_first, when=platform.quoted(3))

    outcome = run_dock(platform, candidates_of(9))

    assert twin.fired

    ours = platform.exec_id("r0-s1", nth=0)
    theirs = platform.exec_id("r0-s1", nth=1)
    assert platform.statuses()[ours] == "Cancelled"
    assert platform.confirms_of(ours) == 0 and platform.confirms_of(theirs) == 0
    cancelled_at = [c.kind for c in platform.calls].index("cancel")
    first_confirm = [c.kind for c in platform.calls].index("confirm")
    assert cancelled_at < first_confirm
    assert len(platform.of("confirm")) == 2, "the other two shards are confirmed here"
    assert statuses_of(outcome) == ["scored"] * 9
    assert outcome.committed_cost == pytest.approx(9.0)


def test_a_younger_twin_that_another_driver_confirmed_is_adopted_and_our_older_quote_is_cancelled() -> (
    None
):
    """A twin that is already paid for proceeds, although it is younger: our quote is cancelled, never confirmed, and the shard is paid once."""
    platform = FakePlatform()

    def another_driver_confirmed_later() -> None:
        platform.clone(platform.exec_id("r0-s2"), created_at=LATER, status="Running")

    twin = platform.on_list(another_driver_confirmed_later, when=platform.quoted(3))

    outcome = run_dock(platform, candidates_of(9))

    assert twin.fired

    ours, twin = platform.exec_id("r0-s2", nth=0), platform.exec_id("r0-s2", nth=1)
    assert platform.confirms_of(ours) == 0
    assert platform.confirms_of(twin) == 0
    assert platform.statuses()[ours] == "Cancelled"
    assert platform.statuses()[twin] == "Completed", "it is adopted and waited for"
    assert "duplicates:1" in outcome.stages[0].notes
    assert statuses_of(outcome) == ["scored"] * 9
    assert outcome.committed_cost == pytest.approx(9.0), "each shard is paid once"


def test_a_younger_twin_that_both_drivers_confirmed_is_left_running_and_counted() -> (
    None
):
    """When the older twin is confirmed too, it proceeds, and the younger one's money is spent and counted."""
    platform = FakePlatform()

    def another_driver_confirmed_both() -> None:
        platform.clone(platform.exec_id("r0-s2"), created_at=EARLIER, status="Running")
        platform.clone(platform.exec_id("r0-s2"), created_at=LATER, status="Running")

    twin = platform.on_list(another_driver_confirmed_both, when=platform.quoted(3))

    outcome = run_dock(platform, candidates_of(9))

    assert twin.fired

    paid_first, paid_second = (
        platform.exec_id("r0-s2", nth=1),
        platform.exec_id("r0-s2", nth=2),
    )
    assert platform.statuses()[platform.exec_id("r0-s2", nth=0)] == "Cancelled"
    assert platform.statuses()[paid_first] == "Completed", "the older one is adopted"
    assert platform.statuses()[paid_second] == "Running", "the younger is not touched"
    assert "duplicates:2" in outcome.stages[0].notes
    assert outcome.committed_cost == pytest.approx(12.0), (
        "both twins' money is spent, and our own quote was never confirmed"
    )


def test_a_duplicate_settled_in_an_early_round_is_still_counted_at_the_end() -> None:
    """A twin that round 0 cancelled is dead by the last round, but the note still reports it."""
    platform = FakePlatform()
    platform.verdict = never_scored("L002")

    def another_driver_confirmed_first() -> None:
        platform.clone(platform.exec_id("r0-s1"), created_at=EARLIER, status="Running")

    twin = platform.on_list(another_driver_confirmed_first, when=platform.quoted(2))

    outcome = run_dock(
        platform, candidates_of(8), settings=DockingSettings(shard_size=4)
    )

    assert twin.fired
    assert len(platform.of("cancel")) == 1, "our younger quote was cancelled"
    assert "rounds:3" in outcome.stages[0].notes, "later rounds ran after the settle"
    assert "duplicates:1" in outcome.stages[0].notes


def test_second_driver_sees_first_drivers_confirmed_quotes() -> None:
    """A second call counts what the first confirmed, adopts it, and confirms only what is missing."""
    platform = FakePlatform()

    def stop_at_second_confirm() -> None:
        if len(platform.of("confirm")) == 1:
            raise RuntimeError("the first call stops here")

    with pytest.raises(RuntimeError):
        run_dock(
            platform, candidates_of(9), max_cost=9.0, token_check=stop_at_second_confirm
        )
    assert len(platform.of("confirm")) == 1
    confirmed = platform.exec_id("r0-s0")
    assert platform.statuses()[confirmed] == "Running"

    outcome = run_dock(platform, candidates_of(9), max_cost=9.0)

    assert platform.confirms_of(confirmed) == 1, (
        "the first call's confirm is not repeated"
    )
    assert len(platform.of("confirm")) == 3
    assert len(platform.of("create")) == 5, "two cancelled quotes are made again"
    assert outcome.committed_cost == pytest.approx(9.0)
    assert statuses_of(outcome) == ["scored"] * 9


def test_two_interleaved_drivers_confirm_each_shard_once() -> None:
    """A second call that runs completely between the first call's list and create confirms each shard once."""
    platform = FakePlatform()
    results: dict[str, DockOutcome] = {}

    def second_driver_runs_completely() -> None:
        results["second"] = run_dock(platform, candidates_of(9))

    platform.create_hooks[:] = [second_driver_runs_completely]

    first = run_dock(
        platform,
        candidates_of(9),
        settings=DockingSettings(shard_size=4, max_parallel_shards=1),
    )

    assert len(platform.of("confirm")) == 3, "each shard is confirmed exactly once"
    assert len(platform.of("create")) == 6, "both calls created every shard"
    assert len(platform.of("cancel")) == 3, "the first call cancelled its younger twins"
    confirmed = [c.execution_id for c in platform.of("confirm")]
    assert len(set(confirmed)) == 3
    for outcome in (first, results["second"]):
        assert statuses_of(outcome) == ["scored"] * 9
        assert outcome.committed_cost == pytest.approx(9.0)
    cancelled = {c.execution_id for c in platform.of("cancel")}
    assert cancelled.isdisjoint(confirmed)


def test_a_twin_that_appears_while_an_earlier_wave_runs_is_settled_before_the_next_wave() -> (
    None
):
    """Another driver confirms an older twin of a later shard during wave one: wave two adopts it and never confirms ours."""
    platform = FakePlatform()
    real_wait = platform.executions.wait
    fired: list[bool] = []

    def wait(ids: list[str], *, poll_interval: float, timeout: float | None = None):
        if not fired:
            fired.append(True)
            platform.clone(
                platform.exec_id("r0-s1"), created_at=EARLIER, status="Running"
            )
        return real_wait(ids, poll_interval=poll_interval, timeout=timeout)

    platform.executions.wait = wait  # type: ignore[method-assign]

    outcome = run_dock(
        platform,
        candidates_of(12),
        settings=DockingSettings(shard_size=4, max_parallel_shards=1),
    )

    assert fired, "the twin was added while the first wave was waited for"
    ours, twin = platform.exec_id("r0-s1", nth=0), platform.exec_id("r0-s1", nth=1)
    assert platform.statuses()[ours] == "Cancelled"
    assert platform.confirms_of(ours) == 0 and platform.confirms_of(twin) == 0
    assert len(platform.of("confirm")) == 2, "the other two shards are confirmed here"
    assert statuses_of(outcome) == ["scored"] * 12
    assert outcome.committed_cost == pytest.approx(12.0), "each shard is paid once"


def test_a_twin_confirmed_before_the_gate_does_not_stop_a_call_that_fits_the_cap() -> (
    None
):
    """Our quote of a shard that another driver already runs is not counted as still to be paid: the cap equals the true need."""
    platform = FakePlatform()
    twin = platform.on_list(
        lambda: platform.clone(
            platform.exec_id("r0-s1"), created_at=EARLIER, status="Running"
        ),
        when=platform.quoted(3),
    )

    outcome = run_dock(
        platform,
        candidates_of(12),
        settings=DockingSettings(shard_size=4),
        max_cost=12.0,
    )

    assert twin.fired
    assert len(platform.of("confirm")) == 2
    assert statuses_of(outcome) == ["scored"] * 12
    assert outcome.committed_cost == pytest.approx(12.0)


# -- gaps and rounds -------------------------------------------------------------------


def verdict_for(**by_index: Verdict) -> Callable[[dict[str, Any], list[str]], Verdict]:
    """Return a verdict function keyed by the position in the execution's name."""

    def decide(dto: dict[str, Any], ids: list[str]) -> Verdict:
        for index, verdict in by_index.items():
            if f":{index}:" in str(dto["name"]):
                return verdict
        return Verdict()

    return decide


def never_scored(*ligands: str, then: Verdict | None = None) -> Callable:
    """Return a verdict function under which some ligands never get a pose."""
    missing = set(ligands)

    def decide(dto: dict[str, Any], ids: list[str]) -> Verdict:
        base = then or Verdict()
        return Verdict(
            base.status,
            scored=[ligand for ligand in ids if ligand not in missing],
            reason=base.reason,
        )

    return decide


def test_failed_shard_with_partial_poses_keeps_scores_and_redocks_only_gap() -> None:
    """A shard that failed after some poses keeps them; only the ligands without one are docked again."""
    platform = FakePlatform()
    platform.verdict = verdict_for(
        **{"r0-s0": Verdict("Failed", scored=["L000", "L001"], reason=FAILURE)}
    )

    outcome = run_dock(platform, candidates_of(8))

    second_round = [c for c in platform.of("create") if ":r1-s" in str(c.name)]
    assert len(second_round) == 1
    assert set(second_round[0].ligands) == {"L002", "L003"}
    assert len(platform.of("create")) == 3, "two first-round shards and one for the gap"
    assert statuses_of(outcome) == ["scored"] * 8
    table = outcome.table.set_index("ligand_id")
    assert list(table.loc[["L000", "L001"], "dock_round"]) == [0, 0]
    assert list(table.loc[["L002", "L003"], "dock_round"]) == [1, 1]
    failed = platform.exec_id("r0-s0")
    assert table.loc["L000", "dock_execution_id"] == failed, (
        "the poses of a failed shard count"
    )
    assert "rounds:2" in outcome.stages[0].notes


def test_failed_shards_that_published_poses_never_count_as_a_failure_with_no_result() -> (
    None
):
    """A failed shard that kept some poses is no zero-result failure: the gap shards are not halved and the call ends."""
    platform = FakePlatform()
    platform.verdict = verdict_for(
        **{
            "r0-s0": Verdict("Failed", scored=["L000", "L001"], reason=FAILURE),
            "r1-s0": Verdict("Failed", scored=["L002"], reason=FAILURE),
        }
    )

    outcome = run_dock(platform, candidates_of(4))

    assert statuses_of(outcome) == ["scored"] * 4
    sizes = [len(call.ligands) for call in platform.of("create")]
    assert sizes == [4, 2, 1], (
        "each gap round holds what is left, at the setting's size"
    )
    assert "rounds:3" in outcome.stages[0].notes


def test_completed_shard_with_missing_ligands_is_a_gap() -> None:
    """A shard that finished as Completed can still have ligands without a pose: they are docked again."""
    platform = FakePlatform()
    platform.verdict = verdict_for(**{"r0-s0": Verdict(scored=["L000", "L001"])})

    outcome = run_dock(platform, candidates_of(4))

    second = [c for c in platform.of("create") if ":r1-s" in str(c.name)]
    assert [set(c.ligands) for c in second] == [{"L002", "L003"}]
    assert statuses_of(outcome) == ["scored"] * 4


def test_completed_shard_status_does_not_hide_a_ligand_without_a_pose() -> None:
    """Every execution is Completed, yet a ligand that never gets a pose ends failed, not scored."""
    platform = FakePlatform()
    platform.verdict = never_scored("L001")

    outcome = run_dock(platform, candidates_of(4))

    assert set(platform.statuses().values()) == {"Completed"}
    assert statuses_of(outcome) == ["scored", "failed", "scored", "scored"]
    row = outcome.table.set_index("ligand_id").loc["L001"]
    assert row["dock_reason"] == "no_pose"
    assert pd.isna(row["pose_score"])
    stage = outcome.stages[0]
    assert (stage.n_in, stage.n_out, stage.n_failed, stage.n_skipped) == (4, 3, 1, 0)
    assert stage.reasons == {"no_pose": 1}
    assert outcome.has_gaps
    assert list(outcome.dropped["reason"]) == ["no_pose"]
    assert_stage_adds_up(outcome)


def test_pose_row_without_score_is_a_gap() -> None:
    """A pose row that has no pose score is not a score: the ligand is a gap."""
    platform = FakePlatform()
    platform.verdict = lambda dto, ids: Verdict(no_score=frozenset({"L002"}))

    outcome = run_dock(
        platform,
        candidates_of(4),
        settings=DockingSettings(shard_size=4, max_gap_rounds=1),
    )

    assert statuses_of(outcome) == ["scored", "scored", "failed", "scored"]
    assert len(platform.of("create")) == 2, "the gap was docked once more"


def test_a_score_of_zero_is_a_score() -> None:
    """A valid pose score of exactly 0.0 counts as scored, like any other number."""
    platform = FakePlatform()

    original = platform.publish

    def publish_with_zero(dto: dict[str, Any], verdict: Verdict) -> None:
        original(dto, verdict)
        for row in platform.rows:
            if row["data"]["ligand_id"] == "L001":
                row["data"]["pose_score"] = 0.0
                row["data"]["binding_energy"] = 0.0

    platform.publish = publish_with_zero  # type: ignore[method-assign]

    outcome = run_dock(platform, candidates_of(4))

    row = outcome.table.set_index("ligand_id").loc["L001"]
    assert row["dock_status"] == "scored"
    assert row["pose_score"] == 0.0 and not pd.isna(row["pose_score"])
    assert len(platform.of("create")) == 1


def test_gap_rounds_are_bounded() -> None:
    """A ligand that never gets a pose is docked again at most max_gap_rounds times."""
    platform = FakePlatform()
    platform.verdict = never_scored("L001")

    outcome = run_dock(
        platform,
        candidates_of(4),
        settings=DockingSettings(shard_size=4, max_gap_rounds=2),
    )

    assert len(platform.of("create")) == 3
    assert "rounds:3" in outcome.stages[0].notes
    assert statuses_of(outcome).count("failed") == 1

    once = FakePlatform(run_id="1f6d1c2e-3b4a-4c5d-8e9f-a1b2c3d4e5f6")
    once.verdict = never_scored("L001")
    run_dock(
        once, candidates_of(4), settings=DockingSettings(shard_size=4, max_gap_rounds=0)
    )
    assert len(once.of("create")) == 1


def test_a_round_that_completes_with_no_score_at_all_is_not_docked_again(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Every execution completed and not one ligand of the run has a score: the gap rounds are not paid for, and the run says why."""
    platform = FakePlatform()
    platform.verdict = lambda dto, ids: Verdict("Completed", scored=[])

    with caplog.at_level("WARNING", logger="deeporigin.drug_discovery.sharded_docking"):
        outcome = run_dock(platform, candidates_of(12))

    assert [len(call.ligands) for call in platform.of("create")] == [4, 4, 4], (
        "only the first round was docked"
    )
    assert len(platform.of("confirm")) == 3
    assert outcome.committed_cost == pytest.approx(12.0)
    assert statuses_of(outcome) == ["failed"] * 12
    assert "rounds:1" in outcome.stages[0].notes
    assert set(outcome.dropped["reason"]) == {"no_pose"}
    assert all("unreadable rather than missing" in d for d in outcome.dropped["detail"])
    assert any(
        "may be unreadable rather than missing" in record.getMessage()
        for record in caplog.records
        if record.levelname == "WARNING"
    )


def test_a_call_again_after_a_round_that_read_nothing_docks_nothing_new() -> None:
    """The same run id adopts the executions that completed, reads them again and pays for nothing more."""
    platform = FakePlatform()
    platform.verdict = lambda dto, ids: Verdict("Completed", scored=[])
    run_dock(platform, candidates_of(12))
    created, confirmed = len(platform.of("create")), len(platform.of("confirm"))

    again = run_dock(platform, candidates_of(12))

    assert len(platform.of("create")) == created
    assert len(platform.of("confirm")) == confirmed
    assert again.committed_cost == pytest.approx(12.0)
    assert statuses_of(again) == ["failed"] * 12


def test_a_completed_shard_with_no_score_is_docked_again_when_another_shard_scored() -> (
    None
):
    """The stop is for a run that scored nothing at all: one shard with no score among scored ones is a gap like any other."""
    platform = FakePlatform()
    platform.verdict = verdict_for(**{"r0-s0": Verdict("Completed", scored=[])})

    outcome = run_dock(platform, candidates_of(8))

    second_round = [c for c in platform.of("create") if ":r1-s" in str(c.name)]
    assert len(second_round) == 1
    assert set(second_round[0].ligands) == {"L000", "L001", "L002", "L003"}
    assert statuses_of(outcome) == ["scored"] * 8
    assert "rounds:2" in outcome.stages[0].notes


def test_a_failed_shard_next_to_a_completed_one_with_no_score_is_still_docked_again() -> (
    None
):
    """Only a round in which every execution completed ends the rounds: the retry of a shard that failed outright is kept."""
    platform = FakePlatform()
    platform.verdict = verdict_for(
        **{
            "r0-s0": Verdict("Completed", scored=[]),
            "r0-s1": Verdict("Failed", scored=[], reason=FAILURE),
        }
    )

    outcome = run_dock(platform, candidates_of(8))

    second_round = [c for c in platform.of("create") if ":r1-s" in str(c.name)]
    docked_again = sorted(ligand for c in second_round for ligand in c.ligands)
    assert docked_again == [f"L{number:03d}" for number in range(8)]
    assert statuses_of(outcome) == ["scored"] * 8
    assert "rounds:2" in outcome.stages[0].notes


def test_a_round_with_no_score_and_no_gap_round_to_hold_back_keeps_the_usual_detail() -> (
    None
):
    """With max_gap_rounds=0 nothing is held back, so the candidates keep the usual detail of a ligand that came back without a pose."""
    platform = FakePlatform()
    platform.verdict = lambda dto, ids: Verdict("Completed", scored=[])

    outcome = run_dock(
        platform,
        candidates_of(4),
        settings=DockingSettings(shard_size=4, max_gap_rounds=0),
    )

    assert len(platform.of("create")) == 1
    assert statuses_of(outcome) == ["failed"] * 4
    assert all("after every round" in d for d in outcome.dropped["detail"])


# -- a listing that cannot be trusted ----------------------------------------------


def hiding(part: str) -> Callable[[list[dict[str, Any]], int], Any]:
    """Return a listing that leaves out every execution whose name has ``part``."""

    def answer(rows: list[dict[str, Any]], number: int) -> dict[str, Any]:
        shown = [row for row in rows if part not in str(row["name"])]
        return {"data": shown, "count": len(shown)}

    return answer


def assert_nothing_was_confirmed_and_the_quotes_were_cancelled(
    platform: FakePlatform,
) -> None:
    """Check that no execution was confirmed and every quote this call made was cancelled."""
    assert platform.of("confirm") == []
    assert platform.of("create"), "the quotes were created before the listing was read"
    assert {dto["status"] for dto in platform.dtos.values()} == {"Cancelled"}


def test_a_listing_blind_to_the_docking_rows_stops_before_any_confirm() -> None:
    """Quotes that the listing does not show cannot be counted, so none is confirmed.

    Without the check the run docks every shard, finds no pose (it cannot read
    the executions it made), docks the gap again, and never counts the spending.
    """
    platform = FakePlatform()
    platform.list_answer = hiding(":dock:")

    with pytest.raises(StageError, match="does not show 3 execution") as caught:
        run_dock(platform, candidates_of(9), max_cost=1000.0)

    assert "cannot count what it spends" in str(caught.value)
    assert caught.value.stage == "dock"
    assert_nothing_was_confirmed_and_the_quotes_were_cancelled(platform)


def test_a_listing_blind_to_the_docking_rows_cannot_spend_the_cap_again_on_a_resume() -> (
    None
):
    """A finished, paid run is called again while the listing hides its docking rows.

    The second call finds nothing to adopt and creates the shards again; the
    listing does not show them either, so it stops before confirming one.
    """
    platform = FakePlatform()
    run_dock(platform, candidates_of(9), max_cost=10.0)
    paid = len(platform.of("confirm"))
    assert paid == 3
    platform.list_answer = hiding(":dock:")

    with pytest.raises(StageError, match="does not show"):
        run_dock(platform, candidates_of(9), max_cost=10.0)

    assert len(platform.of("confirm")) == paid, "nothing more was confirmed"
    assert len(platform.of("create")) == 6, "the shards were quoted again, for free"
    again = [d for d in platform.dtos.values() if d["status"] == "Cancelled"]
    assert len(again) == 3, "and the new quotes were cancelled"


@pytest.mark.parametrize("answer", [{}, {"data": None}, [], None, {"data": "x"}])
@pytest.mark.parametrize("after", [0, 2])
def test_a_malformed_listing_stops_the_call_before_any_confirm(
    answer: Any, after: int
) -> None:
    """A listing that is not a list is never read as an empty one.

    ``after`` is how many listings are answered properly first: none, or the two
    that come before the quotes are made.
    """
    platform = FakePlatform()
    platform.list_answer = lambda rows, number: (
        {"data": rows} if number <= after else answer
    )

    with pytest.raises(StageError, match="did not come back as a list"):
        run_dock(platform, candidates_of(9), max_cost=1000.0)

    assert platform.of("confirm") == []
    assert {c.kind for c in platform.calls} <= {"list", "create", "get", "cancel"}
    assert all(d["status"] == "Cancelled" for d in platform.dtos.values())


def test_a_short_listing_stops_the_call_before_any_confirm() -> None:
    """A page smaller than the count says exist is a blind listing, not a short run."""
    platform = FakePlatform()
    platform.list_answer = lambda rows, number: {
        "data": rows[:1] if number > 2 else rows,
        "count": len(rows),
    }

    with pytest.raises(StageError, match="holds 1 of the"):
        run_dock(platform, candidates_of(9), max_cost=1000.0)

    assert platform.of("confirm") == []


def test_a_listing_that_lags_once_stops_the_call_and_the_next_call_pays_nothing() -> (
    None
):
    """The stop is free: a listing that hides a new execution once cancels its quotes, and calling again adopts them."""
    platform = FakePlatform()

    def lags(rows: list[dict[str, Any]], number: int) -> dict[str, Any]:
        newest = max(rows, key=lambda row: str(row["executionId"]), default=None)
        shown = [
            row for row in rows if number != 3 or newest is None or row is not newest
        ]
        return {"data": shown, "count": len(shown)}

    platform.list_answer = lags

    with pytest.raises(StageError, match="does not show"):
        run_dock(platform, candidates_of(9), max_cost=1000.0)

    assert platform.of("confirm") == [], "nothing was confirmed behind the blind spot"
    platform.list_answer = None

    outcome = run_dock(platform, candidates_of(9), max_cost=1000.0)

    assert statuses_of(outcome) == ["scored"] * 9
    assert outcome.committed_cost == pytest.approx(9.0), "every ligand paid for once"


def test_a_listing_that_loses_an_execution_it_showed_before_stops_the_call() -> None:
    """Executions are not removed while a run goes on, so a missing one is a blind listing."""
    platform = FakePlatform()
    earlier = platform.store(f"cw:{RUN_ID[:8]}:dock:r0-s9:abcdef", ["L900"])

    def forgets(rows: list[dict[str, Any]], number: int) -> dict[str, Any]:
        shown = (
            rows
            if number == 1
            else [r for r in rows if r["executionId"] != earlier["executionId"]]
        )
        return {"data": shown, "count": len(shown)}

    platform.list_answer = forgets

    with pytest.raises(StageError, match="saw before"):
        run_dock(platform, candidates_of(9), max_cost=1000.0)

    assert platform.of("confirm") == []


def rival_shown_only_by_the_second_listing(
    platform: FakePlatform, *, quote: float
) -> dict[str, Any]:
    """Make an execution of another call appear at the second listing and vanish from the third.

    Returns a box that holds it under ``"dto"`` once it has appeared, so that a
    test can name it and check that it was not what the call itself created.
    """
    box: dict[str, Any] = {}

    def appear() -> None:
        box["dto"] = platform.store(
            f"cw:{RUN_ID[:8]}:dock:r1-s0:aaaaaa",
            ["R001"],
            status="Running",
            quote=quote,
        )

    platform.on_list(appear, when=lambda: True, nth=2)

    def hide(rows: list[dict[str, Any]], number: int) -> dict[str, Any]:
        if number >= 3 and "dto" in box:
            rows = [r for r in rows if r["executionId"] != box["dto"]["executionId"]]
        return {"data": rows, "count": len(rows)}

    platform.list_answer = hide
    return box


def committed_on(platform: FakePlatform) -> float:
    """Return what the run has committed on the platform, every caller's quotes together."""
    return sum(
        dto["quotationResult"]["successfulQuotations"][0]["priceTotal"]
        for dto in platform.dtos.values()
        if dto["status"] not in {"Quoted", "Cancelled"}
    )


def test_a_listing_that_loses_an_execution_only_a_later_listing_showed_stops_the_call() -> (
    None
):
    """What one listing showed binds every listing after it, not only what the opening listing showed."""
    platform = FakePlatform()
    box = rival_shown_only_by_the_second_listing(platform, quote=8.0)

    with pytest.raises(StageError, match="saw before"):
        run_dock(platform, candidates_of(9), max_cost=12.0)

    assert box["dto"]["executionId"] not in [
        call.execution_id for call in platform.of("create")
    ], "it belongs to another call, so only a listing can have shown it"
    assert platform.of("confirm") == []


def test_the_cap_holds_when_another_call_is_first_seen_by_a_later_listing() -> None:
    """Whatever the call makes of a listing that hides what it showed, the run stays under the cap."""
    platform = FakePlatform()
    rival_shown_only_by_the_second_listing(platform, quote=8.0)

    with contextlib.suppress(DeepOriginException):
        run_dock(platform, candidates_of(9), max_cost=12.0)

    assert committed_on(platform) <= 12.0, "the run committed more than the cap"


def test_an_execution_a_later_listing_shows_is_counted_against_the_cap() -> None:
    """A quote another call confirms while this one is quoting leaves no room under the cap."""
    platform = FakePlatform()
    rival = platform.on_list(
        spend_elsewhere(platform, 8.0), when=platform.quoted(3), nth=1
    )

    error = raises_approval(platform, candidates_of(9), max_cost=12.0)

    assert rival.fired
    assert error.committed == pytest.approx(8.0)
    assert platform.of("confirm") == []
    assert committed_on(platform) == pytest.approx(8.0)


def test_the_ledger_keeps_what_this_call_confirmed_when_the_listing_shows_old_statuses() -> (
    None
):
    """A listing that still shows a confirmed quote as quoted cannot free its room under the cap.

    Round 0 confirms 4 and one ligand has no pose. The listing shows every
    execution as quoted, so what it derives is 0, but the call itself confirmed
    4, so the gap round (a quote of 1) does not fit a cap of 4.5.
    """
    platform = FakePlatform()
    platform.verdict = never_scored("L001")

    def stale(rows: list[dict[str, Any]], number: int) -> dict[str, Any]:
        for row in rows:
            row["status"] = "Quoted"
        return {"data": rows, "count": len(rows)}

    platform.list_answer = stale

    error = raises_approval(platform, candidates_of(4), max_cost=4.5)

    assert len(platform.of("confirm")) == 1, "only the first round was confirmed"
    assert error.committed == pytest.approx(4.0)
    assert error.quoted == pytest.approx(1.0)


def test_gap_round_is_requoted_and_cap_checked() -> None:
    """The gap is quoted again as its own round and checked against what is left of the cap."""
    platform = FakePlatform()
    platform.verdict = never_scored("L001")

    error = raises_approval(platform, candidates_of(4), max_cost=4.5)

    assert [c.approve_amount for c in platform.of("create")] == [-1, -1]
    assert len(platform.of("confirm")) == 1, "only the first round was confirmed"
    assert error.committed == pytest.approx(4.0)
    assert error.quoted == pytest.approx(1.0)
    outcome = error.outcome
    assert statuses_of(outcome) == ["scored", "skipped", "scored", "scored"]
    assert outcome.committed_cost == pytest.approx(4.0)
    assert_stage_adds_up(outcome)


def test_a_gap_round_under_a_cap_that_admits_one_shard_docks_the_first_ligands_of_the_gap() -> (
    None
):
    """The gap keeps the order of the candidates between rounds: when the cap fits one shard it is the first one."""
    platform = FakePlatform()

    def first_four_only_in_round_zero(dto: dict[str, Any], ids: list[str]) -> Verdict:
        in_round_zero = ":r0-s" in str(dto["name"])
        return Verdict(scored=[x for x in ids if not in_round_zero or x < "L004"])

    platform.verdict = first_four_only_in_round_zero
    # round zero commits 12, then the gap of 8 ligands is quoted in two shards of 4
    # (20 in all, which the cap of 20 allows) and another call spends 4 before the wave
    spend = platform.on_list(
        spend_elsewhere(platform, 4.0),
        when=lambda: len(platform.of("create")) >= 5
        and len(platform.of("confirm")) == 3,
        nth=2,
    )

    outcome = run_dock(platform, candidates_of(12), max_cost=20.0)

    assert spend.fired
    first, second = (creates_with_index(platform, f"r1-s{n}")[0] for n in (0, 1))
    assert first.ligands == ("L004", "L005", "L006", "L007")
    assert second.ligands == ("L008", "L009", "L010", "L011")
    assert platform.confirms_of(platform.exec_id("r1-s0")) == 1
    assert platform.statuses()[platform.exec_id("r1-s1")] == "Cancelled"
    assert statuses_of(outcome) == ["scored"] * 8 + ["skipped"] * 4
    assert_stage_adds_up(outcome)


def test_ligands_that_failed_with_no_result_are_planned_after_the_others() -> None:
    """In a gap round the ligands whose shard failed outright come last, so a cap that runs out spares the others."""
    platform = FakePlatform()
    platform.verdict = verdict_for(
        **{
            "r0-s0": Verdict("Failed", scored=[], reason=FAILURE),
            "r0-s1": Verdict(scored=["L004", "L005", "L007"]),
        }
    )

    outcome = run_dock(platform, candidates_of(8))

    fresh = creates_with_index(platform, "r1-s0")[0]
    after_failure = creates_with_index(platform, "r1-s1")[0]
    assert fresh.ligands == ("L006",), "L006 only lacked a pose"
    assert after_failure.ligands == ("L000", "L001", "L002", "L003")
    assert statuses_of(outcome) == ["scored"] * 8


def test_zero_pose_failed_shard_is_halved_then_stops() -> None:
    """A shard that fails with no pose at all is docked again at half the size; failing again stops the call."""
    platform = FakePlatform()
    platform.verdict = lambda dto, ids: Verdict("Failed", scored=[], reason=FAILURE)

    with pytest.raises(StageError) as info:
        run_dock(platform, candidates_of(8), settings=DockingSettings(shard_size=8))

    sizes = [len(c.ligands) for c in platform.of("create")]
    assert sizes[0] == 8
    assert sorted(sizes[1:]) == [4, 4], "the second try is at half the size"
    message = info.value.user_message
    assert "the node ran out of memory" in message
    assert platform.exec_id("r0-s0") in message
    assert platform.exec_id("r1-s0") in message


def test_zero_pose_failure_of_a_started_cancelled_shard_counts_too() -> None:
    """A shard cancelled after it started, with no pose, is a whole-run failure like a failed one."""
    platform = FakePlatform()
    platform.verdict = lambda dto, ids: Verdict("Cancelled", scored=[])

    with pytest.raises(StageError):
        run_dock(platform, candidates_of(8), settings=DockingSettings(shard_size=8))

    assert [len(c.ligands) for c in platform.of("create")][:2] == [8, 4]


def test_a_failed_part_is_docked_again_at_half_its_own_size() -> None:
    """A shard the platform made this call split is retried at half the part's size, not half the setting."""
    platform = FakePlatform(max_create_ligands=8)
    platform.verdict = verdict_for(
        **{"r0-s0-0": Verdict("Failed", scored=[], reason=FAILURE)}
    )

    outcome = run_dock(
        platform,
        candidates_of(32),
        settings=DockingSettings(shard_size=16),
        max_cost=100.0,
    )

    retried = [
        len(call.ligands) for call in platform.of("create") if "r1-" in call.name
    ]
    assert retried == [4, 4], "half of the eight that failed, not half of sixteen"
    assert statuses_of(outcome) == ["scored"] * 32


def test_a_failed_shard_smaller_than_the_setting_is_still_halved() -> None:
    """With a shard size above the number of candidates, the retry halves what really failed."""
    platform = FakePlatform()
    platform.verdict = lambda dto, ids: (
        Verdict("Failed", scored=[], reason=FAILURE) if len(ids) == 12 else Verdict()
    )

    outcome = run_dock(
        platform,
        candidates_of(12),
        settings=DockingSettings(shard_size=500),
        max_cost=100.0,
    )

    assert [len(call.ligands) for call in platform.of("create")] == [12, 6, 6]
    assert statuses_of(outcome) == ["scored"] * 12


@pytest.mark.parametrize(
    ("failed", "retried"),
    [
        (1, [1]),
        (3, [3]),
        (4, [4]),
        (5, [3, 2]),
        (7, [4, 3]),
        (8, [4, 4]),
        (9, [3, 3, 3]),
        (10, [5, 5]),
        (13, [5, 4, 4]),
    ],
)
def test_a_failed_shard_is_docked_again_at_half_its_size_and_not_below_the_smallest(
    failed: int, retried: list[int]
) -> None:
    """Half of what failed, rounded down, but never below the smallest shard size: a shard of that size or less is docked again as it was."""
    platform = FakePlatform()
    platform.verdict = verdict_for(
        **{"r0-s0": Verdict("Failed", scored=[], reason=FAILURE)}
    )

    outcome = run_dock(
        platform,
        candidates_of(failed),
        settings=DockingSettings(shard_size=500),
        max_cost=100.0,
    )

    sizes = [len(call.ligands) for call in platform.of("create")]
    assert sizes[0] == failed
    assert sorted(sizes[1:], reverse=True) == retried, (
        "the shards of a round are created in parallel, so only their sizes count"
    )
    assert statuses_of(outcome) == ["scored"] * failed


def test_a_shard_that_fails_twice_at_the_smallest_size_stops_without_claiming_a_smaller_shard() -> (
    None
):
    """At the smallest shard size the retry is the same size, so the stop says only that it failed before."""
    platform = FakePlatform()
    platform.verdict = lambda dto, ids: Verdict("Failed", scored=[], reason=FAILURE)

    with pytest.raises(StageError) as info:
        run_dock(platform, candidates_of(4), settings=DockingSettings(shard_size=4))

    assert [len(call.ligands) for call in platform.of("create")] == [4, 4]
    assert "smaller shard" not in info.value.user_message
    assert "had already failed this way" in info.value.user_message


def test_a_lone_ligand_that_fails_twice_with_no_result_stops_and_names_both_executions() -> (
    None
):
    """The stop names every execution that failed the ligands, also when only one ligand is concerned."""
    platform = FakePlatform()
    platform.verdict = lambda dto, ids: Verdict("Failed", scored=[], reason=FAILURE)

    with pytest.raises(StageError) as info:
        run_dock(platform, candidates_of(1), settings=DockingSettings(shard_size=4))

    first, second = (call.execution_id for call in platform.of("create"))
    assert f"Executions: {first}, {second}." in info.value.user_message


def test_zero_pose_failure_never_halves_below_the_smallest_shard() -> None:
    """Half of 7 is 3, but the second try plans shards of 4: two shards, not three."""
    platform = FakePlatform()
    platform.verdict = lambda dto, ids: Verdict("Failed", scored=[], reason=FAILURE)

    with pytest.raises(StageError):
        run_dock(platform, candidates_of(7), settings=DockingSettings(shard_size=7))

    sizes = [len(c.ligands) for c in platform.of("create")]
    assert sizes[0] == 7
    assert sorted(sizes[1:]) == [3, 4], "two shards from a size of 4"


def test_a_candidate_table_with_no_rows_gives_an_empty_outcome() -> None:
    """Filtering every candidate away docks nothing and returns an empty outcome, not a pandas error."""
    platform = FakePlatform()

    outcome = run_dock(platform, candidates_of(3).iloc[0:0])

    assert statuses_of(outcome) == []
    assert len(outcome.dropped) == 0
    assert outcome.free_docked == 0
    assert outcome.committed_cost == 0.0
    assert not outcome.has_gaps
    assert platform.of("create") == [] and platform.of("confirm") == []
    stage = outcome.stages[0]
    assert (stage.n_in, stage.n_out, stage.n_failed, stage.n_skipped) == (0, 0, 0, 0)


def test_a_candidate_table_of_rows_without_a_ligand_id_gives_an_empty_outcome() -> None:
    """A table whose rows all lack a ligand id docks nothing: the masks stay boolean."""
    platform = FakePlatform()
    candidates = candidates_of(3).copy()
    candidates["ligand_id"] = ""

    outcome = run_dock(platform, candidates)

    assert statuses_of(outcome) == ["skipped"] * 3
    assert platform.of("create") == []
    assert outcome.free_docked == 0
    assert outcome.stages[0].n_in == 0
    assert len(outcome.dropped) == 0, (
        "a candidate with no ligand id is not dropped here"
    )


# -- create-time rejection: isolate, quarantine, continue --------------------------------

ISOLATING = DockingSettings(shard_size=8, max_rejected_fraction=0.2)
REJECTED = "dock_preflight_rejected"


def confirmed_ligands(platform: FakePlatform) -> set[str]:
    """Return every ligand of every execution that received a confirm."""
    return {
        ligand
        for call in platform.of("confirm")
        for ligand in platform.ligands_of(platform.dtos[call.execution_id])
    }


def stored_rejections(platform: FakePlatform) -> list[dict[str, Any]]:
    """Return the executions that the tool's input checks rejected."""
    return [dto for dto in platform.dtos.values() if dto["status"] == "Failed"]


def create_positions(platform: FakePlatform) -> list[str]:
    """Return the position (such as ``r0-s0-01``) of every create, in order."""
    return [parse_execution_name(call.name)[2] for call in platform.of("create")]


def test_create_time_rejection_isolates_the_offender_and_docks_the_rest() -> None:
    """One bad ligand in a shard of eight: the other seven are quoted, confirmed and scored, the offender is failed."""
    platform = FakePlatform(rejections={"L003": UNSUPPORTED_ELEMENT})

    outcome = run_dock(platform, candidates_of(8), settings=ISOLATING)

    assert statuses_of(outcome) == ["scored"] * 3 + ["failed"] + ["scored"] * 4
    assert outcome.table.loc[3, "dock_reason"] == REJECTED
    assert outcome.table["dock_reason"].drop(3).isna().all()
    assert outcome.table["pose_score"].drop(3).tolist() == [
        score_of(f"L{i:03d}") for i in (0, 1, 2, 4, 5, 6, 7)
    ]
    assert pd.isna(outcome.table.loc[3, "pose_score"])
    assert confirmed_ligands(platform) == {f"L{i:03d}" for i in range(8)} - {"L003"}
    assert len(platform.of("confirm")) == 3
    assert len(stored_rejections(platform)) == 4, (
        "the shard and the halves that held L003"
    )
    assert all(call.approve_amount == -1 for call in platform.of("create"))
    assert outcome.committed_cost == pytest.approx(7.0), (
        "a rejected create costs nothing"
    )
    stage = outcome.stages[0]
    assert (stage.n_in, stage.n_out, stage.n_failed, stage.n_skipped) == (8, 7, 1, 0)
    assert stage.reasons == {REJECTED: 1}
    assert "isolation_creates:6" in stage.notes
    assert "rejected_check:ligand_pdbqt_unsupported_elements=1" in stage.notes
    assert len(outcome.dropped) == 1
    assert outcome.dropped.iloc[0]["reason"] == REJECTED
    assert "ligand_pdbqt_unsupported_elements" in outcome.dropped.iloc[0]["detail"]
    assert outcome.has_gaps
    assert_stage_adds_up(outcome)


def test_single_ligand_rejection_is_quarantined() -> None:
    """A lone ligand that the tool rejects is set aside with its check names, and nothing is created for it again."""
    platform = FakePlatform(rejections={"L000": UNSUPPORTED_ELEMENT})

    outcome = run_dock(
        platform,
        candidates_of(1),
        settings=DockingSettings(shard_size=4, max_rejected_fraction=1.0),
    )

    assert len(platform.of("create")) == 1
    assert platform.of("confirm") == []
    assert statuses_of(outcome) == ["failed"]
    assert outcome.table.loc[0, "dock_reason"] == REJECTED
    assert outcome.stages[0].reasons == {REJECTED: 1}
    assert "ligand_pdbqt_unsupported_elements" in outcome.dropped.iloc[0]["detail"]
    assert_stage_adds_up(outcome)


def test_a_pair_with_one_offender_is_split_into_two_single_creates() -> None:
    """A shard of two is split into its two ligands, and only the offender is set aside."""
    platform = FakePlatform(rejections={"L001": UNSUPPORTED_ELEMENT})

    outcome = run_dock(
        platform,
        candidates_of(2),
        settings=DockingSettings(shard_size=4, max_rejected_fraction=0.5),
    )

    assert create_positions(platform) == ["r0-s0", "r0-s0-0", "r0-s0-1"]
    assert statuses_of(outcome) == ["scored", "failed"]
    assert confirmed_ligands(platform) == {"L000"}


def test_rejection_not_specific_to_ligands_stops_without_bisecting() -> None:
    """A pocket that cannot be resolved is the request's fault: the call stops at once, with no further create and no spend."""
    platform = FakePlatform(reject_all=RESOLVE_POCKET)

    with pytest.raises(StageError) as info:
        run_dock(platform, candidates_of(8), settings=ISOLATING)

    message = info.value.user_message
    assert "not specific to single ligands" in message
    assert "Input Entity Resolution (input_entity_resolution)" in message
    assert "Failed to resolve pocket" in message
    assert "The rejected request was never quoted, so it cost nothing" in message
    assert platform.of("create")[0].execution_id in message
    assert len(platform.of("create")) == 1, "nothing was split"
    assert platform.of("confirm") == []


@pytest.mark.parametrize(
    "action",
    [
        "reject",
        "reject_pocket",
        "reject_without_message",
        "reject_junk",
        "reject_unnamed",
        "reject_mixed",
    ],
)
def test_anything_not_known_to_be_about_ligands_stops_the_call(action: str) -> None:
    """An unknown check, a resolution problem that is not about a ligand, a rejection with no readable problem, or one problem of two that is not about a ligand: the call stops with no further create."""
    platform = FakePlatform()
    platform.create_script[:] = [action]

    with pytest.raises(StageError) as info:
        run_dock(platform, candidates_of(8), settings=ISOLATING)

    assert "not specific to single ligands" in info.value.user_message
    assert len(platform.of("create")) == 1
    assert platform.of("confirm") == []


def test_unknown_check_name_stops_with_the_validation_text() -> None:
    """A check the SDK does not know is treated as a fault of the request: the call stops, naming the execution and the check."""
    platform = FakePlatform()
    platform.create_script[:] = ["reject"]

    with pytest.raises(StageError) as info:
        run_dock(platform, candidates_of(4))

    message = info.value.user_message
    assert platform.of("create")[0].execution_id in message
    assert "Valid SMILES (valid_smiles)" in message
    assert "The rejected request was never quoted, so it cost nothing" in message
    assert len(platform.of("create")) == 1
    assert platform.of("confirm") == []


def test_input_entity_resolution_for_a_ligand_is_isolated_not_fatal() -> None:
    """The resolution check counts as about a ligand when its message says a ligand could not be resolved."""
    platform = FakePlatform(
        rejections={
            "L002": ("input_entity_resolution", "Failed to resolve ligand L002.")
        }
    )

    outcome = run_dock(platform, candidates_of(8), settings=ISOLATING)

    assert statuses_of(outcome)[2] == "failed"
    assert statuses_of(outcome).count("scored") == 7
    assert "rejected_check:input_entity_resolution=1" in outcome.stages[0].notes


def test_a_ligand_blocked_only_when_it_is_alone_is_set_aside_in_a_gap_round() -> None:
    """A ligand the tool skips in a batch and rejects when the request holds it alone is quarantined, not a stop."""
    platform = FakePlatform(soft_rejections={"L000": LIGAND_DISCONNECTED})
    settings = DockingSettings(
        shard_size=8, max_gap_rounds=1, max_rejected_fraction=0.2
    )

    outcome = run_dock(platform, candidates_of(8), settings=settings)

    assert statuses_of(outcome) == ["failed"] + ["scored"] * 7
    assert outcome.table.loc[0, "dock_reason"] == REJECTED
    assert "ligand_disconnected" in outcome.dropped.iloc[0]["detail"]
    assert outcome.committed_cost == pytest.approx(8.0), "the first round, paid once"
    assert "rejected_check:ligand_disconnected=1" in outcome.stages[0].notes
    assert_stage_adds_up(outcome)


def test_a_ligand_blocked_only_when_it_is_alone_is_not_docked_again_on_a_resume() -> (
    None
):
    """The gap round's rejection is stored, so a call made again adds no create and reports the same thing."""
    platform = FakePlatform(soft_rejections={"L000": LIGAND_DISCONNECTED})
    settings = DockingSettings(
        shard_size=8, max_gap_rounds=1, max_rejected_fraction=0.2
    )
    first = run_dock(platform, candidates_of(8), settings=settings)
    creates = len(platform.of("create"))

    again = run_dock(platform, candidates_of(8), settings=settings)

    assert len(platform.of("create")) == creates
    pd.testing.assert_frame_equal(first.table, again.table)
    assert again.committed_cost == pytest.approx(first.committed_cost)


def test_bisection_that_ends_on_a_ligand_blocked_alone_sets_it_aside() -> None:
    """A shard split for one offender reaches a ligand the tool blocks only alone: both are set aside and the rest are docked."""
    platform = FakePlatform(
        rejections={"L001": UNSUPPORTED_ELEMENT},
        soft_rejections={"L000": LIGAND_DISCONNECTED},
    )
    settings = DockingSettings(shard_size=8, max_rejected_fraction=0.3)

    outcome = run_dock(platform, candidates_of(8), settings=settings)

    assert statuses_of(outcome) == ["failed", "failed"] + ["scored"] * 6
    assert {
        note for note in outcome.stages[0].notes if note.startswith("rejected_check:")
    } == {
        "rejected_check:ligand_disconnected=1",
        "rejected_check:ligand_pdbqt_unsupported_elements=1",
    }
    assert_stage_adds_up(outcome)


@pytest.mark.parametrize(
    "problem", [FILE_DOWNLOAD_LIGAND, UNSAFE_PATH_LIGAND], ids=["download", "path"]
)
def test_a_file_problem_that_names_a_ligand_is_isolated_not_fatal(
    problem: tuple[str, str],
) -> None:
    """The file checks are made for every input, so one that names a ligand is isolated like any other ligand problem."""
    platform = FakePlatform(rejections={"L002": problem})

    outcome = run_dock(platform, candidates_of(8), settings=ISOLATING)

    assert statuses_of(outcome)[2] == "failed"
    assert statuses_of(outcome).count("scored") == 7
    assert f"rejected_check:{problem[0]}=1" in outcome.stages[0].notes


@pytest.mark.parametrize(
    "problem",
    [FILE_DOWNLOAD_PROTEIN, UNSAFE_PATH_REFERENCE],
    ids=["download", "path"],
)
def test_a_file_problem_that_names_no_ligand_stops_the_call(
    problem: tuple[str, str],
) -> None:
    """The same checks about the protein or the reference are a fault of the request: the call stops without splitting."""
    platform = FakePlatform(reject_all=problem)

    with pytest.raises(StageError) as info:
        run_dock(platform, candidates_of(8), settings=ISOLATING)

    assert "not specific to single ligands" in info.value.user_message
    assert len(platform.of("create")) == 1
    assert platform.of("confirm") == []


_RESOLVE_L003 = (
    "input_entity_resolution",
    "Failed to resolve ligand L003: the platform did not answer.",
)


def test_a_stored_lookup_failure_is_tried_again_by_a_later_call() -> None:
    """A ligand the platform could not look up is docked by the next call, once the lookup answers."""
    platform = FakePlatform(rejections={"L003": _RESOLVE_L003})
    first = run_dock(platform, candidates_of(8), settings=ISOLATING)
    assert statuses_of(first)[3] == "failed"
    assert first.committed_cost == pytest.approx(7.0)

    platform.rejections.clear()
    again = run_dock(platform, candidates_of(8), settings=ISOLATING)

    assert statuses_of(again) == ["scored"] * 8
    assert again.committed_cost == pytest.approx(8.0), "only the one that was left"


def test_a_stored_molecular_rejection_is_not_tried_again_by_a_later_call() -> None:
    """A check of the molecule itself gives the same answer every time, so the stored rejection stands."""
    platform = FakePlatform(rejections={"L003": UNSUPPORTED_ELEMENT})
    run_dock(platform, candidates_of(8), settings=ISOLATING)
    creates = len(platform.of("create"))

    platform.rejections.clear()
    again = run_dock(platform, candidates_of(8), settings=ISOLATING)

    assert len(platform.of("create")) == creates, "nothing was created again"
    assert statuses_of(again)[3] == "failed"


def test_a_stored_rejection_of_a_lookup_and_a_molecule_is_not_tried_again() -> None:
    """One problem that cannot clear is enough to keep the stored rejection: the shard is not created again."""
    platform = FakePlatform(
        rejections={"L003": _RESOLVE_L003, "L005": UNSUPPORTED_ELEMENT}
    )
    run_dock(
        platform,
        candidates_of(8),
        settings=DockingSettings(shard_size=8, max_rejected_fraction=0.3),
    )
    rejected_shards = {
        parse_execution_name(call.name)[2]
        for call in platform.of("create")
        if len(call.ligands) > 1
    }
    assert "r0-s0" in rejected_shards

    platform.rejections.clear()
    creates = len(platform.of("create"))
    run_dock(
        platform,
        candidates_of(8),
        settings=DockingSettings(shard_size=8, max_rejected_fraction=0.3),
    )

    created_again = [
        parse_execution_name(call.name)[2] for call in platform.of("create")[creates:]
    ]
    assert "r0-s0" not in created_again, "the shard held a molecular rejection too"


def _stored_failure(index: str, digest: str, reason: Any) -> pd.DataFrame:
    """Return the listing of one docking execution that was stored as failed with ``reason``."""
    return pd.DataFrame(
        {
            "step": [EXECUTION_STEP_DOCK],
            "index": [index],
            "hash": [digest],
            "status": ["Failed"],
            "status_reason": [reason],
            "created_at": ["2026-01-01T10:00:00Z"],
            "execution_id": ["exec-1"],
        }
    )


def test_a_lone_ligand_is_sent_again_only_when_every_problem_of_its_rejection_can_clear() -> (
    None
):
    """One problem that cannot clear keeps the stored rejection of a lone ligand, and a shard of several is always replayed."""
    lone = sharded_docking._Shard(
        round=0, base="r0-s0", ligand_ids=["L000"], digest="abc123"
    )
    pair = sharded_docking._Shard(
        round=0, base="r0-s0", ligand_ids=["L000", "L001"], digest="abc123"
    )
    clears = rejection_reason(RESOLVE_LIGAND)
    both = rejection_reason(RESOLVE_LIGAND, UNSUPPORTED_ELEMENT)

    assert (
        sharded_docking._stored_rejection(
            lone, _stored_failure("r0-s0", "abc123", clears)
        )
        is None
    )
    assert (
        sharded_docking._stored_rejection(
            lone, _stored_failure("r0-s0", "abc123", both)
        )
        == both
    )
    assert (
        sharded_docking._stored_rejection(
            pair, _stored_failure("r0-s0", "abc123", clears)
        )
        == clears
    )


_UNREADABLE = "oc1ccoc1"
"""A structure the screen's parse accepts but the ligand class cannot read."""


def test_a_structure_the_ligand_class_cannot_read_is_set_aside_not_fatal() -> None:
    """A structure that no request could carry is left out of the rounds, and the rest are docked."""
    platform = FakePlatform()
    candidates = candidates_of(8)
    candidates.loc[3, "structure_key"] = _UNREADABLE

    outcome = run_dock(platform, candidates, settings=ISOLATING)

    assert statuses_of(outcome) == ["scored"] * 3 + ["failed"] + ["scored"] * 4
    assert outcome.table.loc[3, "dock_reason"] == REJECTED
    assert "ligand_structure_unreadable" in outcome.dropped.iloc[0]["detail"]
    assert "rejected_check:ligand_structure_unreadable=1" in outcome.stages[0].notes
    assert outcome.committed_cost == pytest.approx(7.0)
    assert all("L003" not in call.ligands for call in platform.of("create"))
    assert_stage_adds_up(outcome)


def test_a_call_whose_structures_are_all_unreadable_creates_nothing() -> None:
    """Every candidate unreadable means no round at all, and an outcome that says so."""
    platform = FakePlatform()
    candidates = candidates_of(2)
    candidates["structure_key"] = _UNREADABLE

    outcome = run_dock(platform, candidates, settings=ISOLATING)

    assert statuses_of(outcome) == ["failed"] * 2
    assert platform.of("create") == []
    assert outcome.committed_cost == 0.0
    assert outcome.has_gaps


def test_a_transient_resolution_error_is_absorbed_by_the_split() -> None:
    """A shard rejected once for a ligand that could not be resolved is created again as halves that pass."""
    platform = FakePlatform()
    platform.create_script[:] = ["reject_resolve"]

    outcome = run_dock(platform, candidates_of(8), settings=ISOLATING)

    assert statuses_of(outcome) == ["scored"] * 8
    assert create_positions(platform) == ["r0-s0", "r0-s0-0", "r0-s0-1"]
    assert len(platform.of("confirm")) == 2
    assert outcome.stages[0].n_failed == 0
    assert not outcome.has_gaps


def test_a_flat_reference_pose_is_named_as_a_possible_cause_when_every_create_is_rejected() -> (
    None
):
    """The tool's message is the same for the pose as for a ligand, so the stop says the pose may be the cause."""
    platform = FakePlatform(reject_all=POSE_WITHOUT_3D)
    settings = DockingSettings(shard_size=8, max_rejected_fraction=0.05)

    with pytest.raises(StageError) as info:
        run_dock(platform, candidates_of(32), settings=settings)

    footer = info.value.footer
    assert "constrained_ligand_structure_3d also run on the reference pose" in footer
    assert "look at the reference pose first" in footer
    assert "call again with a new run id" in footer
    assert "max_rejected_fraction" in info.value.user_message
    assert platform.of("confirm") == []


def test_the_isolation_limit_stop_names_the_reference_pose_too() -> None:
    """The stop that reports too many creates to find the ligands gives the same hint."""
    platform = FakePlatform(reject_all=POSE_WITHOUT_3D)
    settings = DockingSettings(
        shard_size=16, max_isolation_creates=6, max_rejected_fraction=1.0
    )

    with pytest.raises(StageError) as info:
        run_dock(platform, candidates_of(16), settings=settings)

    assert "max_isolation_creates" in info.value.user_message
    assert "also run on the reference pose" in info.value.footer
    assert platform.of("confirm") == []


def test_a_stop_for_a_check_only_a_ligand_can_fail_does_not_point_at_the_pose() -> None:
    """The hint belongs to the three checks the pose goes through; a ligand's own check does not get it."""
    platform = FakePlatform(rejections={f"L{i:03d}": LIGAND_EMBED for i in range(32)})
    settings = DockingSettings(shard_size=8, max_rejected_fraction=0.05)

    with pytest.raises(StageError) as info:
        run_dock(platform, candidates_of(32), settings=settings)

    assert "ligand_smiles_embed=" in info.value.user_message
    assert "reference pose" not in info.value.footer


def test_the_advice_names_every_shared_check_that_was_failed_and_only_those() -> None:
    """The helper reads the failed checks of all rejected ligands, in name order."""
    assert _shared_input_advice([]) == ""
    assert _shared_input_advice([("ligand_smiles_embed",)]) == ""
    advice = _shared_input_advice(
        [
            ("ligand_pdbqt_unsupported_elements", "ligand_smiles_embed"),
            ("constrained_ligand_structure_3d",),
        ]
    )
    assert advice.startswith(
        " constrained_ligand_structure_3d, ligand_pdbqt_unsupported_elements also "
        "run on the reference pose"
    )
    assert "ligand_smiles_embed" not in advice


def test_the_checks_the_reference_pose_goes_through_are_per_ligand_checks_without_a_ligand_in_their_message() -> (
    None
):
    """They stay isolated by splitting (a subset of the per-ligand checks) and none of them is one that the message tells apart."""
    assert DOCKING_SHARED_INPUT_CHECKS <= DOCKING_PER_LIGAND_CHECKS
    assert DOCKING_SHARED_INPUT_CHECKS == {
        "ligand_pdbqt_unsupported_elements",
        "ligand_pdbqt_metal_only",
        "constrained_ligand_structure_3d",
    }
    assert not DOCKING_SHARED_INPUT_CHECKS & set(
        sharded_docking._LIGAND_MESSAGE_PREFIXES
    )


def test_isolation_is_bounded() -> None:
    """When every ligand is rejected the call stops after a bounded number of creates, not one per ligand."""
    platform = FakePlatform(
        rejections={f"L{i:03d}": UNSUPPORTED_ELEMENT for i in range(16)}
    )
    settings = DockingSettings(
        shard_size=16, max_isolation_creates=6, max_rejected_fraction=1.0
    )

    with pytest.raises(StageError) as info:
        run_dock(platform, candidates_of(16), settings=settings)

    isolation_creates = len(platform.of("create")) - 1
    assert 0 < isolation_creates <= 6
    message = info.value.user_message
    assert "max_isolation_creates" in message
    assert "nothing has been spent" in message
    assert platform.of("confirm") == []


def test_a_limit_of_zero_creates_allows_no_split_at_all() -> None:
    """With no creates allowed for isolation a rejected shard of several ligands stops the call."""
    platform = FakePlatform(rejections={"L001": UNSUPPORTED_ELEMENT})

    with pytest.raises(StageError, match="max_isolation_creates"):
        run_dock(
            platform,
            candidates_of(8),
            settings=DockingSettings(shard_size=8, max_isolation_creates=0),
        )

    assert len(platform.of("create")) == 1


def test_the_isolation_limit_counts_each_round_on_its_own() -> None:
    """The creates are counted per round: a later round starts again from zero."""
    platform = FakePlatform(rejections={"L003": UNSUPPORTED_ELEMENT})
    platform.verdict = never_scored("L001", "L002", "L005")
    platform.on_list(
        lambda: platform.rejections.update({"L002": UNSUPPORTED_ELEMENT}),
        when=lambda: len(platform.of("confirm")) == 3,
    )
    settings = DockingSettings(
        shard_size=8,
        max_gap_rounds=1,
        max_isolation_creates=6,
        max_rejected_fraction=0.5,
    )

    outcome = run_dock(platform, candidates_of(8), settings=settings)

    second_round = [p for p in create_positions(platform) if p.startswith("r1")]
    assert second_round == ["r1-s0", "r1-s0-0", "r1-s0-00", "r1-s0-01", "r1-s0-1"]
    assert statuses_of(outcome)[3] == "failed"
    assert statuses_of(outcome)[2] == "failed"
    assert "isolation_creates:10" in outcome.stages[0].notes, (
        "six creates in round 0 and four in round 1, each under the limit of six"
    )


_REJECTED_OF_EIGHT = ["L001", "L003", "L006"]


@pytest.mark.parametrize(
    ("fraction", "rejected", "stops"),
    [
        (0.05, _REJECTED_OF_EIGHT[:1], False),
        (0.05, _REJECTED_OF_EIGHT[:2], False),
        (0.05, _REJECTED_OF_EIGHT, True),
        (0.0, _REJECTED_OF_EIGHT[:1], True),
        (0.374, _REJECTED_OF_EIGHT, True),
        (0.375, _REJECTED_OF_EIGHT, False),
        (1.0, _REJECTED_OF_EIGHT, False),
    ],
)
def test_rejected_fraction_above_the_bound_stops(
    fraction: float, rejected: list[str], stops: bool
) -> None:
    """More rejected ligands than the share allows, and than the two that are always allowed, stop the round before anything is confirmed."""
    platform = FakePlatform(rejections=dict.fromkeys(rejected, UNSUPPORTED_ELEMENT))
    settings = DockingSettings(shard_size=8, max_rejected_fraction=fraction)

    if not stops:
        outcome = run_dock(platform, candidates_of(8), settings=settings)
        assert statuses_of(outcome).count("scored") == 8 - len(rejected)
        return
    with pytest.raises(StageError) as info:
        run_dock(platform, candidates_of(8), settings=settings)

    message = info.value.user_message
    assert f"reject {len(rejected)} of the 8 ligands" in message
    assert "max_rejected_fraction" in message
    assert f"ligand_pdbqt_unsupported_elements={len(rejected)}" in message
    assert "Nothing was confirmed and nothing has been spent" in message
    assert platform.of("confirm") == []
    assert set(platform.statuses().values()) <= {"Cancelled", "Failed"}


def test_a_fault_that_hits_the_whole_round_stops_before_every_shard_is_split() -> None:
    """The share is read as soon as a ligand is set aside, so a round that rejects everything stops after a few splits."""
    platform = FakePlatform(
        rejections={f"L{i:03d}": UNSUPPORTED_ELEMENT for i in range(32)}
    )
    settings = DockingSettings(shard_size=8, max_rejected_fraction=0.05)

    with pytest.raises(StageError) as info:
        run_dock(platform, candidates_of(32), settings=settings)

    assert "max_rejected_fraction" in info.value.user_message
    assert len(platform.of("create")) <= 20, (
        "the four shards are not each bisected down to their single ligands"
    )
    assert platform.of("confirm") == []


def test_the_advice_after_a_rejection_stop_is_one_that_works() -> None:
    """The text says to raise the share or use a new run id; removing the ligands under the same run id is in fact refused."""
    platform = FakePlatform(
        rejections=dict.fromkeys(_REJECTED_OF_EIGHT, UNSUPPORTED_ELEMENT)
    )
    candidates = candidates_of(8)
    with pytest.raises(StageError) as info:
        run_dock(platform, candidates, settings=DockingSettings(shard_size=8))

    footer = info.value.footer
    assert "raise max_rejected_fraction" in footer and "same run id" in footer
    assert "new run id" in footer

    outcome = run_dock(
        platform,
        candidates,
        settings=DockingSettings(shard_size=8, max_rejected_fraction=0.5),
    )

    assert statuses_of(outcome).count("scored") == 5
    assert create_positions(platform).count("r0-s0") == 1, (
        "the rejected shard is found by name, not made again"
    )


def test_the_fraction_stop_names_the_ligands_and_what_the_run_has_spent() -> None:
    """A gate in a gap round, after a paid round, says what was spent and which ligands the checks found."""
    platform = FakePlatform(rejections={})
    platform.verdict = never_scored("L001", "L003", "L006")
    platform.on_list(
        lambda: platform.rejections.update(
            dict.fromkeys(_REJECTED_OF_EIGHT, UNSUPPORTED_ELEMENT)
        ),
        when=lambda: len(platform.of("confirm")) == 1,
    )
    settings = DockingSettings(
        shard_size=8, max_gap_rounds=1, max_rejected_fraction=0.2
    )

    with pytest.raises(StageError) as info:
        run_dock(platform, candidates_of(8), settings=settings)

    message = info.value.user_message
    assert "Nothing was spent" not in message
    assert "has committed 8.00" in message, "the first round was paid for"
    assert all(ligand in message for ligand in _REJECTED_OF_EIGHT)


def test_the_fraction_stop_of_a_first_round_still_says_nothing_was_spent() -> None:
    """When no round of the run was paid for, the message says so plainly."""
    platform = FakePlatform(
        rejections=dict.fromkeys(_REJECTED_OF_EIGHT, UNSUPPORTED_ELEMENT)
    )

    with pytest.raises(StageError) as info:
        run_dock(platform, candidates_of(8), settings=DockingSettings(shard_size=8))

    message = info.value.user_message
    assert "nothing has been spent" in message
    assert all(ligand in message for ligand in _REJECTED_OF_EIGHT)
    assert "a new run id pays for every ligand" in info.value.footer
    assert "needs fewer creates still" in info.value.footer
    assert "cheaper" not in info.value.footer, (
        "it saves creates, not money already paid"
    )


def test_the_budget_stop_says_what_the_run_has_spent_and_which_ligands() -> None:
    """The isolation budget stop carries the same two facts as the fraction stop."""
    platform = FakePlatform(
        rejections={f"L{i:03d}": UNSUPPORTED_ELEMENT for i in range(16)}
    )
    settings = DockingSettings(
        shard_size=16, max_isolation_creates=6, max_rejected_fraction=1.0
    )

    with pytest.raises(StageError) as info:
        run_dock(platform, candidates_of(16), settings=settings)

    message = info.value.user_message
    assert "nothing has been spent" in message
    assert "a new run id pays for every ligand" in info.value.footer
    assert "needs fewer creates, and" in info.value.footer
    assert "cheaper" not in info.value.footer, (
        "it saves creates, not money already paid"
    )


def test_the_summary_of_a_stop_names_the_ligands_and_counts_the_checks() -> None:
    """The ligands the bisection found are named in the stop messages, with the count left out beyond five."""
    few = sharded_docking._checks_summary(
        {"L001": ("ligand_smiles_embed",), "L003": ("ligand_smiles_embed",)}
    )
    many = sharded_docking._checks_summary(
        {f"L{i:03d}": ("ligand_pdbqt_metal_only",) for i in range(7)}
    )

    assert few == " (ligands: L001, L003; checks: ligand_smiles_embed=2)"
    assert many.startswith(" (ligands: L000, L001, L002, L003, L004 and 2 more;")
    assert "ligand_pdbqt_metal_only=7" in many
    assert sharded_docking._checks_summary({}) == ""
    assert sharded_docking._checks_summary({"L001": ()}) == "", (
        "a ligand with no readable check names no check to show"
    )


def test_the_isolation_budget_grows_with_the_shards_of_the_round() -> None:
    """Each shard of a round has its own budget: a fault in every shard is not stopped by a limit sized for one."""
    platform = FakePlatform(
        rejections={"L001": UNSUPPORTED_ELEMENT, "L009": UNSUPPORTED_ELEMENT}
    )
    settings = DockingSettings(
        shard_size=8, max_isolation_creates=6, max_rejected_fraction=0.5
    )

    outcome = run_dock(platform, candidates_of(16), settings=settings)

    isolation = len(platform.of("create")) - 2
    assert isolation > 6, "more creates than one shard's budget"
    assert f"isolation_creates:{isolation}" in outcome.stages[0].notes
    assert statuses_of(outcome).count("scored") == 14


def test_the_budget_of_a_round_stops_a_fault_that_hits_every_shard() -> None:
    """Every ligand rejected costs about two creates each, far above the budget of the shards, and stops the call."""
    platform = FakePlatform(
        rejections={f"L{i:03d}": UNSUPPORTED_ELEMENT for i in range(32)}
    )
    settings = DockingSettings(
        shard_size=16, max_isolation_creates=4, max_rejected_fraction=1.0
    )

    with pytest.raises(StageError) as info:
        run_dock(platform, candidates_of(32), settings=settings)

    message = info.value.user_message
    assert "8 creates" in message and "4 for each of its 2 shard(s)" in message
    assert platform.of("confirm") == []


def test_rejected_fraction_is_counted_for_the_round_not_the_run() -> None:
    """Ligands rejected in the first round do not count against a later round's share."""
    platform = FakePlatform(rejections={"L003": UNSUPPORTED_ELEMENT})
    platform.verdict = never_scored("L001", "L002", "L005", "L006")
    settings = DockingSettings(
        shard_size=8, max_gap_rounds=1, max_rejected_fraction=0.2
    )

    outcome = run_dock(platform, candidates_of(8), settings=settings)

    assert statuses_of(outcome)[3] == "failed"
    assert outcome.stages[0].notes[0] == "rounds:2"


def test_rejected_shard_is_rederived_on_resume_without_requote() -> None:
    """A call made again finds the rejected shards by name, splits them the same way and creates nothing."""
    platform = FakePlatform(rejections={"L003": UNSUPPORTED_ELEMENT})
    first = run_dock(platform, candidates_of(8), settings=ISOLATING)
    creates = len(platform.of("create"))
    confirms = len(platform.of("confirm"))

    again = run_dock(platform, candidates_of(8), settings=ISOLATING)

    assert len(platform.of("create")) == creates
    assert len(platform.of("confirm")) == confirms
    pd.testing.assert_frame_equal(first.table, again.table)
    assert again.stages[0].notes == first.stages[0].notes
    assert again.committed_cost == pytest.approx(first.committed_cost)
    assert statuses_of(again).count("failed") == 1


def test_after_a_cap_stop_the_resume_creates_only_the_quotes_again() -> None:
    """When a call stopped on the cap after isolating, the call that follows makes the cancelled quotes again and no rejected shard."""
    platform = FakePlatform(rejections={"L003": UNSUPPORTED_ELEMENT})
    with pytest.raises(ApprovalError) as stopped:
        run_dock(platform, candidates_of(8), settings=ISOLATING, max_cost=6.0)
    assert stopped.value.quoted == pytest.approx(7.0), "the gate sums every sub-shard"
    first_creates = create_positions(platform)
    assert len(first_creates) == 7

    outcome = run_dock(platform, candidates_of(8), settings=ISOLATING)

    later = create_positions(platform)[len(first_creates) :]
    assert sorted(later) == ["r0-s0-00", "r0-s0-010", "r0-s0-1"]
    assert len(stored_rejections(platform)) == 4, "no rejected shard was created again"
    assert statuses_of(outcome).count("scored") == 7


def test_a_rejection_that_was_not_about_ligands_is_created_again_on_resume() -> None:
    """A stored rejection of the request itself is not trusted: once its cause is gone, the same call goes through."""
    platform = FakePlatform(reject_all=RESOLVE_POCKET)
    with pytest.raises(StageError):
        run_dock(platform, candidates_of(4))

    platform.reject_all = None
    outcome = run_dock(platform, candidates_of(4))

    assert statuses_of(outcome) == ["scored"] * 4
    assert create_positions(platform) == ["r0-s0", "r0-s0"]


def test_a_stored_rejection_under_other_inputs_is_not_this_shards() -> None:
    """A rejection stored at the same position with another hash is not read as this shard's own."""
    platform = FakePlatform()
    with pytest.raises(ApprovalError):
        run_dock(platform, candidates_of(4), max_cost=0.5)
    other = execution_name(
        platform.run_id, EXECUTION_STEP_DOCK, "r0-s0", {"ligands": "other"}
    )
    platform.store(
        other,
        ["L000", "L001"],
        status="Failed",
        reason=rejection_reason(UNSUPPORTED_ELEMENT),
    )

    outcome = run_dock(platform, candidates_of(4))

    assert statuses_of(outcome) == ["scored"] * 4
    assert create_positions(platform)[1:] == ["r0-s0"], (
        "created as one shard, not split"
    )


def test_quarantined_ligand_is_not_redocked_in_gap_rounds() -> None:
    """A ligand the tool rejects would be rejected again, so a gap round never includes it."""
    platform = FakePlatform(rejections={"L003": UNSUPPORTED_ELEMENT})
    platform.verdict = never_scored("L005")
    settings = DockingSettings(
        shard_size=8, max_gap_rounds=2, max_rejected_fraction=0.2
    )

    outcome = run_dock(platform, candidates_of(8), settings=settings)

    later = [c for c in platform.of("create") if ":r1-s" in str(c.name)]
    assert [c.ligands for c in later] == [("L005",)]
    assert all("L003" not in c.ligands for c in later)
    assert statuses_of(outcome)[3] == "failed"
    assert outcome.table.loc[3, "dock_reason"] == REJECTED
    assert outcome.table.loc[5, "dock_reason"] == "no_pose"


def test_sub_shard_names_carry_the_binary_suffix_and_a_distinct_hash() -> None:
    """The halves are named with a 0 or 1 added per split, and the hash follows each half's own ligands."""
    platform = FakePlatform(rejections={"L003": UNSUPPORTED_ELEMENT})

    run_dock(platform, candidates_of(8), settings=ISOLATING)

    names = [parse_execution_name(call.name) for call in platform.of("create")]
    assert [n[2] for n in names] == [
        "r0-s0",
        "r0-s0-0",
        "r0-s0-00",
        "r0-s0-01",
        "r0-s0-010",
        "r0-s0-011",
        "r0-s0-1",
    ]
    hashes = [n[3] for n in names]
    assert len(set(hashes)) == len(hashes), "every half has its own hash"
    assert all(len(h) == 6 and set(h) <= set("0123456789abcdef") for h in hashes)
    assert len({c.ligands for c in platform.of("create")}) == 7


def test_the_hash_of_a_half_does_not_depend_on_the_order_of_its_ligands() -> None:
    """A half's hash covers its sorted ligand ids: the same ligands in another order give the same name."""
    first = FakePlatform(rejections={"L003": UNSUPPORTED_ELEMENT})
    second = FakePlatform(rejections={"L003": UNSUPPORTED_ELEMENT})
    table = candidates_of(8)

    run_dock(first, table, settings=ISOLATING)
    run_dock(second, table.iloc[[1, 0, 3, 2, 5, 4, 7, 6]], settings=ISOLATING)

    def hash_by_ligands(platform: FakePlatform) -> dict[frozenset[str], str]:
        return {
            frozenset(c.ligands): parse_execution_name(c.name)[3]
            for c in platform.of("create")
        }

    in_order = hash_by_ligands(first)
    shuffled = hash_by_ligands(second)
    assert len(in_order) == 7
    assert in_order == shuffled


def test_isolation_quotes_use_minus_one_and_the_gate_covers_all_sub_shards() -> None:
    """Every create of the isolation asks for a quote, and the total of every parked sub-shard is checked against the cap before any confirm."""
    platform = FakePlatform(rejections={"L003": UNSUPPORTED_ELEMENT})

    with pytest.raises(ApprovalError) as stopped:
        run_dock(platform, candidates_of(8), settings=ISOLATING, max_cost=6.99)

    assert stopped.value.quoted == pytest.approx(7.0)
    assert platform.of("confirm") == []
    assert len(platform.of("create")) == 7
    assert {c.approve_amount for c in platform.of("create")} == {-1}

    exact = FakePlatform(rejections={"L003": UNSUPPORTED_ELEMENT})
    outcome = run_dock(exact, candidates_of(8), settings=ISOLATING, max_cost=7.0)
    assert statuses_of(outcome).count("scored") == 7
    assert {c.approve_amount for c in exact.of("create")} == {-1}


def test_an_unquoted_execution_the_tool_rejects_while_the_call_waits_for_it_is_isolated() -> (
    None
):
    """A landed create with no quote yet that the tool's checks then reject is bisected like a rejected create."""
    platform = FakePlatform(rejections={"L003": UNSUPPORTED_ELEMENT})
    platform.create_script[:] = ["landed_504_checking"]

    outcome = run_dock(platform, candidates_of(8), settings=ISOLATING)

    assert statuses_of(outcome) == ["scored"] * 3 + ["failed"] + ["scored"] * 4
    assert outcome.table.loc[3, "dock_reason"] == REJECTED
    assert confirmed_ligands(platform) == {f"L{i:03d}" for i in range(8)} - {"L003"}
    assert outcome.committed_cost == pytest.approx(7.0), (
        "a rejected execution costs nothing"
    )


def test_the_listing_of_the_call_reaches_the_read_of_an_execution_found_after_its_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What the wait finds is read with the listing, so the halves an earlier call made can be adopted."""
    seen: list[int] = []
    read = sharded_docking._Driver._read_created

    def spy(self: Any, shard: Any, rows: Any) -> Any:
        seen.append(len(rows))
        return read(self, shard, rows)

    monkeypatch.setattr(sharded_docking._Driver, "_read_created", spy)
    platform = FakePlatform(rejections={"L003": UNSUPPORTED_ELEMENT})
    platform.create_script[:] = ["landed_504_checking"]

    run_dock(platform, candidates_of(8), settings=ISOLATING)

    assert any(seen), "the wait hands over the listing it found the execution in"


def test_a_create_that_landed_as_a_rejection_is_isolated_too() -> None:
    """A create that raised an error but landed as a rejection is found by listing and isolated like any other."""
    platform = FakePlatform(rejections={"L003": UNSUPPORTED_ELEMENT})
    platform.create_script[:] = ["reject_landed"]

    outcome = run_dock(platform, candidates_of(8), settings=ISOLATING)

    assert statuses_of(outcome)[3] == "failed"
    assert statuses_of(outcome).count("scored") == 7


def test_stage_invariant_holds_with_quarantined_ligands() -> None:
    """Rejected, unscored and scored ligands all add up, with several rejections, a gap round and a repeated ligand id."""
    platform = FakePlatform(
        rejections={
            "L001": UNSUPPORTED_ELEMENT,
            "L006": ("ligand_smiles_embed", "could not be embedded"),
            "L010": ("ligand_pdbqt_metal_only", "an ion"),
        }
    )
    platform.verdict = never_scored("L004")
    table = candidates_of(12)
    table.loc[12] = table.loc[1].copy()
    settings = DockingSettings(
        shard_size=8, max_gap_rounds=1, max_rejected_fraction=0.5
    )

    outcome = run_dock(platform, table, settings=settings)

    assert_stage_adds_up(outcome)
    stage = outcome.stages[0]
    assert stage.reasons == {"no_pose": 1, REJECTED: 4}, (
        "the repeated id is counted on both rows"
    )
    assert stage.n_in == 13 and stage.n_out == 8
    assert {n for n in stage.notes if n.startswith("rejected_check:")} == {
        "rejected_check:ligand_pdbqt_metal_only=1",
        "rejected_check:ligand_pdbqt_unsupported_elements=2",
        "rejected_check:ligand_smiles_embed=1",
    }
    assert (
        outcome.table.loc[outcome.table["ligand_id"] == "L001", "dock_reason"]
        .eq(REJECTED)
        .all()
    )
    assert len(outcome.dropped) == 5
    details = " ".join(outcome.dropped["detail"])
    assert "ligand_smiles_embed" in details and "ligand_pdbqt_metal_only" in details


def test_the_result_read_leaves_out_the_executions_that_were_never_quoted() -> None:
    """A create-time rejection can hold no pose, so its id is left out of the filter the read sends."""
    platform = FakePlatform(rejections={"L003": UNSUPPORTED_ELEMENT})

    run_dock(platform, candidates_of(8), settings=ISOLATING)

    rejected = {dto["executionId"] for dto in stored_rejections(platform)}
    assert len(rejected) == 4, "the shard and the halves that held the ligand"
    asked = {
        job
        for call in platform.results.calls
        for job in call["filter"].get("compute_job_id", {}).get("in", [])
    }
    assert asked, "the read names the executions it wants"
    assert not asked & rejected
    assert asked <= {
        dto["executionId"]
        for dto in platform.dtos.values()
        if dto["executionId"] not in rejected
    }


def test_rejected_rows_without_a_quote_add_nothing_to_the_committed_cost() -> None:
    """The ledger counts only quotes that were confirmed: rejected executions have none."""
    platform = FakePlatform(
        rejections={"L000": UNSUPPORTED_ELEMENT, "L007": UNSUPPORTED_ELEMENT}
    )

    outcome = run_dock(
        platform,
        candidates_of(8),
        settings=DockingSettings(shard_size=8, max_rejected_fraction=0.5),
    )

    assert outcome.committed_cost == pytest.approx(6.0)
    rows = list_run_executions(
        platform.client, run_id=platform.run_id, project_id=platform.project_id
    )
    assert CostLedger.from_executions(rows, 100.0).committed == pytest.approx(6.0)
    assert len(outcome.executions) == len(platform.dtos)


def test_leaving_the_rejected_ligands_out_keeps_the_same_run_id_usable() -> None:
    """Nothing was quoted before a rejection stop, so a shorter candidate list is planned afresh under the same run id."""
    platform = FakePlatform(
        rejections=dict.fromkeys(_REJECTED_OF_EIGHT, UNSUPPORTED_ELEMENT)
    )
    candidates = candidates_of(8)
    with pytest.raises(StageError):
        run_dock(platform, candidates, settings=DockingSettings(shard_size=8))

    kept = candidates[~candidates["ligand_id"].isin(_REJECTED_OF_EIGHT)]
    outcome = run_dock(platform, kept, settings=DockingSettings(shard_size=8))

    assert statuses_of(outcome) == ["scored"] * 5
    assert outcome.committed_cost == pytest.approx(5.0), "only the five that are left"


def test_a_shorter_candidate_list_is_docked_after_a_rejection_of_the_request() -> None:
    """A create the checks rejected is paid for by no one, so dropping a ligand and calling again under the same run id docks the rest."""
    platform = FakePlatform()
    platform.create_script[:] = ["reject"]

    with pytest.raises(StageError) as info:
        run_dock(platform, candidates_of(8), settings=DockingSettings(shard_size=4))
    assert "same run id" in info.value.footer

    shorter = candidates_of(8).iloc[1:]
    outcome = run_dock(platform, shorter, settings=DockingSettings(shard_size=4))

    assert statuses_of(outcome) == ["scored"] * 7
    assert outcome.committed_cost == pytest.approx(7.0)


def test_each_ligand_is_sent_with_its_own_structure_in_every_shard_and_round() -> None:
    """Every create pairs a ligand id with the structure of that candidate: in shards, in split parts and in gap rounds."""
    platform = FakePlatform(max_create_ligands=8)
    platform.verdict = never_scored("L003", "L012")
    candidates = candidates_of(20)
    wanted = dict(
        zip(candidates["ligand_id"], candidates["structure_key"], strict=True)
    )
    assert len(set(wanted.values())) == 20, "each candidate has a structure of its own"

    run_dock(platform, candidates, settings=DockingSettings(shard_size=16))

    creates = platform.of("create")
    sent = [pair for call in creates for pair in call.pairs]
    assert all(wanted[ligand] == structure for ligand, structure in sent)
    assert {ligand for ligand, _ in sent} == set(wanted)
    assert creates_with_index(platform, "r0-s0-0"), "a shard was split"
    gap = [call for call in creates if ":r1-s" in str(call.name)]
    assert [sorted(call.pairs) for call in gap] == [
        [("L003", wanted["L003"]), ("L012", wanted["L012"])]
    ], "the gap round sends the same pairs again"


_TAUTOMERS = ["O=C1CCCCC1", "OC1=CCCCC1", "CC(C)=O", "C=C(C)O"]
"""Structures that differ from the alcohols of ``candidates_of`` and survive the ligand's own parsing."""


def test_the_structure_key_is_what_is_sent_when_it_differs_from_the_smiles_column() -> (
    None
):
    """The normalised structure is docked: what the smiles column holds for a candidate is not what goes out."""
    platform = FakePlatform()
    frame = candidates_of(4)
    frame["smiles"] = _TAUTOMERS
    assert (frame["smiles"] != frame["structure_key"]).all()

    run_dock(platform, frame)

    sent = dict(pair for call in platform.of("create") for pair in call.pairs)
    assert sent == dict(zip(frame["ligand_id"], frame["structure_key"], strict=True))


def test_the_smiles_column_is_what_is_sent_when_there_is_no_structure_key() -> None:
    """A table without a structure key is docked as written in its smiles column."""
    platform = FakePlatform()
    frame = candidates_of(4)
    frame["smiles"] = _TAUTOMERS
    frame = frame.drop(columns=["structure_key"])

    run_dock(platform, frame)

    sent = dict(pair for call in platform.of("create") for pair in call.pairs)
    assert sent == dict(zip(frame["ligand_id"], _TAUTOMERS, strict=True))


def added_up(values: list[float]) -> float:
    """Add floats one at a time, as a running total does, without any compensation.

    ``sum`` compensates for the rounding of each step from CPython 3.12 on, so a
    test that needs the same answer on every supported interpreter cannot use it
    to say what the noise of a total is.
    """
    total = 0.0
    for value in values:
        total += value
    return total


def test_total_quote_a_hair_above_the_cap_by_float_rounding_is_confirmed() -> None:
    """Three shards of 0.8 add up to just above 2.4 in floats; a cap of 2.4 still holds them."""
    platform = FakePlatform(price=0.2)
    quotes = [0.8] * 3
    assert added_up(quotes) > 2.4, "the sum rounds above the cap, step by step"
    assert sum(quotes) > 2.4, "and it rounds above the cap when it is compensated"

    outcome = run_dock(platform, candidates_of(12), max_cost=2.4)

    assert len(platform.of("confirm")) == 3
    assert statuses_of(outcome) == ["scored"] * 12


def test_ligands_without_id_are_never_submitted() -> None:
    """Rows with no ligand id are not docked, keep a status they came with, else are skipped for it, and are not counted in the stage."""
    platform = FakePlatform()
    frame = candidates_of(4)
    frame.loc[1, "ligand_id"] = None
    frame.loc[2, "ligand_id"] = float("nan")
    frame.loc[3, "ligand_id"] = ""
    frame["dock_status"] = [None, "failed", None, "skipped"]
    frame["dock_reason"] = [None, "no_pose", None, "cost_cap"]

    outcome = run_dock(platform, frame)

    assert {ligand for c in platform.of("create") for ligand in c.ligands} == {"L000"}
    assert statuses_of(outcome) == ["scored", "failed", "skipped", "skipped"]
    assert list(outcome.table["dock_reason"]) == [
        None,
        "no_pose",
        "registration_unresolved",
        "cost_cap",
    ]
    stage = outcome.stages[0]
    assert (stage.n_in, stage.n_out, stage.n_failed, stage.n_skipped) == (1, 1, 0, 0)
    assert len(outcome.dropped) == 0, (
        "rows that were never docked are not dropped by this stage"
    )
    assert outcome.has_gaps


def test_a_table_with_no_ligand_ids_is_returned_untouched_without_spending() -> None:
    """With nothing to dock, no execution is created and every row is skipped for want of a ligand, which is a gap."""
    platform = FakePlatform()
    frame = candidates_of(3)
    frame["ligand_id"] = [None, None, None]

    outcome = run_dock(platform, frame)

    assert platform.of("create") == [] and platform.of("confirm") == []
    assert statuses_of(outcome) == ["skipped"] * 3
    assert set(outcome.table["dock_reason"]) == {"registration_unresolved"}
    assert outcome.stages[0].n_in == 0
    assert outcome.stages[0].notes[:5] == (
        "rounds:0",
        "shards:0",
        "free_docked:0",
        "shard_split:0",
        "duplicates:0",
    ), "a call with nothing to dock did nothing, whatever its counters start at"
    assert outcome.has_gaps
    assert_stage_adds_up(outcome)


def test_a_ligand_id_that_is_not_text_is_refused() -> None:
    """An id that is not a string is a mistake in the caller's table, not something to dock."""
    frame = candidates_of(2)
    frame["ligand_id"] = [5, "L001"]

    with pytest.raises(ValueError, match="row 0 must be text"):
        run_dock(FakePlatform(), frame)


@pytest.mark.parametrize(
    ("structures", "row"),
    [
        pytest.param(["CCO", None], 1, id="a missing structure"),
        pytest.param(["CCO", ""], 1, id="an empty structure"),
        pytest.param(["CCO", 5], 1, id="a structure that is not text"),
        pytest.param(None, 0, id="no structure column at all"),
    ],
)
def test_a_candidate_with_an_id_but_no_structure_is_refused(
    structures: list[object] | None, row: int
) -> None:
    """A row with an id and nothing to build the ligand from cannot be docked, and the error names the row."""
    frame = candidates_of(2)
    if structures is None:
        frame = frame.drop(
            columns=[name for name in ("structure_key", "smiles") if name in frame]
        )
    else:
        frame["structure_key"] = structures

    with pytest.raises(
        ValueError, match=f"row {row} has a ligand id but no structure_key or smiles"
    ):
        run_dock(FakePlatform(), frame)


def test_duplicate_ligand_ids_are_docked_once_and_scored_on_every_row() -> None:
    """Two rows with the same ligand id share one docking, with the structure of the first row, and one score."""
    platform = FakePlatform()
    frame = candidates_of(3)
    frame["ligand_id"] = ["L000", "L001", "L000"]

    outcome = run_dock(platform, frame)

    assert sorted(ligand for c in platform.of("create") for ligand in c.ligands) == [
        "L000",
        "L001",
    ]
    sent = dict(pair for c in platform.of("create") for pair in c.pairs)
    assert sent == {
        "L000": frame.loc[0, "structure_key"],
        "L001": frame.loc[1, "structure_key"],
    }
    assert frame.loc[0, "structure_key"] != frame.loc[2, "structure_key"]
    assert statuses_of(outcome) == ["scored"] * 3
    assert outcome.table["pose_score"].iloc[0] == outcome.table["pose_score"].iloc[2]
    assert outcome.stages[0].n_in == 3


def test_candidates_must_be_a_table_with_ligand_ids() -> None:
    """The input is checked before anything is sent."""
    with pytest.raises(ValueError, match="ligand_id column"):
        run_dock(FakePlatform(), pd.DataFrame({"smiles": ["CCO"]}))
    with pytest.raises(ValueError, match="ligand_id column"):
        run_dock(FakePlatform(), ["CCO"])  # type: ignore[arg-type]


# -- waiting, ingestion and interrupts -------------------------------------------------


def test_empty_read_before_ingestion_is_not_a_gap() -> None:
    """Rows that become readable only after ingestion are read after it: nothing is docked again."""
    platform = FakePlatform(publish_at="ingestion")

    outcome = run_dock(platform, candidates_of(6))

    assert statuses_of(outcome) == ["scored"] * 6
    assert len(platform.of("create")) == 2, "no gap round was needed"
    assert len(platform.of("ingestion")) == 2
    assert not outcome.has_gaps


def test_failed_shard_is_still_waited_for_ingestion_and_read() -> None:
    """A shard that ended Failed is never an early return: its ingestion is waited for and its poses are read."""
    platform = FakePlatform(publish_at="ingestion")
    platform.verdict = verdict_for(
        **{"r0-s0": Verdict("Failed", scored=["L000", "L001"], reason=FAILURE)}
    )

    outcome = run_dock(platform, candidates_of(4))

    failed = platform.exec_id("r0-s0")
    assert failed in [c.execution_id for c in platform.of("ingestion")]
    table = outcome.table.set_index("ligand_id")
    assert list(table.loc[["L000", "L001"], "dock_execution_id"]) == [failed, failed]
    assert list(table.loc[["L000", "L001"], "dock_round"]) == [0, 0]


def test_ingestion_is_waited_for_after_each_shard_finished() -> None:
    """Ingestion of a shard is waited for with the project id, after the shard's wait."""
    platform = FakePlatform()

    run_dock(platform, candidates_of(4))

    kinds = [c.kind for c in platform.calls]
    assert kinds.index("wait") < kinds.index("ingestion")
    assert (
        platform.of("ingestion")[0].execution_id == platform.of("wait")[0].execution_id
    )


def test_ingestion_timeout_stops_with_stage_error() -> None:
    """When ingestion does not finish, the call stops and says so; nothing is read as missing."""
    platform = FakePlatform()
    platform.ingestion_script[:] = ["timeout"] * 50

    with pytest.raises(StageError) as info:
        run_dock(platform, candidates_of(4), ingestion_timeout=0.05)

    message = info.value.user_message
    assert "ingestion not finished" in message
    assert platform.exec_id("r0-s0") in message
    assert len(platform.of("create")) == 1, "nothing was docked again"


def test_ingestion_timeout_read_partial_marks_pending_not_gap() -> None:
    """With read_partial, unread ligands are pending (skipped in the count), never a gap, never docked again."""
    platform = FakePlatform(publish_at="ingestion")
    platform.ingestion_script[:] = ["timeout"] * 50

    outcome = run_dock(
        platform,
        candidates_of(6),
        on_ingestion_timeout="read_partial",
        ingestion_timeout=0.05,
    )

    assert statuses_of(outcome) == ["pending"] * 6
    assert set(outcome.table["dock_reason"]) == {"ingestion_pending"}
    stage = outcome.stages[0]
    assert (stage.n_in, stage.n_out, stage.n_failed, stage.n_skipped) == (6, 0, 0, 6)
    assert stage.reasons == {"ingestion_pending": 6}
    assert not outcome.has_gaps, "pending is not a gap"
    assert len(platform.of("create")) == 2, "nothing was docked again"
    assert len(outcome.dropped) == 6
    assert_stage_adds_up(outcome)


def test_read_partial_keeps_what_is_readable_and_a_second_call_reads_the_rest() -> None:
    """A partial read scores what it can; calling again reads the rest without new work."""
    platform = FakePlatform()
    platform.verdict = verdict_for(**{"r0-s0": Verdict(scored=["L000"])})
    platform.ingestion_script[:] = ["timeout"] * 50

    first = run_dock(
        platform,
        candidates_of(4),
        on_ingestion_timeout="read_partial",
        ingestion_timeout=0.05,
        settings=DockingSettings(shard_size=4, max_gap_rounds=2),
    )

    assert statuses_of(first) == ["scored", "pending", "pending", "pending"]
    creates, confirms = len(platform.of("create")), len(platform.of("confirm"))
    assert creates == 1
    platform.ingestion_script.clear()
    platform.verdict = lambda dto, ids: Verdict()
    platform.rows.clear()
    platform.publish(platform.dtos[platform.exec_id("r0-s0")], Verdict())

    second = run_dock(platform, candidates_of(4))

    assert statuses_of(second) == ["scored"] * 4
    assert len(platform.of("create")) == creates
    assert len(platform.of("confirm")) == confirms


def created(platform: FakePlatform) -> list[str]:
    """Return the position of every shard created, in order, the ones of a round sorted."""
    positions = [call.name.split(":")[3] for call in platform.of("create")]
    by_round: dict[str, list[str]] = {}
    for position in positions:
        by_round.setdefault(position.split("-")[0], []).append(position)
    return [position for _, group in by_round.items() for position in sorted(group)]


def test_read_partial_holds_the_gap_round_until_every_shard_is_read() -> None:
    """A round with an unread shard plans no gap round, so a later call plans the same one and adopts everything."""
    platform = FakePlatform()
    platform.verdict = never_scored("L002", "L005")
    platform.slow_ingestion = {"r0-s1"}
    settings = DockingSettings(shard_size=4, max_gap_rounds=2)
    partial = dict(
        on_ingestion_timeout="read_partial", ingestion_timeout=0.05, settings=settings
    )

    first = run_dock(platform, candidates_of(8), **partial)

    assert created(platform) == ["r0-s0", "r0-s1"]
    assert first.committed_cost == 8.0
    blocked = [
        detail
        for detail in first.dropped["detail"]
        if detail.startswith("abcdefgh-000002")
    ]
    assert blocked == [
        "abcdefgh-000002: no pose came back for this ligand, and it was not docked "
        "again because a shard of its round could not be read yet: call again with "
        "the same run id"
    ]

    platform.slow_ingestion.clear()
    second = run_dock(platform, candidates_of(8), **partial)

    assert created(platform) == ["r0-s0", "r0-s1", "r1-s0", "r2-s0"], (
        "the gap rounds are planned once every shard of round 0 is read"
    )
    assert (
        statuses_of(second)
        == ["scored"] * 2 + ["failed"] + ["scored"] * 2 + ["failed"] + ["scored"] * 2
    )
    assert second.committed_cost == 12.0


def test_a_round_that_cannot_be_read_in_the_last_round_does_not_promise_another_one() -> (
    None
):
    """A ligand left without a pose in the last allowed round is not told to call again for another round."""
    platform = FakePlatform()
    platform.verdict = never_scored("L002", "L005")
    platform.slow_ingestion = {"r0-s1"}

    outcome = run_dock(
        platform,
        candidates_of(8),
        on_ingestion_timeout="read_partial",
        ingestion_timeout=0.05,
        settings=DockingSettings(shard_size=4, max_gap_rounds=0),
    )

    assert statuses_of(outcome)[5] == "pending"
    details = [d for d in outcome.dropped["detail"] if d.startswith("abcdefgh-000002")]
    assert details == [
        "abcdefgh-000002: no pose came back for this ligand after every round"
    ]


def test_read_partial_called_again_while_a_shard_is_unread_creates_nothing() -> None:
    """A repeat call that still cannot read the shard docks nothing again and pays nothing more."""
    platform = FakePlatform()
    platform.verdict = never_scored("L002", "L005")
    platform.slow_ingestion = {"r0-s1"}
    partial = dict(
        on_ingestion_timeout="read_partial",
        ingestion_timeout=0.05,
        settings=DockingSettings(shard_size=4, max_gap_rounds=2),
    )
    run_dock(platform, candidates_of(8), **partial)
    creates, confirms = len(platform.of("create")), len(platform.of("confirm"))

    again = run_dock(platform, candidates_of(8), **partial)

    assert len(platform.of("create")) == creates == 2
    assert len(platform.of("confirm")) == confirms == 2
    assert again.committed_cost == 8.0
    assert "pending" in statuses_of(again)


def test_a_round_whose_shards_are_all_read_still_docks_its_gaps() -> None:
    """The hold is only for an unread shard: a round that is read through plans its gap round as before."""
    platform = FakePlatform()
    platform.verdict = never_scored("L002", "L005", then=Verdict())
    platform.slow_ingestion = set()

    outcome = run_dock(
        platform,
        candidates_of(8),
        on_ingestion_timeout="read_partial",
        ingestion_timeout=0.05,
        settings=DockingSettings(shard_size=4, max_gap_rounds=1),
    )

    assert created(platform) == ["r0-s0", "r0-s1", "r1-s0"]
    assert statuses_of(outcome).count("failed") == 2
    assert outcome.committed_cost == 10.0


def test_shard_wait_timeout_stops_and_resume_adopts() -> None:
    """A shard that does not finish in time stops the call; calling again adopts it without a new quote."""
    platform = FakePlatform()
    platform.wait_script[:] = ["timeout"] * 200

    with pytest.raises(StageError) as info:
        run_dock(
            platform,
            candidates_of(8),
            settings=DockingSettings(shard_size=4, shard_timeout_seconds=0.05),
        )

    assert "did not finish within" in info.value.user_message
    creates, confirms = len(platform.of("create")), len(platform.of("confirm"))
    assert set(platform.statuses().values()) == {"Running"}

    platform.wait_script.clear()
    outcome = run_dock(platform, candidates_of(8))

    assert len(platform.of("create")) == creates
    assert len(platform.of("confirm")) == confirms
    assert statuses_of(outcome) == ["scored"] * 8


def test_a_lost_connection_while_waiting_for_a_shard_says_it_is_billed_and_how_to_go_on() -> (
    None
):
    """A dropped connection in the wait is a stage error that names the run and says the shard is billed."""
    platform = FakePlatform()
    platform.wait_script[:] = ["lost"]

    with pytest.raises(StageError) as info:
        run_dock(platform, candidates_of(4))

    message, fix = info.value.user_message, info.value.footer
    assert "The wait for" in message and "to finish failed" in message
    assert "connection reset by peer" in message
    assert "billed" in message and f"Run id: {RUN_ID}" in message
    assert platform.exec_id("r0-s0") in fix and f"({RUN_ID})" in fix
    creates, confirms = len(platform.of("create")), len(platform.of("confirm"))

    outcome = run_dock(platform, candidates_of(4))

    assert len(platform.of("create")) == creates, (
        "the shard is adopted, not created again"
    )
    assert len(platform.of("confirm")) == confirms, "and it is not confirmed again"
    assert statuses_of(outcome) == ["scored"] * 4


def test_a_lost_connection_while_waiting_for_ingestion_says_it_is_billed_and_how_to_go_on() -> (
    None
):
    """The same holds for the wait for the results to be ingested."""
    platform = FakePlatform()
    platform.ingestion_script[:] = ["lost"]

    with pytest.raises(StageError) as info:
        run_dock(platform, candidates_of(4))

    message, fix = info.value.user_message, info.value.footer
    assert "to be ingested failed" in message
    assert "connection reset by peer" in message
    assert "billed" in message and f"Run id: {RUN_ID}" in message
    assert platform.exec_id("r0-s0") in fix and f"({RUN_ID})" in fix
    creates, confirms = len(platform.of("create")), len(platform.of("confirm"))

    outcome = run_dock(platform, candidates_of(4))

    assert len(platform.of("create")) == creates
    assert len(platform.of("confirm")) == confirms
    assert statuses_of(outcome) == ["scored"] * 4


@pytest.mark.parametrize("script", ["wait_script", "ingestion_script"])
def test_a_platform_error_in_either_wait_is_worded_like_a_dropped_connection(
    script: str,
) -> None:
    """An error the platform answers with is handled like a lost connection: the shard is billed."""
    platform = FakePlatform()
    getattr(platform, script)[:] = ["server_error"]

    with pytest.raises(StageError) as info:
        run_dock(platform, candidates_of(4))

    message = info.value.user_message
    assert "the platform failed" in message
    assert "billed" in message and f"Run id: {RUN_ID}" in message


def test_a_platform_restriction_in_the_wait_is_not_reworded() -> None:
    """A refusal by the platform's rules keeps its own words and action."""
    platform = FakePlatform()
    platform.wait_script[:] = ["restriction"]

    with pytest.raises(PlatformRestrictionError, match="over its limit"):
        run_dock(platform, candidates_of(4))


def test_a_stage_error_of_the_callers_token_check_in_the_wait_is_not_reworded() -> None:
    """The token check runs between the wait slices, and what it raises is not taken for a lost wait."""
    platform = FakePlatform()
    platform.wait_script[:] = ["timeout"] * 5

    def token_check() -> None:
        if platform.of("wait"):
            raise StageError("the token is about to expire", stage="dock")

    with pytest.raises(StageError) as info:
        run_dock(platform, candidates_of(4), token_check=token_check)

    assert info.value.user_message.startswith("the token is about to expire")
    assert "failed (" not in info.value.user_message


def test_a_stage_error_of_the_callers_token_check_in_the_ingestion_wait_is_not_reworded() -> (
    None
):
    """The same holds while the results are waited for."""
    platform = FakePlatform()
    platform.ingestion_script[:] = ["timeout"] * 5

    def token_check() -> None:
        if platform.of("ingestion"):
            raise StageError("the token is about to expire", stage="dock")

    with pytest.raises(StageError) as info:
        run_dock(platform, candidates_of(4), token_check=token_check)

    assert info.value.user_message.startswith("the token is about to expire")
    assert "failed (" not in info.value.user_message


def test_token_check_runs_between_wait_slices() -> None:
    """When a wait slice times out, the caller's check runs before the next slice."""
    platform = FakePlatform()
    platform.wait_script[:] = ["timeout", "timeout"]
    checks: list[int] = []

    run_dock(
        platform,
        candidates_of(4),
        token_check=lambda: checks.append(len(platform.of("wait"))),
    )

    assert len(platform.of("wait")) == 3
    assert any(count in (1, 2) for count in checks), "checked after a slice timed out"


def test_a_slice_never_waits_longer_than_a_minute() -> None:
    """Waits are asked for in slices of at most 60 seconds, whatever the overall limit."""
    platform = FakePlatform()

    run_dock(platform, candidates_of(4), ingestion_timeout=100000.0)

    assert all(c.timeout <= 60.0 for c in platform.of("wait"))
    assert all(c.timeout <= 60.0 for c in platform.of("ingestion"))


@pytest.fixture()
def interruptible() -> Iterator[None]:
    """Make sure a simulated Ctrl-C reaches the main thread, whatever started the process.

    ``_thread.interrupt_main`` does nothing unless Python's own handler is the one
    installed for SIGINT, and a process that was started in the background by a
    shell inherits SIGINT as ignored. The handler is put back afterwards.
    """
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    yield
    signal.signal(signal.SIGINT, previous)


@contextlib.contextmanager
def interrupt_when(entered: threading.Event) -> Iterator[None]:
    """Interrupt the main thread once a call has been entered, and clean the helper thread up.

    The helper never interrupts after the block has ended, so a late signal cannot
    reach the test that follows.

    Args:
        entered: Set by the fake platform when a blocked call has been entered.

    Yields:
        Nothing; the block is the call that is to be interrupted.
    """
    cancelled = threading.Event()

    def work() -> None:
        while not entered.wait(0.01):
            if cancelled.is_set():
                return
        if not cancelled.is_set():
            _thread.interrupt_main()

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    try:
        yield
    finally:
        cancelled.set()
        thread.join(_WAIT)
        assert not thread.is_alive(), "the interrupting thread did not end"


def await_workers() -> None:
    """Wait until no worker thread of a docking call is alive, as a bounded wait."""
    deadline = time.monotonic() + _WAIT
    while time.monotonic() < deadline:
        if not any(
            thread.name.startswith("dock-shard") and thread.is_alive()
            for thread in threading.enumerate()
        ):
            return
        time.sleep(0.005)
    pytest.fail("worker threads of the call are still alive")


def failed_future(error: BaseException) -> futures.Future:
    """Return a future that has already failed with an error."""
    future: futures.Future = futures.Future()
    future.set_exception(error)
    return future


def collect_failed(
    *errors: BaseException, caplog: pytest.LogCaptureFixture
) -> tuple[BaseException, str]:
    """Collect workers that all failed before the wait began, and return the error that is raised and the log."""
    driver = SimpleNamespace(_stop=threading.Event())
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=sharded_docking.logger.name):
        with pytest.raises(BaseException) as raised:
            sharded_docking._Driver._collect(
                driver, [failed_future(error) for error in errors]
            )
    assert driver._stop.is_set()
    return raised.value, caplog.text


@pytest.mark.parametrize("restriction_first", [True, False])
def test_workers_that_fail_together_report_a_platform_restriction_first_and_log_the_rest(
    restriction_first: bool, caplog: pytest.LogCaptureFixture
) -> None:
    """A restriction names a limit the caller must change, so it is the error that is raised whichever worker had it, and the other error is logged."""
    for _ in range(25):
        restriction = PlatformRestrictionError(
            "the account is over its limit", action="raise the limit"
        )
        other = StageError("creating a shard failed", stage="dock", fix="call again")
        errors = (restriction, other) if restriction_first else (other, restriction)

        raised, log = collect_failed(*errors, caplog=caplog)

        assert raised is restriction
        assert "creating a shard failed" in log


def test_of_two_errors_of_one_kind_the_worker_submitted_first_reports_and_the_other_is_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The error does not depend on the order in which a set happens to hold the finished workers."""
    for _ in range(25):
        first = StageError("the first shard failed", stage="dock", fix="call again")
        second = StageError("the second shard failed", stage="dock", fix="call again")

        raised, log = collect_failed(first, second, caplog=caplog)

        assert raised is first
        assert "the second shard failed" in log


def test_an_error_that_only_says_the_driver_was_stopped_is_not_the_one_reported(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A worker that saw the stop flag gives way to the worker whose error set it, and is not logged as a failure."""
    for _ in range(25):
        other = StageError("creating a shard failed", stage="dock", fix="call again")

        raised, log = collect_failed(sharded_docking._Stopped(), other, caplog=caplog)

        assert raised is other
        assert "another worker failed" not in log


def test_the_interrupt_message_says_a_confirmation_in_flight_may_have_been_accepted() -> (
    None
):
    """The call stops on the caller's thread, which is the one that sends a confirmation, so one may have been accepted without the answer being read."""
    error = sharded_docking._interrupted(RUN_ID)

    assert (
        "stay quoted and cost nothing, except that a confirmation" in error.user_message
    )
    assert "may have been accepted" in error.user_message
    assert "and then its execution runs and is billed" in error.user_message
    assert "including one whose confirmation was accepted" in error.footer


def test_keyboard_interrupt_returns_without_waiting_and_names_the_run_id(
    interruptible: None,
) -> None:
    """Ctrl-C during creation returns while the create is still in flight, naming the run id; queued shards never start."""
    platform = FakePlatform(block="create")
    try:
        with interrupt_when(platform.entered):
            with pytest.raises(StageError) as info:
                run_dock(
                    platform,
                    candidates_of(9),
                    settings=DockingSettings(shard_size=4, max_parallel_shards=1),
                )
        in_flight = platform.active["create"]
    finally:
        platform.release()

    message = info.value.user_message
    assert in_flight == 1, "control came back while the create was still blocked"
    assert RUN_ID in message
    assert "same run id" in info.value.footer
    await_workers()
    assert len(platform.of("create")) == 1, "queued shards were cancelled, not started"
    assert platform.of("confirm") == []


def test_keyboard_interrupt_while_waiting_stops_the_workers_quietly(
    interruptible: None,
) -> None:
    """Ctrl-C while shards run returns at once; workers stop at their next slice and do not ingest."""
    platform = FakePlatform(block="wait")
    try:
        with interrupt_when(platform.entered):
            with pytest.raises(StageError) as info:
                run_dock(platform, candidates_of(8))
        in_flight = platform.active["wait"]
    finally:
        platform.release()

    assert in_flight >= 1, "control came back while a wait was still blocked"
    assert RUN_ID in info.value.user_message
    assert "keep running" in info.value.user_message
    await_workers()
    assert platform.of("ingestion") == [], "workers that saw the stop flag left quietly"
    assert len(platform.of("confirm")) == 2


def test_a_call_that_stops_on_an_error_returns_only_after_its_other_workers_have_left() -> (
    None
):
    """The error of one worker reaches the caller only once the worker of the other shard has left its blocked wait."""
    platform = FakePlatform()
    platform.wait_script[:] = ["timeout"]
    platform.wait_hooks[:] = [None, lambda: platform.released.wait(_WAIT)]
    releaser = threading.Timer(0.3, platform.release)

    def token_check() -> None:
        if platform.of("wait"):
            raise RuntimeError("the token check failed")

    releaser.start()
    try:
        with pytest.raises(RuntimeError, match="the token check failed"):
            run_dock(platform, candidates_of(8), token_check=token_check)
        still_blocked = platform.active["wait"]
    finally:
        platform.release()
        releaser.join(_WAIT)

    assert still_blocked == 0, "the call raised while a worker was still in its wait"
    await_workers()


def test_keyboard_interrupt_from_the_token_check_is_converted_too() -> None:
    """An interrupt that arrives in the calling thread between requests is reported the same way."""
    platform = FakePlatform()

    def token_check() -> None:
        if platform.of("confirm"):
            raise KeyboardInterrupt

    with pytest.raises(StageError) as info:
        run_dock(platform, candidates_of(9), token_check=token_check)

    assert RUN_ID in info.value.user_message
    assert len(platform.of("confirm")) == 1


def module_tree() -> ast.Module:
    """Return the parsed source of the module under test, read as UTF-8."""
    return ast.parse(Path(sharded_docking.__file__).read_text(encoding="utf-8"))


def test_driver_uses_an_explicit_executor_and_no_parallel_helper() -> None:
    """The driver never puts its executor in a ``with`` block, nor uses the generic parallel helper.

    Leaving the block waits for every task the executor still holds, which would
    undo the stop the driver sends when a shard fails. The rule is read off the
    parsed module, so a comment or a docstring that names either cannot decide
    it.
    """
    tree = module_tree()

    opened = [
        ast.unparse(item.context_expr)
        for node in ast.walk(tree)
        if isinstance(node, ast.With)
        for item in node.items
    ]
    assert [text for text in opened if "ThreadPoolExecutor" in text] == []
    used = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    used |= {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    used |= {
        (node.asname or node.name).split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.alias)
    }
    assert "run_func_in_parallel" not in used


# -- create paths ------------------------------------------------------------------------


def creates_with_index(platform: FakePlatform, index: str) -> list[Call]:
    """Return the create calls whose name carries a position."""
    return [c for c in platform.of("create") if f":{index}:" in str(c.name)]


def test_shard_too_large_is_split() -> None:
    """A create the platform refuses as too large is made again as two halves, and noted."""
    platform = FakePlatform(max_create_ligands=8)

    outcome = run_dock(
        platform, candidates_of(16), settings=DockingSettings(shard_size=16)
    )

    sizes = sorted(len(c.ligands) for c in platform.of("create"))
    assert sizes == [8, 8, 16]
    assert len(creates_with_index(platform, "r0-s0-0")) == 1
    assert len(creates_with_index(platform, "r0-s0-1")) == 1
    assert len(platform.of("confirm")) == 2
    assert "shard_split:1" in outcome.stages[0].notes
    assert "shards:2" in outcome.stages[0].notes
    assert statuses_of(outcome) == ["scored"] * 16
    assert_stage_adds_up(outcome)


def test_shard_too_large_is_split_recursively_down_to_the_floor() -> None:
    """Halves that are still too large are split again, until each part is accepted."""
    platform = FakePlatform(max_create_ligands=4)

    outcome = run_dock(
        platform, candidates_of(16), settings=DockingSettings(shard_size=16)
    )

    stored = [c for c in platform.of("create") if len(c.ligands) <= 4]
    assert len(stored) == 4 and all(len(c.ligands) == 4 for c in stored)
    assert "shard_split:3" in outcome.stages[0].notes
    assert statuses_of(outcome) == ["scored"] * 16


def test_shard_too_large_at_the_floor_is_an_error() -> None:
    """A shard of fewer than eight ligands cannot be split, so an endless refusal is an error."""
    platform = FakePlatform(max_create_ligands=3)

    with pytest.raises(StageError) as info:
        run_dock(platform, candidates_of(16), settings=DockingSettings(shard_size=16))

    assert "too small to split" in info.value.user_message
    assert platform.of("confirm") == []


def test_a_shard_of_seven_is_at_the_floor_and_is_not_split_into_four_and_three() -> (
    None
):
    """Seven is one below twice the smallest shard: splitting it would make a part under the floor."""
    platform = FakePlatform(max_create_ligands=6)

    with pytest.raises(StageError) as info:
        run_dock(platform, candidates_of(7), settings=DockingSettings(shard_size=7))

    assert "too small to split" in info.value.user_message
    assert [len(call.ligands) for call in platform.of("create")] == [7]
    assert platform.of("confirm") == []


def test_a_shard_of_eight_is_the_smallest_one_that_is_split() -> None:
    """One ligand more and the same refusal gives two parts of exactly the smallest size."""
    platform = FakePlatform(max_create_ligands=6)

    outcome = run_dock(
        platform,
        candidates_of(8),
        settings=DockingSettings(shard_size=8),
        max_cost=100.0,
    )

    assert [len(call.ligands) for call in platform.of("create")] == [8, 4, 4]
    assert statuses_of(outcome) == ["scored"] * 8


def test_the_first_half_of_an_odd_split_gets_the_extra_ligand() -> None:
    """Which half an odd shard's extra ligand goes to fixes the parts' names, so it is pinned by membership."""
    platform = FakePlatform(max_create_ligands=8)

    outcome = run_dock(
        platform,
        candidates_of(9),
        settings=DockingSettings(shard_size=9),
        max_cost=100.0,
    )

    creates = platform.of("create")
    assert [len(call.ligands) for call in creates] == [9, 5, 4]
    assert creates[1].ligands == tuple(f"L{i:03d}" for i in range(5))
    assert creates[2].ligands == tuple(f"L{i:03d}" for i in range(5, 9))
    assert statuses_of(outcome) == ["scored"] * 9


def test_create_timeout_adopts_the_execution_that_landed() -> None:
    """A create whose answer was lost is found by listing again, and adopted instead of created twice."""
    platform = FakePlatform()
    platform.create_script[:] = ["landed_504"]

    outcome = run_dock(platform, candidates_of(9))

    assert len(platform.of("create")) == 3, "no shard was created twice"
    assert len(platform.of("confirm")) == 3
    assert statuses_of(outcome) == ["scored"] * 9
    assert outcome.committed_cost == pytest.approx(9.0)


def test_a_create_whose_answer_was_lost_while_the_platform_still_checked_it_is_waited_for() -> (
    None
):
    """A landed create with no quote yet is not a running execution: it is waited for, then quoted and confirmed once."""
    platform = FakePlatform()
    platform.create_script[:] = ["landed_504_checking"]

    outcome = run_dock(platform, candidates_of(9))

    assert len(platform.of("create")) == 3, "no shard was created twice"
    assert len(platform.of("confirm")) == 3
    assert statuses_of(outcome) == ["scored"] * 9
    assert outcome.committed_cost == pytest.approx(9.0)
    waited = platform.of("create")[0].execution_id
    assert platform.confirms_of(waited) == 1
    reads = [c for c in platform.of("get") if c.execution_id == waited]
    assert len(reads) >= platform.checking_reads + 1, "it was read until it was quoted"


def test_an_execution_of_the_same_ligands_at_another_position_that_is_not_quoted_yet_is_waited_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A shard whose ligands an earlier call made into an execution elsewhere does not take it for a running one."""
    platform = FakePlatform(checking_reads=10**9)
    platform.create_script[:] = ["ok", "landed_504_checking"]
    settings = DockingSettings(shard_size=4, max_gap_rounds=0)
    candidates = candidates_of(8)
    monkeypatch.setattr(sharded_docking, "_QUOTE_WAIT_SECONDS", 0.05)
    with pytest.raises(StageError):
        run_dock(platform, candidates, settings=settings)
    left = platform.of("create")[1]
    assert platform.dtos[left.execution_id]["status"] == "Created"
    platform.dtos[left.execution_id]["_checks"] = 3  # the checks end at the third read
    monkeypatch.setattr(sharded_docking, "_QUOTE_WAIT_SECONDS", 900.0)
    made = len(platform.of("create"))
    alone = candidates[candidates["ligand_id"].isin(left.ligands)].reset_index(
        drop=True
    )

    outcome = run_dock(platform, alone, settings=settings)

    assert len(platform.of("create")) == made, "the execution that exists is used"
    assert platform.confirms_of(left.execution_id) == 1
    assert statuses_of(outcome) == ["scored"] * 4
    assert outcome.committed_cost == pytest.approx(4.0)


def test_a_create_that_the_platform_rejects_while_the_call_waits_for_it_is_read_as_a_failed_quote() -> (
    None
):
    """What an unquoted execution turns into is read like the answer to a create: a failed one stops the call."""
    platform = FakePlatform(checked_as="FailedQuotation")
    platform.create_script[:] = ["landed_504_checking"]

    with pytest.raises(StageError) as info:
        run_dock(platform, candidates_of(9))

    assert "FailedQuotation" in str(info.value)
    assert "Nothing was confirmed and nothing has been spent" in str(info.value)
    assert platform.of("confirm") == []


def test_an_execution_that_is_never_quoted_stops_the_call_with_nothing_confirmed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The wait for a quote has a limit, and nothing is confirmed when it passes."""
    platform = FakePlatform(checking_reads=10**9)
    platform.create_script[:] = ["landed_504_checking"]
    monkeypatch.setattr(sharded_docking, "_QUOTE_WAIT_SECONDS", 0.05)

    with pytest.raises(StageError) as info:
        run_dock(platform, candidates_of(9))

    message = str(info.value)
    assert "has not been quoted after 0.05 seconds" in message
    assert "Nothing was confirmed and nothing has been spent" in message
    assert "Call again with the same run id" in info.value.footer
    assert "client.executions.cancel" in info.value.footer
    assert "A new run id pays for every shard again" in info.value.footer
    assert platform.of("create")[0].execution_id in message, "the id to cancel"
    assert info.value.stage == "dock"
    assert platform.of("confirm") == []


def test_an_execution_never_quoted_in_a_gap_round_says_what_the_round_before_committed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stop does not say that nothing was confirmed by the call when an earlier round of it was paid for."""
    platform = FakePlatform(checking_reads=10**9)
    platform.verdict = never_scored("L001")
    platform.create_script[:] = ["ok", "landed_504_checking"]
    monkeypatch.setattr(sharded_docking, "_QUOTE_WAIT_SECONDS", 0.05)

    with pytest.raises(StageError) as info:
        run_dock(
            platform,
            candidates_of(4),
            settings=DockingSettings(shard_size=4, max_gap_rounds=1),
        )

    message = str(info.value)
    assert "has not been quoted after 0.05 seconds" in message
    assert (
        "Nothing was confirmed in this round; the run has committed 4.00 so far, "
        "which stands."
    ) in message
    assert "by this call" not in message
    assert len(platform.of("confirm")) == 1, "only the first round was confirmed"


def test_a_resumed_call_waits_for_the_execution_an_earlier_call_left_unquoted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The listing of a later call shows the unquoted execution: it is adopted after the wait, not created again."""
    platform = FakePlatform(checking_reads=10**9)
    platform.create_script[:] = ["landed_504_checking"]
    monkeypatch.setattr(sharded_docking, "_QUOTE_WAIT_SECONDS", 0.05)
    with pytest.raises(StageError):
        run_dock(platform, candidates_of(9))
    stuck = platform.of("create")[0]
    platform.dtos[stuck.execution_id]["_checks"] = 1
    monkeypatch.setattr(sharded_docking, "_QUOTE_WAIT_SECONDS", 30.0)

    outcome = run_dock(platform, candidates_of(9))

    names = [call.name for call in platform.of("create")]
    assert names.count(stuck.name) == 1, "the unquoted execution was adopted"
    assert platform.confirms_of(stuck.execution_id) == 1
    assert statuses_of(outcome) == ["scored"] * 9
    assert outcome.committed_cost == pytest.approx(9.0)


def break_reads_of_unquoted(platform: FakePlatform, error: Exception) -> None:
    """Make every read of an execution that is still being checked raise ``error``."""
    real = platform.executions.get

    def read(execution_id: str) -> dict[str, Any]:
        if platform.dtos[execution_id].get("_checks") is not None:
            raise error
        return real(execution_id)

    platform.executions.get = read  # type: ignore[method-assign]


def test_a_lost_connection_while_waiting_for_a_quote_says_nothing_was_confirmed() -> (
    None
):
    """The wait for a quote is cut short by a network error: the call stops and says that nothing was spent."""
    platform = FakePlatform()
    platform.create_script[:] = ["landed_504_checking"]
    break_reads_of_unquoted(platform, httpx.ReadError("connection reset by peer"))

    with pytest.raises(StageError) as info:
        run_dock(platform, candidates_of(9))

    message = str(info.value)
    assert "to be quoted was cut short" in message
    assert "connection reset by peer" in message
    assert "Nothing was confirmed and nothing has been spent" in message
    assert "same run id" in info.value.footer
    assert platform.of("confirm") == []


def test_a_platform_restriction_while_waiting_for_a_quote_is_raised_as_it_is() -> None:
    """A refusal by the platform is not reworded as a failed wait."""
    platform = FakePlatform()
    platform.create_script[:] = ["landed_504_checking"]
    break_reads_of_unquoted(
        platform,
        PlatformRestrictionError(
            "the account is over its limit", action="raise the limit"
        ),
    )

    with pytest.raises(PlatformRestrictionError):
        run_dock(platform, candidates_of(9))

    assert platform.of("confirm") == []


def test_a_stop_ends_the_wait_for_a_quote_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A worker that waits for a quote does not hold the call up when another worker's create stops it."""
    platform = FakePlatform(checking_reads=10**9)
    platform.create_script[:] = ["landed_504_checking", "restriction"]
    monkeypatch.setattr(sharded_docking, "_QUOTE_WAIT_SECONDS", 5.0)
    waiting = threading.Event()
    real = platform.executions.get

    def read(execution_id: str) -> dict[str, Any]:
        waiting.set()
        return real(execution_id)

    def second_create_waits_until_the_first_is_waiting() -> None:
        assert waiting.wait(_WAIT), "the first shard never waited for its quote"

    platform.executions.get = read  # type: ignore[method-assign]
    platform.create_hooks[:] = [None, second_create_waits_until_the_first_is_waiting]
    started = time.monotonic()

    with pytest.raises(PlatformRestrictionError):
        run_dock(platform, candidates_of(8))

    assert time.monotonic() - started < 4.0, "the wait went on after the stop"


@pytest.mark.parametrize(
    ("row", "awaiting"),
    [
        ({"status": "Created", "quote": None}, True),
        ({"status": "Created", "quote": float("nan"), "confirmed": False}, True),
        ({"status": "Created", "quote": None, "confirmed": True}, False),
        ({"status": "Created", "quote": 4.0}, False),
        ({"status": "Created", "quote": 4.0, "confirmed": False}, False),
        ({"status": "Quoted", "quote": 4.0}, False),
        ({"status": "Running", "quote": None, "confirmed": True}, False),
        ({"status": "Failed", "quote": None, "status_reason": REJECTION}, False),
    ],
    ids=[
        "created-without-a-quote",
        "created-without-a-quote-and-not-confirmed",
        "created-without-a-quote-but-confirmed",
        "created-with-a-quote",
        "created-with-a-quote-and-not-confirmed",
        "quoted",
        "running",
        "rejected-at-create",
    ],
)
def test_only_a_created_execution_with_no_quote_and_no_bill_is_awaiting_its_quote(
    row: dict, awaiting: bool
) -> None:
    """An execution whose confirmation is being carried out shows Created too, but it has its quote."""
    assert sharded_docking._awaiting_quote(pd.Series(row)) is awaiting


def test_create_that_lost_its_response_is_adopted_too() -> None:
    """A transport error after the create landed is recovered the same way."""
    platform = FakePlatform()
    platform.create_script[:] = ["landed_lost"]

    outcome = run_dock(platform, candidates_of(9))

    assert len(platform.of("create")) == 3
    assert statuses_of(outcome) == ["scored"] * 9


def test_a_create_that_finishes_while_another_worker_reads_the_listing_is_not_a_missing_one() -> (
    None
):
    """A worker recovers a lost create while the other worker's create completes during its read.

    The listing was read before the other create finished, so it cannot show
    it; the check compares it with what the call had created before the read.
    """
    platform = FakePlatform()
    platform.create_script[:] = ["landed_504"]
    snapshot_taken = threading.Event()

    def second_create_waits_for_the_read() -> None:
        assert snapshot_taken.wait(_WAIT), "the recovery listing was never read"

    def create_finishes_during_the_read(
        rows: list[dict[str, Any]], number: int
    ) -> dict[str, Any]:
        if platform.of("create") and not snapshot_taken.is_set():
            snapshot_taken.set()
            deadline = time.monotonic() + _WAIT
            while time.monotonic() < deadline and not platform.of("get"):
                time.sleep(0.001)
            assert platform.of("get"), "the other create never finished"
        return {"data": rows, "count": len(rows)}

    # The first create to reach its hook goes on at once and its answer is lost;
    # the second one is held back until the listing of that recovery is read.
    platform.create_hooks[:] = [None, second_create_waits_for_the_read]
    platform.list_answer = create_finishes_during_the_read

    outcome = run_dock(platform, candidates_of(8))

    assert len(platform.of("create")) == 2, "no shard was created twice"
    assert statuses_of(outcome) == ["scored"] * 8
    assert outcome.committed_cost == pytest.approx(8.0)


def test_create_timeout_of_a_large_shard_that_did_not_land_is_split() -> None:
    """A timeout on a shard of more than 100 ligands that did not land is taken as too large."""
    platform = FakePlatform()
    platform.create_script[:] = ["timeout_504"]

    outcome = run_dock(
        platform, candidates_of(120), settings=DockingSettings(shard_size=120)
    )

    assert sorted(len(c.ligands) for c in platform.of("create")) == [60, 60, 120]
    assert "shard_split:1" in outcome.stages[0].notes
    assert statuses_of(outcome) == ["scored"] * 120


def test_create_transport_timeout_of_a_large_shard_is_split() -> None:
    """A transport timeout counts the same way as an HTTP one."""
    platform = FakePlatform()
    platform.create_script[:] = ["timeout_lost"]

    outcome = run_dock(
        platform, candidates_of(104), settings=DockingSettings(shard_size=104)
    )

    assert sorted(len(c.ligands) for c in platform.of("create")) == [52, 52, 104]
    assert statuses_of(outcome) == ["scored"] * 104


def test_a_create_timeout_at_exactly_one_hundred_ligands_is_an_error_not_a_split() -> (
    None
):
    """A shard of 100 ligands is not above the limit: a timeout that did not land stops the call, naming the shard."""
    platform = FakePlatform()
    platform.create_script[:] = ["timeout_504"]

    with pytest.raises(StageError) as info:
        run_dock(platform, candidates_of(100), settings=DockingSettings(shard_size=100))

    assert ":r0-s0:" in info.value.user_message
    assert len(platform.of("create")) == 1, "nothing was created in its place"
    assert platform.of("confirm") == []


def test_a_create_timeout_at_one_hundred_and_one_ligands_is_split() -> None:
    """One ligand more and the same timeout is read as a request that was too large."""
    platform = FakePlatform()
    platform.create_script[:] = ["timeout_504"]

    outcome = run_dock(
        platform, candidates_of(101), settings=DockingSettings(shard_size=101)
    )

    halves = [c for c in platform.of("create") if len(c.ligands) < 101]
    assert [len(c.ligands) for c in halves] == [51, 50]
    assert halves[0].ligands == tuple(f"L{i:03d}" for i in range(51)), (
        "the first half holds the extra ligand, which fixes the parts' names"
    )
    assert halves[1].ligands == tuple(f"L{i:03d}" for i in range(51, 101))
    assert statuses_of(outcome) == ["scored"] * 101


def test_a_request_timeout_status_on_a_large_shard_is_split_like_a_gateway_timeout() -> (
    None
):
    """HTTP 408 is a timeout as 504 is: a create of more than 100 ligands that did not land is split."""
    platform = FakePlatform()
    platform.create_script[:] = ["timeout_408"]

    outcome = run_dock(
        platform, candidates_of(120), settings=DockingSettings(shard_size=120)
    )

    assert sorted(len(c.ligands) for c in platform.of("create")) == [60, 60, 120]
    assert statuses_of(outcome) == ["scored"] * 120


def test_a_server_error_on_a_large_shard_is_an_error_not_a_split() -> None:
    """Only a timeout or a 413 reads as too large: an HTTP 500 on 120 ligands stops the call."""
    platform = FakePlatform()
    platform.create_script[:] = ["server_error"]

    with pytest.raises(StageError) as info:
        run_dock(platform, candidates_of(120), settings=DockingSettings(shard_size=120))

    assert "Creating" in info.value.user_message
    assert len(platform.of("create")) == 1, "nothing was created in its place"
    assert platform.of("confirm") == []


@pytest.mark.parametrize("action", ["timeout_504", "timeout_lost", "server_error"])
def test_create_failure_of_a_small_shard_that_did_not_land_is_an_error(
    action: str,
) -> None:
    """A shard of up to 100 ligands that did not land is not split: the call stops and says why."""
    platform = FakePlatform()
    platform.create_script[:] = [action]

    with pytest.raises(StageError) as info:
        run_dock(platform, candidates_of(4))

    assert "Creating" in info.value.user_message
    assert platform.of("confirm") == []
    assert len(platform.of("create")) == 1


def test_adopted_shard_after_a_create_error_is_not_split_even_when_large() -> None:
    """A large shard whose create landed is adopted whole: it was not too large."""
    platform = FakePlatform()
    platform.create_script[:] = ["landed_504"]

    outcome = run_dock(
        platform, candidates_of(120), settings=DockingSettings(shard_size=120)
    )

    assert len(platform.of("create")) == 1
    assert "shard_split:0" in outcome.stages[0].notes
    assert statuses_of(outcome) == ["scored"] * 120


def split_run(kind: str) -> tuple[FakePlatform, pd.DataFrame, DockingSettings]:
    """Return a platform, candidates and settings for a call that splits its large shard.

    ``timeout`` splits one shard of 120 ligands after a create that timed out and
    did not land; ``refused`` splits one shard of 32 ligands twice over, because
    the platform refuses a create of more than 8.
    """
    if kind == "timeout":
        platform = FakePlatform()
        platform.create_script[:] = ["timeout_504"]
        return platform, candidates_of(120), DockingSettings(shard_size=120)
    return (
        FakePlatform(max_create_ligands=8),
        candidates_of(32),
        DockingSettings(shard_size=32),
    )


@pytest.mark.parametrize("kind", ["timeout", "refused"])
def test_recall_after_a_split_adopts_the_parts_and_creates_nothing(kind: str) -> None:
    """Calling a finished run again finds the parts of the split shard: nothing is created, confirmed or paid for again."""
    platform, candidates, settings = split_run(kind)
    first = run_dock(platform, candidates, settings=settings)
    calls = len(platform.of("create")), len(platform.of("confirm"))

    again = run_dock(platform, candidates, settings=settings)

    assert (len(platform.of("create")), len(platform.of("confirm"))) == calls
    assert again.committed_cost == pytest.approx(first.committed_cost)
    assert again.committed_cost == pytest.approx(len(candidates))
    pd.testing.assert_frame_equal(first.table, again.table)
    assert again.stages[0].notes == first.stages[0].notes


@pytest.mark.parametrize("kind", ["timeout", "refused"])
def test_recall_after_a_split_under_a_cap_equal_to_the_first_spend_is_not_refused(
    kind: str,
) -> None:
    """The parent shard is not quoted again next to its parts, so the cap that fitted the first call fits the second."""
    platform, candidates, settings = split_run(kind)
    cap = float(len(candidates))
    run_dock(platform, candidates, settings=settings, max_cost=cap)

    again = run_dock(platform, candidates, settings=settings, max_cost=cap)

    assert statuses_of(again) == ["scored"] * len(candidates)
    assert again.committed_cost == pytest.approx(cap)


def test_a_parent_quote_that_lands_after_the_split_is_cancelled_and_never_confirmed() -> (
    None
):
    """A create that landed late next to its own parts is a stale quote: a later call cancels it instead of confirming it."""
    platform, candidates, settings = split_run("timeout")
    run_dock(platform, candidates, settings=settings)
    confirms = len(platform.of("confirm"))
    parent = next(c for c in platform.of("create") if len(c.ligands) == 120)
    late = platform.store(parent.name, list(parent.ligands))["executionId"]

    again = run_dock(platform, candidates, settings=settings)

    assert platform.confirms_of(late) == 0
    assert len(platform.of("confirm")) == confirms
    assert [c.execution_id for c in platform.of("cancel")] == [late]
    assert platform.statuses()[late] == "Cancelled"
    assert len(platform.of("create")) == 3
    assert again.committed_cost == pytest.approx(120.0)
    assert statuses_of(again) == ["scored"] * 120


def test_a_late_parent_quote_is_left_alone_but_never_confirmed_when_quotes_are_kept() -> (
    None
):
    """With cancel_quoted_on_stop off no quote is cancelled, and the stale parent is still never confirmed."""
    platform, candidates, settings = split_run("timeout")
    run_dock(platform, candidates, settings=settings)
    parent = next(c for c in platform.of("create") if len(c.ligands) == 120)
    late = platform.store(parent.name, list(parent.ligands))["executionId"]

    again = run_dock(
        platform, candidates, settings=settings, cancel_quoted_on_stop=False
    )

    assert platform.confirms_of(late) == 0
    assert platform.of("cancel") == []
    assert platform.statuses()[late] == "Quoted"
    assert statuses_of(again) == ["scored"] * 120


def store_late_parent(platform: FakePlatform, *, checks: int | None = 2) -> str:
    """Store the create of the whole shard as it lands after the split, before the platform has quoted it; return its id.

    ``checks`` is the read at which the platform ends its checks and the
    execution becomes a quote; ``None`` leaves it unquoted for good.
    """
    parent = next(c for c in platform.of("create") if len(c.ligands) == 120)
    dto = platform.store(parent.name, list(parent.ligands), status="Created")
    dto["quotationResult"] = None
    if checks is not None:
        dto["_checks"] = checks
    return dto["executionId"]


def test_a_late_parent_that_is_not_quoted_yet_is_never_confirmed_next_to_paid_parts() -> (
    None
):
    """The whole shard's create can land after the split while the platform still checks it: it is neither waited for nor confirmed, for that would pay for the shard a second time."""
    platform, candidates, settings = split_run("timeout")
    run_dock(platform, candidates, settings=settings)
    confirms = len(platform.of("confirm"))
    late = store_late_parent(platform)

    again = run_dock(platform, candidates, settings=settings)

    assert platform.confirms_of(late) == 0
    assert len(platform.of("confirm")) == confirms
    assert [c.execution_id for c in platform.of("cancel")] == [late]
    assert platform.statuses()[late] == "Cancelled"
    assert [c for c in platform.of("get") if c.execution_id == late] == [], (
        "not waited for"
    )
    assert len(platform.of("create")) == 3
    assert again.committed_cost == pytest.approx(120.0)
    assert statuses_of(again) == ["scored"] * 120


def test_a_late_parent_that_is_not_quoted_yet_is_left_alone_when_quotes_are_kept() -> (
    None
):
    """With cancel_quoted_on_stop off nothing is cancelled, and the late parent is still neither waited for nor confirmed."""
    platform, candidates, settings = split_run("timeout")
    run_dock(platform, candidates, settings=settings)
    late = store_late_parent(platform)

    again = run_dock(
        platform, candidates, settings=settings, cancel_quoted_on_stop=False
    )

    assert platform.confirms_of(late) == 0
    assert platform.of("cancel") == []
    assert [c for c in platform.of("get") if c.execution_id == late] == []
    assert platform.statuses()[late] == "Created"
    assert again.committed_cost == pytest.approx(120.0)
    assert statuses_of(again) == ["scored"] * 120


def test_a_late_parent_that_is_not_quoted_yet_does_not_fail_a_call_under_the_cap_of_the_first_spend() -> (
    None
):
    """The late parent is not counted as a shard to pay for, so the cap that fitted the first call fits the second."""
    platform, candidates, settings = split_run("timeout")
    cap = float(len(candidates))
    run_dock(platform, candidates, settings=settings, max_cost=cap)
    late = store_late_parent(platform)

    again = run_dock(platform, candidates, settings=settings, max_cost=cap)

    assert platform.confirms_of(late) == 0
    assert statuses_of(again) == ["scored"] * 120
    assert again.committed_cost == pytest.approx(cap)


def test_the_layout_check_decides_as_the_preparation_does_about_a_late_parent_not_quoted_yet(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Next to its parts a late parent does not stand, so a part that is missing means a create is to come."""
    platform, candidates, settings = split_run("timeout")
    run_dock(platform, candidates, settings=settings)
    missing = platform.exec_id("r0-s0-1")
    platform.dtos[missing]["status"] = "Cancelled"  # gone from the platform
    platform.dtos[missing]["startedAt"] = None
    store_late_parent(platform, checks=None)
    seen: list[bool] = []
    original = sharded_docking._Driver._require_known_layout

    def spy(self: Any, shards: list[Any], rows: pd.DataFrame) -> None:
        seen.extend(self._needs_create(shard, rows) for shard in shards)
        original(self, shards, rows)

    monkeypatch.setattr(sharded_docking._Driver, "_require_known_layout", spy)
    made = len(platform.of("create"))

    run_dock(platform, candidates, settings=settings)

    assert seen == [True]
    assert len(platform.of("create")) == made + 1, "the missing part, and nothing else"


def test_a_shard_docked_under_another_position_adopts_the_paid_execution_not_an_older_unquoted_one() -> (
    None
):
    """Of two executions of the shard's ligands at other positions the one nearer to being paid for is adopted, whichever is older."""
    platform = FakePlatform()
    candidates = candidates_of(4)
    settings = DockingSettings(shard_size=4)
    run_dock(platform, candidates, settings=settings)
    made = platform.of("create")[0]
    platform.dtos[made.execution_id]["name"] = made.name.replace(":r0-s0:", ":r0-s1:")
    platform.dtos[made.execution_id]["createdAt"] = LATER
    waiting = platform.store(
        made.name.replace(":r0-s0:", ":r0-s2:"),
        list(made.ligands),
        status="Created",
        created_at=EARLIER,
    )
    waiting["quotationResult"] = None
    waiting["_checks"] = 2
    calls = len(platform.of("create")), len(platform.of("confirm"))

    again = run_dock(platform, candidates, settings=settings)

    assert (len(platform.of("create")), len(platform.of("confirm"))) == calls
    assert platform.confirms_of(waiting["executionId"]) == 0
    assert again.committed_cost == pytest.approx(4.0)
    assert statuses_of(again) == ["scored"] * 4


def test_a_quote_parked_at_the_planned_position_gives_way_to_a_finished_execution_of_the_same_ligands_elsewhere(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Confirming the quote would dock the same ligands a second time: the execution that stands is adopted and read."""
    platform = FakePlatform()
    candidates = candidates_of(4)
    settings = DockingSettings(shard_size=4)
    run_dock(platform, candidates, settings=settings)
    made = platform.of("create")[0]
    platform.dtos[made.execution_id]["name"] = made.name.replace(":r0-s0:", ":r0-s1:")
    parked = platform.store(
        made.name, list(made.ligands), status="Quoted", created_at=EARLIER
    )
    seen: list[bool] = []
    original = sharded_docking._Driver._require_known_layout

    def spy(self: Any, shards: list[Any], rows: pd.DataFrame) -> None:
        seen.extend(self._needs_create(shard, rows) for shard in shards)
        original(self, shards, rows)

    monkeypatch.setattr(sharded_docking._Driver, "_require_known_layout", spy)
    calls = len(platform.of("create")), len(platform.of("confirm"))

    again = run_dock(platform, candidates, settings=settings)

    assert seen == [False], "the layout check agrees with the preparation"
    assert (len(platform.of("create")), len(platform.of("confirm"))) == calls
    assert platform.confirms_of(parked["executionId"]) == 0
    assert again.committed_cost == pytest.approx(4.0)
    assert statuses_of(again) == ["scored"] * 4


@pytest.mark.parametrize(
    ("elsewhere", "creates"), [("finished", 0), ("quote", 1)], ids=["finished", "quote"]
)
def test_the_layout_check_decides_as_the_preparation_does_about_a_twin_elsewhere(
    monkeypatch: pytest.MonkeyPatch, elsewhere: str, creates: int
) -> None:
    """A finished execution of the shard's ligands at another position means no create is to come although a part is missing; a quote does not."""
    platform, candidates, settings = split_run("timeout")
    run_dock(platform, candidates, settings=settings)
    missing = platform.exec_id("r0-s0-1")
    platform.dtos[missing]["status"] = "Cancelled"  # gone from the platform
    platform.dtos[missing]["startedAt"] = None
    parent = next(c for c in platform.of("create") if len(c.ligands) == 120)
    platform.store(parent.name, list(parent.ligands), status="Quoted")
    twin = platform.store(
        parent.name.replace(":r0-s0:", ":r0-s1:"),
        list(parent.ligands),
        status="Running" if elsewhere == "finished" else "Quoted",
        started=elsewhere == "finished",
    )
    if elsewhere == "finished":
        platform.finish(twin)
    seen: list[bool] = []
    original = sharded_docking._Driver._require_known_layout

    def spy(self: Any, shards: list[Any], rows: pd.DataFrame) -> None:
        seen.extend(self._needs_create(shard, rows) for shard in shards)
        original(self, shards, rows)

    monkeypatch.setattr(sharded_docking._Driver, "_require_known_layout", spy)
    made = len(platform.of("create"))

    again = run_dock(platform, candidates, settings=settings)

    assert seen == [bool(creates)]
    assert len(platform.of("create")) == made + creates
    assert statuses_of(again) == ["scored"] * 120


def test_a_quote_parked_at_the_planned_position_is_kept_next_to_a_quote_elsewhere() -> (
    None
):
    """Two quotes of the same ligands are twins, not a paid execution: the one at the planned position goes on, as before."""
    platform = FakePlatform()
    candidates = candidates_of(4)
    settings = DockingSettings(shard_size=4)
    raises_approval(platform, candidates, settings=settings, max_cost=1.0)
    made = platform.of("create")[0]
    platform.dtos[made.execution_id]["name"] = made.name.replace(":r0-s0:", ":r0-s1:")
    platform.dtos[made.execution_id]["status"] = "Quoted"
    platform.dtos[made.execution_id]["createdAt"] = EARLIER
    here = platform.store(
        made.name, list(made.ligands), status="Quoted", created_at=LATER
    )

    again = run_dock(platform, candidates, settings=settings)

    assert platform.confirms_of(here["executionId"]) == 1
    assert platform.confirms_of(made.execution_id) == 0
    assert statuses_of(again) == ["scored"] * 4


SHARD_TWIN_STATES = ("none", "quote", "unquoted", "finished")
SHARD_TWIN_NEARNESS = {"finished": 0, "quote": 1, "unquoted": 2}


def shard_twin_cases() -> list[Any]:
    """Return every pair of states of the two executions of one shard's ligands, the other one older and younger."""
    cases = []
    for own in SHARD_TWIN_STATES:
        for other in SHARD_TWIN_STATES:
            for older in (False, True):
                if other == "none" and older:
                    continue
                label = f"own-{own}-other-{other}" + ("-older" if older else "")
                cases.append(pytest.param(own, other, older, id=label))
    return cases


def store_shard_twin(
    platform: FakePlatform, name: str, ligands: list[str], state: str, created_at: str
) -> str | None:
    """Store an execution of the ligands in a state (none stores nothing); return its id."""
    if state == "none":
        return None
    if state == "quote":
        return platform.store(name, ligands, created_at=created_at)["executionId"]
    if state == "unquoted":
        dto = platform.store(name, ligands, status="Created", created_at=created_at)
        dto["quotationResult"] = None
        dto["_checks"] = 2
        dto["_after"] = ("Quoted", None)
        return dto["executionId"]
    dto = platform.store(
        name, ligands, status="Running", created_at=created_at, started=True
    )
    platform.finish(dto)
    return dto["executionId"]


@pytest.mark.parametrize(("own", "other", "older"), shard_twin_cases())
def test_a_shard_follows_the_execution_of_its_ligands_nearest_to_being_paid_for(
    own: str, other: str, older: bool
) -> None:
    """Whatever two executions of a shard's ligands exist at two positions, one of them goes on, is confirmed once at most, and the ligands are paid for once."""
    platform = FakePlatform()
    candidates = candidates_of(4)
    settings = DockingSettings(shard_size=4)
    run_dock(platform, candidates, settings=settings)
    made = platform.of("create")[0]
    del platform.dtos[made.execution_id]
    ligands = list(made.ligands)
    own_id = store_shard_twin(platform, made.name, ligands, own, LATER)
    other_id = store_shard_twin(
        platform,
        made.name.replace(":r0-s0:", ":r0-s1:"),
        ligands,
        other,
        EARLIER if older else "2026-01-01T13:00:00.000Z",
    )
    creates, confirms = len(platform.of("create")), len(platform.of("confirm"))

    again = run_dock(platform, candidates, settings=settings)

    own_rank, other_rank = SHARD_TWIN_NEARNESS.get(own), SHARD_TWIN_NEARNESS.get(other)
    if own_rank is not None and (other_rank is None or own_rank <= other_rank):
        chosen, rank = own_id, own_rank
    elif other_rank is not None:
        chosen, rank = other_id, other_rank
    else:
        chosen, rank = None, None
    confirmed = len(platform.of("confirm")) - confirms
    assert len(platform.of("create")) - creates == (1 if chosen is None else 0)
    assert confirmed == (0 if rank == 0 else 1)
    for twin in (own_id, other_id):
        if twin is not None:
            assert platform.confirms_of(twin) == (1 if twin == chosen and rank else 0)
    finished = (own == "finished") + (other == "finished")
    assert again.committed_cost == pytest.approx(4.0 * (finished + (rank != 0)))
    assert statuses_of(again) == ["scored"] * 4


def test_parts_that_were_only_cancelled_quotes_are_not_adopted() -> None:
    """After a stop on the cap the parts are cancelled quotes: a call with a higher cap quotes the shard again, once."""
    platform, candidates, settings = split_run("timeout")
    raises_approval(platform, candidates, settings=settings, max_cost=10.0)
    assert [len(c.ligands) for c in platform.of("create")] == [120, 60, 60]
    assert set(platform.statuses().values()) == {"Cancelled"}

    outcome = run_dock(platform, candidates, settings=settings)

    assert [len(c.ligands) for c in platform.of("create")] == [120, 60, 60, 120]
    assert len(platform.of("confirm")) == 1
    assert statuses_of(outcome) == ["scored"] * 120
    assert outcome.committed_cost == pytest.approx(120.0), "paid once"


def test_a_recall_that_finds_only_the_second_half_of_a_split_shard_adopts_it() -> None:
    """With the first half gone, the second half is still a part: the first is made again and no whole shard is created."""
    platform, candidates, settings = split_run("timeout")
    raises_approval(
        platform,
        candidates,
        settings=settings,
        max_cost=10.0,
        cancel_quoted_on_stop=False,
    )
    assert [len(c.ligands) for c in platform.of("create")] == [120, 60, 60]
    gone, kept = platform.exec_id("r0-s0-0"), platform.exec_id("r0-s0-1")
    original = creates_with_index(platform, "r0-s0-0")[0]
    platform.dtos[gone]["status"] = "Cancelled"  # cancelled outside this driver
    made = len(platform.of("create"))

    outcome = run_dock(platform, candidates, settings=settings)

    recall = platform.of("create")[made:]
    assert [len(c.ligands) for c in recall] == [60], "the first half only"
    assert (recall[0].name, recall[0].ligands) == (original.name, original.ligands)
    assert platform.confirms_of(kept) == 1, "the quote of the second half was adopted"
    assert platform.confirms_of(platform.exec_id("r0-s0-0", nth=1)) == 1
    assert platform.confirms_of(gone) == 0
    assert platform.of("cancel") == []
    assert statuses_of(outcome) == ["scored"] * 120
    assert outcome.committed_cost == pytest.approx(120.0)


def test_a_parent_that_was_confirmed_is_adopted_and_its_parts_are_left_alone() -> None:
    """If the parent itself is running, it is the shard: the parts that are still only quotes are not confirmed too."""
    platform, candidates, settings = split_run("timeout")

    def stop_before_the_first_confirm() -> None:
        if len(platform.of("create")) >= 3:
            raise RuntimeError("the first call ends after quoting the parts")

    with pytest.raises(RuntimeError):
        run_dock(
            platform,
            candidates,
            settings=settings,
            token_check=stop_before_the_first_confirm,
            cancel_quoted_on_stop=False,
        )
    parent = next(c for c in platform.of("create") if len(c.ligands) == 120)
    running = platform.store(
        parent.name, list(parent.ligands), status="Running", started=True
    )["executionId"]
    parts = [c.execution_id for c in platform.of("create") if len(c.ligands) == 60]

    again = run_dock(platform, candidates, settings=settings)

    assert platform.of("confirm") == []
    assert [platform.statuses()[part] for part in parts] == ["Quoted", "Quoted"]
    assert platform.statuses()[running] == "Completed"
    assert len(platform.of("create")) == 3
    assert again.committed_cost == pytest.approx(120.0)
    assert statuses_of(again) == ["scored"] * 120


# -- resume --------------------------------------------------------------------------------

ONE_BY_ONE = DockingSettings(shard_size=4, max_parallel_shards=1)


def test_resume_adopts_running_shard_and_does_not_requote() -> None:
    """A call that stopped while a shard ran is resumed: the shard is adopted, not quoted or confirmed again."""
    platform = FakePlatform()
    platform.wait_script[:] = ["timeout"] * 200

    with pytest.raises(StageError):
        run_dock(
            platform,
            candidates_of(9),
            settings=DockingSettings(
                shard_size=4, max_parallel_shards=1, shard_timeout_seconds=0.05
            ),
        )
    running = platform.exec_id("r0-s0")
    assert platform.statuses()[running] == "Running"
    platform.wait_script.clear()

    outcome = run_dock(platform, candidates_of(9), settings=ONE_BY_ONE)

    assert len(creates_with_index(platform, "r0-s0")) == 1, (
        "the running shard was not quoted again"
    )
    assert platform.confirms_of(running) == 1
    assert statuses_of(outcome) == ["scored"] * 9
    assert outcome.committed_cost == pytest.approx(9.0)


def test_resume_adopts_a_finished_shard_without_waiting_for_it() -> None:
    """A shard that already finished is adopted, its results are waited for and read, and it is not run again."""
    platform = FakePlatform()

    def stop_before_second_wave() -> None:
        if len(platform.of("confirm")) == 1:
            raise RuntimeError("stopped between waves")

    with pytest.raises(RuntimeError):
        run_dock(
            platform,
            candidates_of(9),
            settings=ONE_BY_ONE,
            token_check=stop_before_second_wave,
        )
    done = platform.exec_id("r0-s0")
    assert platform.statuses()[done] == "Completed"
    waits_before = len([c for c in platform.of("wait") if c.execution_id == done])

    outcome = run_dock(platform, candidates_of(9), settings=ONE_BY_ONE)

    assert len(creates_with_index(platform, "r0-s0")) == 1
    assert platform.confirms_of(done) == 1
    assert (
        len([c for c in platform.of("wait") if c.execution_id == done]) == waits_before
    )
    assert statuses_of(outcome) == ["scored"] * 9


def test_resume_reads_a_failed_shard_and_does_not_recreate_it() -> None:
    """A shard that failed with some poses is read as it is on a resume: never created, confirmed or paid for again."""
    platform = FakePlatform()
    platform.verdict = verdict_for(
        **{"r0-s0": Verdict("Failed", scored=["L000"], reason=FAILURE)}
    )
    raises_approval(platform, candidates_of(4), max_cost=4.5)
    failed = platform.exec_id("r0-s0")
    assert platform.statuses()[failed] == "Failed"

    outcome = run_dock(platform, candidates_of(4), max_cost=100.0)

    assert len(creates_with_index(platform, "r0-s0")) == 1
    assert platform.confirms_of(failed) == 1, (
        "the failed shard was never confirmed again"
    )
    assert len(creates_with_index(platform, "r1-s0")) == 2, (
        "the gap was quoted again after the stop"
    )
    assert statuses_of(outcome) == ["scored"] * 4
    assert outcome.committed_cost == pytest.approx(4.0 + 3.0)


def test_resume_after_cap_stop_requotes_cancelled_quotes_and_respects_the_ledger() -> (
    None
):
    """Quotes cancelled by a stop on the cap cost nothing, are made again on resume, and are not counted twice."""
    platform = FakePlatform()
    raises_approval(platform, candidates_of(9), max_cost=5.0)
    assert CostLedger.from_executions(listing_of(platform), 9.0).committed == 0.0

    outcome = run_dock(platform, candidates_of(9), max_cost=9.0)

    assert len(platform.of("create")) == 6
    assert len(platform.of("confirm")) == 3
    assert outcome.committed_cost == pytest.approx(9.0)
    assert statuses_of(outcome) == ["scored"] * 9


UNFINISHED_CONFIRM = {
    "code": "CancelledStaleClaim",
    "message": "Cancelled a Created execution whose confirm claim went stale.",
    "detail": {"billingTransactionRecorded": False},
}
"""The status reason of an execution the platform cancelled because its confirmation never finished."""


def test_a_shard_cancelled_after_an_unfinished_confirm_counts_against_the_cap_on_resume() -> (
    None
):
    """The platform cannot say whether the confirmation charged before it died, so the resume treats the quote as spent.

    A resume that read the execution as a quote cancelled before it ran would
    confirm the same shard again under a cap that has room for one shard only,
    and could pay for it twice.
    """
    platform = FakePlatform()
    raises_approval(platform, candidates_of(4), max_cost=0.5)
    (stale,) = platform.statuses()
    assert platform.dtos[stale]["startedAt"] is None
    platform.dtos[stale]["statusReason"] = UNFINISHED_CONFIRM
    assert CostLedger.from_executions(listing_of(platform), 9.0).committed == (
        pytest.approx(4.0)
    )

    error = raises_approval(platform, candidates_of(4), max_cost=5.0)

    assert error.committed == pytest.approx(4.0)
    assert error.quoted == pytest.approx(4.0)
    assert platform.of("confirm") == [], "nothing was confirmed under the cap"

    outcome = run_dock(platform, candidates_of(4), max_cost=8.0)

    assert len(platform.of("confirm")) == 1
    assert outcome.committed_cost == pytest.approx(8.0)
    assert statuses_of(outcome) == ["scored"] * 4


def test_a_cancelled_quote_with_no_reason_does_not_take_room_under_the_cap(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The same resume without the reason is the free cancel it always was: the shard is quoted and confirmed again, with nothing said about a charge."""
    platform = FakePlatform()
    raises_approval(platform, candidates_of(4), max_cost=0.5)

    with caplog.at_level("WARNING", logger="deeporigin.drug_discovery.sharded_docking"):
        outcome = run_dock(platform, candidates_of(4), max_cost=5.0)

    assert len(platform.of("confirm")) == 1
    assert outcome.committed_cost == pytest.approx(4.0)
    assert not [r for r in caplog.records if "confirmation" in r.getMessage()]


def test_the_ledger_names_the_executions_cancelled_after_an_unfinished_confirm(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The warning carries the execution ids, so the charge can be looked for in billing."""
    platform = FakePlatform()
    raises_approval(platform, candidates_of(4), max_cost=0.5)
    (stale,) = platform.statuses()
    platform.dtos[stale]["statusReason"] = UNFINISHED_CONFIRM

    with caplog.at_level("WARNING", logger="deeporigin.drug_discovery.sharded_docking"):
        CostLedger.from_executions(listing_of(platform), 9.0)

    messages = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert len(messages) == 1
    assert stale in messages[0]
    assert "cannot say whether the organization was charged" in messages[0]
    assert "raise max_cost" in messages[0]


def test_resume_never_exceeds_cap_across_two_processes() -> None:
    """What the first call confirmed counts against the cap of the next call, which stops where it would overspend."""
    platform = FakePlatform()

    def stop_before_second_wave() -> None:
        if len(platform.of("confirm")) == 1:
            raise RuntimeError("the first process ends here")

    with pytest.raises(RuntimeError):
        run_dock(
            platform,
            candidates_of(9),
            max_cost=9.0,
            settings=ONE_BY_ONE,
            token_check=stop_before_second_wave,
        )
    assert CostLedger.from_executions(listing_of(platform), 9.0).committed == 3.0

    error = raises_approval(
        platform, candidates_of(9), max_cost=5.0, settings=ONE_BY_ONE
    )

    assert error.committed == pytest.approx(3.0), "the first call's confirm is counted"
    assert error.quoted == pytest.approx(6.0)
    assert len(platform.of("confirm")) == 1, "the second call confirmed nothing"

    outcome = run_dock(platform, candidates_of(9), max_cost=9.0, settings=ONE_BY_ONE)

    assert len(platform.of("confirm")) == 3
    assert outcome.committed_cost == pytest.approx(9.0)


def test_resume_with_changed_parameters_is_refused() -> None:
    """The same run id with other inputs is refused, naming the step; nothing is confirmed."""
    platform = FakePlatform()
    raises_approval(
        platform, candidates_of(4), max_cost=1.0, cancel_quoted_on_stop=False
    )

    with pytest.raises(RunMismatchError):
        run_dock(
            platform, candidates_of(4), settings=DockingSettings(shard_size=4, effort=3)
        )
    with pytest.raises(RunMismatchError):
        run_dock(platform, candidates_of(4, first=100))

    assert platform.of("confirm") == []


def pose_entity(path: str, result_id: str | None) -> SimpleNamespace:
    """Return a stand-in for a synced reference pose with the given file and result id."""
    return SimpleNamespace(
        id=REFERENCE_ID,
        remote_path=path,
        sync=lambda **kwargs: None,
        properties={} if result_id is None else {"pose_result_id": result_id},
    )


CHANGED_INPUTS = {
    # Every setting that is handed to the docking tool and is part of a shard's
    # identity, plus the entities and the pocket. ``batch_size`` is handed over
    # too and is deliberately absent; the test below keeps that in step.
    "effort": {"settings": DockingSettings(shard_size=4, effort=3)},
    "constraint_energy": {
        "settings": DockingSettings(shard_size=4, constraint_energy=9.0)
    },
    "mcs_smarts": {"settings": DockingSettings(shard_size=4, mcs_smarts="[#6]")},
    "mcs_smiles": {"settings": DockingSettings(shard_size=4, mcs_smiles="CC")},
    "tool_version": {"settings": DockingSettings(shard_size=4, tool_version="9.9")},
    "protein": {"protein": entity("protein-2")},
    "reference_ligand": {"reference_ligand": entity("reference-2")},
    "reference_ligand_file": {
        "reference_ligand": SimpleNamespace(
            id=REFERENCE_ID, remote_path="files/other", sync=lambda **kwargs: None
        )
    },
    "reference_pose_file": {"reference_pose": pose_entity("files/other-pose", None)},
    "reference_pose_id": {"reference_pose": pose_entity("files/x", "p2")},
    "pocket_centre": {"pocket": moved_pocket()},
    "pocket_box": {"pocket": resized_pocket()},
}


def test_a_resume_with_another_batch_size_adopts_what_exists() -> None:
    """batch_size is not part of a shard's identity: the resume adopts, and the shard keeps the value it was made with."""
    platform = FakePlatform()
    raises_approval(
        platform,
        candidates_of(4),
        max_cost=1.0,
        cancel_quoted_on_stop=False,
        settings=DockingSettings(shard_size=4, batch_size=8),
    )
    sent = [call.batch_size for call in platform.of("create")]

    outcome = run_dock(
        platform,
        candidates_of(4),
        settings=DockingSettings(shard_size=4, batch_size=32),
        max_cost=100.0,
    )

    assert sent == [8]
    assert len(platform.of("create")) == 1, "the quote that exists is adopted"
    assert statuses_of(outcome) == ["scored"] * 4


def test_the_batch_size_is_the_one_passed_setting_outside_a_shard_s_identity() -> None:
    """Adding a passed setting to the name, or leaving one out, has to be a deliberate act.

    The cases above refuse a resume for every input a name records. This keeps
    them in step with the settings the tool is handed, so that a setting added
    to either side without the other fails here rather than silently refusing,
    or silently adopting, every resume in flight.
    """
    passed = set(sharded_docking._PASSED_SETTINGS)

    assert passed - set(CHANGED_INPUTS) == {"batch_size"}
    assert "batch_size" not in sharded_docking._DEFAULTED_SETTINGS
    params = sharded_docking._fixed_params(
        entity(PROTEIN_ID),
        POCKET,
        entity(REFERENCE_ID),
        pose_entity("files/x", None),
        DockingSettings(shard_size=4, batch_size=16),
    )
    assert "batch_size" not in params
    assert passed - {"batch_size"} <= set(params)


def test_the_shards_dock_in_the_lab_frame_box_of_a_pocket_that_also_has_an_oriented_box() -> (
    None
):
    """The tool is not handed a rotation, so an oriented box would put the search box in the wrong place."""
    oriented = Pocket(
        center=[1.0, 2.0, 3.0],
        box_size_x=20.0,
        box_size_y=21.0,
        box_size_z=22.0,
        box=PocketBox(
            box_size_x=12.0,
            box_size_y=13.0,
            box_size_z=14.0,
            rotation_deg=[10.0, 20.0, 30.0],
        ),
    )

    params = sharded_docking._fixed_params(
        entity(PROTEIN_ID),
        oriented,
        entity(REFERENCE_ID),
        pose_entity("files/x", None),
        DockingSettings(shard_size=4),
    )

    assert params["pocket"] == {
        "center": [1.0, 2.0, 3.0],
        "box": [20.0, 21.0, 22.0],
    }


@pytest.mark.parametrize("name", list(CHANGED_INPUTS))
def test_resume_under_any_changed_input_is_refused_and_confirms_nothing(
    name: str,
) -> None:
    """A parked quote made under other inputs is never adopted: the run id is refused, whichever input changed."""
    platform = FakePlatform()
    raises_approval(
        platform, candidates_of(4), max_cost=1.0, cancel_quoted_on_stop=False
    )

    with pytest.raises(RunMismatchError):
        run_dock(platform, candidates_of(4), **CHANGED_INPUTS[name])

    assert platform.of("confirm") == []
    assert set(platform.statuses().values()) == {"Quoted"}


def test_a_finished_run_called_again_with_another_reference_pose_is_refused() -> None:
    """The results of one pose are never returned for another: nothing is created or confirmed."""
    platform = FakePlatform()
    run_dock(platform, candidates_of(9), max_cost=9.0)
    creates, confirms = len(platform.of("create")), len(platform.of("confirm"))

    with pytest.raises(RunMismatchError, match="other inputs"):
        run_dock(
            platform,
            candidates_of(9),
            max_cost=9.0,
            reference_pose=pose_entity("files/other-pose", "p9"),
        )

    assert (len(platform.of("create")), len(platform.of("confirm"))) == (
        creates,
        confirms,
    )


def counts(platform: FakePlatform) -> tuple[int, int]:
    """Return how many creates and confirms the fake platform has recorded."""
    return len(platform.of("create")), len(platform.of("confirm"))


def paid_parts_run() -> tuple[FakePlatform, DockOutcome]:
    """Dock 24 ligands in shards of 8 on a platform that refuses a create above 4 ligands.

    Every shard is split in two parts of 4, so six executions are paid for.
    """
    platform = FakePlatform(max_create_ligands=4)
    outcome = run_dock(
        platform,
        candidates_of(24),
        settings=DockingSettings(shard_size=8),
        max_cost=100.0,
    )
    assert counts(platform) == (9, 6)
    return platform, outcome


def test_a_smaller_shard_size_after_a_split_adopts_the_parts_and_pays_nothing_twice() -> (
    None
):
    """Shards of 4 are the parts the first call made: they are adopted, not made and paid again."""
    platform, first = paid_parts_run()

    again = run_dock(
        platform,
        candidates_of(24),
        settings=DockingSettings(shard_size=4),
        max_cost=100.0,
    )

    assert counts(platform) == (9, 6), "no create and no confirm"
    assert again.committed_cost == pytest.approx(24.0)
    assert statuses_of(again) == ["scored"] * 24
    assert list(again.table["pose_score"]) == list(first.table["pose_score"])
    assert set(platform.statuses().values()) == {"Completed"}


def paid_parts_of_eight() -> FakePlatform:
    """Dock 32 ligands in shards of 16 on a platform that refuses a create above 8 ligands.

    Every shard is split in two parts of 8, so four executions are paid for.
    """
    platform = FakePlatform(max_create_ligands=8)
    outcome = run_dock(
        platform,
        candidates_of(32),
        settings=DockingSettings(shard_size=16),
        max_cost=100.0,
    )
    assert counts(platform) == (6, 4)
    assert outcome.committed_cost == pytest.approx(32.0)
    return platform


def test_a_shard_size_equal_to_the_part_size_adopts_the_parts() -> None:
    """Shards of 8 are exactly the parts a split made, so they are adopted although no shard sits at their position."""
    platform = paid_parts_of_eight()

    again = run_dock(
        platform,
        candidates_of(32),
        settings=DockingSettings(shard_size=8),
        max_cost=100.0,
    )

    assert counts(platform) == (6, 4), "no create and no confirm"
    assert again.committed_cost == pytest.approx(32.0)
    assert statuses_of(again) == ["scored"] * 32


def test_a_resume_at_another_shard_size_says_which_setting_to_restore() -> None:
    """Shards of another size hold other ligands at a position that exists: the advice names shard_size."""
    platform = FakePlatform()
    run_dock(
        platform,
        candidates_of(8),
        settings=DockingSettings(shard_size=4),
        max_cost=100.0,
    )
    before = counts(platform)

    with pytest.raises(RunMismatchError) as caught:
        run_dock(
            platform,
            candidates_of(8),
            settings=DockingSettings(shard_size=8),
            max_cost=100.0,
        )

    assert counts(platform) == before, "nothing was created or confirmed"
    assert "shard_size" in caught.value.footer
    assert "new run id" in caught.value.footer
    assert "second time" in caught.value.footer, "a new run id pays again"
    assert caught.value.step == "dock"


def test_a_resume_at_a_smaller_shard_size_says_which_setting_to_restore() -> None:
    """The same advice when the second call plans smaller shards than the first."""
    platform = FakePlatform()
    run_dock(
        platform,
        candidates_of(8),
        settings=DockingSettings(shard_size=8),
        max_cost=100.0,
    )
    before = counts(platform)

    with pytest.raises(RunMismatchError) as caught:
        run_dock(
            platform,
            candidates_of(8),
            settings=DockingSettings(shard_size=4),
            max_cost=100.0,
        )

    assert counts(platform) == before
    assert "shard_size" in caught.value.footer


def test_another_shard_size_after_a_stop_that_cancelled_every_quote_starts_the_shards_again() -> (
    None
):
    """With nothing live left at a position, another shard size is not refused, and the shard is paid once."""
    platform = FakePlatform()
    raises_approval(
        platform,
        candidates_of(8),
        settings=DockingSettings(shard_size=4),
        max_cost=1.0,
    )
    assert len(platform.of("create")) == 2
    assert set(platform.statuses().values()) == {"Cancelled"}, "the stop cancelled both"
    assert len(platform.of("confirm")) == 0, "nothing was paid"

    outcome = run_dock(
        platform,
        candidates_of(8),
        settings=DockingSettings(shard_size=8),
        max_cost=100.0,
    )

    assert [len(c.ligands) for c in platform.of("create")] == [4, 4, 8]
    assert len(platform.of("confirm")) == 1, "only the new shard was confirmed"
    assert statuses_of(outcome) == ["scored"] * 8
    assert outcome.committed_cost == pytest.approx(8.0), "paid once"


def test_a_shard_size_that_matches_no_part_of_a_split_is_refused_before_any_create() -> (
    None
):
    """Shards of 6 would dock ligands that the parts of 4 paid for, so nothing is created."""
    platform, _ = paid_parts_run()

    with pytest.raises(RunMismatchError, match="paid docking execution") as caught:
        run_dock(
            platform,
            candidates_of(24),
            settings=DockingSettings(shard_size=6),
            max_cost=100.0,
        )

    assert counts(platform) == (9, 6)
    message = str(caught.value)
    assert "r0-s0-0" in message and "up to 6 ligands" in message
    assert "Nothing of this round was created or confirmed" in message
    assert caught.value.step == "dock"


def test_a_resume_that_regroups_the_ligands_is_refused_before_any_create_although_one_shard_matches() -> (
    None
):
    """Ten ligands in shards of 4 plan 4, 3 and 3: the first shard is the one the run paid for.

    The second shard sits at a position the run holds with other ligands, and the
    third is new. The call is refused as a whole, before the third is created or
    confirmed, and not after it has created the shard that does not match.
    """
    platform = FakePlatform()
    run_dock(
        platform,
        candidates_of(8),
        settings=DockingSettings(shard_size=4),
        max_cost=100.0,
    )
    before = counts(platform)
    assert before == (2, 2)

    with pytest.raises(
        RunMismatchError, match=r"\('r0-s1'\) already exists in this run with other"
    ):
        run_dock(
            platform,
            candidates_of(10),
            settings=DockingSettings(shard_size=4),
            max_cost=100.0,
        )

    assert counts(platform) == before, "nothing was created or confirmed"


def test_a_resume_with_fewer_candidates_adopts_the_parts_of_an_earlier_split() -> None:
    """Fewer candidates at a smaller shard size still find the parts a split left, and pay nothing twice."""
    platform = FakePlatform(max_create_ligands=8)
    run_dock(
        platform,
        candidates_of(32),
        settings=DockingSettings(shard_size=16),
        max_cost=100.0,
    )
    before = counts(platform)

    outcome = run_dock(
        platform,
        candidates_of(32).iloc[:24],
        settings=DockingSettings(shard_size=8),
        max_cost=100.0,
    )

    assert counts(platform) == before
    assert statuses_of(outcome) == ["scored"] * 24


def test_a_resume_whose_first_half_changed_names_the_setting_to_restore() -> None:
    """Changing the ligands of the first half of a shard is refused with the setting to restore, and nothing is sent."""
    platform = FakePlatform(max_create_ligands=8)
    first = candidates_of(16)
    run_dock(platform, first, settings=DockingSettings(shard_size=16), max_cost=100.0)
    before = counts(platform)
    changed = first.copy()
    changed["ligand_id"] = [
        f"X{i:03d}" if i < 8 else v for i, v in enumerate(first["ligand_id"])
    ]

    with pytest.raises(RunMismatchError) as info:
        run_dock(
            platform,
            changed,
            settings=DockingSettings(shard_size=16),
            max_cost=100.0,
        )

    assert "shard_size" in info.value.footer
    assert counts(platform) == before


def test_a_call_that_only_adopts_the_parts_of_a_split_is_not_refused() -> None:
    """With nothing to create, paid executions that this layout does not cover do not stop the call."""
    platform, _ = paid_parts_run()
    before = counts(platform)

    outcome = run_dock(
        platform,
        candidates_of(8),
        settings=DockingSettings(shard_size=4),
        max_cost=100.0,
    )

    assert counts(platform) == before, "nothing created and nothing confirmed"
    assert statuses_of(outcome) == ["scored"] * 8


def test_a_call_that_only_adopts_the_quotes_it_left_parked_is_not_refused() -> None:
    """Adopting a parked quote creates nothing, so another call's paid execution does not stop the resume.

    The first call leaves both quotes parked when the cap refuses the round, and
    another call of the run has paid for work of its own in the meantime. The
    resume has only quotes to adopt, so there is nothing it could dock twice.
    """
    platform = FakePlatform()
    spend = platform.on_list(
        spend_elsewhere(platform, 4.0), when=platform.quoted(2), nth=1
    )
    raises_approval(
        platform, candidates_of(8), max_cost=5.0, cancel_quoted_on_stop=False
    )
    assert spend.fired
    assert set(platform.statuses().values()) == {"Quoted", "Running"}
    before = counts(platform)

    outcome = run_dock(platform, candidates_of(8), max_cost=100.0)

    assert len(platform.of("create")) == before[0], "the parked quotes were adopted"
    assert len(platform.of("confirm")) == before[1] + 2
    assert statuses_of(outcome) == ["scored"] * 8


def two_level_split_run() -> FakePlatform:
    """Dock 16 ligands as one shard that has to be split twice, down to four parts of 4."""
    platform = FakePlatform(max_create_ligands=4)
    run_dock(
        platform,
        candidates_of(16),
        settings=DockingSettings(shard_size=16),
        max_cost=100.0,
    )
    assert counts(platform) == (7, 4), counts(platform)
    return platform


def test_a_resume_after_a_two_level_split_adopts_the_parts_and_creates_only_the_rest() -> (
    None
):
    """The parts of a part belong to a shard's layout too, so a resume that grows the run adopts them."""
    platform = two_level_split_run()
    made = len(platform.of("create"))

    outcome = run_dock(
        platform,
        candidates_of(32),
        settings=DockingSettings(shard_size=16),
        max_cost=100.0,
    )

    assert statuses_of(outcome) == ["scored"] * 32
    docked = {f"L{i:03d}" for i in range(16)}
    again = [
        call
        for call in platform.of("create")[made:]
        if docked.intersection(call.ligands)
    ]
    assert again == [], "no ligand of the adopted parts was created again"


def test_a_resume_at_the_size_of_the_parts_creates_only_what_is_new() -> None:
    """A shard whose ligands an earlier layout docked at another position is adopted, so only the new shard is created."""
    platform = two_level_split_run()
    made = len(platform.of("create"))

    outcome = run_dock(
        platform,
        candidates_of(20),
        settings=DockingSettings(shard_size=4),
        max_cost=100.0,
    )

    assert statuses_of(outcome) == ["scored"] * 20
    later = platform.of("create")[made:]
    assert [set(call.ligands) for call in later] == [
        {f"L{i:03d}" for i in range(16, 20)}
    ], "the sixteen that were docked are adopted where the earlier layout put them"


def test_a_shorter_list_at_the_size_of_the_parts_is_not_refused() -> None:
    """A round holds a paid shard this call does not reach, but every shard it plans was docked under another layout, so nothing is created and nothing is refused."""
    platform = two_level_split_run()
    run_dock(
        platform,
        candidates_of(20),
        settings=DockingSettings(shard_size=4),
        max_cost=100.0,
    )
    before = counts(platform)

    outcome = run_dock(
        platform,
        candidates_of(16),
        settings=DockingSettings(shard_size=4),
        max_cost=100.0,
    )

    assert counts(platform) == before, "nothing was created or confirmed again"
    assert statuses_of(outcome) == ["scored"] * 16


def test_a_shorter_list_after_an_isolation_is_not_refused() -> None:
    """The round paid for a shard this call no longer reaches, but the shard it plans is found by its stored rejection and its paid parts, so nothing is created."""
    platform = FakePlatform(rejections={"L003": UNSUPPORTED_ELEMENT})
    run_dock(platform, candidates_of(16), settings=ISOLATING)
    before = counts(platform)

    outcome = run_dock(platform, candidates_of(8), settings=ISOLATING)

    assert counts(platform) == before, "nothing was created or confirmed again"
    assert statuses_of(outcome).count("scored") == 7
    assert statuses_of(outcome)[3] == "failed"


def test_a_run_that_grows_after_an_isolation_knows_the_parts_it_paid_for() -> None:
    """The halves the isolation paid for go down to one ligand, and a later call's layout has to contain them."""
    platform = FakePlatform(rejections={"L003": UNSUPPORTED_ELEMENT})
    first = run_dock(platform, candidates_of(8), settings=ISOLATING)
    assert first.committed_cost == pytest.approx(7.0)
    sizes = sorted(
        len(platform.ligands_of(platform.dtos[call.execution_id]))
        for call in platform.of("confirm")
    )
    assert sizes == [1, 2, 4], "the parts that were paid for go below the shard floor"
    made = len(platform.of("create"))

    outcome = run_dock(platform, candidates_of(16), settings=ISOLATING)

    assert statuses_of(outcome).count("scored") == 15
    assert statuses_of(outcome)[3] == "failed"
    docked = {f"L{i:03d}" for i in range(8)}
    again = [
        call
        for call in platform.of("create")[made:]
        if docked.intersection(call.ligands)
    ]
    assert again == [], "nothing of the first eight was created again"
    assert outcome.committed_cost == pytest.approx(15.0)


def test_a_larger_shard_size_after_a_split_is_refused_before_any_create() -> None:
    """A shard of 32 would have halves of 16 at the positions of the parts of 8."""
    platform = FakePlatform(max_create_ligands=8)
    run_dock(
        platform,
        candidates_of(32),
        settings=DockingSettings(shard_size=16),
        max_cost=100.0,
    )
    before = counts(platform)

    with pytest.raises(RunMismatchError):
        run_dock(
            platform,
            candidates_of(32),
            settings=DockingSettings(shard_size=32),
            max_cost=100.0,
        )

    assert counts(platform) == before


def test_paid_executions_that_the_candidates_no_longer_reach_do_not_stop_a_call_with_nothing_to_create() -> (
    None
):
    """A shorter candidate list that keeps the first shards the same adopts them and creates nothing."""
    platform = FakePlatform()
    run_dock(
        platform,
        candidates_of(24),
        settings=DockingSettings(shard_size=8),
        max_cost=100.0,
    )
    before = counts(platform)

    outcome = run_dock(
        platform,
        candidates_of(16),
        settings=DockingSettings(shard_size=8),
        max_cost=100.0,
    )

    assert counts(platform) == before
    assert statuses_of(outcome) == ["scored"] * 16


def halved_run() -> tuple[FakePlatform, DockOutcome]:
    """Dock 8 ligands in one shard that fails with no pose, then again in halves that work."""
    platform = FakePlatform()
    platform.verdict = lambda dto, ids: (
        Verdict("Failed", scored=[], reason=FAILURE) if len(ids) == 8 else Verdict()
    )
    outcome = run_dock(
        platform,
        candidates_of(8),
        settings=DockingSettings(shard_size=8),
        max_cost=100.0,
    )
    assert counts(platform) == (3, 3)
    return platform, outcome


def test_a_shard_size_that_plans_the_same_shards_adopts_the_halves_too() -> None:
    """The halves follow the shard that failed, so a size that plans the same round adopts them and pays nothing."""
    platform, first = halved_run()

    again = run_dock(
        platform,
        candidates_of(8),
        settings=DockingSettings(shard_size=16),
        max_cost=100.0,
    )

    assert counts(platform) == (3, 3), "no create and no confirm"
    assert again.committed_cost == first.committed_cost


def test_a_shard_size_that_plans_another_round_zero_is_still_refused() -> None:
    """A size that splits round 0 differently holds other ligands at a position that exists."""
    platform = FakePlatform()
    platform.verdict = lambda dto, ids: (
        Verdict("Failed", scored=[], reason=FAILURE) if len(ids) == 16 else Verdict()
    )
    run_dock(
        platform,
        candidates_of(16),
        settings=DockingSettings(shard_size=16),
        max_cost=100.0,
    )
    before = counts(platform)

    with pytest.raises(RunMismatchError):
        run_dock(
            platform,
            candidates_of(16),
            settings=DockingSettings(shard_size=8),
            max_cost=100.0,
        )

    assert counts(platform) == before


def test_another_shard_size_that_halves_the_failed_shard_the_same_way_pays_nothing_twice() -> (
    None
):
    """A size whose half still gives shards of 4 reproduces the second try, which is adopted."""
    platform, first = halved_run()

    again = run_dock(
        platform,
        candidates_of(8),
        settings=DockingSettings(shard_size=12),
        max_cost=100.0,
    )

    assert counts(platform) == (3, 3)
    assert statuses_of(again) == ["scored"] * 8
    assert again.committed_cost == pytest.approx(first.committed_cost)


def test_resume_of_a_finished_run_with_a_lower_cap_reads_it_and_spends_nothing() -> (
    None
):
    """With nothing parked there is nothing to confirm: a lower cap does not stop reading a finished run."""
    platform = FakePlatform()
    first = run_dock(platform, candidates_of(9), max_cost=9.0)
    confirms = len(platform.of("confirm"))

    again = run_dock(platform, candidates_of(9), max_cost=2.0)

    assert len(platform.of("confirm")) == confirms
    assert len(platform.of("create")) == 3
    pd.testing.assert_frame_equal(first.table, again.table)
    assert again.committed_cost == pytest.approx(9.0)


def test_resume_with_a_lower_cap_stops_when_something_is_still_parked() -> None:
    """If a quote is still parked, the committed cost above the lower cap stops the call before any confirm."""
    platform = FakePlatform()

    def stop_before_second_wave() -> None:
        if len(platform.of("confirm")) == 1:
            raise RuntimeError("the first process ends here")

    with pytest.raises(RuntimeError):
        run_dock(
            platform,
            candidates_of(9),
            max_cost=9.0,
            settings=ONE_BY_ONE,
            token_check=stop_before_second_wave,
        )
    confirms = len(platform.of("confirm"))

    error = raises_approval(
        platform, candidates_of(9), max_cost=2.0, settings=ONE_BY_ONE
    )

    assert error.committed == pytest.approx(3.0)
    assert len(platform.of("confirm")) == confirms


def test_a_cap_refusal_of_a_run_that_has_spent_says_what_stands() -> None:
    """The refusal names what the run has committed, so it does not say that nothing was spent."""
    platform = FakePlatform()

    def stop_before_second_wave() -> None:
        if len(platform.of("confirm")) == 1:
            raise RuntimeError("the first process ends here")

    with pytest.raises(RuntimeError):
        run_dock(
            platform,
            candidates_of(9),
            max_cost=9.0,
            settings=ONE_BY_ONE,
            token_check=stop_before_second_wave,
        )

    error = raises_approval(
        platform, candidates_of(9), max_cost=2.0, settings=ONE_BY_ONE
    )

    message = error.user_message
    assert "already committed 3.00" in message
    assert (
        "Nothing was confirmed in this round, and what the run has already "
        "committed stands." in message
    )
    assert "nothing was spent" not in message


def test_a_cap_refusal_of_a_run_that_has_spent_nothing_claims_no_more() -> None:
    """With nothing committed, the refusal says only that nothing of the round was confirmed."""
    platform = FakePlatform()

    error = raises_approval(platform, candidates_of(4), max_cost=1.0)

    message = error.user_message
    assert "already committed 0.00" in message
    assert "Nothing was confirmed in this round." in message
    assert "stands" not in message


def test_plain_recall_of_a_completed_multi_round_run_changes_nothing() -> None:
    """Calling a finished run again, with gap rounds behind it, reads the same result and spends nothing."""
    platform = FakePlatform()
    platform.verdict = verdict_for(
        **{
            "r0-s0": Verdict(scored=["L000", "L003"]),
            "r1-s0": Verdict(scored=["L001"]),
        }
    )
    first = run_dock(platform, candidates_of(4))
    calls = len(platform.of("create")), len(platform.of("confirm"))
    assert calls == (3, 3)
    assert "rounds:3" in first.stages[0].notes

    again = run_dock(platform, candidates_of(4))

    assert (len(platform.of("create")), len(platform.of("confirm"))) == calls
    pd.testing.assert_frame_equal(first.table, again.table)
    assert again.stages[0].notes == first.stages[0].notes
    assert again.committed_cost == first.committed_cost


def test_a_pose_that_turns_up_late_for_an_earlier_round_is_found_by_the_next_read() -> (
    None
):
    """A gap round reads every execution of the rounds before it too, so a pose that became readable meanwhile is kept."""
    platform = FakePlatform()
    platform.verdict = never_scored("L003")

    def publish_the_pose_of_the_first_round() -> None:
        first_round = platform.dtos[platform.exec_id("r0-s0")]
        platform.publish(first_round, Verdict(scored=["L003"]))

    # the first listing after the gap round's create comes after the first round was read
    late = platform.on_list(
        publish_the_pose_of_the_first_round,
        when=lambda: len(platform.of("create")) >= 2,
    )

    outcome = run_dock(platform, candidates_of(4))

    assert late.fired
    assert statuses_of(outcome) == ["scored"] * 4
    assert outcome.table.loc[3, "dock_execution_id"] == platform.exec_id("r0-s0")
    assert len(platform.of("create")) == 2, "no third round: the ligand has a pose"


# -- results and settings ------------------------------------------------------------------


def test_free_docked_rows_keep_their_flag_and_are_counted_in_a_note() -> None:
    """A pose docked without the constraint is a scored row with its flag, counted in a note, not dropped."""
    platform = FakePlatform()
    platform.verdict = lambda dto, ids: Verdict(free=frozenset({"L001"}))

    outcome = run_dock(platform, candidates_of(4))

    table = outcome.table.set_index("ligand_id")
    assert not table["dock_constrained"].isna().any()
    assert list(table["dock_constrained"].astype(bool)) == [True, False, True, True]
    assert statuses_of(outcome) == ["scored"] * 4
    assert outcome.free_docked == 1
    assert "free_docked:1" in outcome.stages[0].notes
    stage = outcome.stages[0]
    assert (stage.n_out, stage.n_dropped, stage.n_failed) == (4, 0, 0)
    assert not outcome.has_gaps
    assert outcome.dropped.empty


def test_the_table_keeps_the_input_columns_index_and_order() -> None:
    """The candidate table comes back with its own columns, index and row order, and is not modified."""
    platform = FakePlatform()
    frame = candidates_of(4)
    frame.index = [40, 30, 20, 10]
    frame["note"] = ["a", "b", "c", "d"]
    before = frame.copy()

    outcome = run_dock(platform, frame)

    pd.testing.assert_frame_equal(frame, before)
    assert list(outcome.table.index) == [40, 30, 20, 10]
    assert list(outcome.table["note"]) == ["a", "b", "c", "d"]
    assert list(outcome.table["candidate_id"]) == list(frame["candidate_id"])


def test_the_docking_columns_have_the_documented_types() -> None:
    """Every docking column has the dtype that the shared vocabulary names, on every path."""
    from deeporigin.utils.constants import CANDIDATE_DOCK_TABLE_DTYPES

    platform = FakePlatform()
    platform.verdict = never_scored("L001")
    outcome = run_dock(platform, candidates_of(4))

    for column, dtype in CANDIDATE_DOCK_TABLE_DTYPES.items():
        assert str(outcome.table[column].dtype) == dtype, column
    documented = [
        "dock_status",
        "dock_reason",
        "pose_score",
        "binding_energy",
        "pose_id",
        "dock_constrained",
        "dock_execution_id",
        "dock_tool_version",
        "dock_round",
    ]
    assert list(CANDIDATE_DOCK_TABLE_DTYPES) == documented
    assert list(outcome.table.columns)[-len(documented) :] == documented, (
        "the mapping's order is the order of the columns it adds to the table"
    )
    row = outcome.table.set_index("ligand_id").loc["L000"]
    assert row["dock_tool_version"] == "3"
    assert row["pose_id"]
    assert row["binding_energy"] is not None


def test_every_result_column_is_read_from_its_own_field() -> None:
    """Each result column holds the value of the field it names, not of a neighbouring one.

    Every field the reader looks at carries a value of its own here, so swapping
    two of them in the mapping cannot leave the table unchanged.
    """
    platform = FakePlatform()

    outcome = run_dock(platform, candidates_of(4), settings=DockingSettings())

    execution = platform.exec_id("r0-s0")
    table = outcome.table.set_index("ligand_id")
    for ligand in (f"L{i:03d}" for i in range(4)):
        row = table.loc[ligand]
        assert row["pose_score"] == pytest.approx(score_of(ligand)), ligand
        assert row["binding_energy"] == pytest.approx(energy_of(ligand)), ligand
        assert row["pose_id"] == pose_id_of(ligand, execution), ligand
        assert row["dock_execution_id"] == execution, ligand
        assert row["dock_tool_version"] == "3", ligand
        assert bool(row["dock_constrained"]) is True, ligand
        assert row["dock_round"] == 0, ligand
    assert table["binding_energy"].nunique() > 1, "the energies tell the ligands apart"
    assert not table["binding_energy"].equals(-table["pose_score"])


def test_the_executions_frame_lists_the_run_s_docking_executions() -> None:
    """The outcome lists each docking execution with its name, status, quote, round and shard."""
    platform = FakePlatform()
    platform.verdict = never_scored("L001")

    outcome = run_dock(platform, candidates_of(4))

    frame = outcome.executions
    assert list(frame.columns) == [
        "name",
        "execution_id",
        "status",
        "quote",
        "round",
        "shard",
    ]
    assert list(frame["round"]) == [0, 1, 2]
    assert list(frame["shard"]) == ["s0", "s0", "s0"]
    assert list(frame["quote"]) == [4.0, 1.0, 1.0]
    assert set(frame["status"]) == {"Completed"}


def test_names_record_the_inputs_and_a_default_setting_is_the_tool_default() -> None:
    """A shard's name changes with the inputs; leaving effort unset names the tool's default."""

    def name_with(run_id: str, **changes: Any) -> str:
        platform = FakePlatform(run_id=run_id)
        settings = changes.pop("settings", DockingSettings(shard_size=4))
        raises_approval(
            platform, candidates_of(4), max_cost=1.0, settings=settings, **changes
        )
        return platform.dtos[platform.exec_id("r0-s0")]["name"].rsplit(":", 1)[1]

    base = name_with(RUN_ID)
    explicit_default = name_with(
        RUN_ID, settings=DockingSettings(shard_size=4, effort=1)
    )
    other_effort = name_with(RUN_ID, settings=DockingSettings(shard_size=4, effort=2))
    other_energy = name_with(
        RUN_ID, settings=DockingSettings(shard_size=4, constraint_energy=9.0)
    )
    other_scaffold = name_with(
        RUN_ID, settings=DockingSettings(shard_size=4, mcs_smarts="[#6]")
    )
    other_protein = name_with(RUN_ID, protein=entity("protein-2"))
    other_pocket = name_with(RUN_ID, pocket=moved_pocket())
    other_box = name_with(RUN_ID, pocket=resized_pocket())
    other_reference = name_with(RUN_ID, reference_ligand=entity("reference-2"))
    other_scaffold_smiles = name_with(
        RUN_ID, settings=DockingSettings(shard_size=4, mcs_smiles="CC")
    )
    other_version = name_with(
        RUN_ID, settings=DockingSettings(shard_size=4, tool_version="9.9")
    )

    assert base == explicit_default
    assert (
        len(
            {
                base,
                other_effort,
                other_energy,
                other_scaffold,
                other_scaffold_smiles,
                other_version,
                other_protein,
                other_reference,
                other_pocket,
                other_box,
            }
        )
        == 10
    ), "every input a shard is made from is part of its name"


def first_docking_kwargs(platform: FakePlatform, **kwargs: Any) -> dict[str, Any]:
    """Run a call of four candidates and return what the first docking object was built with."""
    seen: list[dict[str, Any]] = []

    def factory(**built_with: Any) -> FakeDocking:
        seen.append(built_with)
        return FakeDocking(platform, **built_with)

    run_dock(platform, candidates_of(4), docking_factory=factory, **kwargs)
    return seen[0]


def test_the_settings_that_are_set_reach_the_docking_object() -> None:
    """Only the settings that were given are passed on, each as given; the tool class keeps its own default for the rest."""
    full = first_docking_kwargs(
        FakePlatform(),
        settings=DockingSettings(
            shard_size=4,
            effort=3,
            constraint_energy=7.5,
            batch_size=2,
            tool_version="3.1",
            mcs_smiles="CC",
        ),
    )
    assert (
        full["effort"],
        full["constraint_energy"],
        full["batch_size"],
        full["tool_version"],
    ) == (3, 7.5, 2, "3.1")
    assert full["mcs_smiles"] == "CC"
    assert "mcs_smarts" not in full

    scaffold = first_docking_kwargs(
        FakePlatform(), settings=DockingSettings(shard_size=4, mcs_smarts="[#6]")
    )
    assert scaffold["mcs_smarts"] == "[#6]"
    unset = {"effort", "constraint_energy", "batch_size", "tool_version", "mcs_smiles"}
    assert not unset & scaffold.keys(), "a setting that was not given is not passed"


def test_each_input_of_a_shard_reaches_the_docking_object_as_the_one_it_is() -> None:
    """The protein, the reference ligand and the reference pose each reach the tool as themselves, and are not mixed up."""
    platform = FakePlatform()
    protein, reference, pose = (
        entity("protein-7"),
        entity("reference-7"),
        entity("pose-7"),
    )

    kwargs = first_docking_kwargs(
        platform, protein=protein, reference_ligand=reference, reference_pose=pose
    )

    assert kwargs["protein"] is protein
    assert kwargs["reference_ligand"] is reference
    assert kwargs["reference_pose"] is pose
    assert kwargs["client"] is platform.client
    assert [ligand.id for ligand in kwargs["ligands"].ligands] == [
        "L000",
        "L001",
        "L002",
        "L003",
    ]
    assert kwargs["pocket"] is POCKET


def test_protein_and_reference_are_synced_once_before_any_shard_is_made() -> None:
    """The protein and the reference structures are synced once in the calling thread, before the workers start."""
    platform = FakePlatform()
    synced: list[str] = []

    def record(name: str):
        def sync(**kwargs: Any) -> None:
            synced.append(name)
            platform.calls.append(Call("sync"))

        return sync

    protein = entity(PROTEIN_ID)
    protein.sync = record("protein")
    reference = entity(REFERENCE_ID)
    reference.sync = record("reference")
    reference.remote_path = None
    pose = entity(REFERENCE_ID)
    pose.remote_path = None
    pose.sync = record("pose")

    dock_in_shards(
        platform.client,
        protein=protein,
        pocket=POCKET,
        reference_ligand=reference,
        reference_pose=pose,
        candidates=candidates_of(9),
        run_id=RUN_ID,
        project_id=PROJECT_ID,
        max_cost=100.0,
        settings=DockingSettings(shard_size=4),
        poll_interval=0.001,
        docking_factory=factory_of(platform),
    )

    assert synced == ["protein", "reference", "pose"]
    first_create = [c.kind for c in platform.calls].index("create")
    assert [c.kind for c in platform.calls][:first_create].count("sync") == 3


def test_no_more_shards_run_at_once_than_the_setting_allows() -> None:
    """At most max_parallel_shards creates, and waits, are in flight at the same time."""
    platform = FakePlatform()
    creates = threading.Barrier(3, timeout=_WAIT)
    waits = threading.Barrier(3, timeout=_WAIT)
    platform.create_hooks[:] = [creates.wait] * 3
    platform.wait_hooks[:] = [waits.wait] * 3

    run_dock(
        platform,
        candidates_of(24),
        settings=DockingSettings(shard_size=4, max_parallel_shards=3),
    )

    assert platform.peak["create"] == 3, "three creates were in flight together"
    assert platform.peak["wait"] == 3, "three waits were in flight together"


def test_shards_are_confirmed_in_waves_and_each_wave_is_waited_for() -> None:
    """The second wave is confirmed only after every shard of the first has finished and been ingested."""
    platform = FakePlatform()

    run_dock(
        platform,
        candidates_of(12),
        settings=DockingSettings(shard_size=4, max_parallel_shards=2),
    )

    log = [(c.kind, c.execution_id) for c in platform.calls]
    confirms = [i for i, (kind, _) in enumerate(log) if kind == "confirm"]
    ingestions = [i for i, (kind, _) in enumerate(log) if kind == "ingestion"]
    assert len(confirms) == 3 and len(ingestions) == 3
    assert sorted(ingestions[:2]) == ingestions[:2]
    assert confirms[2] > max(ingestions[:2]), (
        "wave two starts after wave one is ingested"
    )
    assert confirms[1] < min(ingestions), (
        "the shards of one wave are confirmed together"
    )


def test_a_started_cancelled_shard_is_read_on_resume_and_not_created_again() -> None:
    """A shard cancelled after it started is adopted read-only: its poses count, and it is not quoted again."""
    platform = FakePlatform()
    platform.verdict = verdict_for(
        **{"r0-s0": Verdict("Cancelled", scored=["L000", "L001"])}
    )
    raises_approval(platform, candidates_of(4), max_cost=4.5)
    cancelled = platform.exec_id("r0-s0")
    assert platform.dtos[cancelled]["startedAt"] is not None

    outcome = run_dock(platform, candidates_of(4), max_cost=100.0)

    assert len(creates_with_index(platform, "r0-s0")) == 1
    assert platform.confirms_of(cancelled) == 1
    assert statuses_of(outcome) == ["scored"] * 4


def test_a_resumed_started_cancelled_shard_without_a_pose_is_docked_again_at_half_its_size() -> (
    None
):
    """Adopting a shard carries the start it is known to have had, which makes a pose-less shard a whole-run failure.

    The first call leaves one started, cancelled shard of eight with no pose at
    all and is allowed no gap round. The resume adopts it, so it must read that
    the shard ran, and dock its ligands again in two shards of four, not in one
    shard of eight that would fail the same way.
    """
    platform = FakePlatform()
    platform.verdict = lambda dto, ids: Verdict("Cancelled", scored=[])
    settings = DockingSettings(shard_size=8, max_gap_rounds=0)
    run_dock(platform, candidates_of(8), settings=settings, max_cost=100.0)
    assert [len(call.ligands) for call in platform.of("create")] == [8]
    made = len(platform.of("create"))
    platform.verdict = lambda dto, ids: (
        Verdict() if len(ids) == 4 else Verdict("Cancelled", scored=[])
    )

    again = run_dock(
        platform,
        candidates_of(8),
        settings=DockingSettings(shard_size=8),
        max_cost=100.0,
    )

    assert [len(call.ligands) for call in platform.of("create")[made:]] == [4, 4]
    assert statuses_of(again) == ["scored"] * 8


def test_a_ligand_not_docked_again_because_the_cap_was_reached_says_so() -> None:
    """A ligand without a pose whose gap round never ran is not reported as docked again after every round."""
    platform = FakePlatform()
    platform.verdict = verdict_for(**{"r0-s0": Verdict(scored=["L000", "L001"])})
    # another call spends 4 before the first wave: the first shard of 3 fits the cap
    # of 9 and the next two do not, so the round ends with the cap reached
    spend = platform.on_list(
        spend_elsewhere(platform, 4.0), when=platform.quoted(3), nth=2
    )

    outcome = run_dock(platform, candidates_of(9), max_cost=9.0)

    assert spend.fired
    row = outcome.dropped.iloc[0]
    assert (
        outcome.table.loc[2, "dock_reason"] == "no_pose" and row["reason"] == "no_pose"
    )
    assert row["detail"].startswith(outcome.table.loc[2, "candidate_id"])
    assert "not docked again" in row["detail"] and "cap" in row["detail"]
    assert "every round" not in row["detail"]
    skipped = outcome.dropped[outcome.dropped["reason"] == "cost_cap"]
    assert len(skipped) == 6
    assert_stage_adds_up(outcome)


def test_a_ligand_without_a_pose_after_the_last_round_says_every_round_was_tried() -> (
    None
):
    """When no further round was allowed anyway, a cap that was reached does not change what the table says."""
    platform = FakePlatform()
    platform.verdict = verdict_for(**{"r0-s0": Verdict(scored=["L000", "L001"])})
    spend = platform.on_list(
        spend_elsewhere(platform, 4.0), when=platform.quoted(3), nth=2
    )

    outcome = run_dock(
        platform,
        candidates_of(9),
        max_cost=9.0,
        settings=DockingSettings(shard_size=4, max_gap_rounds=0),
    )

    assert spend.fired
    assert "after every round" in outcome.dropped.iloc[0]["detail"]


def test_dropped_rows_say_what_was_dropped_and_why() -> None:
    """The dropped table has one row per unscored candidate: structure, source, stage, reason and detail."""
    platform = FakePlatform()
    platform.verdict = never_scored("L001")
    frame = candidates_of(4)

    outcome = run_dock(platform, frame)

    dropped = outcome.dropped
    assert list(dropped.columns) == ["smiles", "source", "stage", "reason", "detail"]
    assert len(dropped) == 1
    row = dropped.iloc[0]
    assert row["smiles"] == frame.loc[1, "structure_key"]
    assert row["source"] == frame.loc[1, "source"]
    assert row["stage"] == "dock" and row["reason"] == "no_pose"
    assert frame.loc[1, "candidate_id"] in row["detail"]
    assert {str(dtype) for dtype in dropped.dtypes} == {"object"}


# -- the stage count adds up on every path ---------------------------------------------------


def case_all_scored() -> DockOutcome:
    """Every ligand is scored."""
    return run_dock(FakePlatform(), candidates_of(9))


def case_gap_never_scored() -> DockOutcome:
    """One ligand never gets a pose."""
    platform = FakePlatform()
    platform.verdict = never_scored("L001", "L005")
    return run_dock(platform, candidates_of(9))


def case_cap_stop_midway() -> DockOutcome:
    """The cap runs out between waves."""
    platform = FakePlatform()
    spend = platform.on_list(
        spend_elsewhere(platform, 4.0), when=platform.quoted(3), nth=2
    )
    outcome = run_dock(platform, candidates_of(9), max_cost=9.0)
    assert spend.fired
    return outcome


def case_approval_error() -> DockOutcome:
    """The quotes do not fit under the cap."""
    return raises_approval(FakePlatform(), candidates_of(9), max_cost=5.0).outcome


def case_gap_round_approval_error() -> DockOutcome:
    """The cap stops the gap round."""
    platform = FakePlatform()
    platform.verdict = never_scored("L001")
    return raises_approval(platform, candidates_of(4), max_cost=4.5).outcome


def case_read_partial() -> DockOutcome:
    """Ingestion does not finish and the partial read is accepted."""
    platform = FakePlatform(publish_at="ingestion")
    platform.ingestion_script[:] = ["timeout"] * 50
    return run_dock(
        platform,
        candidates_of(9),
        on_ingestion_timeout="read_partial",
        ingestion_timeout=0.05,
    )


def case_free_docked() -> DockOutcome:
    """A pose was docked without the constraint."""
    platform = FakePlatform()
    platform.verdict = lambda dto, ids: Verdict(free=frozenset({"L002"}))
    return run_dock(platform, candidates_of(9))


def case_no_ids() -> DockOutcome:
    """No candidate has a ligand id."""
    frame = candidates_of(3)
    frame["ligand_id"] = [None, "", None]
    return run_dock(FakePlatform(), frame)


def case_some_ids() -> DockOutcome:
    """Some candidates have no ligand id."""
    frame = candidates_of(5)
    frame.loc[[1, 3], "ligand_id"] = None
    return run_dock(FakePlatform(), frame)


def case_split_shard() -> DockOutcome:
    """A shard is split in two."""
    platform = FakePlatform(max_create_ligands=8)
    return run_dock(
        platform, candidates_of(16), settings=DockingSettings(shard_size=16)
    )


def case_duplicate_ligand_rows() -> DockOutcome:
    """Two rows share a ligand id."""
    frame = candidates_of(4)
    frame["ligand_id"] = ["L000", "L001", "L000", "L001"]
    return run_dock(FakePlatform(), frame)


CASES = {
    "all_scored": case_all_scored,
    "gap_never_scored": case_gap_never_scored,
    "cap_stop_midway": case_cap_stop_midway,
    "approval_error": case_approval_error,
    "gap_round_approval_error": case_gap_round_approval_error,
    "read_partial": case_read_partial,
    "free_docked": case_free_docked,
    "no_ids": case_no_ids,
    "some_ids": case_some_ids,
    "split_shard": case_split_shard,
    "duplicate_ligand_rows": case_duplicate_ligand_rows,
}


@pytest.mark.parametrize("case", list(CASES))
def test_stage_invariant_holds_on_every_path(case: str) -> None:
    """Rows in equal rows out plus failed plus skipped, and the reasons add up, whichever way the call ended."""
    outcome = CASES[case]()

    assert_stage_adds_up(outcome)
    assert outcome.has_gaps == (
        outcome.table["dock_status"].isin(["failed", "skipped"]).any()
    )
    noted = next(
        int(note.split(":")[1])
        for note in outcome.stages[0].notes
        if note.startswith("free_docked:")
    )
    assert outcome.free_docked == noted


# -- arguments and the client ------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [
        0,
        -1.0,
        float("nan"),
        float("inf"),
        True,
        "5",
        None,
        10**400,
        -(10**400),
        np.timedelta64(5, "ns"),
        np.timedelta64(5, "D"),
    ],
)
def test_max_cost_must_be_a_finite_number_above_zero(bad: Any) -> None:
    """The cap is checked before anything is sent."""
    platform = FakePlatform()

    with pytest.raises(ValueError, match="max_cost"):
        run_dock(platform, candidates_of(4), max_cost=bad)

    assert platform.calls == []


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("on_ingestion_timeout", "ignore"),
        ("poll_interval", 0),
        ("poll_interval", True),
        ("ingestion_timeout", -1.0),
        ("ingestion_timeout", float("nan")),
    ],
)
def test_waiting_arguments_are_checked(name: str, value: Any) -> None:
    """The arguments that govern waiting are checked before anything is sent."""
    platform = FakePlatform()

    with pytest.raises(ValueError, match=name):
        run_dock(platform, candidates_of(4), **{name: value})

    assert platform.calls == []


@pytest.mark.parametrize("unit", ["D", "h", "s", "ns"])
def test_a_numpy_time_span_is_not_a_number_wherever_the_module_reads_one(
    unit: str,
) -> None:
    """``int`` and ``float`` refuse a time span in most units and read a bare count from the rest, so every check names the value instead."""
    span = np.timedelta64(5, unit)

    with pytest.raises(ValueError, match="shard_size"):
        sharded_docking._require_integer("shard_size", span, minimum=4)
    with pytest.raises(ValueError, match="energy"):
        sharded_docking._as_finite_float("energy", span)
    with pytest.raises(ValueError, match="amount"):
        sharded_docking._require_amount("amount", span)
    with pytest.raises(ValueError, match="max_cost"):
        sharded_docking._check_amount(span)
    assert sharded_docking._finite_number(span) is None


def test_the_client_must_belong_to_the_run_and_its_project() -> None:
    """A client whose session or project differs would hide executions from the next call."""
    platform = FakePlatform()
    platform.client._session = "another-session-id"
    with pytest.raises(ValueError, match="session must be the run id"):
        run_dock(platform, candidates_of(4))

    platform = FakePlatform()
    platform.client.project_id = "another-project"
    with pytest.raises(ValueError, match="not project_id"):
        run_dock(platform, candidates_of(4))

    platform = FakePlatform()
    with pytest.raises(ValueError):
        dock_in_shards(
            platform.client,
            protein=entity(PROTEIN_ID),
            pocket=POCKET,
            reference_ligand=entity(REFERENCE_ID),
            reference_pose=entity(REFERENCE_ID),
            candidates=candidates_of(4),
            run_id="not a run id",
            project_id=PROJECT_ID,
            max_cost=5.0,
        )
    assert platform.calls == []


def test_project_id_must_be_text() -> None:
    """An empty project id is refused."""
    platform = FakePlatform()
    platform.project_id = ""
    platform.client.project_id = ""

    with pytest.raises(ValueError, match="project_id"):
        run_dock(platform, candidates_of(4))


def test_protein_and_reference_need_platform_ids() -> None:
    """A protein or reference ligand that has no platform id cannot be docked against."""
    platform = FakePlatform()
    with pytest.raises(ValueError, match="protein must have a platform id"):
        run_dock(platform, candidates_of(4), protein=entity(None))
    assert platform.calls == []


def test_the_ledger_given_must_have_the_cap_of_the_call() -> None:
    """A ledger with another cap would let the gate and the ledger disagree."""
    with pytest.raises(ValueError, match="ledger's cap"):
        run_dock(
            FakePlatform(), candidates_of(4), max_cost=10.0, ledger=CostLedger(5.0)
        )


def test_the_ledger_given_is_derived_from_the_platform_and_kept_current() -> None:
    """A ledger passed in is brought to what the platform shows, and holds nothing reserved at the end."""
    platform = FakePlatform()
    ledger = CostLedger(100.0)
    ledger.reserve(50.0)

    outcome = run_dock(platform, candidates_of(9), max_cost=100.0, ledger=ledger)

    assert ledger.reserved == 0.0
    assert (
        ledger.committed == pytest.approx(9.0) == pytest.approx(outcome.committed_cost)
    )


def test_progress_is_logged_per_wave_and_per_round(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Each wave and each round is reported at INFO with what is confirmed, skipped and committed."""
    platform = FakePlatform()
    platform.verdict = never_scored("L001")

    with caplog.at_level("DEBUG", logger="deeporigin.drug_discovery.sharded_docking"):
        run_dock(
            platform,
            candidates_of(4),
            settings=DockingSettings(shard_size=4, max_gap_rounds=1),
        )

    info = [r.getMessage() for r in caplog.records if r.levelname == "INFO"]
    assert any("round 0 wave 1 of 1" in m and "committed" in m for m in info)
    assert any("round 1 wave 1 of 1" in m for m in info)
    assert any("parked as quotes" in m for m in info)
    assert any(
        "round 0 read: 3 of 4 ligands scored, 1 without a pose" in m for m in info
    )
    assert any(
        "round 1 read: 0 of 1 ligands scored, 1 without a pose" in m for m in info
    )
    assert any(r.levelname == "DEBUG" for r in caplog.records)
    assert "approve" not in " ".join(info).lower()


def test_the_mock_faults_for_sharded_docking_default_to_nothing_and_reset_to_it(
    mock_faults: MockFaults,
) -> None:
    """The faults added for sharded docking are off by default, and a reset turns a test's settings off."""
    assert mock_faults.docking_create_413_above is None
    assert mock_faults.docking_create_timeout_once is False
    assert mock_faults.docking_ingestion_delay_s == 0.0
    assert mock_faults.docking_confirm_status_once is None
    assert mock_faults.docking_confirm_noop_once is False
    assert mock_faults.docking_zero_pose_fail == 0

    mock_faults.docking_create_413_above = 3
    mock_faults.docking_create_timeout_once = True
    mock_faults.docking_ingestion_delay_s = 1.5
    mock_faults.docking_confirm_status_once = 503
    mock_faults.docking_confirm_noop_once = True
    mock_faults.docking_zero_pose_fail = 2
    mock_faults.reset()

    assert mock_faults == MockFaults()


def test_the_module_names_a_text_it_repeats_once() -> None:
    """A text of five characters or more that the code uses three times is a constant, not a repeated literal."""
    tree = module_tree()
    docstrings = {
        id(node.value) for node in ast.walk(tree) if isinstance(node, ast.Expr)
    }
    counts = Counter(
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and id(node) not in docstrings
        and len(node.value) >= 5
    )

    assert {text: n for text, n in counts.items() if n >= 3} == {}


# -- reading a quote and a reason off an execution ------------------------------------


@pytest.mark.parametrize(
    "dto",
    [
        {"quotationResult": ["not", "a", "mapping"]},
        {"quotationResult": {"successfulQuotations": [{"priceTotal": "free"}]}},
        {"quotationResult": {"successfulQuotations": [{"priceTotal": [1.0]}]}},
    ],
    ids=["a list for the result", "a price in words", "a price that is a list"],
)
def test_a_quotation_that_cannot_be_read_is_no_quote(dto: dict[str, Any]) -> None:
    """An unreadable quotation is no quote: nothing is confirmed on a price that is not known."""
    assert sharded_docking._quote_of_dto(dto) is None


def test_the_quote_of_an_execution_is_the_sum_of_its_quotations() -> None:
    """Each quotation the platform made adds its price to the quote of the execution."""
    dto = {
        "quotationResult": {
            "successfulQuotations": [{"priceTotal": 1.5}, {"priceTotal": 2.0}]
        }
    }

    assert sharded_docking._quote_of_dto(dto) == pytest.approx(3.5)


@pytest.mark.parametrize(
    ("reason", "text"),
    [
        ({"message": "no capacity"}, "no capacity"),
        ("plain reason", "plain reason"),
        ({"message": ""}, "no reason was given"),
        ({"title": "only a title"}, "no reason was given"),
        ("", "no reason was given"),
        (None, "no reason was given"),
        (7, "no reason was given"),
    ],
)
def test_the_reason_of_a_failed_execution_is_its_message_or_its_text(
    reason: Any, text: str
) -> None:
    """A reason given as a mapping with a message or as plain text is shown; any other says none was given."""
    assert sharded_docking._reason_text(reason) == text


def test_the_outcome_of_docking_cannot_be_changed_by_the_caller() -> None:
    """What docking produced is a report of one call: its fields are not reassigned."""
    outcome = run_dock(FakePlatform(), candidates_of(2))

    with pytest.raises(dataclasses.FrozenInstanceError):
        outcome.committed_cost = 0.0  # type: ignore[misc]


def test_what_stays_the_same_for_the_whole_of_a_call_cannot_be_reassigned_during_it() -> (
    None
):
    """The cap, the run id and the settings of a call are fixed: no field of its context can be set again."""
    fields = {f.name: None for f in dataclasses.fields(sharded_docking._Context)}
    context = sharded_docking._Context(**fields)

    for name in fields:
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(context, name, 500.0)
    assert {name: getattr(context, name) for name in fields} == fields


@pytest.mark.parametrize(
    ("name", "execution_id", "label"),
    [
        ("", None, "r0-s1"),
        ("shard-name", None, "shard-name"),
        ("shard-name", "exec-9", "shard-name (exec-9)"),
        ("", "exec-9", " (exec-9)"),
    ],
)
def test_a_shard_is_named_by_its_name_and_its_execution_when_it_has_them(
    name: str, execution_id: str | None, label: str
) -> None:
    """A message names a shard by its name, by its position when it has no name, and by its id once it has one."""
    shard = sharded_docking._Shard(
        round=0, base="r0-s1", ligand_ids=["L1"], name=name, execution_id=execution_id
    )

    assert shard.label == label


@pytest.mark.parametrize(
    ("execution_id", "status", "started", "paid"),
    [
        (None, None, False, False),
        (None, "Running", False, False),
        ("exec-1", None, False, False),
        ("exec-1", "Quoted", False, False),
        ("exec-1", "Running", False, True),
        ("exec-1", "Completed", False, True),
        ("exec-1", "FailedQuotation", False, False),
        ("exec-1", "InsufficientFunds", False, False),
        ("exec-1", "Cancelled", False, False),
        ("exec-1", "Cancelled", True, True),
    ],
    ids=[
        "nothing created",
        "a status without an execution",
        "an execution whose status is unknown",
        "a quote that was never confirmed",
        "running",
        "completed",
        "a quotation that failed",
        "a confirm that found no funds",
        "cancelled before it started",
        "cancelled after it started",
    ],
)
def test_a_shard_is_paid_for_only_when_its_execution_was_confirmed_and_not_refused(
    execution_id: str | None, status: str | None, started: bool, paid: bool
) -> None:
    """Only an execution that is running, or that ended after it started, has been paid for."""
    shard = sharded_docking._Shard(
        round=0,
        base="r0-s1",
        ligand_ids=["L1"],
        execution_id=execution_id,
        status=status,
        started=started,
    )

    assert sharded_docking._is_paid(shard) is paid


@pytest.mark.parametrize(
    "record",
    [sharded_docking._Verdicts, sharded_docking._Tally],
    ids=["verdicts", "tally"],
)
def test_what_a_call_reports_is_fixed_once_it_is_built(record: type) -> None:
    """The verdicts and the counts a call ends with cannot be set again after they are built."""
    fields = {f.name: None for f in dataclasses.fields(record)}
    built = record(**fields)

    for name in fields:
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(built, name, 500.0)
    assert {name: getattr(built, name) for name in fields} == fields


@pytest.mark.parametrize(
    ("known", "started_at", "started"),
    [
        (True, pd.Timestamp("2026-01-01T00:00:00Z"), True),
        (True, pd.NaT, False),
        (False, pd.Timestamp("2026-01-01T00:00:00Z"), False),
        (False, pd.NaT, False),
    ],
)
def test_an_adopted_execution_has_started_only_when_the_listing_knows_it_and_shows_when(
    known: bool, started_at: Any, started: bool
) -> None:
    """A start time with no way to know it was read, or a read with no start time, is not a start."""
    shard = sharded_docking._Shard(round=0, base="r0-s0", ligand_ids=["L1"])
    row = pd.Series(
        {
            "quote": 2.0,
            "execution_id": "exec-1",
            "status": "Running",
            "status_reason": None,
            "started_known": known,
            "started_at": started_at,
        }
    )

    sharded_docking._adopt(shard, row)

    assert shard.started is started
    assert (shard.execution_id, shard.status, shard.quote) == ("exec-1", "Running", 2.0)


def test_an_adopted_execution_with_no_quote_keeps_the_quote_the_shard_had() -> None:
    """A listing that shows no quote does not erase one that was already read."""
    shard = sharded_docking._Shard(round=0, base="r0-s0", ligand_ids=["L1"], quote=3.0)
    row = pd.Series(
        {
            "quote": float("nan"),
            "execution_id": "exec-1",
            "status": "Quoted",
            "status_reason": None,
            "started_known": False,
            "started_at": pd.NaT,
        }
    )

    sharded_docking._adopt(shard, row)

    assert shard.quote == 3.0


class _RecordingEntity:
    """An entity that records how it was synced and has the id it is given."""

    def __init__(self, entity_id: Any, remote_path: str | None = "remote") -> None:
        """Say what id it has and whether it is already on the platform."""
        self.id = entity_id
        self.remote_path = remote_path
        self.synced: list[dict[str, Any]] = []

    def sync(self, **kwargs: Any) -> None:
        """Record the call."""
        self.synced.append(kwargs)


def test_the_inputs_are_synced_lazily_and_the_pose_only_when_it_is_not_on_the_platform() -> (
    None
):
    """An input that is already there is not sent again, and a pose with a remote path is not synced at all."""
    client = SimpleNamespace()
    protein = _RecordingEntity("P1")
    ligand = _RecordingEntity("L1")
    placed = _RecordingEntity("X", remote_path="remote")
    unplaced = _RecordingEntity("Y", remote_path=None)

    sharded_docking.sync_inputs(client, protein, ligand, placed)
    sharded_docking.sync_inputs(client, protein, ligand, unplaced)

    assert protein.synced == [{"lazy": True, "client": client}] * 2
    assert ligand.synced == [{"lazy": True, "client": client}] * 2
    assert placed.synced == []
    assert unplaced.synced == [{"lazy": True, "client": client}]


@pytest.mark.parametrize("bad_id", [None, "", 7, ["P1"]])
@pytest.mark.parametrize("which", ["protein", "reference_ligand"])
def test_inputs_without_a_platform_id_after_syncing_are_refused_by_name(
    which: str, bad_id: Any
) -> None:
    """An input that has no text id once synced cannot be docked, and the error says which one."""
    entities = {
        "protein": _RecordingEntity("P1"),
        "reference_ligand": _RecordingEntity("L1"),
    }
    entities[which] = _RecordingEntity(bad_id)

    with pytest.raises(ValueError, match=f"{which} must have a platform id"):
        sharded_docking.sync_inputs(
            SimpleNamespace(),
            entities["protein"],
            entities["reference_ligand"],
            _RecordingEntity("X"),
        )


def test_a_plan_with_no_shards_has_no_layout_to_refuse_whatever_the_run_holds() -> None:
    """The layout check of an empty plan returns at once, even when the run already has executions."""
    holds = pd.DataFrame({"name": ["cw:run:dock:r0-s0:abc"]})

    assert (
        sharded_docking._Driver._require_known_layout(SimpleNamespace(), [], holds)
        is None
    )


def test_a_listing_that_hides_many_executions_names_the_first_few_and_counts_the_rest() -> (
    None
):
    """Five ids are named and the rest only counted, and exactly five need no "more"."""
    driver = SimpleNamespace(
        _seen_lock=threading.Lock(), _seen=set(), _ctx=SimpleNamespace(run_id="run-1")
    )

    with pytest.raises(StageError) as many:
        sharded_docking._Driver._require_visible(
            driver, pd.DataFrame(), {f"e{n}" for n in range(8)}
        )
    with pytest.raises(StageError) as five:
        sharded_docking._Driver._require_visible(
            driver, pd.DataFrame(), {f"e{n}" for n in range(5)}
        )

    assert "does not show 8 execution(s)" in str(many.value)
    assert "e0, e1, e2, e3, e4 and 3 more." in str(many.value)
    assert "e5" not in str(many.value)
    assert "e0, e1, e2, e3, e4." in str(five.value)


def test_the_round_of_a_docking_execution_is_read_from_its_name_when_it_has_one() -> (
    None
):
    """Only a docking execution whose name says a round and whose id is text is listed with that round."""
    rows = pd.DataFrame(
        {
            "step": [EXECUTION_STEP_DOCK] * 4 + ["search"],
            "index": ["r0-s0", "unreadable", "r2-s1", "r12-s0", "r1-s0"],
            "execution_id": ["e0", "e1", None, "e3", "e4"],
        }
    )

    assert sharded_docking._execution_rounds(rows) == {"e0": 0, "e3": 12}


@pytest.mark.parametrize(
    ("status_reason", "checks"),
    [
        (None, []),
        ("text", []),
        ({}, []),
        ({"detail": "not a list"}, []),
        ({"detail": [None, 3, "x", ["y"]]}, []),
        (
            {
                "detail": [
                    None,
                    {"check_name": "kekulize"},
                    3,
                    {"title": "Bad Thing"},
                    {},
                ]
            },
            ["kekulize", "bad_thing", "unknown"],
        ),
    ],
)
def test_a_malformed_rejection_detail_is_paired_without_raising(
    status_reason: Any, checks: list[str]
) -> None:
    """Only the mappings of a detail list count, and each one is paired with the check it names."""
    pairs = sharded_docking._problems(status_reason)

    assert [check for check, _ in pairs] == checks


@pytest.mark.parametrize(
    ("problem", "text"),
    [
        ({"title": "Bad Thing", "detail": "it broke"}, "Bad Thing (check): it broke"),
        ({"title": "Bad Thing"}, "Bad Thing (check)"),
        ({"detail": "it broke"}, "check: it broke"),
        ({"title": "", "detail": ""}, "check"),
        ({"title": 5, "detail": ["it broke"]}, "check"),
        ({"title": None, "detail": 7}, "check"),
        ({}, "check"),
    ],
    ids=[
        "title-and-message",
        "title-only",
        "message-only",
        "both-empty",
        "neither-is-text",
        "neither-is-text-either",
        "nothing",
    ],
)
def test_a_problem_of_a_rejection_is_told_with_the_title_and_the_message_it_has(
    problem: dict, text: str
) -> None:
    """The check is always named, with the title and the message when they are text, and never with a value that is not."""
    assert sharded_docking._problem_text("check", problem) == text


def test_a_stored_rejection_naming_every_check_that_can_clear_is_tried_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rejection whose problems are exactly the checks that read the platform is not replayed: all of them, not only fewer."""
    monkeypatch.setattr(
        sharded_docking, "DOCKING_TRANSIENT_CHECKS", frozenset({_RESOLVE_L003[0]})
    )
    platform = FakePlatform(rejections={"L003": _RESOLVE_L003})
    first = run_dock(platform, candidates_of(8), settings=ISOLATING)
    assert statuses_of(first)[3] == "failed"

    platform.rejections.clear()
    again = run_dock(platform, candidates_of(8), settings=ISOLATING)

    assert statuses_of(again) == ["scored"] * 8


@pytest.mark.parametrize("fraction", [-0.01, 1.01, 1.5, 2.0])
def test_a_rejected_fraction_outside_zero_to_one_is_refused(fraction: float) -> None:
    """The share of a round that may be rejected is a share: nothing below 0 or above 1."""
    with pytest.raises(ValueError, match="max_rejected_fraction must be from 0 to 1"):
        DockingSettings(max_rejected_fraction=fraction)


@pytest.mark.parametrize("fraction", [0, 0.0, 0.05, 1, 1.0])
def test_a_rejected_fraction_from_zero_to_one_is_accepted(fraction: float) -> None:
    """Both ends are allowed: none may be rejected, or all."""
    settings = DockingSettings(max_rejected_fraction=fraction)

    assert settings.max_rejected_fraction == fraction


def test_the_layout_names_listed_are_cut_after_a_few_and_counted_beyond_them() -> None:
    """Up to the limit the names are listed as they are; one more and the rest is counted."""
    limit = sharded_docking._LAYOUT_NAMES_LISTED
    names = [f"name-{n}" for n in range(limit + 3)]

    assert sharded_docking._listed(names[:limit]) == ", ".join(names[:limit])
    assert (
        sharded_docking._listed(names[: limit + 1])
        == ", ".join(names[:limit]) + " and 1 more"
    )
    assert sharded_docking._listed(names) == ", ".join(names[:limit]) + " and 3 more"
    assert sharded_docking._listed([]) == ""


@pytest.mark.parametrize(
    "error",
    [
        httpx.ReadTimeout("the read timed out"),
        httpx.ReadError("connection reset by peer"),
    ],
)
def test_a_lost_connection_in_the_read_of_a_round_says_the_round_is_billed(
    error: Exception,
) -> None:
    """The scores are read after the money is spent, so a failed read names the run and says how to go on."""
    platform = FakePlatform()
    real = platform.results.get
    state = {"calls": 0}

    def get(*args: Any, **kwargs: Any) -> Any:
        state["calls"] += 1
        if state["calls"] == 1:
            raise error
        return real(*args, **kwargs)

    platform.results.get = get  # type: ignore[method-assign]

    with pytest.raises(StageError) as info:
        run_dock(platform, candidates_of(4))

    message = info.value.user_message
    assert platform.run_id in message and "is billed" in message
    assert str(error) in message
    assert "same run id" in (info.value.footer or "")
    assert info.value.__cause__ is error
    assert len(platform.of("confirm")) == 1, "the shard was confirmed and is billed"

    outcome = run_dock(platform, candidates_of(4))

    assert len(platform.of("confirm")) == 1, "nothing is paid for twice"
    assert statuses_of(outcome) == ["scored"] * 4


def test_a_lost_connection_in_the_listing_after_a_confirm_says_the_run_is_billed() -> (
    None
):
    """The listing is read after a confirm too, and a failed read of it is not a raw network error."""
    platform = FakePlatform()
    real = platform.executions.list
    state = {"failed": False}

    def listing(**kwargs: Any) -> dict[str, Any]:
        if platform.of("confirm") and not state["failed"]:
            state["failed"] = True
            raise httpx.ReadTimeout("the list timed out")
        return real(**kwargs)

    platform.executions.list = listing  # type: ignore[method-assign]

    with pytest.raises(StageError) as info:
        run_dock(platform, candidates_of(4))

    message = info.value.user_message
    assert "The list of the run's executions failed" in message
    assert platform.run_id in message and "is billed" in message
    assert "same run id" in (info.value.footer or "")
    assert len(platform.of("confirm")) == 1

    outcome = run_dock(platform, candidates_of(4))

    assert len(platform.of("confirm")) == 1, "nothing is paid for twice"
    assert statuses_of(outcome) == ["scored"] * 4


def test_a_platform_restriction_in_a_read_is_not_turned_into_another_error() -> None:
    """A restriction stays what it is, as it does in the waits."""
    platform = FakePlatform()
    restriction = PlatformRestrictionError(message="not allowed", http_status=403)
    real = platform.results.get

    def get(*args: Any, **kwargs: Any) -> Any:
        if platform.of("confirm"):
            raise restriction
        return real(*args, **kwargs)

    platform.results.get = get  # type: ignore[method-assign]

    with pytest.raises(PlatformRestrictionError) as info:
        run_dock(platform, candidates_of(4))

    assert info.value is restriction


def test_docking_outcomes_compare_by_identity_and_can_be_hashed() -> None:
    """An outcome holds tables, so comparing or hashing one must not look inside them."""
    first = run_dock(FakePlatform(), candidates_of(4))
    second = run_dock(FakePlatform(), candidates_of(4))

    assert first == first
    assert first != second
    assert second in [first, second]
    assert len({first, second}) == 2
    assert dataclasses.is_dataclass(first)


def test_the_text_of_the_module_states_the_adoption_rule_as_it_is_applied() -> None:
    """The module text and the text of dock_in_shards say what the selection does, and the collector's text what it promises."""
    for text in (sharded_docking.__doc__, sharded_docking.dock_in_shards.__doc__):
        flat = " ".join(text.split())
        assert "or the oldest when none was" not in flat
        assert "the oldest quote" in flat
        assert "has not quoted yet" in flat

    collect = " ".join(sharded_docking._Driver._collect.__doc__.split())
    assert "seen within one slice" in collect
    assert "seen at once" not in collect


def test_a_lost_connection_in_the_read_of_a_just_created_quote_says_how_to_go_on() -> (
    None
):
    """The read of the quote right after a create fails: the error names the run, and nothing was confirmed."""
    platform = FakePlatform()
    real = platform.executions.get
    state = {"calls": 0}

    def get(execution_id: str) -> dict[str, Any]:
        state["calls"] += 1
        if state["calls"] == 1:
            raise httpx.ReadTimeout("the read timed out")
        return real(execution_id)

    platform.executions.get = get  # type: ignore[method-assign]

    with pytest.raises(StageError) as info:
        run_dock(platform, candidates_of(4))

    message = info.value.user_message
    assert message.startswith("The read of ")
    assert " failed (the read timed out)" in message
    assert platform.run_id in message
    assert "same run id" in (info.value.footer or "")
    assert len(platform.of("confirm")) == 0, "nothing was spent"

    outcome = run_dock(platform, candidates_of(4))

    assert len(platform.of("confirm")) == 1
    assert statuses_of(outcome) == ["scored"] * 4
