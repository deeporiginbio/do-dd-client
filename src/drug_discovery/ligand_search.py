"""LigandSearch -- find purchasable analogues of a query molecule.

Backed by the platform tool ``deeporigin.ligand-search``. A
:class:`LigandSearch` is configured with a query molecule and the libraries to
search, then executed with a blocking :meth:`run` or an asynchronous
:meth:`start`. Either way, results are retrieved with :meth:`get_results` as a
:class:`pandas.DataFrame`.

Each library has one way to be searched, so there is no search-mode input:

- ``enamine_real_synthons`` searches Enamine REAL combinatorial space. It is
  scored by the selected ``fingerprint`` (``MCS`` or ``ECFP4``) and keeps hits at
  or above ``threshold``.
- ``onepot`` runs Onepot's own similarity search and takes neither input.

Selecting both searches each in one execution and ranks all hits together by
score, best first, whichever library they came from. ``limit`` is applied once,
after that merge, so one library can fill it.

The tool writes hits to a CSV in file storage; :meth:`get_results` finds it,
downloads it and parses it for you, and :meth:`download_results` saves it
without parsing. A search over ``enamine_real_synthons`` runs as a queued job
that can take a few minutes, so :meth:`run` waits for it (see its ``timeout``);
for a long wait, use :meth:`start`, then
:meth:`~deeporigin.drug_discovery.execution.Execution.wait` (or ``await``
:meth:`watch` in a notebook).

Usage::

    from deeporigin.drug_discovery import Ligand, LigandSearch

    query = Ligand.from_smiles("CC(=O)Nc1ccc(O)cc1")

    search = LigandSearch(query=query, limit=500)
    hits = search.run()

    # Asynchronous, for a slow search
    search = LigandSearch(query=query, fingerprint="MCS")
    search.start()
    search.wait()
    hits = search.get_results()

In a notebook, ``await search.watch(blocking=True)`` can replace
``search.wait()``; ``watch`` is a coroutine, so calling it without ``await``
does not wait for anything.

Searching ``onepot`` sends the query structure to Onepot, a third party. It is
never selected by default; pass it explicitly to opt in::

    hits = LigandSearch(
        query=query,
        libraries=["enamine_real_synthons", "onepot"],
    ).run()
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Self, TypeVar
import warnings

from beartype import beartype
import pandas as pd

from deeporigin.drug_discovery.execution import Execution, IngestionOutcome
from deeporigin.drug_discovery.execution_mixins import (
    AsyncExecutableMixin,
    SyncExecutableMixin,
)
from deeporigin.drug_discovery.notebook_watch_mixin import NotebookWatchMixin
from deeporigin.drug_discovery.structures.ligand import Ligand
from deeporigin.exceptions import DeepOriginException, PlatformRestrictionError
from deeporigin.platform.client import DeepOriginClient
from deeporigin.platform.constants import (
    TERMINAL_STATES,
    TOOL_KEYS_AND_VERSIONS,
    is_success_status,
    normalize_platform_status,
)
from deeporigin.platform.errors import raise_for_platform_restriction
from deeporigin.utils.constants import (
    LIGAND_SEARCH_CAPPED_LIBRARIES,
    LIGAND_SEARCH_CAPPED_LIMIT_MAX,
    LIGAND_SEARCH_DEFAULT_FINGERPRINT,
    LIGAND_SEARCH_DEFAULT_LIBRARIES,
    LIGAND_SEARCH_DEFAULT_LIMIT,
    LIGAND_SEARCH_DEFAULT_THRESHOLD,
    LIGAND_SEARCH_FINGERPRINTS,
    LIGAND_SEARCH_LARGE_LIMIT_MIN_VERSION,
    LIGAND_SEARCH_LIBRARIES,
    LIGAND_SEARCH_LIMIT_MAX,
    LIGAND_SEARCH_LIMIT_MIN,
    LIGAND_SEARCH_MAX_LIBRARIES,
    LIGAND_SEARCH_POLL_INTERVAL_SECONDS,
    LIGAND_SEARCH_RESULT_ROWS_LIMIT,
    LIGAND_SEARCH_RESULTS_CSV_COLUMNS,
    LIGAND_SEARCH_RUN_TIMEOUT_SECONDS,
    LIGAND_SEARCH_THIRD_PARTY_LIBRARIES,
    LIGAND_SEARCH_THRESHOLD_MAX,
    LIGAND_SEARCH_THRESHOLD_MIN,
)

_Number = TypeVar("_Number", int, float)


_MAX_STORED_SMILES_LENGTH = 10_000
"""Longest stored query SMILES :meth:`LigandSearch.from_dto` hands to the parser.

Well above any real molecule. A longer stored value is read as absent, because
the parser is native code: a pathological string can end the interpreter rather
than raise, which would take :meth:`LigandSearch.list` down with it."""


_MAX_POLL_INTERVAL_SECONDS = 86_400
"""Longest ``poll_interval`` (one day) ``run()`` accepts.

Larger values are refused, because a poll interval of a day or more is not
useful and, from about 9.2e9 seconds, ``time.sleep`` raises ``OverflowError``,
which would surface only after the search was submitted."""


def _is_positive_number(value: float | int) -> bool:
    """Return whether ``value`` is a real number above zero.

    ``NaN`` and booleans are not. ``NaN`` compares false against everything, so
    a ``value <= 0`` refusal would let it through, to block or to fail only after
    a search has been submitted.

    Args:
        value: The number to check.

    Returns:
        ``True`` for a positive ``int`` or ``float`` (including infinity).
    """
    return not isinstance(value, bool) and value > 0


def _caller_stacklevel() -> int:
    """Return the ``stacklevel`` that attributes a warning to the caller's own code.

    Python shows a warning once for each line it is attributed to, and a fixed
    ``stacklevel`` lands on a line inside this package, the same line for every
    caller, so the warning would be shown once in a whole session. The level is
    counted up to the first frame that is outside the package, which is the
    line of the caller's own code that submitted the search.

    Returns:
        The ``stacklevel`` to pass to ``warnings.warn`` from the function that
        called this one.
    """
    inside = __name__.split(".", 1)[0] + "."
    level = 1
    frame = sys._getframe(1)
    while frame is not None and frame.f_globals.get("__name__", "").startswith(inside):
        frame = frame.f_back
        level += 1
    return level


def _stored_number(stored: Any, kind: type[_Number], default: _Number) -> _Number:
    """Read a number from a stored execution input, or fall back to ``default``.

    Args:
        stored: The stored value, of any type (or ``None`` when absent).
        kind: ``int`` or ``float``, the type to convert to.
        default: Returned when ``stored`` is absent or cannot be converted.

    Returns:
        ``stored`` converted to ``kind``, or ``default``.
    """
    if stored is None:
        return default
    try:
        return kind(stored)
    except (TypeError, ValueError, OverflowError):
        return default


class LigandSearch(
    Execution,
    SyncExecutableMixin,
    AsyncExecutableMixin,
    NotebookWatchMixin,
):
    """Search purchasable compound libraries for analogues of a query molecule.

    Configure the instance with a query
    :class:`~deeporigin.drug_discovery.structures.ligand.Ligand` and the
    libraries to search, then call :meth:`run` for a blocking execution or
    :meth:`start` for an asynchronous one. :meth:`get_results` returns the hits
    as a :class:`pandas.DataFrame` in either case.

    Attributes:
        query: Query molecule. Its ``smiles`` is sent inline; its ``id`` (when
            set) is sent as the query's ``ligand_id``. ``None`` on an instance
            rehydrated from an execution that stored no usable query SMILES (for
            example one created with a molblock only, a SMILES that cannot be
            parsed, or one longer than 10,000 characters).
        libraries: Libraries searched by this instance.
        fingerprint: Similarity method used for ``enamine_real_synthons``.
        threshold: Minimum similarity score a ``enamine_real_synthons`` hit must
            reach. Not applied to ``onepot`` hits.
        limit: Maximum hits returned, applied once after merging every library.
        cap_hit: Whether the tool reported the result list as cut short, or
            ``None`` before results have been read. ``True`` means the
            libraries returned more hits than ``limit`` and the surplus was
            dropped, or ``onepot`` returned more than the 1,000 hits it can
            contribute to one search (so it can be ``True`` with
            :attr:`row_count` well below ``limit``). Exactly ``limit`` hits
            with nothing left over is ``False``, and ``False`` does not prove
            the search was exhaustive: see :attr:`row_count`.
        row_count: Number of hit rows in the results CSV, or ``None`` before
            results have been read. A count below ``limit`` is not proof that
            no further matches exist, in particular with ``fingerprint="ECFP4"``
            and a high ``limit``.
        search_mode: What the run actually searched, as reported by the tool, or
            ``None`` before results have been read.
    """

    tool_key: str = TOOL_KEYS_AND_VERSIONS["ligand_search"]["tool_key"]

    @beartype
    def __init__(
        self,
        *,
        query: Ligand,
        libraries: list[str] | None = None,
        fingerprint: str = LIGAND_SEARCH_DEFAULT_FINGERPRINT,
        threshold: float | int = LIGAND_SEARCH_DEFAULT_THRESHOLD,
        limit: int = LIGAND_SEARCH_DEFAULT_LIMIT,
        tool_version: str = TOOL_KEYS_AND_VERSIONS["ligand_search"]["tool_version"],
        client: DeepOriginClient | None = None,
    ) -> None:
        """Configure a ligand search for a single query molecule.

        Args:
            query: Query molecule. Must have a SMILES string.
            libraries: Libraries to search; one or both of
                :data:`~deeporigin.utils.constants.LIGAND_SEARCH_LIBRARIES`.
                Defaults to ``enamine_real_synthons`` alone. Including
                ``onepot`` sends the query structure to a third party, so it is
                never added for you.
            fingerprint: Similarity method for ``enamine_real_synthons``, one of
                :data:`~deeporigin.utils.constants.LIGAND_SEARCH_FINGERPRINTS`.
                Ignored by ``onepot``, which uses its own method.
            threshold: Minimum similarity score, between 0 and 1 (an ``int``
                0 or 1 is accepted). Booleans are rejected. Applies to
                ``enamine_real_synthons`` only; ``onepot`` hits are not
                filtered by it, because its scores are on its own scale.
            limit: Maximum hits to return, between
                :data:`~deeporigin.utils.constants.LIGAND_SEARCH_LIMIT_MIN` and
                :data:`~deeporigin.utils.constants.LIGAND_SEARCH_LIMIT_MAX`.
                A search that covers only ``onepot`` is held to
                :data:`~deeporigin.utils.constants.LIGAND_SEARCH_CAPPED_LIMIT_MAX`.
                A value above that ceiling needs ligand-search
                3.1.0 or newer registered on the environment
                (:data:`~deeporigin.utils.constants.LIGAND_SEARCH_LARGE_LIMIT_MIN_VERSION`);
                an environment still on an older release refuses it. Applied
                once, after hits from every library are merged and ranked
                together. A limit in the tens of thousands may take much
                longer to run: submit it with :meth:`start` and collect it with
                :meth:`~deeporigin.drug_discovery.execution.Execution.wait`
                rather than relying on the default :meth:`run` timeout.
                Booleans are rejected.
            tool_version: Platform tool version to run. Settable so callers can
                pin or upgrade independently of the SDK release.
            client: Optional API client. Uses the default if not provided.

        Raises:
            ValueError: If the query has no SMILES, a library or fingerprint is
                unknown, or a numeric bound is exceeded.
        """
        super().__init__(client=client)
        self.tool_version = tool_version
        self._query: Ligand | None = query
        self._libraries = (
            list(LIGAND_SEARCH_DEFAULT_LIBRARIES)
            if libraries is None
            else list(libraries)
        )
        self._fingerprint = fingerprint
        self._threshold = threshold
        self._limit = limit
        self._cap_hit: bool | None = None
        self._row_count: int | None = None
        self._search_mode: str | None = None
        self._results_csv_path: str | None = None
        self._validate()
        self._threshold = float(self._threshold)

    def _validate(self) -> None:
        """Validate the configured inputs.

        Raises:
            ValueError: If any input is invalid.
        """
        if self._query is None or not self._query.smiles:
            raise ValueError(
                "LigandSearch requires a query ligand with a SMILES string."
            )

        self._validate_libraries()

        if self._fingerprint not in LIGAND_SEARCH_FINGERPRINTS:
            raise ValueError(
                f"Unknown fingerprint {self._fingerprint!r}. "
                f"Allowed: {sorted(LIGAND_SEARCH_FINGERPRINTS)}"
            )
        if isinstance(self._threshold, bool):
            raise ValueError(
                f"threshold must be a number between {LIGAND_SEARCH_THRESHOLD_MIN} "
                f"and {LIGAND_SEARCH_THRESHOLD_MAX}, got {self._threshold!r}."
            )
        if not (
            LIGAND_SEARCH_THRESHOLD_MIN
            <= self._threshold
            <= LIGAND_SEARCH_THRESHOLD_MAX
        ):
            raise ValueError(
                f"threshold must be between {LIGAND_SEARCH_THRESHOLD_MIN} and "
                f"{LIGAND_SEARCH_THRESHOLD_MAX}, got {self._threshold}."
            )
        if isinstance(self._limit, bool):
            raise ValueError(f"limit must be an integer, got {self._limit!r}.")
        if not (LIGAND_SEARCH_LIMIT_MIN <= self._limit <= LIGAND_SEARCH_LIMIT_MAX):
            raise ValueError(
                f"limit must be between {LIGAND_SEARCH_LIMIT_MIN} and "
                f"{LIGAND_SEARCH_LIMIT_MAX}, got {self._limit}."
            )
        if (
            set(self._libraries) <= LIGAND_SEARCH_CAPPED_LIBRARIES
            and self._limit > LIGAND_SEARCH_CAPPED_LIMIT_MAX
        ):
            raise ValueError(
                f"limit must be at most {LIGAND_SEARCH_CAPPED_LIMIT_MAX} when only "
                f"{sorted(LIGAND_SEARCH_CAPPED_LIBRARIES)} is searched, got "
                f"{self._limit}. Add enamine_real_synthons to search for more."
            )

    def _validate_libraries(self) -> None:
        """Validate the requested libraries.

        Raises:
            ValueError: If the list is empty, too long, contains a duplicate, or
                names a library that does not exist.
        """
        if not self._libraries:
            raise ValueError(
                f"libraries must name at least one of {sorted(LIGAND_SEARCH_LIBRARIES)}."
            )
        if len(self._libraries) > LIGAND_SEARCH_MAX_LIBRARIES:
            raise ValueError(
                f"At most {LIGAND_SEARCH_MAX_LIBRARIES} libraries may be searched "
                f"at once, got {len(self._libraries)}."
            )
        if len(set(self._libraries)) != len(self._libraries):
            raise ValueError(f"libraries contains duplicates: {self._libraries}.")
        unknown = sorted(set(self._libraries) - LIGAND_SEARCH_LIBRARIES)
        if unknown:
            raise ValueError(
                f"Unknown libraries {unknown}. "
                f"Allowed: {sorted(LIGAND_SEARCH_LIBRARIES)}"
            )

    @property
    def query(self) -> Ligand | None:
        """Query molecule searched for analogues (read-only).

        ``None`` only on an instance rehydrated from an execution that stored no
        usable query SMILES.
        """
        return self._query

    @property
    def libraries(self) -> list[str]:
        """Libraries this search covers (read-only)."""
        return list(self._libraries)

    @property
    def fingerprint(self) -> str:
        """Similarity method used for ``enamine_real_synthons`` (read-only)."""
        return self._fingerprint

    @property
    def threshold(self) -> float:
        """Minimum score for ``enamine_real_synthons`` hits (read-only).

        Not applied to ``onepot`` hits.
        """
        return self._threshold

    @property
    def limit(self) -> int:
        """Maximum hits returned, applied after merging libraries (read-only)."""
        return self._limit

    @property
    def sends_query_to_third_party(self) -> bool:
        """Whether this search sends the query structure outside Deep Origin.

        ``True`` when any selected library is served by a third party, such as
        ``onepot``.
        """
        return bool(set(self._libraries) & LIGAND_SEARCH_THIRD_PARTY_LIBRARIES)

    def _warn_about_third_party_egress(self) -> None:
        """Warn when submitting this search sends the query outside Deep Origin.

        Selecting a third-party library is an explicit opt-in, but the opt-in
        can be several calls away from the submission (a copied snippet, a
        rehydrated execution, :meth:`duplicate`), so the egress is announced
        again every time a payload is built.
        """
        if not self.sends_query_to_third_party:
            return
        outside = sorted(set(self._libraries) & LIGAND_SEARCH_THIRD_PARTY_LIBRARIES)
        warnings.warn(
            f"This search sends the query structure outside Deep Origin: "
            f"{outside} are served by third parties, which receive the query "
            "SMILES. Drop them from libraries to keep the query in Deep Origin.",
            stacklevel=_caller_stacklevel(),
        )

    @property
    def cap_hit(self) -> bool | None:
        """Whether the tool reported the results CSV as cut short.

        Set when the libraries returned more hits than :attr:`limit` and the
        surplus was dropped, and also when ``onepot`` returned more than the
        1,000 hits it can contribute to one search (so it can be ``True`` with
        :attr:`row_count` below :attr:`limit`). A search that finds exactly
        :attr:`limit` hits with nothing left over is not marked as cut, and
        ``False`` does not prove the search was exhaustive: a search can return
        fewer hits than :attr:`limit` without being marked as cut. ``None``
        until results have been read.
        """
        return self._cap_hit

    @property
    def row_count(self) -> int | None:
        """Number of hit rows in the results CSV, or ``None`` before results are read."""
        return self._row_count

    @property
    def search_mode(self) -> str | None:
        """What the run searched, as reported by the tool.

        The REAL method (``MCS`` or ``ECFP4``) when ``enamine_real_synthons`` was
        searched, otherwise ``ONEPOT``. ``None`` until results have been read.
        """
        return self._search_mode

    @property
    def results_csv_path(self) -> str | None:
        """Remote path of the results CSV, or ``None`` before results are read."""
        return self._results_csv_path

    def __repr__(self) -> str:
        """Return a concise summary of this LigandSearch."""
        parts = [f"LigandSearch libraries={self._libraries!r}"]
        if self._query is not None and self._query.id is not None:
            parts.append(f"query_id={self._query.id!r}")
        if self.id:
            parts.append(f"id={self.id!r}")
        status = getattr(self, "status", None)
        if status:
            parts.append(f"status={status!r}")
        return f"<{' '.join(parts)}>"

    def _make_payload(
        self,
        *,
        approve_amount: int | None = None,
        sync: bool = True,
    ) -> dict[str, Any]:
        """Build the POST body for ``executions.create``.

        The ligand search input schema forbids unknown properties, so ``sync`` is
        sent as a top-level body field rather than inside ``inputs``. The
        platform decides for itself whether a given search returns in the create
        call or runs as a queued job; :meth:`run` handles both.

        Args:
            approve_amount: Spend cap forwarded as ``approveAmount`` when set.
                Must not be negative: a ligand search has no quote step.
            sync: ``True`` to ask for a blocking execution.

        Returns:
            Payload dict for ``executions.create``.

        Raises:
            ValueError: If ``approve_amount`` is negative (a quote request), or
                the configured inputs are invalid, including an instance
                rehydrated from an execution that stored no query SMILES.
        """
        if approve_amount is not None and approve_amount < 0:
            raise ValueError(
                "Ligand search has no quote step: the platform runs the search "
                "as soon as it is submitted. Call run() or start() without "
                "quote=True or a negative approve_amount."
            )
        self._validate()
        assert self._query is not None  # narrowed by _validate
        self._warn_about_third_party_egress()

        query_input: dict[str, Any] = {"smiles": self._query.smiles}
        if self._query.id is not None:
            query_input["ligand_id"] = self._query.id

        inputs: dict[str, Any] = {
            "query": query_input,
            "libraries": list(self._libraries),
            "fingerprint": self._fingerprint,
            "threshold": self._threshold,
            "limit": self._limit,
        }

        payload: dict[str, Any] = {
            "inputs": inputs,
            "outputs": {},
            "metadata": {},
            "sync": sync,
        }
        if self.name is not None:
            payload["name"] = self.name
        if approve_amount is not None:
            payload["approveAmount"] = approve_amount
        return payload

    def _submit(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Create the execution, explaining a rejection the tool version can cause.

        The default tool version is a bare major, which the platform resolves to
        the newest registered release of that major. A ``limit`` above
        :data:`~deeporigin.utils.constants.LIGAND_SEARCH_CAPPED_LIMIT_MAX` is
        therefore accepted by the SDK but refused by an environment where only
        an older release is registered, with a message that names no version.
        A caller that pinned a full version is told that the release it names
        has to be that new, because nothing resolves it to a newer one.
        A request the platform refuses is refused with a status of 400 for other
        reasons as well, such as a name that is too long, and the platform's
        message does not always say which input it is about, so the explanation
        is given as what to do if the message is about ``limit``, and the
        platform's own words come first.

        Args:
            payload: Body for ``executions.create``.

        Returns:
            The created execution payload.

        Raises:
            DeepOriginException: Whatever the create raised, with the
                prerequisite spelled out when the rejection can be explained by
                the registered tool version.
        """
        try:
            return self._create_execution(data=payload)
        except PlatformRestrictionError:
            raise
        except DeepOriginException as error:
            if (
                error.http_status != 400
                or self._limit <= LIGAND_SEARCH_CAPPED_LIMIT_MAX
            ):
                raise
            pinned_in_full = "." in self.tool_version
            if pinned_in_full:
                version_note = (
                    f"tool_version={self.tool_version!r} was pinned by the "
                    "caller, so the release it names has to be that new."
                )
                newer = (
                    f"pin ligand-search {LIGAND_SEARCH_LARGE_LIMIT_MIN_VERSION} "
                    "or newer"
                )
            else:
                version_note = (
                    f"tool_version={self.tool_version!r} resolves to the newest "
                    "registered release of that major version, so an "
                    "environment still on an older one caps limit at "
                    f"{LIGAND_SEARCH_CAPPED_LIMIT_MAX}."
                )
                newer = "ask for the newer tool version to be registered"
            raise DeepOriginException(
                title="Ligand search rejected the request",
                message=(
                    f"{error.user_message} This search asks for limit="
                    f"{self._limit}, and a limit above "
                    f"{LIGAND_SEARCH_CAPPED_LIMIT_MAX} needs ligand-search "
                    f"{LIGAND_SEARCH_LARGE_LIMIT_MIN_VERSION} or newer to be "
                    f"registered. {version_note}"
                ),
                fix=(
                    "If the message above is about limit, lower it to "
                    f"{LIGAND_SEARCH_CAPPED_LIMIT_MAX} or less, or {newer}. "
                    "If it is about something else, correct that input first."
                ),
                http_status=error.http_status,
                response_data=error.response_data,
            ) from error

    def _refuse_a_second_submission(self) -> None:
        """Refuse to submit when this instance already has an unfinished search.

        :meth:`run` would otherwise create a second execution and rebind
        :attr:`id` to it, orphaning the first one while it keeps running.
        :meth:`~deeporigin.drug_discovery.execution_mixins.AsyncExecutableMixin.start`
        refuses the same way.

        Raises:
            ValueError: If this instance has an execution in a non-terminal
                state.
        """
        status = getattr(self, "status", None)
        if status is None or status in TERMINAL_STATES:
            return
        raise ValueError(
            f"Cannot run: execution {self.id!r} is already in {status!r} state. "
            "Call wait() and then get_results() on this instance to collect it, "
            "or duplicate() this search to submit a second one."
        )

    @beartype
    def run(
        self,
        *,
        timeout: float | int | None = LIGAND_SEARCH_RUN_TIMEOUT_SECONDS,
        poll_interval: float | int = LIGAND_SEARCH_POLL_INTERVAL_SECONDS,
    ) -> pd.DataFrame:
        """Execute the search, wait for it to finish, and return a DataFrame.

        Submits one execution and returns its hits via :meth:`get_results`. A
        search over ``onepot`` alone finishes within the call. A search that
        includes ``enamine_real_synthons`` runs as a queued job, so this polls
        the execution until it finishes, up to ``timeout`` seconds.

        Args:
            timeout: Longest time, in seconds, to wait for a queued search.
                ``None`` waits indefinitely. When it runs out, the search keeps
                running: call :meth:`~deeporigin.drug_discovery.execution.Execution.wait`
                and then :meth:`get_results` on this instance. This bounds the
                wait for the search itself, not the whole call: on the queued
                route, collecting the results can add up to
                300 seconds
                (:data:`~deeporigin.utils.constants.SYNC_RUN_INGESTION_TIMEOUT_SECONDS`)
                while data platform finishes ingesting them.
            poll_interval: Seconds between status checks while waiting.

        Returns:
            A :class:`pandas.DataFrame` of hits, with the columns in
            :data:`~deeporigin.utils.constants.LIGAND_SEARCH_RESULTS_CSV_COLUMNS`.

        Raises:
            ValueError: If ``poll_interval`` is not a positive number of at most
                86400 seconds (one day), or ``timeout`` is neither ``None`` nor
                a positive number. ``NaN`` and booleans are refused for both;
                infinity is refused for ``poll_interval`` (it is above the
                one-day bound) and accepted for ``timeout``, where it means the
                same as ``None``. Also raised when this instance already has an
                execution that has not finished, since that one would be
                orphaned. Everything is checked before anything is submitted,
                so no execution is created.
            DeepOriginException: If the execution did not complete successfully
                (the message carries the platform's reason, when it gave one),
                did not finish within ``timeout``, or no results CSV could be
                found.
            PlatformRestrictionError: If licensing or billing rejected the run.
        """
        if (
            not _is_positive_number(poll_interval)
            or poll_interval > _MAX_POLL_INTERVAL_SECONDS
        ):
            raise ValueError(
                "poll_interval must be a positive number of at most "
                f"{_MAX_POLL_INTERVAL_SECONDS} seconds, got {poll_interval!r}."
            )
        if timeout is not None and not _is_positive_number(timeout):
            raise ValueError(
                f"timeout must be a positive number or None, got {timeout!r}."
            )
        self._refuse_a_second_submission()
        dto = self._submit(self._make_payload(sync=True))
        self.update_from_dto(dto)

        if self.status not in TERMINAL_STATES:
            try:
                dto = self.wait(poll_interval=poll_interval, timeout=timeout) or dto
            except TimeoutError as error:
                raise DeepOriginException(
                    title="Ligand search is still running",
                    message=(
                        f"Ligand search execution {self.id!r} did not finish "
                        f"within {timeout:g}s and is still running. Call wait() "
                        "and then get_results() on this instance to collect it."
                    ),
                ) from error

        # get_results() checks the same payload for a successful completion
        # before it reads anything, so there is no second check here.
        return self.get_results(dto)

    @beartype
    def wait(
        self,
        *,
        poll_interval: float | int = LIGAND_SEARCH_POLL_INTERVAL_SECONDS,
        timeout: float | int | None = None,
    ) -> dict[str, Any] | None:
        """Block until this execution reaches a terminal state.

        Same as :meth:`~deeporigin.drug_discovery.execution.Execution.wait`,
        but whole-second values such as ``wait(timeout=600)`` are accepted.

        Args:
            poll_interval: Seconds to sleep between status checks.
            timeout: Maximum total seconds to wait. ``None`` waits indefinitely.

        Returns:
            The latest execution DTO, or ``None`` if the platform returned none.

        Raises:
            ValueError: If this instance has no execution id yet.
            TimeoutError: If ``timeout`` elapses before the execution terminates.
        """
        return super().wait(
            poll_interval=float(poll_interval),
            timeout=None if timeout is None else float(timeout),
        )

    def _start_impl(self, *, approve_amount: int | None = None, **kwargs: Any) -> None:
        """Submit the search as a persisted async execution.

        Args:
            approve_amount: Spend cap, or ``None`` to omit it. A negative value
                (what ``start(quote=True)`` resolves to) is refused, because a
                ligand search has no quote step: it would run, not wait for
                confirmation.
            **kwargs: Unused; accepted for the shared ``start`` signature.

        Raises:
            ValueError: If ``approve_amount`` is negative, or the response has
                no ``executionId``.
        """
        payload = self._make_payload(approve_amount=approve_amount, sync=False)
        execution_dto = self._submit(payload)
        if execution_dto.get("executionId") is None:
            raise ValueError("Execution response must contain 'executionId'")
        self.update_from_dto(execution_dto)

    def _raise_unless_completed(self, dto: dict[str, Any]) -> None:
        """Raise unless ``dto`` describes a successfully completed execution.

        Args:
            dto: Execution payload.

        Raises:
            PlatformRestrictionError: If licensing or billing rejected the run.
            DeepOriginException: If the execution is still running, or ended
                without success. The message carries ``statusReason`` when the
                platform gave one.
        """
        status = normalize_platform_status(dto.get("status"))
        if is_success_status(status):
            return
        exec_id = dto.get("executionId") or self.id
        if status not in TERMINAL_STATES:
            raise DeepOriginException(
                title="Ligand search has not finished",
                message=(
                    f"Ligand search execution {exec_id!r} is in {status!r} state. "
                    "Call wait() before get_results() (in a notebook, "
                    "await watch(blocking=True))."
                ),
            )
        raise_for_platform_restriction(dto)
        reason = dto.get("statusReason")
        if isinstance(reason, dict):
            reason = reason.get("message") or reason
        detail = f": {reason}" if reason else "."
        raise DeepOriginException(
            title="Ligand search did not complete",
            message=(
                f"Ligand search execution ended in {status!r} state "
                f"(execution id {exec_id!r}){detail}"
            ),
        )

    @beartype
    def get_results(self, dto: dict[str, Any] | None = None) -> pd.DataFrame:
        """Return this execution's hits as a :class:`pandas.DataFrame`.

        Finds the results CSV the execution produced (see
        :meth:`download_results`), downloads it and parses it.

        Also populates :attr:`cap_hit`, :attr:`row_count`, :attr:`search_mode`
        and :attr:`results_csv_path`.

        Args:
            dto: Optional execution payload from ``executions.create`` /
                ``executions.get``. Passing it avoids an extra GET.

        Returns:
            A DataFrame of hits, best score first.

        Raises:
            ValueError: If :attr:`id` is unset, or ``dto`` describes a different
                execution.
            DeepOriginException: If the execution has not finished or did not
                succeed, or no results CSV could be found.
        """
        self._load_results_pointer(dto)

        with tempfile.TemporaryDirectory() as tmpdir:
            local_path = os.path.join(tmpdir, "results.csv")
            self.client.files.download(
                remote_path=self._results_csv_path,
                local_path=local_path,
            )
            # One pass: chunked dtype inference mixes types in large files.
            df = pd.read_csv(local_path, low_memory=False)

        return self._order_columns(df)

    @beartype
    def download_results(self, local_path: str | Path) -> str:
        """Download the raw results CSV without parsing it.

        Useful when the hit list is large enough that you would rather read it
        in chunks, or keep it on disk.

        Args:
            local_path: Where to write the CSV, as a string or a
                :class:`pathlib.Path`.

        Returns:
            ``local_path``, as a string.

        Raises:
            ValueError: If :attr:`id` is unset.
            DeepOriginException: If the execution has not finished or did not
                succeed, or has no results CSV.
        """
        self._load_results_pointer(None)

        self.client.files.download(
            remote_path=self._results_csv_path,
            local_path=local_path,
        )
        return str(local_path)

    def _load_results_pointer(self, dto: dict[str, Any] | None) -> None:
        """Locate this execution's results CSV and record its summary fields.

        Sets :attr:`results_csv_path`, :attr:`cap_hit`, :attr:`row_count` and
        :attr:`search_mode`.

        A search that returns within the create call carries its summary in
        ``jobOutputs``. A search that ran as a queued job publishes its results
        as a result row instead, which is read from result-explorer once the
        platform has finished ingesting it.

        Args:
            dto: Execution payload, or ``None`` to fetch it.

        Raises:
            ValueError: If :attr:`id` is unset, or ``dto`` describes a different
                execution.
            DeepOriginException: If the execution has not finished or did not
                succeed, or names no results CSV.
        """
        exec_id = self._ensure_id()
        if dto is None:
            dto = self.client.executions.get(exec_id)  # ty:ignore[unresolved-attribute]
        if not isinstance(dto, dict):
            dto = {}
        supplied_id = dto.get("executionId")
        if supplied_id is not None and supplied_id != exec_id:
            raise ValueError(
                f"The execution payload describes execution {supplied_id!r}, "
                f"not {exec_id!r}. Pass this execution's payload, or none at "
                "all to have it fetched."
            )
        self._raise_unless_completed(dto)

        job_outputs = dto.get("jobOutputs")
        pointer = self._pointer_from_summary(
            job_outputs if isinstance(job_outputs, dict) else {}
        )
        ingestion: IngestionOutcome = "confirmed"
        if pointer is None:
            ingestion = self._wait_for_result_ingestion()
            pointer = self._pointer_from_result_rows()
        if pointer is None and ingestion != "confirmed":
            raise self._ingestion_error(exec_id, ingestion)
        if pointer is None:
            raise DeepOriginException(
                title="No ligand search results",
                message=(
                    f"Ligand search execution {exec_id!r} completed but published "
                    "no results file."
                ),
            )

        self._results_csv_path = pointer["csv_file_path"]
        self._search_mode = pointer["search_mode"]
        self._cap_hit = pointer["cap_hit"]
        self._row_count = pointer["row_count"]

    @staticmethod
    def _ingestion_error(
        exec_id: str, ingestion: IngestionOutcome
    ) -> DeepOriginException:
        """Build the error for a run whose results never reached the data platform.

        Args:
            exec_id: Execution the results belong to.
            ingestion: Why no results pointer could be read.

        Returns:
            An exception that says whether calling again can help.
        """
        if ingestion == "failed":
            return DeepOriginException(
                title="Ligand search results were not ingested",
                message=(
                    f"Ligand search execution {exec_id!r} completed, but data "
                    "platform ingestion of its results ended without success, so "
                    "its results cannot be read. Calling get_results() again "
                    "will not change that; run the search again."
                ),
            )
        return DeepOriginException(
            title="Ligand search results not ready",
            message=(
                f"Ligand search execution {exec_id!r} completed, but data "
                "platform has not confirmed that its results are ingested yet. "
                "Call get_results() again in a moment."
            ),
        )

    @staticmethod
    def _pointer_from_summary(source: dict[str, Any]) -> dict[str, Any] | None:
        """Normalize a results summary or result row into one pointer dict.

        Accepts the summary a search returns in the create call
        (``results_csv``, ``truncated``) and the result row a queued search
        publishes (``csv_file_path``, ``cap_hit``); both carry ``row_count``
        and ``search_mode``.

        Every field is read defensively: this is server JSON, and a malformed
        value must not raise an error the documented API does not name. A path
        that is not a string names no results file, and a row count that is not
        a number reads as absent.

        Args:
            source: Summary or result-row dict.

        Returns:
            A dict with ``csv_file_path``, ``search_mode``, ``row_count`` and
            ``cap_hit``, or ``None`` when ``source`` names no results file.
        """
        csv_path = source.get("results_csv") or source.get("csv_file_path")
        if not isinstance(csv_path, str) or not csv_path:
            return None
        truncated = source.get("truncated")
        if truncated is None:
            truncated = source.get("cap_hit", False)
        stored_rows = source.get("row_count")
        try:
            row_count = None if stored_rows is None else int(stored_rows)
        except (TypeError, ValueError, OverflowError):
            row_count = None
        return {
            "csv_file_path": csv_path,
            "search_mode": source.get("search_mode"),
            "row_count": row_count,
            "cap_hit": bool(truncated),
        }

    def _pointer_from_result_rows(self) -> dict[str, Any] | None:
        """Read the results pointer from this execution's result rows.

        Reads the execution's first few result rows in one query and returns
        the first that names a results CSV. Rows are matched by content rather
        than by result type, since a search publishes only that one row.

        Returns:
            A pointer dict (see :meth:`_pointer_from_summary`), or ``None`` when
            no row names a results CSV.
        """
        response = super().get_results(limit=LIGAND_SEARCH_RESULT_ROWS_LIMIT)
        records = response.get("data") if isinstance(response, dict) else None
        for record in records if isinstance(records, list) else []:
            data = record.get("data") if isinstance(record, dict) else None
            if not isinstance(data, dict):
                continue
            pointer = self._pointer_from_summary(data)
            if pointer is not None:
                return pointer
        return None

    @staticmethod
    def _order_columns(df: pd.DataFrame) -> pd.DataFrame:
        """Return ``df`` with known columns in their documented order.

        Columns the CSV does not carry are skipped, and any column not in the
        documented set is kept at the end rather than dropped, so a newer tool
        version never loses data here.
        """
        ordered = [c for c in LIGAND_SEARCH_RESULTS_CSV_COLUMNS if c in df.columns]
        extra = [c for c in df.columns if c not in ordered]
        return df[ordered + extra]

    def duplicate(self, *, client: DeepOriginClient | None = None) -> Self:
        """Create a fresh copy with the same search but no execution state.

        The copy has no ``id``, ``status``, execution payload, progress,
        lifecycle fields (timestamps, owner, app, session and spend cap) or
        result metadata (:attr:`cap_hit`, :attr:`row_count`,
        :attr:`search_mode`, :attr:`results_csv_path` are all ``None``), and is
        ready for :meth:`run` or :meth:`start`. It does
        not share the source's notebook watch task either, so watching the copy
        cannot cancel a watch running on the source.

        Args:
            client: Optional API client for the new instance. Falls back to
                this instance's client.

        Returns:
            A new ``LigandSearch`` sharing this search's configuration.
        """
        new = super().duplicate(client=client)
        new._cap_hit = None
        new._row_count = None
        new._search_mode = None
        new._results_csv_path = None
        # The base class deletes these rather than clearing them, which turns a
        # read on the copy into an AttributeError, and leaves the source run's
        # lifecycle fields and watch task in place.
        new.status = None
        new.progress = None
        new._dto = None
        new.app = None
        new.approve_amount = None
        new.created_at = None
        new.created_by = None
        new.started_at = None
        new.completed_at = None
        new.session = None
        new._watch_task = None
        return new

    @classmethod
    def from_dto(
        cls,
        dto: dict[str, Any],
        *,
        client: DeepOriginClient | None = None,
    ) -> Self:
        """Construct a ``LigandSearch`` from a tools execution DTO.

        Rehydrates the query molecule and search parameters from ``userInputs``
        (falling back to ``inputs`` for older payloads). An execution that
        stored no query SMILES (for example one created with a molblock only, or
        a self-test), or one that cannot be parsed, is rehydrated with
        :attr:`query` set to ``None`` rather than refused, so one such execution
        never breaks :meth:`list`, :meth:`from_id` or :meth:`from_last_run`.
        Stored inputs are not re-validated: this is a record of what ran. A
        ``threshold`` or ``limit`` that cannot be converted to a number, or
        ``libraries`` that is not a non-empty list, is read as absent and takes
        the tool's default. A query SMILES longer than 10,000 characters is not
        handed to the parser and leaves :attr:`query` as ``None``. Other stored
        values are kept as stored, converted where they can be (a numeric string
        becomes a number, and the library names and a non-string ``fingerprint``
        go through ``str``).

        Args:
            dto: Execution payload (same shape as ``client.executions.get``).
            client: Optional API client. Uses the default if not provided.

        Returns:
            A ``LigandSearch`` with ``id``, pricing fields, and domain inputs set.
        """
        instance = super().from_dto(dto, client=client)
        # A stored value that cannot be converted is read as absent, not raised
        # on: one odd record must not stop list() from returning the rest.
        inputs: dict[str, Any] = next(
            (
                stored
                for stored in (dto.get("userInputs"), dto.get("inputs"))
                if isinstance(stored, dict) and stored
            ),
            {},
        )

        query_in = inputs.get("query")
        if not isinstance(query_in, dict):
            query_in = {}
        smiles = query_in.get("smiles")
        if smiles is not None and len(str(smiles)) > _MAX_STORED_SMILES_LENGTH:
            # Far longer than any real molecule. The parser is native code, so
            # a pathological string can fail in ways Python cannot catch.
            smiles = None
        query: Ligand | None = None
        if smiles:
            try:
                query = Ligand.from_smiles(str(smiles))
            except DeepOriginException:
                # A SMILES this RDKit cannot read (stored by another client or
                # version) is still a record worth inspecting.
                query = None
            if query is not None and query_in.get("ligand_id") is not None:
                query.id = str(query_in["ligand_id"])

        libraries = inputs.get("libraries")
        instance._query = query
        instance._libraries = (
            [str(name) for name in libraries]
            if isinstance(libraries, list) and libraries
            else list(LIGAND_SEARCH_DEFAULT_LIBRARIES)
        )
        instance._fingerprint = str(
            inputs.get("fingerprint") or LIGAND_SEARCH_DEFAULT_FINGERPRINT
        )
        instance._threshold = _stored_number(
            inputs.get("threshold"), float, LIGAND_SEARCH_DEFAULT_THRESHOLD
        )
        instance._limit = _stored_number(
            inputs.get("limit"), int, LIGAND_SEARCH_DEFAULT_LIMIT
        )
        instance._cap_hit = None
        instance._row_count = None
        instance._search_mode = None
        instance._results_csv_path = None
        return instance
