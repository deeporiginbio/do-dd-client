"""Executions API wrapper for DeepOriginClient."""

from __future__ import annotations

import builtins
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import random
import time
from typing import TYPE_CHECKING, Any
import uuid
import warnings

from beartype import beartype
import httpx

from deeporigin.exceptions import DeepOriginException
from deeporigin.platform.errors import raise_for_platform_restriction

if TYPE_CHECKING:
    from deeporigin.platform.client import DeepOriginClient

from deeporigin.platform.constants import (
    CREATE_ANSWERED_STATES,
    EXECUTION_VISIBILITY_VALUES,
    TERMINAL_STATES,
    WORKFLOW_EXECUTION_METHOD,
    ExecutionVisibility,
    is_success_status,
    normalize_platform_status,
)
from deeporigin.platform.project_scope import stamp_execution_project_id
from deeporigin.platform.sse import (
    StreamUnavailableError,
    abort_stream_after,
    iter_dirty_filters,
    open_project_stream,
)
from deeporigin.utils.constants import (
    DATA_PLATFORM_INGESTION_POLL_SECONDS,
    DATA_PLATFORM_INGESTION_SWEEP_SECONDS,
    DATA_PLATFORM_INGESTION_TIMEOUT_SECONDS,
    SSE_MAX_READ_TIMEOUT_SECONDS,
    SSE_RECONNECT_BACKOFF_SECONDS,
    SSE_RECONNECT_MAX_BACKOFF_SECONDS,
    SSE_STABLE_CONNECTION_SECONDS,
    TOOL_EXECUTION_CORRELATION_HEADER,
    TOOL_EXECUTION_GET_ACCEPT_HEADER,
    TOOL_EXECUTION_POST_TIMEOUT_SECONDS,
    TOOL_EXECUTION_RECOVERY_LOOKBACK_SECONDS,
    TOOL_EXECUTION_RECOVERY_POLL_SECONDS,
)

_INGESTION_FILTER_ID = "execution"

# Transport errors after which the create request may have reached tools-service
# and its 201 been lost on the way back. A connect error is not among them: the
# request never left, so no execution exists.
_LOST_CREATE_RESPONSE_ERRORS = (
    httpx.ReadTimeout,
    httpx.ReadError,
    httpx.RemoteProtocolError,
)


def quotation_total(dto: dict[str, Any]) -> float | None:
    """Return the summed ``priceTotal`` across all successful quotations in a DTO.

    Workflow tools (for example RBFE with system-prep + FEP) return one
    quotation row per billable item. Single-tool executions typically have
    one row.

    Args:
        dto: Raw execution dictionary from ``executions.create`` or ``get``.

    Returns:
        The total price, or ``None`` if no successful quotation row has a price.
    """
    quotation = dto.get("quotationResult") or {}
    successful = quotation.get("successfulQuotations") or []
    total = 0.0
    found = False
    for row in successful:
        if not isinstance(row, dict):
            continue
        price = row.get("priceTotal")
        if price is None:
            continue
        total += float(price)
        found = True
    return total if found else None


def _create_has_answered(dto: dict, *, approve_amount: float | None) -> bool:
    """Return whether the create POST that made ``dto`` has certainly answered.

    tools-service can still be working inside the create request while the row
    is ``Created`` or ``Quoted`` (estimating, quoting, auto-confirming), or
    ``Running`` for a direct or deferred run, so none of those is an answer by
    itself. A workflow run answers once it is queued: the write that queues it
    turns its ``Quoted`` row into ``Created``, so a ``Created`` row with a
    ``quotationResult`` is the answer, and so is its ``Running`` row. A manual
    confirm's claim writes the same ``Created`` row before billing and queueing
    it, marked by ``confirmClaimedAt`` until it queues, so a marked row is not.
    A tool whose billing is skipped has no quote, so only its ``Running`` row
    is.
    tools-service never auto-confirms a quote above an explicit
    ``approveAmount``, so a ``Quoted`` row whose total exceeds it is the
    answer.

    Args:
        dto: Execution DTO as returned by :meth:`Executions.get`.
        approve_amount: The ``approveAmount`` the create sent, if any.

    Returns:
        ``True`` when the row can be handed back to the create caller.
    """
    status = dto.get("status")
    quotation = dto.get("quotationResult")
    quoted = isinstance(quotation, dict) and bool(quotation)
    if status == "Quoted":
        return (
            quoted
            and approve_amount is not None
            and (quotation_total(dto) or 0.0) > approve_amount
        )
    if status in ("Created", "Running"):
        # tools-service reads a missing method as "workflow"; waiting on such a
        # row is deliberately more cautious than the server.
        estimator = dto.get("estimatorOutput")
        method = estimator.get("method") if isinstance(estimator, dict) else None
        queued = quoted and not dto.get("confirmClaimedAt")
        return method == WORKFLOW_EXECUTION_METHOD and (status == "Running" or queued)
    return status in CREATE_ANSWERED_STATES


@dataclass
class _IngestionWait:
    """State of one :meth:`Executions.wait_for_ingestion` call.

    Attributes:
        execution_id: Tools-service execution id (``compute_job_id``).
        project_id: Project the execution belongs to.
        deadline: ``time.monotonic()`` value at which the wait gives up.
        next_sweep: ``time.monotonic()`` value at which the row is re-read
            even if no frame asks for it. Every read pushes it back.
        last_read: ``time.monotonic()`` value of the latest row read, or of
            the start of the wait before the first read.
        warned_polling: Whether the wait has already warned that SSE is not
            available and it is polling.
    """

    execution_id: str
    project_id: str
    deadline: float
    next_sweep: float
    last_read: float
    warned_polling: bool = False

    def time_left(self) -> float:
        """Return seconds left before the deadline, raising once it has passed.

        Returns:
            Positive seconds remaining.

        Raises:
            TimeoutError: If the deadline has passed.
        """
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(
                "Timed out waiting for data-platform ingestion "
                f"(execution_id={self.execution_id!r}, "
                f"project_id={self.project_id!r})."
            )
        return remaining

    def sweep_due(self) -> bool:
        """Return whether the row should be re-read without a frame asking.

        Returns:
            True once ``next_sweep`` has passed.
        """
        return time.monotonic() >= self.next_sweep


def _rejects_include_hidden(error: DeepOriginException) -> bool:
    """Return whether a search failed because ``include_hidden`` is unknown.

    Backends without the flag reject it as an unknown key with a 400 that
    names the field.

    Args:
        error: The error raised by :meth:`Executions.search`.

    Returns:
        True when the 400 names ``include_hidden``.
    """
    if error.http_status != 400 or not isinstance(error.response_data, dict):
        return False
    errors = error.response_data.get("errors")
    return isinstance(errors, list) and any(
        isinstance(item, dict) and item.get("field") == "include_hidden"
        for item in errors
    )


def _reconnect_delay(failures: int) -> float:
    """Return the jittered pause before reopening an SSE stream.

    Doubles from ``SSE_RECONNECT_BACKOFF_SECONDS`` with each consecutive
    failure, up to ``SSE_RECONNECT_MAX_BACKOFF_SECONDS``, then picks a point
    between half and all of it so clients dropped together do not reconnect
    together.

    Args:
        failures: Consecutive failed connects; ``0`` after a stable stream.

    Returns:
        Seconds to wait.
    """
    delay = min(
        SSE_RECONNECT_BACKOFF_SECONDS * 2 ** max(failures - 1, 0),
        SSE_RECONNECT_MAX_BACKOFF_SECONDS,
    )
    return random.uniform(delay / 2, delay)


def _created_after_to_iso_utc(created_after: datetime | str) -> str:
    """Format a lower bound for ``createdAt: {$gt: ...}`` tools list filters.

    Args:
        created_after: Instant or ISO-8601 string (as accepted by the API).

    Returns:
        UTC timestamp string with millisecond precision and ``Z`` suffix,
        matching typical execution DTO ``createdAt`` values.
    """
    if isinstance(created_after, str):
        return created_after
    dt = created_after
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


class Executions:
    """Executions API wrapper.

    Provides access to tool execution-related endpoints through the DeepOriginClient.
    """

    def __init__(self, client: DeepOriginClient) -> None:
        """Initialize Executions wrapper.

        Args:
            client: The DeepOriginClient instance to use for API calls.
        """
        self._c = client

    def create(
        self,
        *,
        tool_key: str,
        tool_version: str,
        data: dict,
        timeout: float | None = None,
        visibility: ExecutionVisibility | None = None,
    ) -> dict:
        """Create (run) an execution of a tool with a specific version.

        Each call sends a fresh correlation id as the ``x-correlation-id``
        header. If the response is lost after the request was sent (read
        timeout, read error, or the server closing the connection), the
        execution may still exist: ``create`` finds it by that id and, once
        tools-service has certainly answered the POST, returns its DTO with a
        warning instead of raising. The POST itself is never sent twice.

        Args:
            tool_key: Key of the tool to run.
            tool_version: Version of the tool to run.
            data: Data transfer object (DTO) containing tool execution parameters.
                This is typically generated by the `make_payload` function.
                If "clusterId" is not present, it will be set to the default cluster ID.
            timeout: HTTP timeout in seconds for this request. If None, uses
                ``TOOL_EXECUTION_POST_TIMEOUT_SECONDS`` (600s), since quoting and
                synchronous execution creation can exceed the client's default
                short timeout (e.g. molprops, protonation, system-prep).
                When ``client.tag`` is set, it is sent as ``tag`` unless the
                caller already included ``tag`` in ``data``. When
                ``client.billing_tag`` is set, it is sent as ``billing`` unless
                the caller already included ``billing`` in ``data``.
                Uses ``retry=False`` so a failed create (including gateway 504)
                is not retried; retries can otherwise duplicate long sync jobs.
                The same value bounds the recovery described above.
            visibility: Optional activity-history visibility, ``"visible"`` or
                ``"hidden"``. ``"hidden"`` opts the run out of user-facing activity
                views (it still exists, and stays visible to admin/audit/billing).
                Sent unless the caller already included ``visibility`` in ``data``.
                Falls back to the client-level ``_visibility`` default when both
                are unset; when every source is ``None`` the key is omitted and
                the server decides. Validated whichever source supplies it.
                Note ``data={"visibility": None}`` does not suppress a client-level
                default -- ``None`` reads as "unset" at every level, so resolution
                falls through to it. To force one run visible on a client that
                defaults to hidden, pass ``visibility="visible"`` explicitly.

        Returns:
            Dictionary containing the execution response from the API, or the
            recovered execution's DTO when the response was lost.

        Raises:
            ValueError: If the resolved ``visibility`` -- from ``data``, the
                argument, or the client default -- is not ``"visible"`` or
                ``"hidden"``.
            PlatformRestrictionError: If licensing or billing rejects execution.
                The exception preserves the platform reason, action, and response.
            httpx.TransportError: The original read timeout, read error or
                protocol error, when no single execution carries this call's
                correlation id, or when looking it up fails.
            DeepOriginException: When the response was lost and, after
                ``timeout`` more seconds, the recovered execution is still in
                a state not known to be the answer or to follow it (a
                ``Created`` or ``Quoted`` row the SDK cannot tell apart from
                one inside the request, or a run inside the request), or when
                it cannot be read. The message names the execution id; inspect
                it before confirming, cancelling or starting it again.
        """
        payload = data.copy()

        # Resolved and validated before any side effect (the clusterId lookup below
        # can issue a request), so a bad value fails instantly and offline.
        #
        # Precedence, highest first: an explicit value already in `data`, the
        # `visibility` argument, then the client-level default. This matches how
        # `tag` / `billing` treat a caller-supplied payload as authoritative.
        # Every source is validated, so no path can fail open -- validating only
        # the argument would leave the winning one unchecked.
        resolved_visibility = next(
            (
                candidate
                for candidate in (
                    payload.get("visibility"),
                    visibility,
                    getattr(self._c, "_visibility", None),
                )
                if candidate is not None
            ),
            None,
        )
        if (
            resolved_visibility is not None
            and resolved_visibility not in EXECUTION_VISIBILITY_VALUES
        ):
            raise ValueError(
                f"visibility must be one of "
                f"{sorted(EXECUTION_VISIBILITY_VALUES)}, got {resolved_visibility!r}"
            )
        if resolved_visibility is None:
            # Drops an explicit `{"visibility": None}` from `data`; the server's
            # schema marks the field optional, which accepts an absent key but
            # rejects a JSON null.
            payload.pop("visibility", None)
        else:
            payload["visibility"] = resolved_visibility

        stamp_execution_project_id(self._c, payload)

        if "clusterId" not in payload:
            payload["clusterId"] = self._c.clusters.get_default_cluster_id()

        payload["app"] = self._c._app
        payload["session"] = self._c._session
        if self._c.tag is not None and "tag" not in payload:
            payload["tag"] = self._c.tag
        if (
            getattr(self._c, "billing_tag", None) is not None
            and "billing" not in payload
        ):
            payload["billing"] = self._c.billing_tag

        req_timeout = (
            timeout if timeout is not None else TOOL_EXECUTION_POST_TIMEOUT_SECONDS
        )
        correlation_id = str(uuid.uuid4())

        # Single attempt: retrying a timed-out sync create can spawn duplicate
        # long-running tool work (e.g. system-prep behind an nginx 504).
        try:
            result = self._c.post_json(
                f"/tools/{self._c.org_key}/tools/{tool_key}/{tool_version}/executions",
                body=payload,
                timeout=req_timeout,
                retry=False,
                # Per request: the cached client is shared across threads.
                headers={TOOL_EXECUTION_CORRELATION_HEADER: correlation_id},
            )
        except _LOST_CREATE_RESPONSE_ERRORS as error:
            amount = payload.get("approveAmount")
            approve_amount = (
                amount
                if isinstance(amount, int | float) and not isinstance(amount, bool)
                else None
            )
            result = self._recover_lost_create(
                error=error,
                correlation_id=correlation_id,
                tool_key=tool_key,
                budget=req_timeout,
                approve_amount=approve_amount,
            )
        raise_for_platform_restriction(result)
        return result

    def _recover_lost_create(
        self,
        *,
        error: httpx.TransportError,
        correlation_id: str,
        tool_key: str,
        budget: float,
        approve_amount: float | None,
    ) -> dict:
        """Return the execution a create call made after its response was lost.

        Finds the execution by the correlation id the create sent, then reads it
        until tools-service has certainly answered the create POST (see
        :func:`_create_has_answered`).

        Args:
            error: The transport error the create POST raised.
            correlation_id: The ``x-correlation-id`` the create POST carried.
            tool_key: Key of the tool the create POST ran.
            budget: Seconds, counted from now, before giving up.
            approve_amount: The ``approveAmount`` the create sent, if any.

        Returns:
            The execution DTO, as :meth:`get` returns it.

        Raises:
            httpx.TransportError: ``error`` itself, when no single execution
                carries this correlation id, or when the lookup fails (chained
                from the lookup's error).
            DeepOriginException: Once the execution is found, when its create
                is still unanswered after ``budget`` (chained from ``error``) or
                it cannot be read (chained from the read's error). Both name the
                execution, so the caller does not start it again blindly.
        """
        deadline = time.monotonic() + budget
        error.add_note(
            f"Correlation id {correlation_id}: find a late execution with "
            f"client.executions.list(correlation_id={correlation_id!r})."
        )
        execution_id = self._find_lost_create(
            error=error,
            correlation_id=correlation_id,
            tool_key=tool_key,
            created_after=datetime.now(timezone.utc)
            - timedelta(seconds=budget + TOOL_EXECUTION_RECOVERY_LOOKBACK_SECONDS),
            deadline=deadline,
        )

        # Only the error type: an h11 protocol error's text can echo bytes from
        # a malformed server response.
        lost = (
            f"The response to creating execution {execution_id!r} was lost "
            f"({type(error).__name__})"
        )
        warnings.warn(
            f"{lost}; recovering it by its correlation id.",
            stacklevel=3,
        )
        title = "Tool execution create response lost"
        advice = (
            f"Inspect it with client.executions.get({execution_id!r}) before "
            "confirming, cancelling or starting it again."
        )
        while True:
            try:
                dto = self.get(execution_id)
                if not isinstance(dto, dict):
                    raise ValueError(
                        f"expected a JSON object, got {type(dto).__name__}"
                    )
            except (httpx.HTTPError, DeepOriginException, ValueError) as read_error:
                raise DeepOriginException(
                    title=title,
                    message=f"{lost}, and reading the execution failed. {advice}",
                ) from read_error
            if _create_has_answered(dto, approve_amount=approve_amount):
                return dto
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise DeepOriginException(
                    title=title,
                    message=(
                        f"{lost}, and the execution is still "
                        f"{dto.get('status')!r} after {budget:.0f}s. {advice}"
                    ),
                ) from error
            time.sleep(min(TOOL_EXECUTION_RECOVERY_POLL_SECONDS, remaining))

    def _find_lost_create(
        self,
        *,
        error: httpx.TransportError,
        correlation_id: str,
        tool_key: str,
        created_after: datetime,
        deadline: float,
    ) -> str:
        """Return the id of the one execution a lost create made.

        Only a row whose correlation id, session and tool key all match counts,
        whatever the server's list filter lets through. Looks once, and once more
        after a pause (never past ``deadline``) when nothing matches yet, since
        the row may not be visible at once.

        Args:
            error: The transport error the create POST raised.
            correlation_id: The ``x-correlation-id`` the create POST carried.
            tool_key: Key of the tool the create POST ran.
            created_after: Lower bound on the execution's ``createdAt``.
            deadline: ``time.monotonic()`` value the pause must not pass.

        Returns:
            The execution id.

        Raises:
            httpx.TransportError: ``error`` itself, when no single execution
                matches, or when the lookup fails (chained from its error).
        """
        session = self._c._session

        def matching_ids() -> builtins.list[str]:
            """List the ids of the rows that carry this create's identity.

            Returns:
                The matching execution ids (normally one, or none).
            """
            response = self.list(
                tool_key=tool_key,
                session=session,
                created_after=created_after,
                correlation_id=correlation_id,
            )
            rows = response.get("data") if isinstance(response, dict) else None
            return [
                row["executionId"]
                for row in rows or []
                if isinstance(row, dict)
                and row.get("correlationId") == correlation_id
                and row.get("session") == session
                and (row.get("tool") or {}).get("key") == tool_key
                and row.get("executionId")
            ]

        try:
            matches = matching_ids()
            if not matches:
                pause = min(
                    TOOL_EXECUTION_RECOVERY_POLL_SECONDS, deadline - time.monotonic()
                )
                time.sleep(max(pause, 0.0))
                matches = matching_ids()
        except (httpx.HTTPError, DeepOriginException, ValueError) as lookup_error:
            raise error from lookup_error
        if len(matches) != 1:
            raise error
        return matches[0]

    def _list_tools_executions_page(
        self,
        *,
        page: int | None,
        page_size: int | None,
        order: str | None = None,
        tool_key: str | None = None,
        session: str | None = None,
        project_id: str | None = None,
        created_after: datetime | str | None = None,
        correlation_id: str | None = None,
    ) -> Any:
        """Perform one GET for the tools-service executions list URL with query params.

        Args:
            page: Zero-based page index, or ``None`` to omit (server default).
            page_size: Page size query param, or ``None`` to omit.
            order: Sort order string.
            tool_key: Filter by tool manifest key.
            session: Filter by session tag.
            project_id: Filter by project id.
            created_after: Lower bound on ``createdAt``.
            correlation_id: Filter by the execution's ``correlationId``.

        Returns:
            Parsed JSON from the platform (typically ``{"data": [...], "count": n}``).
        """
        params: dict[str, int | str] = {}
        if page is not None:
            params["page"] = page
        if page_size is not None:
            params["pageSize"] = page_size
        if order is not None:
            params["order"] = order

        filter_dict: dict = {}
        if tool_key is not None:
            filter_dict["tool"] = {"toolManifest": {"key": tool_key}}
        if session is not None:
            filter_dict["session"] = session
        if project_id is not None:
            filter_dict["projectId"] = project_id
        if created_after is not None:
            filter_dict["createdAt"] = {"$gt": _created_after_to_iso_utc(created_after)}
        if correlation_id is not None:
            filter_dict["correlationId"] = correlation_id

        if filter_dict:
            import json

            params["filter"] = json.dumps(filter_dict)

        return self._c.get_json(
            f"/tools/{self._c.org_key}/tools/executions",
            params=params if params else None,
        )

    def _list_tools_executions_fetch_all(
        self,
        *,
        chunk_size: int,
        order: str | None = None,
        tool_key: str | None = None,
        session: str | None = None,
        project_id: str | None = None,
        created_after: datetime | str | None = None,
        correlation_id: str | None = None,
    ) -> dict[str, Any]:
        """Merge every page of tools execution list results for the given filters.

        Args:
            chunk_size: Rows per request (``pageSize`` query param).
            order: Sort order string.
            tool_key: Filter by tool manifest key.
            session: Filter by session tag.
            project_id: Filter by project id.
            created_after: Lower bound on ``createdAt``.
            correlation_id: Filter by the execution's ``correlationId``.

        Returns:
            ``{"data": [...], "count": <server total>}`` with ``data`` concatenated
            across pages in order.
        """
        current_page = 0
        all_dtos: builtins.list[dict[str, Any]] = []
        total_count = 0

        while True:
            response = self._list_tools_executions_page(
                page=current_page,
                page_size=chunk_size,
                order=order,
                tool_key=tool_key,
                session=session,
                project_id=project_id,
                created_after=created_after,
                correlation_id=correlation_id,
            )

            if not isinstance(response, dict):
                all_dtos.extend(response if isinstance(response, builtins.list) else [])
                return {"data": all_dtos, "count": len(all_dtos)}

            page_dtos = response.get("data", [])
            all_dtos.extend(page_dtos)
            total_count = response.get("count", 0)

            if total_count > chunk_size:
                if len(page_dtos) < chunk_size:
                    break
                if len(all_dtos) >= total_count:
                    break
                current_page += 1
            else:
                break

        return {"data": all_dtos, "count": total_count}

    def list(
        self,
        *,
        page: int | None = None,
        page_size: int | None = None,
        order: str | None = None,
        tool_key: str | None = None,
        session: str | None = None,
        project_id: str | None = None,
        created_after: datetime | str | None = None,
        correlation_id: str | None = None,
        fetch_all_pages: bool = False,
    ) -> dict:
        """List tool executions with pagination and filtering.

        Args:
            page: Page number of the pagination (default 0). Ignored when
                ``fetch_all_pages`` is ``True``.
            page_size: Page size of the pagination (max 10,000). When
                ``fetch_all_pages`` is ``True`` and this is ``None``, uses ``1000``.
            order: Order of the pagination, e.g., "executionId? asc", "completedAt? desc".
            tool_key: Tool key to filter by.
            session: Session identifier to filter by. Returns only executions
                tagged with this session on creation (see ``executions.create``
                where ``payload["session"] = self._c._session``). Without this,
                the endpoint returns all executions the caller can see, not
                just ones from the caller's own client.
            project_id: When set, restrict to executions whose root-level
                ``projectId`` matches (same field as in the tools execution
                DTO; may be omitted or null on rows that are not project-scoped).
            created_after: When set, restrict to rows with ``createdAt`` strictly
                after this instant. Passed to the tools-service list filter as
                ``createdAt: {"$gt": "<iso-8601>"}`` (MikroORM operator on the
                entity ``createdAt`` column). Use a timezone-aware
                :class:`~datetime.datetime` or an ISO string such as
                ``2026-05-07T15:13:25.254Z``.
            correlation_id: When set, restrict to the execution whose
                ``correlationId`` matches. :meth:`create` sends a fresh one per
                call as the ``x-correlation-id`` header, and tools-service
                stores it on the row before the tool runs.
            fetch_all_pages: When ``True``, follow pagination until every row
                for the filter is collected, merge ``data`` in page order, and
                return ``{"data": [...], "count": <total>}``. When ``False``,
                performs a single request using ``page`` / ``page_size``.

        Returns:
            Dictionary containing paginated execution data (or all rows when
            ``fetch_all_pages`` is ``True``).
        """
        if fetch_all_pages:
            chunk_size = page_size if page_size is not None else 1000
            return self._list_tools_executions_fetch_all(
                chunk_size=chunk_size,
                order=order,
                tool_key=tool_key,
                session=session,
                project_id=project_id,
                created_after=created_after,
                correlation_id=correlation_id,
            )

        return self._list_tools_executions_page(
            page=page,
            page_size=page_size,
            order=order,
            tool_key=tool_key,
            session=session,
            project_id=project_id,
            created_after=created_after,
            correlation_id=correlation_id,
        )

    def get(self, execution_id: str) -> dict:
        """Get a tool execution by execution ID.

        Requests the tools-service v2.0 execution DTO (``Accept:
        application/json;v=2.0``), which includes the enhanced
        ``progressReport`` tree. Top-level fields such as ``executionId``,
        ``status``, ``userInputs``, and ``jobOutputs`` match the v1 shape
        used elsewhere in this library.

        Args:
            execution_id: The execution ID to fetch.

        Returns:
            Dictionary containing the tool execution data.
        """
        return self._c.get_json(
            f"/tools/{self._c.org_key}/tools/executions/{execution_id}",
            headers={"Accept": TOOL_EXECUTION_GET_ACCEPT_HEADER},
        )

    def search(
        self,
        *,
        project_id: str | None = None,
        tool_key: list[str] | str | None = None,
        status: str | None = None,
        extra_props: list[dict[str, Any]] | None = None,
        limit: int | None = None,
        offset: int | None = None,
        select: list[str] | None = None,
        with_total_count: bool = False,
        compute_job_id: str | None = None,
        include_hidden: bool = False,
    ) -> dict:
        """Search executions via the data-platform endpoint.

        Unlike :meth:`list` (tools-service DTO with camelCase ``projectId``;
        use ``list(project_id=...)`` to filter there), this method hits
        ``POST /data-platform/{org}/executions/search`` which:

        - exposes ``project_id`` as a first-class column and applies it as
          a server-side filter when provided,
        - returns rows with snake_case columns (``tool_key``,
          ``started_at``, ``project_id``, ...) and ``tags`` (``app`` +
          ``session``) / ``compute_metadata`` (``userInputs``, ...) as
          nested objects,
        - supports the standard data-platform ``{"props": [...]}`` filter
          grammar with ``eq`` / ``neq`` / ``in`` / ... ops.

        Args:
            project_id: Scope to this project. **Strongly recommended** —
                without it the response spans every execution the caller
                can see.
            tool_key: Equality filter on ``tool_key`` (e.g.
                ``"deeporigin.bulk-docking"``).
            status: Equality filter on ``status`` (e.g. ``"Completed"``,
                ``"Failed"``, ``"Running"``).
            extra_props: Additional filter props appended to the
                built-in ones. Each prop is a dict with
                ``{"column": str, "op": str, "value": Any}``.
            limit: Max rows to return.
            offset: Skip offset.
            select: Columns to select; all columns by default.
            with_total_count: When True, the server returns a total count
                alongside the page (may be slower).
            compute_job_id: Equality filter on ``compute_job_id`` (the
                tools-service execution id).
            include_hidden: When True, also return runs submitted with
                ``visibility="hidden"``, which the search omits by default.

        Returns:
            The raw response dict, typically ``{"data": [...], "meta": {...}}``.
        """
        props: list[dict[str, Any]] = []
        if project_id is not None:
            props.append({"column": "project_id", "op": "eq", "value": project_id})
        if isinstance(tool_key, (list, tuple)):
            props.append({"column": "tool_key", "op": "in", "value": tool_key})
        elif isinstance(tool_key, str) and tool_key:
            props.append({"column": "tool_key", "op": "eq", "value": tool_key})
        if status is not None:
            props.append({"column": "status", "op": "eq", "value": status})
        if compute_job_id is not None:
            props.append(
                {"column": "compute_job_id", "op": "eq", "value": compute_job_id}
            )
        if extra_props:
            props.extend(extra_props)

        body: dict[str, Any] = {"filter": {"props": props}}
        if limit is not None:
            body["limit"] = limit
        if offset is not None:
            body["offset"] = offset
        if select is not None:
            body["select"] = select
        if with_total_count:
            body["with_total_count"] = True
        if include_hidden:
            body["include_hidden"] = True

        return self._c.post_json(
            f"/data-platform/{self._c.org_key}/executions/search",
            body=body,
        )

    def from_data_platform(self, data_platform_execution_id: str) -> dict:
        """Get an execution from the data-platform API by its execution identifier.

        This identifier is not the same as the tools-service ``execution_id`` used
        by :meth:`get`.

        Args:
            data_platform_execution_id: Data-platform execution ID (e.g. from search UIs).

        Returns:
            Dictionary containing the execution record from the data platform.
        """
        return self._c.get_json(
            f"/data-platform/{self._c.org_key}/executions/{data_platform_execution_id}"
        )

    def cancel(self, execution_id: str) -> None:
        """Cancel a tool execution.

        Args:
            execution_id: The execution ID to cancel.

        Returns:
            None. Returns early if the execution is in a terminal state other than
            ``Quoted``.
        """
        data = self.get(execution_id)

        if data.get("status") in TERMINAL_STATES - {"Quoted"}:
            return

        self._c._patch(
            f"/tools/{self._c.org_key}/tools/executions/{execution_id}:cancel"
        )

    def confirm(
        self,
        execution_id: str,
        *,
        timeout: float | None = None,
        retry: bool = True,
    ) -> dict[str, Any]:
        """Confirm a tool execution.

        Args:
            execution_id: The execution ID to confirm.
            timeout: Optional HTTP timeout in seconds for this request. When
                ``None``, the client's default timeout applies.
            retry: When ``True`` (default), use the client's retry policy for
                transient failures. Set ``False`` for a single attempt.

        Returns:
            Updated execution DTO from the platform (same shape as :meth:`get`).

        Raises:
            PlatformRestrictionError: If licensing or billing rejects confirmation.
        """
        patch_kwargs: dict[str, Any] = {}
        if timeout is not None:
            patch_kwargs["timeout"] = timeout
        if not retry:
            patch_kwargs["retry"] = False
        response = self._c._patch(
            f"/tools/{self._c.org_key}/tools/executions/{execution_id}:confirm",
            **patch_kwargs,
        )
        result = response.json()
        raise_for_platform_restriction(result)
        return result

    @beartype
    def wait(
        self,
        executions: str | builtins.list[str],
        *,
        poll_interval: float = 5.0,
        timeout: float | None = None,
    ) -> builtins.list[dict]:
        """Block until every given execution reaches a terminal state.

        Periodically polls the platform via :meth:`get` for each execution
        whose status is not yet in
        :data:`~deeporigin.platform.constants.TERMINAL_STATES`, sleeping
        ``poll_interval`` seconds between polling cycles. Once all executions
        have terminated (or ``timeout`` elapses), returns the latest DTOs in
        the same order as the input.

        Args:
            executions: A single execution ID string, or a list of execution
                ID strings to wait on.
            poll_interval: Seconds to sleep between polling cycles. Must be
                positive. Defaults to ``5.0``.
            timeout: Maximum total seconds to wait. If ``None`` (default),
                waits indefinitely. When set and exceeded before all
                executions terminate, raises :class:`TimeoutError`.

        Returns:
            Latest execution DTOs (one per input), each in a terminal state.
            List inputs retain all results, including rejected executions.

        Raises:
            ValueError: If ``executions`` is empty, ``poll_interval`` is not
                positive, or any execution ID is an empty string.
            TimeoutError: If ``timeout`` is set and elapses before every
                execution reaches a terminal state.
            PlatformRestrictionError: For a single string ID, if licensing or
                billing rejected execution. List inputs return rejected DTOs.
        """
        ids = [executions] if isinstance(executions, str) else list(executions)
        if not ids:
            raise ValueError("executions must be a non-empty list")
        if poll_interval <= 0:
            raise ValueError(f"poll_interval must be positive, got {poll_interval!r}")
        for index, exec_id in enumerate(ids):
            if not exec_id:
                raise ValueError(f"executions[{index}] is an empty string")

        latest: dict[str, dict] = {}
        deadline = time.monotonic() + timeout if timeout is not None else None

        while pending := self._poll_pending(ids, latest):
            sleep_for = poll_interval
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"Timed out after {timeout}s waiting for "
                        f"{len(pending)} of {len(ids)} executions to "
                        f"reach a terminal state: {pending}"
                    )
                sleep_for = min(poll_interval, remaining)
            time.sleep(sleep_for)

        if isinstance(executions, str):
            raise_for_platform_restriction(latest[executions])
        return [latest[exec_id] for exec_id in ids]

    def _poll_pending(
        self,
        ids: builtins.list[str],
        latest: dict[str, dict],
    ) -> builtins.list[str]:
        """Refresh non-terminal executions and return those still pending.

        Args:
            ids: Execution IDs to inspect (order preserved).
            latest: Cache of the most recent DTO per execution ID; updated
                in place for any execution that gets re-polled.

        Returns:
            IDs whose latest status is not yet in
            :data:`~deeporigin.platform.constants.TERMINAL_STATES`.
        """
        pending: builtins.list[str] = []
        for exec_id in ids:
            cached = latest.get(exec_id)
            if cached is not None and cached.get("status") in TERMINAL_STATES:
                continue
            dto = self.get(exec_id)
            latest[exec_id] = dto
            if dto.get("status") not in TERMINAL_STATES:
                pending.append(exec_id)
        return pending

    @beartype
    def wait_for_ingestion(
        self,
        execution_id: str,
        *,
        project_id: str | None = None,
        timeout: int | float = DATA_PLATFORM_INGESTION_TIMEOUT_SECONDS,
    ) -> dict:
        """Block until an execution's data-platform ingestion has finished.

        Woken by the gateway's SSE stream rather than by polling. Data-platform
        holds an execution at ``DataIngesting`` until its results are ingested,
        so a status in :data:`~deeporigin.platform.constants.TERMINAL_STATES`
        means ingestion is done. The stream watches
        ``execution:{execution_id}``; each ``filters.dirty`` frame re-reads the
        row via :meth:`search` with ``include_hidden=True``, since client runs
        are submitted hidden. The row is also re-read on every connect, and
        each stream is opened before its read, so a completion in between is
        not missed.

        Frames are not replayed, so while the stream is open a sweep re-reads
        the row whenever ``DATA_PLATFORM_INGESTION_SWEEP_SECONDS`` pass
        without a read. Every read pushes the sweep back, so it only fires
        when the stream has gone quiet. While the stream is closed, dropped
        or refused, the row is polled every
        ``DATA_PLATFORM_INGESTION_POLL_SECONDS`` instead.

        A stream that closed, dropped with a network error or was refused
        with a retryable status is reopened after a jittered pause that
        doubles from ``SSE_RECONNECT_BACKOFF_SECONDS`` up to
        ``SSE_RECONNECT_MAX_BACKOFF_SECONDS``. A 404 means the gateway has no
        SSE route, so the first one warns that SSE is not available and the
        wait is polling. A stream that stayed open for
        ``SSE_STABLE_CONNECTION_SECONDS`` resets the pause. An open stream is
        cut off at the deadline, so a read waiting on the next heartbeat
        cannot carry the wait past ``timeout``. A row re-read already in
        flight at the deadline uses the client's own request timeout and
        retries.

        Args:
            execution_id: Tools-service execution id (data-platform
                ``compute_job_id``).
            project_id: Project the execution belongs to. Defaults to the
                client's ``project_id``.
            timeout: Maximum total seconds to wait.

        Returns:
            The data-platform execution row, in a terminal state. A legacy
            ``Succeeded`` status is returned as ``Completed``. Failed and
            cancelled executions are returned, not raised; check ``status``.
            A run that ends without success before data platform records it
            has no row, so ``{"compute_job_id", "status", "statusReason"}``
            from the tools-service run is returned instead.

        Raises:
            ValueError: If ``execution_id`` is empty or no project id is set.
            TimeoutError: If ingestion does not finish within ``timeout``.
            DeepOriginException: If the gateway refuses the stream with a
                non-retryable status (e.g. 401, 403); if the backend
                does not support ``include_hidden``; or if a data-platform
                read fails with a non-retryable status, or with a 5xx that
                outlasts the client's retries.
        """
        if not execution_id:
            raise ValueError("execution_id must be a non-empty string")
        project_id = project_id or self._c.project_id
        if not project_id:
            raise ValueError("project_id is required: pass it or set client.project_id")

        started = time.monotonic()
        wait = _IngestionWait(
            execution_id=execution_id,
            project_id=project_id,
            deadline=started + timeout,
            next_sweep=started + DATA_PLATFORM_INGESTION_SWEEP_SECONDS,
            last_read=started,
        )
        filters = {_INGESTION_FILTER_ID: f"execution:{execution_id}"}
        failures = 0
        while True:
            row, opened_at = self._try_ingestion_stream(wait, filters)
            if row is not None:
                return row
            stable = (
                opened_at is not None
                and time.monotonic() - opened_at >= SSE_STABLE_CONNECTION_SECONDS
            )
            failures = 0 if stable else failures + 1
            row = self._pause_before_reconnect(wait, _reconnect_delay(failures))
            if row is not None:
                return row

    def _try_ingestion_stream(
        self,
        wait: _IngestionWait,
        filters: dict[str, str],
    ) -> tuple[dict | None, float | None]:
        """Open the stream once and wait on it until it closes or the row is terminal.

        A network error or a retryable refusal ends the attempt quietly, so the
        caller reconnects. The first 404 (no SSE route) warns that the wait is
        polling instead.

        Args:
            wait: State of the wait.
            filters: SSE filters naming this execution.

        Returns:
            The terminal row, or ``None`` if the stream ended first, and the
            ``time.monotonic()`` value at which the stream opened, or ``None``
            if it never opened.

        Raises:
            TimeoutError: If the deadline passes while the stream is open.
        """
        remaining = wait.time_left()
        opened_at: float | None = None
        try:
            with (
                open_project_stream(
                    self._c,
                    project_id=wait.project_id,
                    filters=filters,
                    read_timeout=min(remaining, SSE_MAX_READ_TIMEOUT_SECONDS),
                ) as response,
                abort_stream_after(response, wait.deadline - time.monotonic()),
            ):
                opened_at = time.monotonic()
                return self._wait_on_ingestion_stream(response, wait), opened_at
        except StreamUnavailableError as error:
            if error.status_code == 404 and not wait.warned_polling:
                warnings.warn(
                    "SSE is not available (HTTP 404); polling for execution "
                    f"{wait.execution_id!r} instead.",
                    stacklevel=3,
                )
                wait.warned_polling = True
        except httpx.TransportError:
            pass
        return None, opened_at

    def _wait_on_ingestion_stream(
        self,
        response: httpx.Response,
        wait: _IngestionWait,
    ) -> dict | None:
        """Read the row now, then on each matching dirty frame or due sweep.

        Args:
            response: The open SSE stream for this execution's filter.
            wait: State of the wait.

        Returns:
            The row once it is terminal, or ``None`` if the stream closed first.

        Raises:
            TimeoutError: If the deadline passes while the stream is open.
        """
        row = self._terminal_ingestion_row(wait)
        if row is not None:
            return row
        for dirty in iter_dirty_filters(response):
            woken = dirty is not None and _INGESTION_FILTER_ID in dirty
            if woken or wait.sweep_due():
                row = self._terminal_ingestion_row(wait)
                if row is not None:
                    return row
            wait.time_left()
        return None

    def _pause_before_reconnect(
        self,
        wait: _IngestionWait,
        delay: float,
    ) -> dict | None:
        """Sleep before the next connect, polling the row while the stream is down.

        The row is read every ``DATA_PLATFORM_INGESTION_POLL_SECONDS`` since
        the last read, so polling keeps its pace across reconnect attempts. A
        read that fails on the network after the client's retries is skipped
        like a dropped stream; the next poll tries again.

        Args:
            wait: State of the wait.
            delay: Seconds to pause before reconnecting.

        Returns:
            The row if a poll during the pause found it terminal, else
            ``None``.

        Raises:
            TimeoutError: If the deadline passes during the pause.
        """
        resume_at = time.monotonic() + delay
        while True:
            now = time.monotonic()
            poll_at = wait.last_read + DATA_PLATFORM_INGESTION_POLL_SECONDS
            if poll_at >= resume_at:
                time.sleep(min(max(resume_at - now, 0.0), wait.time_left()))
                return None
            if poll_at > now:
                time.sleep(min(poll_at - now, wait.time_left()))
            wait.time_left()
            try:
                row = self._terminal_ingestion_row(wait)
            except httpx.TransportError:
                continue
            if row is not None:
                return row

    def _terminal_ingestion_row(self, wait: _IngestionWait) -> dict | None:
        """Read an execution's data-platform row if it is terminal.

        Pushes the next sweep and poll back, since the row is being read.
        While there is no row, reads the tools-service run instead, so a run
        that failed before data platform recorded it ends the wait.

        Args:
            wait: State of the wait.

        Returns:
            The row, with its status normalized, when the status is terminal;
            the run's id, status and ``statusReason`` when there is no row and
            the run ended without success; else ``None``.
        """
        wait.last_read = time.monotonic()
        wait.next_sweep = wait.last_read + DATA_PLATFORM_INGESTION_SWEEP_SECONDS
        rows = self._read_ingestion_rows(wait)
        if rows:
            status = normalize_platform_status(rows[0].get("status"))
            if status in TERMINAL_STATES:
                return {**rows[0], "status": status}
            return None
        run = self.get(wait.execution_id)
        status = normalize_platform_status(run.get("status"))
        if status in TERMINAL_STATES and not is_success_status(status):
            return {
                "compute_job_id": wait.execution_id,
                "status": status,
                "statusReason": run.get("statusReason"),
            }
        return None

    def _read_ingestion_rows(self, wait: _IngestionWait) -> list[dict]:
        """Search the execution's data-platform row, including hidden runs.

        Args:
            wait: State of the wait.

        Returns:
            The matching rows, at most one.

        Raises:
            DeepOriginException: If the backend does not support
                ``include_hidden``, or the search fails for another reason.
        """
        try:
            response = self.search(
                compute_job_id=wait.execution_id,
                project_id=wait.project_id,
                limit=1,
                include_hidden=True,
            )
        except DeepOriginException as error:
            if not _rejects_include_hidden(error):
                raise
            raise DeepOriginException(
                title="Data platform too old",
                message=(
                    "This environment's data platform does not support "
                    "include_hidden on executions search, so wait_for_ingestion "
                    "cannot read the execution's row."
                ),
                fix="Wait for the environment to be upgraded.",
                http_status=error.http_status,
                response_data=error.response_data,
            ) from error
        return response.get("data") or []
