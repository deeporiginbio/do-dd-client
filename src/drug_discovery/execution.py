"""Base class for the jobs-centric API.

Provides ``Execution`` -- a base class with read-only ``@property`` descriptors
for system-managed fields, platform ``id``, ``wait()``, and ``confirm()`` for tools
executions, lifecycle state management, :attr:`Execution.runtime` from DTO
timestamps, plus ``from_id()``, :meth:`Execution.from_last_run`, and
:meth:`Execution.list` delegate to :meth:`Execution.from_dto`.
:meth:`Execution.sync` refreshes an instance from
``executions.get`` (any execution class, including sync-only or objects built
from a stale DTO). :meth:`Execution.update_from_dto` applies the same fields to
an existing instance (for example after ``executions.create``). The base
``from_dto`` hydrates tools execution fields from the DTO; concrete types
override it, call ``super().from_dto()``, then restore domain-specific state
from ``userInputs``. Subclasses also expose immutable input fields as read-only
properties and compose with mixins (``SyncExecutableMixin``,
``AsyncExecutableMixin``) to build concrete execution types like
``PocketFinder``, ``Docking``, and ``ABFE``.

Quoting is handled directly by ``run()`` and ``start()`` via ``quote=True``
(sugar for ``approve_amount=-1``) or an explicit ``approve_amount``. When the
platform returns a ``Quoted`` DTO the instance is left in that state -- no
automatic confirmation is performed.
"""

from __future__ import annotations

import builtins
import copy
from datetime import datetime, timezone
import functools
import inspect
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self
import warnings

from deeporigin.exceptions import DeepOriginException, PlatformRestrictionError
from deeporigin.platform.constants import (
    ALLOWED_STATUS_TRANSITIONS,
    is_success_status,
    normalize_platform_status,
)
from deeporigin.platform.errors import raise_for_platform_restriction
from deeporigin.platform.executions import quotation_total
from deeporigin.platform.project_scope import (
    adopt_scope,
    assign_project,
    refuse_cross_project,
    require_client_project_id,
    require_same_project,
)
from deeporigin.utils.constants import (
    EXECUTION_LIST_ORDER_CREATED_DESC,
    SYNC_RUN_INGESTION_TIMEOUT_SECONDS,
    TOOL_EXECUTION_POST_TIMEOUT_SECONDS,
    TOOL_KEY_PREFIX,
)
from deeporigin.utils.iso8601 import parse_iso_timestamp_utc

if TYPE_CHECKING:
    import pandas as pd

    from deeporigin.platform.client import DeepOriginClient

QuoteMode = Literal["sync", "async"]

__all__ = ["Execution", "QuoteMode"]


def _default_execution_payload(
    inputs: dict[str, Any],
    *,
    name: str | None,
    approve_amount: int | None,
    sync: bool,
) -> dict[str, Any]:
    """Build the default body dict for ``client.executions.create``.

    Shared by ``_make_payload`` overrides that need nothing beyond ``inputs``,
    an optional ``name``, and ``approveAmount``.
    """
    payload: dict[str, Any] = {
        "inputs": inputs,
        "outputs": {},
        "metadata": {},
        "sync": sync,
    }
    if name is not None:
        payload["name"] = name
    if approve_amount is not None:
        payload["approveAmount"] = approve_amount
    return payload


def _execution_outputs_dict(dto: dict[str, Any]) -> dict[str, Any]:
    """Return ``jobOutputs`` from an execution DTO as a dict."""
    outputs = dto.get("jobOutputs")
    if isinstance(outputs, dict):
        return outputs
    if isinstance(outputs, list) and outputs and isinstance(outputs[0], dict):
        return outputs[0]
    return {}


def _optional_float(value: Any) -> float | None:
    """Return ``float(value)`` or ``None`` when ``value`` is ``None``."""
    if value is None:
        return None
    return float(value)


def _reading_client(
    client: DeepOriginClient, project_id: str | None
) -> DeepOriginClient:
    """Return the client that reads what belongs to *project_id*.

    A client filters results by its selected project, which would hide those of
    a run from another project, or of a run with none.
    """
    if client.project_id is None or client.project_id == project_id:
        return client
    return client._view(project_id)


def _stamps_run_project(getter: Any) -> Any:
    """Wrap a result getter: what a run returns belongs to the run's project.

    The client may have switched since the run, so its selection is not used.
    """

    @functools.wraps(getter)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        # `self` may be a plain argument: some getters are also called on the class.
        inputs = list(getattr(self, "__dict__", {}).values())
        target = self
        dto = getattr(self, "_dto", None)
        if dto is not None:
            reader = _reading_client(self.client, dto.get("projectId") or None)
            if reader is not self.client:
                target = copy.copy(self)
                target.client = reader
        result = getter(target, *args, **kwargs)
        if target is not self:
            vars(self).update(
                (name, value)
                for name, value in vars(target).items()
                if name != "client"
            )
        project_id = self._run_project()
        if project_id:
            assign_project(result, project_id, keep=inputs)
        return result

    wrapper._stamps_project = True
    return wrapper


def _restoring_client(
    client: DeepOriginClient, project_id: str | None
) -> DeepOriginClient:
    """Return the client to restore a run of *project_id* with.

    Refuses a run from another project than the one *client* has selected.
    """
    if client.project_id is None:
        return client.for_project(project_id) if project_id else client
    if project_id is None:
        return client._view(None)
    if client.project_id != project_id:
        client._refuse_project(project_id)
    return client


def _restores_project(from_dto: Any) -> Any:
    """Wrap ``from_dto``: select the run's project only if the restore succeeds.

    A client with no project restores through a throwaway client bound to the
    run's project, and a run with no project restores through one that does not
    filter by project. On success, the objects the run holds take its project.
    """
    func = from_dto.__func__

    @functools.wraps(func)
    def wrapper(
        cls: type, dto: dict[str, Any], *, client: DeepOriginClient | None = None
    ) -> Any:
        if client is None:
            from deeporigin.platform.client import DeepOriginClient

            client = DeepOriginClient()
        project_id = str(dto.get("projectId") or "").strip() or None
        reader = _restoring_client(client, project_id)
        instance = func(cls, dto, client=reader)
        if reader is not client:
            if client.project_id is None:
                client.project_id = project_id
            instance.client = client
        # Inputs of a run with no project must not take the selected one.
        # What the run loaded keeps reading through the run's own project.
        adopt_scope(list(vars(instance).values()), client if project_id else reader)
        return instance

    return wrapper


def _guard_class(cls: type) -> None:
    """Apply the project rules to *cls*: its ``from_dto`` and result getters."""
    if "from_dto" in cls.__dict__:
        cls.from_dto = classmethod(_restores_project(cls.__dict__["from_dto"]))
    # Includes getters inherited from mixins, which are not Execution subclasses.
    for name in dir(cls):
        method = inspect.getattr_static(cls, name)
        if name.startswith("get_") and inspect.isfunction(method):
            if not getattr(method, "_stamps_project", False):
                setattr(cls, name, _stamps_run_project(method))


class Execution:
    """Base class for all execution types in the jobs-centric API.

    System-managed fields ``estimate`` and ``cost`` are exposed as read-only
    properties. Platform execution ``id`` and ``confirm()`` live on this class
    for tool-backed jobs. Subclasses implement :meth:`_make_payload` to build
    create payloads; they receive ``sync: bool`` and ``approve_amount`` directly.

    Rehydration: :meth:`from_dto` on this base class performs shared tools DTO
    hydration (``executionId``, pricing, lifecycle fields, ``_dto``).
    Concrete subclasses **must** override :meth:`from_dto`, call
    ``super().from_dto()``, then attach domain-specific state from
    ``userInputs`` (see :class:`~deeporigin.drug_discovery.docking.Docking` and
    :class:`~deeporigin.drug_discovery.pocket_finder.PocketFinder`). Calling
    :meth:`from_id` or :meth:`list` on :class:`Execution` itself raises
    ``NotImplementedError`` (no ``tool_key`` on the bare base class).

    To align with the platform after a job was updated elsewhere (for example
    the web UI) or to poll status, call :meth:`sync` whenever :attr:`id` is set;
    it is not limited to async subclasses.

    Attributes:
        estimate: Cost estimate in dollars, populated from the DTO quotation result.
        cost: Actual cost in dollars, set after execution completes.
        id: Platform execution id when set (read-only :class:`property`; backed by ``_id``).
        dto: Last tools execution DTO from the platform, if any (read-only ``property``;
            backed by ``_dto``).
        name: Optional user label; writable until execution ``id`` is set, then read-only
            (``property``; backed by ``_name``).
        runtime: Elapsed seconds from DTO ``startedAt`` to ``completedAt`` or now; see property.
        tool_key: Platform tool key identifying this execution type (class attribute on
            concrete subclasses; may be updated from the DTO in :meth:`update_from_dto`).
        tool_version: Version string for the tool (updated from the DTO like ``tool_key``).
        _id: Internal storage for the execution UUID; use :attr:`id` for reads. Subclasses
            and tests may assign before the property is wired from the platform.
        _dto: Internal storage for the raw execution dict; use :attr:`dto` for reads.
        _name: Internal storage for the display name; use :attr:`name` and its setter.
    """

    tool_key: str = ""
    # Set by duplicate(), whose copy keeps inputs from that project.
    _source_project: str | None = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Give every ``from_dto`` override the same project handling."""
        super().__init_subclass__(**kwargs)
        _guard_class(cls)

    USER_LOG_COLUMNS: ClassVar[list[str]] = [
        "log_level",
        "tool_key",
        "timestamp",
        "message",
    ]

    def __init__(self, *, client: DeepOriginClient | None = None) -> None:
        """Initialize base execution state and chain mixin ``__init__`` via ``super()``."""
        super().__init__()
        self._estimate: float | None = None
        self._cost: float | None = None
        self._name: str | None = None
        self._id: str | None = None
        self._dto: dict[str, Any] | None = None

        if client is None:
            from deeporigin.platform.client import DeepOriginClient

            client = DeepOriginClient()
        self.client: DeepOriginClient = client

    def _create_execution(
        self,
        *,
        data: dict[str, Any],
    ) -> dict[str, Any]:
        """Submit ``data`` via :meth:`~deeporigin.platform.executions.Executions.create`."""
        resolved_key = self.tool_key
        resolved_version = getattr(self, "tool_version", None)
        if not resolved_key or not resolved_version:
            raise ValueError(
                "tool_key and tool_version are required for execution create"
            )
        require_client_project_id(self.client)
        self._require_own_project()
        try:
            return self.client.executions.create(  # ty:ignore[unresolved-attribute]
                tool_key=resolved_key,
                tool_version=resolved_version,
                data=data,
            )
        except PlatformRestrictionError as exc:
            self._retain_rejected_execution(exc)
            raise

    def _run_project(self) -> str | None:
        """Project this run, or the run it was duplicated from, belongs to."""
        dto = getattr(self, "_dto", None) or {}
        return dto.get("projectId") or self._source_project

    def _require_own_project(self) -> None:
        """Refuse to act when this run or its inputs belong to another project.

        Raises:
            DeepOriginException: If they do.
        """
        refuse_cross_project(self.client, self._run_project())
        require_same_project(
            self.client, [v for k, v in vars(self).items() if k != "client"]
        )

    def _retain_rejected_execution(self, error: PlatformRestrictionError) -> None:
        """Keep lifecycle evidence when a create, confirm, or wait returns a rejected DTO."""
        dto = error.response_data
        if not isinstance(dto, dict) or not dto.get("executionId"):
            return
        # The rejection may carry no project of its own.
        self._source_project = self._run_project()
        tool = dto.get("tool")
        if (
            isinstance(tool, dict)
            and tool.get("key") == self.tool_key
            and tool.get("version")
        ):
            self.update_from_dto(dto)
        elif "tool" not in dto:
            # Some rejection DTOs contain only the execution identity and reason.
            self._id = dto["executionId"]
            self._dto = dto
            self._estimate = None
            self._cost = None
            self.status = normalize_platform_status(dto.get("status"))

    @property
    def id(self) -> str | None:
        """Platform execution ID when set (read-only)."""
        return self._id

    @property
    def dto(self) -> dict[str, Any] | None:
        """Last tools execution DTO from the platform, if any."""
        return self._dto

    @property
    def runtime(self) -> float | None:
        """Seconds from DTO ``startedAt`` to ``completedAt`` or current UTC time.

        Uses :attr:`dto` (same shape as ``client.executions.get``). When
        ``completedAt`` is present, it is the end time; otherwise the end time is
        ``datetime.now(timezone.utc)``. Returns ``None`` if there is no DTO or
        ``startedAt`` is missing or empty.
        """
        if self._dto is None:
            return None
        started_raw = self._dto.get("startedAt")
        if not started_raw:
            return None
        started = parse_iso_timestamp_utc(started_raw)
        completed_raw = self._dto.get("completedAt")
        if completed_raw:
            end = parse_iso_timestamp_utc(completed_raw)
        else:
            end = datetime.now(timezone.utc)
        return (end - started).total_seconds()

    @property
    def estimate(self) -> float | None:
        """Cost estimate in dollars, populated when the platform returns a quotation.

        Set after ``run(quote=True)``, ``start(quote=True)``, or any call with
        ``approve_amount=-1``. ``None`` until a quotation result is received.
        This property cannot be set manually."""
        return self._estimate

    @property
    def cost(self) -> float | None:
        """Actual cost in dollars, set after execution completes.

        This property cannot be set manually."""
        return self._cost

    def _require_no_execution_id(self, attr: str) -> None:
        """Raise if this instance already has a platform execution id.

        Used by input setters so callers can mutate configuration only before
        ``start()``, ``run()``, or a quote.

        Args:
            attr: Public attribute the caller tried to assign.

        Raises:
            AttributeError: If :attr:`id` is set.
        """
        if getattr(self, "_id", None) is not None:
            raise AttributeError(
                f"cannot assign to {attr!r}: execution id is already set"
            )

    @property
    def name(self) -> str | None:
        """Optional user-defined label for this execution.

        May be set or changed only while ``id`` is unset. After an execution
        ID exists, ``name`` is read-only."""
        return self._name

    @name.setter
    def name(self, value: str | None) -> None:
        """Set ``name`` only before the platform assigns an execution ``id``."""
        self._require_no_execution_id("name")
        self._name = value

    def _make_payload(
        self,
        *,
        approve_amount: int | None,
        sync: bool,
    ) -> dict[str, Any]:
        """Build the body dict for ``client.executions.create``.

        Args:
            approve_amount: ``-1`` (or any negative value) to request a quote
                only; ``None`` to omit the field (platform may auto-confirm);
                any positive value sets a spend cap.
            sync: ``True`` for blocking (sync) execution; ``False`` for async.

        Returns:
            Payload for ``executions.create``.

        Raises:
            NotImplementedError: Unless overridden by a concrete tool class.
        """
        raise NotImplementedError(
            f"{type(self).__qualname__} must implement _make_payload()."
        )

    def confirm(self) -> None:
        """Confirm a quoted tools execution on the platform.

        Requires :attr:`id` and ``status`` equal to ``"Quoted"``. Uses
        :meth:`~deeporigin.platform.executions.Executions.confirm` with
        :data:`~deeporigin.utils.constants.TOOL_EXECUTION_POST_TIMEOUT_SECONDS`
        (10 minutes) and ``retry=False``, then applies the returned DTO via
        :meth:`update_from_dto` so ``status``, :attr:`cost`, and :attr:`dto`
        reflect the platform response. For direct (blocking) tools the response
        is typically terminal (``Completed``); for async tools it may be
        ``Created`` or ``Running`` — call :meth:`sync` until the job finishes.

        Raises:
            ValueError: If there is no platform execution id or status is not
                ``"Quoted"``.
            DeepOriginException: If the run has no project, or a project other
                than the client's.
        """
        if self._id is None:
            raise ValueError(
                "Cannot confirm: no platform execution id (quote first or load via "
                "from_id)."
            )
        status = getattr(self, "status", None)
        if status != "Quoted":
            raise ValueError(
                f"Cannot confirm: execution is in {status!r} state, not 'Quoted'."
            )
        project_id = self._run_project()
        if not project_id:
            raise DeepOriginException(
                title="Cannot confirm",
                message=(
                    "This run has no project, so it cannot be checked against "
                    "the client's project."
                ),
                fix="Build a new job in the project you want to run in.",
            )
        refuse_cross_project(self.client, project_id)
        try:
            dto = self.client.executions.confirm(  # ty:ignore[unresolved-attribute]
                self._id,
                timeout=TOOL_EXECUTION_POST_TIMEOUT_SECONDS,
                retry=False,
            )
        except PlatformRestrictionError as exc:
            self._retain_rejected_execution(exc)
            raise

        if dto:
            self.update_from_dto(dto)
        else:
            self.sync()
            raise_for_platform_restriction(self.dto)

    def _set_status(self, new_status: str) -> None:
        """Validate and apply a lifecycle state transition.

        Args:
            new_status: The target status to transition to.

        Raises:
            ValueError: If the transition from the current status is not allowed.
        """
        current = getattr(self, "status", None)
        allowed = ALLOWED_STATUS_TRANSITIONS.get(current, set())
        if new_status not in allowed:
            raise ValueError(
                f"Invalid status transition: {current!r} -> {new_status!r}. "
                f"Allowed transitions from {current!r}: {allowed}"
            )
        self.status = new_status

    def duplicate(self, *, client: DeepOriginClient | None = None) -> Self:
        """Create a fresh copy with the same configuration but no execution state.

        Useful after ``from_id()`` to re-run the same calculation.  The
        returned instance has no ``id``, ``status``, ``estimate``, or
        ``cost`` — it is ready for ``run()`` / ``start()``.

        Args:
            client: Optional API client for the new instance.
                Falls back to the current instance's client.

        Returns:
            A new instance sharing the same domain-specific configuration.

        Raises:
            DeepOriginException: If the new instance's client is not on this
                job's project. A job is never duplicated into another project.
        """
        new = copy.copy(self)
        new._source_project = self._run_project()
        if hasattr(new, "_id"):
            new._id = None
        new._estimate = None
        new._cost = None
        for attr in ("status", "progress", "_dto"):
            if hasattr(new, attr):
                delattr(new, attr)
        if client is not None:
            new.client = client
        source = new._source_project
        if source and new.client.project_id != source:
            raise DeepOriginException(
                title="Cross-project action refused",
                message=(
                    f"A job from project {source!r} cannot be duplicated into "
                    f"{new.client.project_id or 'none'!r}."
                ),
                fix="Build a new job from inputs in the project you want to run in.",
            )
        return new

    @staticmethod
    def _quotation_total(dto: dict[str, Any]) -> float | None:
        """Return the summed ``priceTotal`` across all successful quotations in a DTO.

        Args:
            dto: Raw execution dictionary from ``executions.create`` or ``get``.

        Returns:
            The total price, or ``None`` if no successful quotation row has a price.
        """
        return quotation_total(dto)

    @staticmethod
    def _strip_tool_key_prefix(tool_key: str | None) -> str | None:
        """Return ``tool_key`` without the platform ``deeporigin.`` prefix."""
        if tool_key is None:
            return None
        return tool_key.removeprefix(TOOL_KEY_PREFIX)

    @staticmethod
    def _format_user_log_timestamp(
        raw: str | None,
        *,
        when: datetime | None = None,
    ) -> str | None:
        """Format an ISO log timestamp as a compact, human-readable relative time."""
        if raw is None:
            return None
        try:
            dt = parse_iso_timestamp_utc(raw)
        except (ValueError, TypeError):
            return raw
        ref = when or datetime.now(timezone.utc)
        try:
            import humanize
        except ImportError:
            return raw
        return humanize.naturaltime(dt, when=ref)

    @staticmethod
    def _user_logs_dataframe(
        response: dict[str, Any],
        *,
        when: datetime | None = None,
    ) -> pd.DataFrame:
        """Build a tabular view from a data-platform ``user_logs`` search response.

        Args:
            response: Raw response from
                :meth:`~deeporigin.platform.user_logs.UserLogs.search`.
            when: Optional reference time for relative timestamp formatting.

        Returns:
            A DataFrame with columns from :attr:`USER_LOG_COLUMNS`.
        """
        import pandas as pd

        records = response.get("data") or []
        rows: list[dict[str, Any]] = []
        for record in records:
            if not isinstance(record, dict):
                continue
            rows.append(
                {
                    "log_level": record.get("log_level"),
                    "tool_key": Execution._strip_tool_key_prefix(
                        record.get("tool_key")
                    ),
                    "timestamp": Execution._format_user_log_timestamp(
                        record.get("date") or record.get("created_at"),
                        when=when,
                    ),
                    "message": record.get("message"),
                }
            )
        if not rows:
            return pd.DataFrame(columns=Execution.USER_LOG_COLUMNS)
        return pd.DataFrame(rows)[Execution.USER_LOG_COLUMNS]

    def update_from_dto(self, dto: dict[str, Any]) -> None:
        """Apply tools execution fields from ``dto`` onto this instance.

        Updates ``id``, pricing, lifecycle fields, and ``_dto`` the same
        way as :meth:`from_dto` for a newly created instance. Use after a live
        ``executions.create`` / ``sync()`` response to refresh state without
        constructing a new object (domain inputs on ``self`` are unchanged).

        Args:
            dto: Execution payload (same shape as ``client.executions.get``).

        Raises:
            NotImplementedError: If ``type(self)`` has no ``tool_key`` (bare
                :class:`Execution`).
            ValueError: If the DTO ``tool.key`` does not match ``tool_key``.
        """
        cls = type(self)
        if not cls.tool_key:
            raise NotImplementedError(
                f"{cls.__qualname__}.update_from_dto requires a non-empty class tool_key."
            )

        tool_info = dto["tool"]
        dto_tool_key = tool_info["key"]
        expected_tool_key = getattr(self, "tool_key", None) or cls.tool_key
        if dto_tool_key != expected_tool_key:
            raise ValueError(
                "Cannot apply execution DTO: "
                f"tool key mismatch (dto={dto_tool_key!r}, class={expected_tool_key!r})."
            )

        self._id = dto["executionId"]
        self._estimate = None
        self._cost = None
        self.tool_key = expected_tool_key
        self.tool_version = tool_info["version"]

        self.status = normalize_platform_status(dto.get("status"))
        self.progress = dto.get("progressReport")
        self.app = dto.get("app")
        self.approve_amount = dto.get("approveAmount")
        self.created_at = dto.get("createdAt")
        self.created_by = dto.get("createdBy")
        self.started_at = dto.get("startedAt")
        self.completed_at = dto.get("completedAt")
        self.session = dto.get("session")
        self._dto = dto
        self._name = dto.get("name")

        price = self._quotation_total(dto)
        if price is not None:
            self._estimate = price
            if is_success_status(self.status):
                self._cost = price

    def sync(self) -> None:
        """Fetch the latest tools execution from the platform and refresh fields.

        Calls ``client.executions.get`` for :attr:`id` and applies the response
        with :meth:`update_from_dto`. Use when the job may have changed outside
        this process (for example after submission from the web UI), to poll
        lifecycle state, or to refresh an instance built from an older DTO.
        Available on sync-only and async execution types alike.

        Rejected executions are refreshed without raising for their status, so
        history inspection and notebook displays remain available. HTTP failures
        while fetching the execution still raise.

        If ``executions.get`` returns a falsy value, this instance is left
        unchanged.

        Raises:
            ValueError: If this instance has no execution id yet.
            NotImplementedError: If ``type(self).tool_key`` is empty (bare
                :class:`Execution`).
            ValueError: If the returned DTO ``tool.key`` does not match this
                class (see :meth:`update_from_dto`).
        """
        exec_id = self._id
        if exec_id is None:
            raise ValueError("Cannot sync: no execution has been started (id is None).")
        cls = type(self)
        if not cls.tool_key:
            raise NotImplementedError(
                f"{cls.__qualname__}.sync requires a non-empty class tool_key."
            )
        result = self.client.executions.get(exec_id)  # ty:ignore[unresolved-attribute]
        if result:
            self.update_from_dto(result)

    def _wait_for_result_ingestion(self, timeout: float | None = None) -> None:
        """Block until data platform has ingested this execution's result rows.

        A sync ``run()`` returns as soon as the tool finishes, but its result
        rows reach data platform asynchronously (message queue, then ingest),
        so a read straight after the run can find none. Data platform holds the
        execution at ``DataIngesting`` until the rows are written; this waits
        for it to leave that state.

        A wait that times out, a wait that fails (the gateway refuses the
        stream, or a data-platform read fails), or an ingestion that ends
        without success only warns: the run itself succeeded, and
        ``get_results`` can still fall back to ``jobOutputs``.

        Args:
            timeout: Maximum seconds to wait. Defaults to
                ``SYNC_RUN_INGESTION_TIMEOUT_SECONDS``.
        """
        exec_id = self._ensure_id()
        executions_client: Any = self.client.executions
        if timeout is None:
            timeout = SYNC_RUN_INGESTION_TIMEOUT_SECONDS
        try:
            row = executions_client.wait_for_ingestion(
                exec_id, project_id=self._run_project() or None, timeout=timeout
            )
        except TimeoutError:
            warnings.warn(
                f"Data platform did not finish ingesting results for execution "
                f"{exec_id!r} within {timeout:.0f}s; "
                "results may be incomplete or lack data-platform ids.",
                stacklevel=3,
            )
            return
        except DeepOriginException as error:
            warnings.warn(
                f"Could not wait for data platform to ingest results for execution "
                f"{exec_id!r} ({error.user_message}); results may be incomplete or "
                "lack data-platform ids.",
                stacklevel=3,
            )
            return
        status = normalize_platform_status(row.get("status"))
        if not is_success_status(status):
            warnings.warn(
                f"Data platform ingestion for execution {exec_id!r} ended with "
                f"status {status!r}; results may be incomplete or lack "
                "data-platform ids.",
                stacklevel=3,
            )

    def wait(
        self,
        *,
        poll_interval: float = 5.0,
        timeout: float | None = None,
    ) -> dict[str, Any] | None:
        """Block until this execution reaches a terminal state.

        Args:
            poll_interval: Seconds to sleep between polling cycles.
            timeout: Maximum total seconds to wait. If ``None``, waits indefinitely.

        Returns:
            The latest execution DTO, or ``None`` if the platform returned no DTO.

        Raises:
            ValueError: If this instance has no execution id yet.
            TimeoutError: If ``timeout`` elapses before the execution terminates.
        """
        exec_id = self._ensure_id()
        executions_client: Any = self.client.executions
        try:
            results = executions_client.wait(
                exec_id,
                poll_interval=poll_interval,
                timeout=timeout,
            )
        except PlatformRestrictionError as exc:
            self._retain_rejected_execution(exc)
            raise

        dto = results[0] if results else None
        if dto is not None:
            self.update_from_dto(dto)
        return dto

    @classmethod
    def from_dto(
        cls,
        dto: dict[str, Any],
        *,
        client: DeepOriginClient | None = None,
    ) -> Self:
        """Construct an instance from an execution DTO returned by the platform API.

        Creates a bare instance via ``object.__new__`` (bypassing ``__init__``)
        and populates common tools execution fields (including :attr:`name` from
        the DTO ``name`` field) via :meth:`update_from_dto`. If the instance
        defines ``_init_after_from_dto``
        (e.g. :class:`~deeporigin.drug_discovery.notebook_watch_mixin.NotebookWatchMixin`),
        it is called after common fields are set. Subclasses should call
        ``super().from_dto()`` then rehydrate domain-specific fields from
        ``instance._dto["userInputs"]``.

        Args:
            dto: Execution payload (same shape as ``client.executions.get``).
            client: Optional API client. Uses the default if not provided.

        Returns:
            A partially-hydrated instance with common fields populated.

        Raises:
            DeepOriginException: If the run belongs to another project than the
                client's.
            NotImplementedError: If ``cls`` has no ``tool_key`` (bare
                :class:`Execution`).
            ValueError: If the DTO ``tool.key`` does not match ``cls.tool_key``.
        """
        if not cls.tool_key:
            raise NotImplementedError(
                f"{cls.__qualname__}.from_dto requires a non-empty class tool_key."
            )
        if client is None:
            from deeporigin.platform.client import DeepOriginClient

            client = DeepOriginClient()

        instance = object.__new__(cls)
        instance.client = client
        instance.update_from_dto(dto)

        post_init = getattr(instance, "_init_after_from_dto", None)
        if post_init is not None:
            post_init()
        return instance

    @classmethod
    def from_id(cls, id: str, *, client: DeepOriginClient | None = None) -> Self:
        """Construct an instance from an existing platform execution ID.

        Fetches the execution DTO via ``client.executions.get`` and delegates to
        :meth:`from_dto`. Concrete subclasses override :meth:`from_dto` to attach
        domain state from ``userInputs``.

        Args:
            id: Platform execution ID.
            client: Optional API client. Uses the default if not provided.

        Returns:
            A partially-hydrated instance with common fields populated.

        Raises:
            DeepOriginException: If the run belongs to another project than the
                client's.
            NotImplementedError: If ``cls`` has no ``tool_key`` (bare
                :class:`Execution`).
        """
        if not cls.tool_key:
            raise NotImplementedError(
                f"{cls.__qualname__}.from_id requires a non-empty class tool_key."
            )
        if client is None:
            from deeporigin.platform.client import DeepOriginClient

            client = DeepOriginClient()

        dto = client.executions.get(id)  # ty:ignore[unresolved-attribute]
        return cls.from_dto(dto, client=client)

    @classmethod
    def from_last_run(cls, *, client: DeepOriginClient | None = None) -> Self:
        """Construct an instance from the most recently created execution of this tool.

        Scoped to the client's project, like :meth:`list`. Calls
        ``client.executions.list`` with ``tool_key``, ``order`` set to
        :data:`~deeporigin.utils.constants.EXECUTION_LIST_ORDER_CREATED_DESC`,
        the client's ``project_id``, and ``page_size=1``, then delegates to
        :meth:`from_dto`. Concrete subclasses inherit this method; domain
        state is restored via their ``from_dto`` overrides.

        Args:
            client: Optional API client. Uses the default if not provided.

        Returns:
            A partially-hydrated instance for the newest execution by
            ``createdAt``.

        Raises:
            NotImplementedError: If ``cls`` has no ``tool_key`` (bare
                :class:`Execution`).
            ValueError: If no executions exist for this tool type.
        """
        if not cls.tool_key:
            raise NotImplementedError(
                f"{cls.__qualname__}.from_last_run requires a non-empty class tool_key."
            )
        if client is None:
            from deeporigin.platform.client import DeepOriginClient

            client = DeepOriginClient()

        response = client.executions.list(  # ty:ignore[unresolved-attribute]
            tool_key=cls.tool_key,
            order=EXECUTION_LIST_ORDER_CREATED_DESC,
            project_id=client.project_id,
            page=0,
            page_size=1,
        )
        dtos = response.get("data") or []
        if not dtos:
            raise ValueError(
                f"No executions found for {cls.__qualname__} "
                f"(tool_key={cls.tool_key!r}, project_id={client.project_id!r})."
            )
        return cls.from_dto(dtos[0], client=client)

    @classmethod
    def list(
        cls,
        *,
        client: DeepOriginClient | None = None,
        status: builtins.list[str] | None = None,
    ) -> builtins.list[Self]:
        """List executions of this tool, newest first, scoped to the client's project.

        Args:
            client: Optional API client. Uses the default if not provided.
            status: Optional list of statuses to keep.

        Returns:
            Instances of this class, newest first.

        Raises:
            NotImplementedError: If ``cls`` has no ``tool_key`` (bare
                :class:`Execution`).
        """
        if not cls.tool_key:
            raise NotImplementedError(
                f"{cls.__qualname__}.list requires a non-empty class tool_key."
            )
        if client is None:
            from deeporigin.platform.client import DeepOriginClient

            client = DeepOriginClient()

        all_dtos = client.executions.list(  # ty:ignore[unresolved-attribute]
            fetch_all_pages=True,
            tool_key=cls.tool_key,
            order=EXECUTION_LIST_ORDER_CREATED_DESC,
            project_id=client.project_id,
        ).get("data", [])
        all_dtos = [
            dto for dto in all_dtos if dto.get("tool", {}).get("key") == cls.tool_key
        ]

        instances = []
        for dto in all_dtos:
            # Restored through a bound client so that listing selects nothing.
            project_id = dto.get("projectId")
            if project_id and client.project_id is None:
                instance = cls.from_dto(dto, client=client.for_project(project_id))
                instance.client = client
            else:
                instance = cls.from_dto(dto, client=client)
            instances.append(instance)

        if status is not None:
            instances = [i for i in instances if i.status in status]

        return instances

    def _ensure_id(self) -> str:
        """Ensure this execution has a platform ID, raising if it does not.

        Returns:
            The execution ID string.

        Raises:
            ValueError: If the execution has no ID (i.e. it has not been started yet).
        """
        exec_id = getattr(self, "_id", None)
        if exec_id is None:
            raise ValueError(
                f"{type(self).__name__} has no execution ID. "
                "Call run() or start() to set an ID."
            )
        return exec_id

    def get_results(self, **kwargs: Any) -> Any:
        """Fetch results for this execution from the data platform.

        Thin wrapper around :meth:`deeporigin.platform.results.Results.get`
        scoped to this execution's ``compute_job_id``. Subclasses that need
        result-type-specific filtering (e.g. poses, prepared systems) should
        override this method and call the appropriate ``Results`` wrapper
        directly rather than teaching this base method about those filters.

        Args:
            **kwargs: Forwarded to
                :meth:`~deeporigin.platform.results.Results.get` (typically
                ``filter_dict``, ``limit``, ``select``). When
                :attr:`tool_key` is set, a ``tool_key`` equality filter is
                injected into ``filter_dict`` via ``setdefault`` so callers can
                override it by passing ``tool_key`` themselves.

        Returns:
            Result-explorer response dict with ``data`` and ``meta`` keys.

        Raises:
            ValueError: If the execution has no ID yet.
        """
        exec_id = getattr(self, "_id", None)
        if exec_id is None:
            raise ValueError(
                "Cannot get results: no execution has been started (id is None)."
            )
        request_kwargs = dict(kwargs)
        if self.tool_key:
            filter_dict = dict(request_kwargs.get("filter_dict") or {})
            filter_dict.setdefault("tool_key", {"eq": self.tool_key})
            request_kwargs["filter_dict"] = filter_dict
        return self.client.results.get(compute_job_id=exec_id, **request_kwargs)

    def get_user_logs(
        self,
        *,
        limit: int | None = None,
        offset: int | None = None,
        select: builtins.list[str] | None = None,
        with_total_count: bool = False,
    ) -> pd.DataFrame | None:
        """Search data-platform ``user_logs`` rows for this execution.

        Uses :meth:`deeporigin.platform.user_logs.UserLogs.search` with this
        execution's id (tools ``executionId``), stored as ``execution_id`` on
        ``user_logs`` rows — the same string passed to :meth:`get_results` as
        ``compute_job_id``.

        When no execution id is assigned yet, returns ``None`` without calling
        the API.

        Args:
            limit: Max rows to return (forwarded to ``UserLogs.search``).
            offset: Skip offset (forwarded).
            select: Columns to select (forwarded).
            with_total_count: Request total count from the server (forwarded).

        Returns:
            A DataFrame with columns ``log_level``, ``tool_key``, ``timestamp``,
            and ``message``. ``tool_key`` omits the ``deeporigin.`` prefix;
            ``timestamp`` is a compact humanized relative time. Returns ``None``
            if this instance has no execution id yet or the client has no
            ``user_logs`` API.
        """
        exec_id = getattr(self, "_id", None)
        if exec_id is None:
            return None
        ul = self.client.user_logs
        if ul is None:
            return None
        response = ul.search(
            execution_id=exec_id,
            limit=limit,
            offset=offset,
            select=select,
            with_total_count=with_total_count,
        )
        return self._user_logs_dataframe(response)

    def __repr__(self) -> str:
        """Return a concise summary of the execution."""
        parts: builtins.list[str] = [type(self).__name__]
        if self._name is not None:
            parts.append(f"name={self._name!r}")
        exec_id = getattr(self, "_id", None)
        if exec_id:
            parts.append(f"id={exec_id!r}")
        status = getattr(self, "status", None)
        if status:
            parts.append(f"status={status!r}")
        if self.estimate is not None:
            parts.append(f"estimate=${self.estimate:.2f}")
        if self.cost is not None:
            parts.append(f"cost=${self.cost:.2f}")
        return f"<{' '.join(parts)}>"


_guard_class(Execution)
