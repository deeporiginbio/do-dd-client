"""Synchronous API client for the DeepOrigin Platform.

This module provides a minimal synchronous HTTP client for interacting with the
DeepOrigin Platform API. The client includes built-in authentication, singleton
caching for connection reuse, and convenient access to platform resources like
tools, clusters, files, executions, and user logs.

Construct a client using the no-arg constructor or one of three factory methods:

- ``DeepOriginClient()`` — if ``DO_AUTH_TOKEN`` and ``DO_ORG_KEY`` are set, delegates
  to :meth:`DeepOriginClient.from_env_variables` (``DO_BASE_URL`` is optional; when
  unset the API URL is inferred from the JWT issuer). Otherwise uses disk config
  or the local mock, depending on ``DO_ENV``.
- ``DeepOriginClient.from_headers(headers)`` — served tool (HTTP request headers)
- ``DeepOriginClient.from_env_variables()`` — provisioned container (OS env vars only)
- ``DeepOriginClient.from_disk(env=...)`` — interactive / Jupyter (``~/.deeporigin/``)
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Optional,
    Self,
    Tuple,
    cast,
    get_args,
    overload,
)
import uuid
import weakref

import httpx

from deeporigin.auth import get_token, token_to_env
from deeporigin.config import get_value
from deeporigin.exceptions import DeepOriginException
from deeporigin.platform.errors import _json_or_none, raise_for_platform_restriction
from deeporigin.utils.constants import (
    API_ENDPOINT,
    ENV_VARIABLES,
    ENVS,
    HTTP_RETRYABLE_STATUS_CODES,
)
from deeporigin.utils.env import _ensure_do_folder

if TYPE_CHECKING:
    from deeporigin.platform.billing import Billing
    from deeporigin.platform.clusters import Clusters
    from deeporigin.platform.constants import ExecutionVisibility
    from deeporigin.platform.entities import Entities
    from deeporigin.platform.executions import Executions
    from deeporigin.platform.files import Files
    from deeporigin.platform.organizations import Organizations
    from deeporigin.platform.progress_reports import ProgressReports
    from deeporigin.platform.projects import Projects
    from deeporigin.platform.results import Results
    from deeporigin.platform.tools import Tools
    from deeporigin.platform.user_logs import UserLogs

# Cache for local token to ensure consistency across calls
_LOCAL_TOKEN_CACHE: str | None = None


def _generate_local_token() -> str:
    """Generate a dummy JWT token for local testing.

    Returns:
        A JWT token string for local environment testing.
    """
    global _LOCAL_TOKEN_CACHE

    if _LOCAL_TOKEN_CACHE is not None:
        return _LOCAL_TOKEN_CACHE

    import jwt

    now = int(time.time())
    one_year_seconds = 365 * 24 * 60 * 60
    decoded_token = {
        "exp": now + one_year_seconds,
        "iat": now,
        "jti": "onrtro:11f26c41-4d64-15dc-cc13-bfbbfedbd744",
        "iss": "https://local.deeporigin.io/realms/deeporigin",
        "aud": ["do-app", "auth-service"],
        "sub": "6b06d8f8-1f55-472c-a86c-f19651ba4b20",
        "typ": "Bearer",
        "azp": "pa-token-365d",
        "sid": "3516d772-185c-6422-6bd8-5f7f34cf6a71",
        "scope": "organizations:owner long-live-token",
        "email_verified": True,
        "name": "Local User",
        "given_name": "Local",
        "family_name": "User",
        "email": "user@deeporigin.com",
    }
    _LOCAL_TOKEN_CACHE = jwt.encode(decoded_token, "secret")
    return _LOCAL_TOKEN_CACHE


def _local_auth_token() -> str:
    """Return the token used for toolbox gateway local dev (``DO_AUTH_TOKEN`` or dummy JWT)."""
    env_token = os.environ.get(ENV_VARIABLES["access_token"])
    if env_token:
        return env_token
    return _generate_local_token()


def _base_url_for_token(token: str) -> str:
    """Resolve platform API base URL from a JWT using its issuer claim.

    Args:
        token: Access token string.

    Returns:
        Gateway URL for the environment implied by :func:`~deeporigin.auth.token_to_env`.

    Raises:
        DeepOriginException: If the token cannot be decoded (caller should set
            ``DO_BASE_URL`` / ``base_url`` explicitly or supply a valid JWT).
    """
    import jwt

    try:
        env = token_to_env(token)
    except jwt.exceptions.PyJWTError as exc:
        raise DeepOriginException(
            title="Invalid access token",
            message=(
                "Could not infer the platform API base URL from the access token."
            ),
            fix=(
                "Set DO_BASE_URL or base_url explicitly, or provide a valid JWT "
                "with a recognizable issuer."
            ),
            level="danger",
        ) from exc
    return API_ENDPOINT[env]


class _DeepOriginMeta(type):
    """Metaclass that owns singleton caching and the no-arg priority chain.

    **Why a metaclass instead of __new__ + __init__?**

    Python always calls ``__init__`` after ``__new__``, *even when ``__new__``
    returns an already-initialized cached instance*.  A plain ``__new__``-based
    singleton therefore forces ``__init__`` to carry awkward early-return guards:

    .. code-block:: python

        def __init__(self, ...):
            if base_url is None:   # no-arg path already handled by __new__
                return
            if hasattr(self, "_client"):  # returned from cache, already set up
                return
            ...  # actual initialisation

    Those guards make ``__init__`` hard to reason about because it has three
    distinct entry points bundled into one method.

    The metaclass ``__call__`` runs *before* ``__new__`` and ``__init__`` and
    can return an existing object without ever invoking ``__init__``.  This
    keeps ``__init__`` a clean, unconditional initialiser that always runs
    exactly once per new instance:

    .. code-block:: text

        _DeepOriginMeta.__call__
        │
        ├── no-arg path  → delegates to from_env_variables / from_local / from_disk
        │                  returns directly; __init__ is never called
        │
        ├── cache hit    → returns cls._instances[key]
        │                  __init__ is never called
        │
        └── cache miss   → super().__call__(...)  # __new__ + __init__ run exactly once
                           stores result in cache, returns
    """

    def __call__(
        cls,
        *,
        base_url: str | None = None,
        token: str | None = None,
        org_key: str | None = None,
        project_id: str | None = None,
        _app: str = "python-client",
        _session: str | None = None,
        _visibility: "ExecutionVisibility | None" = None,
        **kwargs: Any,
    ) -> "DeepOriginClient":
        """Intercept construction to handle caching and the no-arg priority chain.

        Args:
            base_url: API base URL. When ``None`` (with no other core fields),
                triggers the no-arg priority chain. When ``None`` but ``token`` is
                explicitly provided, the URL is inferred from the token issuer (see
                :func:`~deeporigin.auth.token_to_env`). The no-arg path that reads
                OS env vars uses :meth:`~DeepOriginClient.from_env_variables` when
                ``DO_AUTH_TOKEN`` and ``DO_ORG_KEY`` are set; ``DO_BASE_URL`` may be
                omitted in that case.
            token: Authentication token.
            org_key: Organization key.
            project_id: Data platform project id. Passing one binds the client to
                that project and makes it part of the cache key.
            _app: Internal app identifier; part of the cache key.
            _session: Internal session identifier; part of the cache key.
            _visibility: Internal default activity-history visibility stamped
                on every execution this client creates; part of the cache key,
                so a client asking for hidden runs never shares an instance
                with one that does not.
            **kwargs: Forwarded to ``__init__`` for new instances.

        Returns:
            A ``DeepOriginClient`` instance (cached or newly created).
        """
        project_id = (project_id or "").strip() or None

        # ---- no-arg priority chain ----
        if base_url is None and token is None and org_key is None:
            env_token = os.environ.get(ENV_VARIABLES["access_token"])
            env_org = os.environ.get(ENV_VARIABLES["org_key"])
            # `_visibility` is forwarded so the no-arg shape -- the one the class
            # docstring calls preferred -- honours it too. Without this it was
            # dropped here, and a client asked for hidden runs silently produced
            # visible ones: the exact fail-open this flag is validated to prevent.
            # `_app` / `_session` are deliberately not forwarded; that gap predates
            # this flag and changing it would move existing clients between cache
            # keys.
            if env_token and env_org:
                instance = cls.from_env_variables(_visibility=_visibility)
            else:
                # Disk path: get_value() applies DO_ENV override over config.json
                cfg = get_value()
                if cfg["env"] == "local":
                    instance = cls.from_local(
                        org_key=cfg["org_key"] or None,
                        _visibility=_visibility,
                    )
                else:
                    instance = cls.from_disk(cfg["env"], _visibility=_visibility)
            return instance.for_project(project_id) if project_id else instance

        # ---- singleton cache lookup ----
        if base_url is None:
            if token is None:
                raise ValueError(
                    "base_url is required when constructing with explicit credentials "
                    "unless token is provided (base URL is inferred from the token)."
                )
            base_url = _base_url_for_token(token)
        normalized_base_url = base_url.rstrip("/") + "/"
        # The last element is the project the client is bound to, never the one
        # currently selected: unbound clients keep None across projects.load().
        key = (
            normalized_base_url,
            token,
            org_key,
            _app,
            _session,
            _visibility,
            project_id,
        )

        if key in cls._instances:
            return cls._instances[key]

        # ---- first-time construction: __new__ + __init__ run exactly once ----
        instance = super().__call__(
            base_url=base_url,
            token=token,
            org_key=org_key,
            project_id=project_id,
            _app=_app,
            _session=_session,
            _visibility=_visibility,
            **kwargs,
        )
        instance._cache_key = key
        cls._instances[key] = instance
        return instance


def _get_header_value(headers: Any, name: str) -> Any:
    """Return header *name* from *headers* using case-insensitive fallback.

    Starlette/FastAPI ``Headers`` implement case-insensitive ``.get``. Plain
    ``dict(request.headers)`` uses lowercase keys only, so canonical names like
    ``X-Do-Auth-Token`` do not match without trying ``name.lower()``.

    Args:
        headers: Mapping with ``.get`` (e.g. Starlette ``Headers`` or ``dict``).
        name: Canonical header name (e.g. ``X-Do-Auth-Token``).

    Returns:
        The header value, or ``None`` if missing or empty.
    """
    if headers is None:
        return None
    for key in (name, name.lower(), name.upper()):
        v = headers.get(key)
        if v not in (None, ""):
            return v
    return None


class DeepOriginClient(metaclass=_DeepOriginMeta):
    """Minimal synchronous API client with built-in singleton cache.

    ``base_url`` and ``token`` are fixed after construction (though ``token``
    may be reassigned via the ``token`` setter). ``org_key`` may be updated on
    the instance; use :func:`deeporigin.config.set_org` to
    persist a default organization. Other mutable attributes (``tag``,
    ``record``, ``max_retries``, etc.) can also be changed after construction.

    Project scope:

    - A client built with ``project_id`` (constructor, :meth:`from_headers` or
      :meth:`for_project`) is bound to it and never changes project.
    - A client built without one holds the currently selected project. With none
      selected, a restored run, an assignment or ``DO_PROJECT_ID`` selects one,
      and it is logged. After that only :func:`deeporigin.projects.load` or
      :func:`deeporigin.projects.create` switch it; any other attempt raises.

    The singleton cache keys on
    ``(base_url, token, org_key, _app, _session, _visibility, project_id)``,
    where ``project_id`` is ``None`` for unbound clients.
    Calling the constructor multiple times with the same resolved values returns
    the same cached instance and reuses the underlying connection pool. The
    exception is ``project_id`` with no credentials, which returns a new
    :meth:`for_project` client each time.
    Changing ``org_key`` or the selected project does not change the cache key.

    Examples:
        # No-arg: prefers OS env vars, falls back to ~/.deeporigin/
        client = DeepOriginClient()

        # Served tool — reads from HTTP request headers
        client = DeepOriginClient.from_headers(request.headers)

        # Provisioned container — DO_AUTH_TOKEN and DO_ORG_KEY required; DO_BASE_URL optional
        client = DeepOriginClient.from_env_variables()

        # Interactive / Jupyter — reads from ~/.deeporigin/ config files
        client = DeepOriginClient.from_disk(env="prod")
    """

    tools: Tools | None
    clusters: Clusters | None
    files: Files  # client always has files
    executions: Executions | None
    user_logs: UserLogs | None
    organizations: Organizations | None
    billing: Billing | None
    entities: Entities | None
    results: Results  # client always has results
    progress_reports: ProgressReports | None
    projects: Projects | None

    # Singleton registry — managed by _DeepOriginMeta.__call__.
    # Key: (base_url, token, org_key, _app, _session, _visibility, bound project)
    _instances: Dict[
        Tuple[str, str | None, str | None, str, str | None, str | None, str | None],
        "DeepOriginClient",
    ] = {}

    # Set on clients made by for_project(): they share the parent's connection
    # and token.
    _parent: "DeepOriginClient | None" = None
    _bound: bool = False

    def __new__(cls, **_kwargs: Any) -> "DeepOriginClient":
        """Allocate a bare instance.

        All caching and the no-arg priority chain live in
        ``_DeepOriginMeta.__call__``.  By the time ``__new__`` is reached we
        already know this is a first-time construction, so just allocate.
        """
        return super().__new__(cls)

    @overload
    def __init__(
        self,
        *,
        project_id: str | None = None,
    ) -> None: ...

    @overload
    def __init__(
        self,
        *,
        token: str,
        org_key: str | None = None,
        project_id: str | None = None,
        timeout: float = 10.0,
        max_retries: int = 3,
        retry_backoff_factor: float = 1.0,
        max_retry_delay: float = 60.0,
        record: bool = False,
        tag: str | None = None,
        billing_tag: str | None = None,
        _app: str = "python-client",
        _session: str | None = None,
        _visibility: "ExecutionVisibility | None" = None,
    ) -> None: ...

    @overload
    def __init__(
        self,
        *,
        base_url: str,
        token: str | None = None,
        org_key: str | None = None,
        project_id: str | None = None,
        timeout: float = 10.0,
        max_retries: int = 3,
        retry_backoff_factor: float = 1.0,
        max_retry_delay: float = 60.0,
        record: bool = False,
        tag: str | None = None,
        billing_tag: str | None = None,
        _app: str = "python-client",
        _session: str | None = None,
        _visibility: "ExecutionVisibility | None" = None,
    ) -> None: ...

    def __init__(
        self,
        *,
        base_url: str | None = None,
        token: str | None = None,
        org_key: str | None = None,
        project_id: str | None = None,
        timeout: float = 10.0,
        max_retries: int = 3,
        retry_backoff_factor: float = 1.0,
        max_retry_delay: float = 60.0,
        record: bool = False,
        tag: str | None = None,
        billing_tag: str | None = None,
        _app: str = "python-client",
        _session: str | None = None,
        _visibility: "ExecutionVisibility | None" = None,
    ) -> None:
        """Initialize a new ``DeepOriginClient`` instance.

        Called exactly once per unique ``(base_url, token, org_key, project_id,
        _app, _session, _visibility)`` tuple.  Caching and the no-arg priority
        chain are handled by ``_DeepOriginMeta.__call__`` before this method is
        ever reached.

        Prefer ``DeepOriginClient()`` or a factory class method over calling
        this method directly.

        Args:
            base_url: API base URL (required whenever this initializer runs).
            token: Authentication token, or ``None`` if requests do not use bearer auth.
            org_key: Organization key.
            project_id: Data platform project id. Optional.
            timeout: Request timeout in seconds.
            max_retries: Maximum retry attempts. Set to 0 to disable.
            retry_backoff_factor: Multiplier for exponential backoff between retries.
                Delay = min(retry_backoff_factor * (2 ** attempt), max_retry_delay).
            max_retry_delay: Maximum delay in seconds between retry attempts.
            record: Whether to record tool execution responses for testing.
            tag: Optional billing tag applied to all tool executions (``tag`` field).
            billing_tag: Optional runtime billing tag (``billing`` field).
                Distinct from :attr:`billing`, the billing API wrapper.
            _app: Internal app identifier. Part of the singleton cache key.
            _session: Internal session identifier. Part of the singleton cache key.
                A UUID v4 is generated when ``None``.
            _visibility: Internal default activity-history visibility (``"hidden"``
                marks runs internal). Stamped by ``executions.create`` on every
                run this client launches unless overridden per call. Part of the
                singleton cache key.
        """
        if base_url is None:
            raise RuntimeError(
                "DeepOriginClient.__init__ requires base_url. Use DeepOriginClient() "
                "for automatic configuration."
            )
        self._base_url = base_url.rstrip("/") + "/"
        self._org_key = org_key
        self._project_id = project_id

        self._bound = project_id is not None
        # Makes the check and the change of a selected project one step.
        self._project_lock = threading.RLock()
        self._init_namespaces()

        self.max_retries = max_retries
        self.retryable_status_codes = HTTP_RETRYABLE_STATUS_CODES
        self.retry_backoff_factor = retry_backoff_factor
        self.max_retry_delay = max_retry_delay
        self.record = record
        self.tag = tag
        self.billing_tag = billing_tag
        self._app = _app
        self._session = str(uuid.uuid4()) if _session is None else _session
        # Client-level default activity-history visibility, stamped by
        # `executions.create` the way `tag` / `billing_tag` are: an internal
        # automation sets it once instead of threading it through every run,
        # which also covers the paths that call `executions.create` directly
        # rather than via `Execution._create_execution`.
        # Validated at the seam that sends it, so client.py keeps no runtime
        # dependency on platform.constants (see the TYPE_CHECKING import).
        self._visibility = _visibility

        self._client = httpx.Client(
            base_url=self._base_url,
            headers={"Accept": "application/json"},
            timeout=timeout,
        )

        if token is None:
            self._token = None
        else:
            self.token = token

        self._finalizer = weakref.finalize(self, self._client.close)

    def _init_namespaces(self) -> None:
        """Create the API namespaces (``results``, ``executions``, ...)."""
        _client = cast(
            Any, self
        )  # ``self`` is ``Self``; wrappers expect ``DeepOriginClient``

        # tools is always available, needed for tools SDK to resolve
        # output schemas
        from deeporigin.platform.tools import Tools

        self.tools = Tools(_client)

        try:
            from deeporigin.platform.clusters import Clusters

            self.clusters = Clusters(_client)
        except ImportError:
            self.clusters = None

        # files is always available
        from deeporigin.platform.files import Files

        self.files = Files(_client)

        try:
            from deeporigin.platform.executions import Executions

            self.executions = Executions(_client)
        except ImportError:
            self.executions = None

        try:
            from deeporigin.platform.user_logs import UserLogs

            self.user_logs = UserLogs(_client)
        except ImportError:
            self.user_logs = None

        try:
            from deeporigin.platform.organizations import Organizations

            self.organizations = Organizations(_client)
        except ImportError:
            self.organizations = None

        try:
            from deeporigin.platform.billing import Billing

            self.billing = Billing(_client)
        except ImportError:
            self.billing = None

        try:
            from deeporigin.platform.entities import Entities

            self.entities = Entities(_client)
        except ImportError:
            self.entities = None

        from deeporigin.platform.results import Results

        self.results = Results(_client)

        try:
            from deeporigin.platform.progress_reports import ProgressReports

            self.progress_reports = ProgressReports(_client)
        except ImportError:
            self.progress_reports = None

        try:
            from deeporigin.platform.projects import Projects

            self.projects = Projects(_client)
        except ImportError:
            self.projects = None

    def for_project(self, project_id: str) -> "DeepOriginClient":
        """Return a client bound to *project_id*, leaving this one untouched.

        Use it to read or run in another project without switching::

            run = ProteinPrep.from_id(run_id, client=client.for_project(other_id))

        The returned client shares this one's connection and token, is not cached,
        and never changes project. Other settings (``org_key``, ``tag``,
        ``billing_tag``, retries) are copied as they are now.

        Args:
            project_id: Data platform project id.

        Returns:
            A new ``DeepOriginClient`` bound to the project.

        Raises:
            ValueError: If ``project_id`` is empty.
        """
        project_id = (project_id or "").strip()
        if not project_id:
            raise ValueError("for_project requires a project_id.")
        return self._view(project_id)

    def _view(self, project_id: str | None) -> "DeepOriginClient":
        """Return an uncached client fixed to *project_id*.

        With ``None`` its reads are not filtered by project and it cannot submit
        anything. Used to read a run that has no project.
        """
        scoped = object.__new__(type(self))
        scoped.__dict__.update(
            (k, v)
            for k, v in self.__dict__.items()
            if k not in ("_finalizer", "_cache_key")
        )
        scoped._parent = self._parent or self
        scoped._project_id = project_id
        scoped._bound = True
        scoped._init_namespaces()
        return scoped

    def __deepcopy__(self, memo: dict) -> "DeepOriginClient":
        """Clients hold a live connection, so copies share them."""
        return self

    # -------- Core properties --------

    @property
    def base_url(self) -> str:
        """Get the API base URL.

        Returns:
            The base URL string.
        """
        return self._base_url

    @property
    def org_key(self) -> str:
        """Get the organization key.

        Returns:
            The organization key string.

        Raises:
            DeepOriginException: If org_key is not set.
        """
        if self._org_key is None or self._org_key == "":
            raise DeepOriginException(
                title="Organization Key Required",
                message="The organization key is not set or is empty. Please configure it before using the client, using the `config` module.",
                fix=(
                    "Assign `client.org_key = ...` for this session, or use "
                    "`config.set_org(org_key)` to persist the default organization."
                ),
                level="danger",
            )
        return self._org_key

    @org_key.setter
    def org_key(self, value: str | None) -> None:
        """Set the organization key for subsequent API calls.

        This only updates the client in memory. Use :func:`deeporigin.config.set_org`
        to persist the default organization in ``~/.deeporigin/``.

        Args:
            value: Organization key string, or ``None`` to clear (the getter will
                raise until set to a non-empty string again).
        """
        self._org_key = value

    @property
    def project_id(self) -> str | None:
        """Data platform project id for this client instance.

        Returns:
            Project id string, or ``None`` if no project is selected.
        """
        return self._project_id

    @project_id.setter
    def project_id(self, value: str | None) -> None:
        """Select a project on a client that has none.

        Use :func:`deeporigin.projects.load` to switch from one project to
        another.

        Args:
            value: Project id string.

        Raises:
            DeepOriginException: If another project is already selected.
        """
        if value == self._project_id:
            return
        with self._project_lock:
            if value == self._project_id:
                return
            if self._project_id is not None:
                self._refuse_project(value)
            self._switch_project(value)

    def _refuse_project(self, value: str | None) -> None:
        """Raise because this client may not move to *value*.

        Args:
            value: The project id that was asked for.

        Raises:
            DeepOriginException: Always.
        """
        state = "is bound to" if self._bound else "is on"
        target = "no project" if value is None else repr(value)
        if value is None:
            fix = "Use a client that has no project selected."
        else:
            fix = (
                f"To work in {value!r} without switching, pass "
                f"client=client.for_project({value!r})."
            )
            if not self._bound:
                fix += f" To switch, call projects.load({value!r})."
        raise DeepOriginException(
            title="Project scope conflict",
            message=(
                f"This client {state} project {self._project_id!r} and will not "
                f"change to {target}."
            ),
            fix=fix,
        )

    def _switch_project(self, value: str | None) -> None:
        """Change the selected project, on an explicit request.

        Args:
            value: Project id string.

        Raises:
            DeepOriginException: If this client is bound to another project.
        """
        with self._project_lock:
            if value == self._project_id:
                return
            if self._bound:
                self._refuse_project(value)
            logging.getLogger(__name__).warning(
                "Project changed from %s to %s", self._project_id or "none", value
            )
            self._project_id = value

    @property
    def token(self) -> str | None:
        """Get the authentication token.

        Returns:
            The authentication token string, or ``None`` if unset.
        """
        return self._parent.token if self._parent else self._token

    @token.setter
    def token(self, value: str | None) -> None:
        """Set the authentication token and update the Authorization header.

        Args:
            value: The new authentication token, or ``None`` to clear bearer auth.
        """
        if self._parent:
            self._parent.token = value
            return
        self._token = value
        if hasattr(self, "_client"):
            if value is None:
                self._client.headers.pop("Authorization", None)
            else:
                self._client.headers["Authorization"] = f"Bearer {value}"

    @property
    def env(self) -> ENVS:
        """Infer the deployment environment from the base URL.

        Returns:
            One of ``"dev"``, ``"staging"``, ``"local"``, ``"prod"``.
        """
        url = self._base_url
        if "dev" in url:
            return "dev"
        if "staging" in url:
            return "staging"
        if "127.0.0.1" in url or "localhost" in url:
            return "local"
        return "prod"

    def __repr__(self) -> str:
        """Return a multiline string representation of the client.

        Returns:
            A multiline string showing the client's name (from token), org_key,
            base_url, optional project_id, and optional tag / billing_tag.
        """
        from deeporigin import auth

        name = "Unknown"
        try:
            if self.token is not None:
                decoded_token = auth.decode_access_token(self.token)
                name = decoded_token.get("name", "Unknown")
        except Exception:
            pass

        lines = [
            "DeepOrigin Platform Client",
            f"  name: {name}",
            f"  org_key: {self._org_key}",
            f"  base_url: {self._base_url}",
        ]
        if self._project_id is not None:
            lines.append(f"  project_id: {self._project_id}")
        else:
            lines.append(" ⚠️ No project set")
        if self.tag is not None:
            lines.append(f"  tag: {self.tag}")
        if self.billing_tag is not None:
            lines.append(f"  billing_tag: {self.billing_tag}")
        return "\n".join(lines)

    # -------- Factory classmethods --------

    @classmethod
    def from_headers(
        cls,
        headers: Any,
        *,
        _app: str = "python-client",
        _session: str | None = None,
        _visibility: "ExecutionVisibility | None" = None,
    ) -> Self:
        """Create a client from HTTP request headers.

        Use this inside a served tool handler where the platform injects the
        caller's credentials and routing info as headers.

        Required headers: ``X-Do-Auth-Token``, ``X-Do-Org-Key``, ``X-Do-Base-Url``.
        Optional header: ``X-Do-Project-Id``.

        Header lookup is case-insensitive and supports plain ``dict`` values
        produced from ``dict(request.headers)`` (lowercase keys).

        Args:
            headers: HTTP request headers object (must support ``.get()``).
            _app: Internal app identifier.
            _session: Internal session identifier.
            _visibility: Internal default activity-history visibility.

        Returns:
            A configured ``DeepOriginClient`` instance.

        Raises:
            ValueError: If any required header is missing.
        """
        required_keys = [
            "X-Do-Auth-Token",
            "X-Do-Org-Key",
            "X-Do-Base-Url",
        ]
        missing = [k for k in required_keys if not _get_header_value(headers, k)]
        if missing:
            raise ValueError(f"Missing required headers: {', '.join(missing)}")

        base_url = _get_header_value(headers, "X-Do-Base-Url")
        raw_pid = _get_header_value(headers, "X-Do-Project-Id")
        project_id = str(raw_pid).strip() if raw_pid else None

        return cls(
            token=_get_header_value(headers, "X-Do-Auth-Token"),
            org_key=_get_header_value(headers, "X-Do-Org-Key"),
            base_url=base_url,
            project_id=project_id,
            _app=_app,
            _session=_session,
            _visibility=_visibility,
        )

    @classmethod
    def from_env_variables(
        cls,
        *,
        timeout: float = 10.0,
        max_retries: int = 3,
        retry_backoff_factor: float = 1.0,
        max_retry_delay: float = 60.0,
        record: bool = False,
        _app: str = "python-client",
        _session: str | None = None,
        _visibility: "ExecutionVisibility | None" = None,
    ) -> Self:
        """Create a client strictly from OS environment variables.

        Use this inside a provisioned container where the platform injects
        credentials as environment variables. Never falls back to disk config:
        missing variables raise immediately.

        Required variables: ``DO_AUTH_TOKEN``, ``DO_ORG_KEY``.
        ``DO_BASE_URL`` is optional if ``DO_AUTH_TOKEN`` is set — the API URL is
        inferred from the token issuer when ``DO_BASE_URL`` is unset.
        Optional variable: ``DO_PROJECT_ID``, which selects the starting project
        without binding the client to it.

        Args:
            timeout: Request timeout in seconds.
            max_retries: Maximum retry attempts. Set to 0 to disable.
            retry_backoff_factor: Multiplier for exponential backoff between retries.
            max_retry_delay: Maximum delay in seconds between retry attempts.
            record: Whether to record tool execution responses for testing.
            _app: Internal app identifier.
            _session: Internal session identifier.
            _visibility: Internal default activity-history visibility.

        Returns:
            A configured ``DeepOriginClient`` instance.

        Raises:
            ValueError: If any required environment variable is missing.
        """
        token = os.environ.get(ENV_VARIABLES["access_token"])
        org_key = os.environ.get(ENV_VARIABLES["org_key"])
        base_url = os.environ.get(ENV_VARIABLES["base_url"])
        project_id_raw = os.environ.get(ENV_VARIABLES["project_id"])

        missing: list[str] = []
        if not token:
            missing.append(ENV_VARIABLES["access_token"])
        if not org_key:
            missing.append(ENV_VARIABLES["org_key"])
        if missing:
            raise ValueError(
                f"Missing required environment variables: {', '.join(missing)}"
            )

        if not base_url:
            base_url = _base_url_for_token(token)

        project_id = project_id_raw.strip() if project_id_raw else None

        client = cls(
            base_url=base_url,
            token=token,
            org_key=org_key,
            timeout=timeout,
            max_retries=max_retries,
            retry_backoff_factor=retry_backoff_factor,
            max_retry_delay=max_retry_delay,
            record=record,
            _app=_app,
            _session=_session,
            _visibility=_visibility,
        )
        with client._project_lock:
            if client.project_id is None and project_id:
                client.project_id = project_id
        return client

    @classmethod
    def from_disk(
        cls,
        env: ENVS | None = None,
        *,
        timeout: float = 10.0,
        max_retries: int = 3,
        retry_backoff_factor: float = 1.0,
        max_retry_delay: float = 60.0,
        record: bool = False,
        _app: str = "python-client",
        _session: str | None = None,
        _visibility: "ExecutionVisibility | None" = None,
    ) -> Self:
        """Create a client from ``~/.deeporigin/`` config files.

        Use this for interactive work in Jupyter notebooks or CLI sessions where
        credentials are stored on disk after authenticating.

        Environment selection order: explicit ``env`` parameter → value in
        ``~/.deeporigin/config.json``. ``"local"`` uses the toolbox gateway at
        ``http://127.0.0.1:4931`` (same as :meth:`from_local`).

        Args:
            env: Deployment target (``"prod"``, ``"staging"``, ``"dev"``, ``"local"``).
                When ``None``, reads from disk config.
            timeout: Request timeout in seconds.
            max_retries: Maximum retry attempts. Set to 0 to disable.
            retry_backoff_factor: Multiplier for exponential backoff between retries.
            max_retry_delay: Maximum delay in seconds between retry attempts.
            record: Whether to record tool execution responses for testing.
            _app: Internal app identifier.
            _session: Internal session identifier.
            _visibility: Internal default activity-history visibility.

        Returns:
            A configured ``DeepOriginClient`` instance.

        Raises:
            ValueError: If the resolved environment is not a valid ``ENVS`` value.
        """
        if env is None:
            env = get_value()["env"] or "prod"

        valid = get_args(ENVS)
        if env not in valid:
            raise ValueError(
                f"Invalid environment: {env!r}. Must be one of: {', '.join(valid)}."
            )

        if env == "local":
            org_key = get_value()["org_key"] or "deeporigin"
            return cls.from_local(
                org_key=org_key,
                timeout=timeout,
                max_retries=max_retries,
                retry_backoff_factor=retry_backoff_factor,
                max_retry_delay=max_retry_delay,
                record=record,
                _app=_app,
                _session=_session,
                _visibility=_visibility,
            )

        token = get_token(env=env)
        org_key = get_value()["org_key"]
        base_url = API_ENDPOINT[env]

        return cls(
            base_url=base_url,
            token=token,
            org_key=org_key,
            project_id=None,
            timeout=timeout,
            max_retries=max_retries,
            retry_backoff_factor=retry_backoff_factor,
            max_retry_delay=max_retry_delay,
            record=record,
            _app=_app,
            _session=_session,
            _visibility=_visibility,
        )

    @classmethod
    def from_local(
        cls,
        *,
        org_key: str | None = None,
        timeout: float = 10.0,
        max_retries: int = 3,
        retry_backoff_factor: float = 1.0,
        max_retry_delay: float = 60.0,
        record: bool = False,
        _app: str = "python-client",
        _session: str | None = None,
        _visibility: "ExecutionVisibility | None" = None,
    ) -> Self:
        """Create a client for the toolbox gateway on localhost.

        Points at ``http://127.0.0.1:4931``. Uses ``DO_AUTH_TOKEN`` when set;
        otherwise generates a dummy JWT. Does not read ``api_tokens.json``.

        Args:
            org_key: Organization key. Defaults to ``"deeporigin"`` when omitted
                or empty.
            timeout: Request timeout in seconds.
            max_retries: Maximum retry attempts. Set to 0 to disable.
            retry_backoff_factor: Multiplier for exponential backoff between retries.
            max_retry_delay: Maximum delay in seconds between retry attempts.
            record: Whether to record tool execution responses for testing.
            _app: Internal app identifier.
            _session: Internal session identifier.
            _visibility: Internal default activity-history visibility.

        Returns:
            A configured ``DeepOriginClient`` instance pointed at the local mock server.
        """
        resolved_org = org_key if org_key else "deeporigin"
        return cls(
            base_url=API_ENDPOINT["local"],
            token=_local_auth_token(),
            org_key=resolved_org,
            project_id=None,
            timeout=timeout,
            max_retries=max_retries,
            retry_backoff_factor=retry_backoff_factor,
            max_retry_delay=max_retry_delay,
            record=record,
            _app=_app,
            _session=_session,
            _visibility=_visibility,
        )

    # -------- Singleton helpers --------

    @classmethod
    def close_all(cls) -> None:
        """Close all cached client instances and clear the registry.

        This method closes all HTTP connections for cached client instances
        and removes them from the singleton registry. Useful for cleanup or
        when switching between different configurations.
        """
        instances = list(cls._instances.values())
        for inst in instances:
            inst.close()
        cls._instances.clear()

    def check_token(self) -> None:
        """Check if the token is expired."""
        from deeporigin import auth

        if self._parent:
            self._parent.check_token()
            return
        if self._token is None:
            raise DeepOriginException(
                title="Authentication Required",
                message="No access token is set on this client.",
                fix=(
                    "Configure credentials via DeepOriginClient(), "
                    "`config.set_org`, or environment variables."
                ),
                level="danger",
            )
        if auth.is_token_expired(self._token):
            raise DeepOriginException(
                title="Token Expired",
                message="Token is expired. Please refer to https://client-docs.deeporigin.io/how-to/auth.html to get a new token.",
                level="danger",
            )

    def health(self) -> dict:
        """Check health of all platform services.

        Calls each service health endpoint and returns a combined response.
        The top-level ``status`` is ``"ok"`` only when every service reports
        ``"ok"``; otherwise it is ``"error"``.

        Returns:
            Dictionary with per-service health and an aggregate ``status``.
        """
        services = {
            "billing": "/billing/health",
            "entities": "/data-platform/health",
            "files": "/files/health",
            "tools": "/tools/health",
        }
        combined: dict[str, Any] = {}
        for name, path in services.items():
            try:
                combined[name] = self.get_json(path)
            except Exception as exc:
                combined[name] = {"status": "error", "error": str(exc)}

        all_ok = all(svc.get("status") == "ok" for svc in combined.values())
        combined["status"] = "ok" if all_ok else "error"
        return combined

    def _detach_from_registry(self) -> None:
        """Remove this instance from the singleton registry.

        Called automatically when the client is closed. Uses the stored cache
        key for O(1) removal.
        """
        key = getattr(self, "_cache_key", None)
        if key is not None and self._instances.get(key) is self:
            self._instances.pop(key, None)
        else:
            for k, inst in list(self._instances.items()):
                if inst is self:
                    self._instances.pop(k, None)
        try:
            del self._cache_key  # type: ignore[attr-defined]
        except AttributeError:
            pass

    # -------- Low-level helpers --------

    def _should_retry(self, error: Exception) -> bool:
        """Determine if a request should be retried based on the error.

        Args:
            error: The exception that occurred.

        Returns:
            True if the request should be retried, False otherwise.
        """
        if self.max_retries == 0:
            return False

        if isinstance(error, (httpx.NetworkError, httpx.TimeoutException)):
            return True

        if isinstance(error, httpx.HTTPStatusError):
            return error.response.status_code in self.retryable_status_codes

        return False

    def _retry_request(
        self,
        request_func: Callable[[], httpx.Response],
        method: str,
        path: str,
        body: dict | None = None,
    ) -> httpx.Response:
        """Execute an HTTP request with retry logic.

        Args:
            request_func: A callable that executes the HTTP request and returns
                a Response. Should raise httpx exceptions on failure.
            method: HTTP method name (e.g., 'GET', 'POST') for error handling.
            path: API endpoint path for error handling.
            body: Optional request body for error handling.

        Returns:
            The HTTP response object.

        Raises:
            httpx.HTTPStatusError: If the request fails after all retries.
            httpx.NetworkError: If network errors persist after all retries.
            httpx.TimeoutException: If timeouts persist after all retries.
        """
        for attempt in range(self.max_retries + 1):
            try:
                response = request_func()
                response.raise_for_status()
                return response
            except httpx.HTTPStatusError as e:
                if not self._should_retry(e) or attempt == self.max_retries:
                    self._handle_request_error(method, path, e, body=body)
                raise_for_platform_restriction(
                    _json_or_none(e.response), http_status=e.response.status_code
                )
                delay = min(
                    self.retry_backoff_factor * (2**attempt), self.max_retry_delay
                )
                time.sleep(delay)
            except (httpx.NetworkError, httpx.TimeoutException) as e:
                if self._should_retry(e) and attempt < self.max_retries:
                    delay = min(
                        self.retry_backoff_factor * (2**attempt), self.max_retry_delay
                    )
                    time.sleep(delay)
                    continue
                raise

    def _handle_request_error(
        self,
        method: str,
        path: str,
        error: httpx.HTTPStatusError,
        body: Optional[dict] = None,
    ) -> None:
        """Handle HTTP request errors by extracting error details and saving curl command.

        Args:
            method: HTTP method (e.g., 'POST', 'PUT').
            path: API endpoint path (relative to base_url).
            error: The HTTPStatusError that was raised.
            body: Optional JSON body that was sent with the request.

        Raises:
            DeepOriginException: Always raises with error details and curl command filepath.
        """
        error_data = _json_or_none(error.response)
        raise_for_platform_restriction(
            error_data, http_status=error.response.status_code
        )
        error_message = None
        error_details = None
        if isinstance(error_data, dict):
            error_message = (
                error_data.get("message")
                or error_data.get("error")
                or error_data.get("detail")
            )
            if "errors" in error_data:
                error_details = json.dumps(error_data["errors"], indent=2)
        if error_message is None:
            if error_data is not None:
                error_message = str(error_data)
            else:
                try:
                    error_message = error.response.text
                except Exception:
                    error_message = f"HTTP {error.response.status_code}"

        full_url = self._base_url.rstrip("/") + "/" + path.lstrip("/")

        curl_parts = ["curl", "-X", method.upper()]

        headers = dict(self._client.headers)
        if body is not None and not any(
            key.lower() == "content-type" for key in headers.keys()
        ):
            headers["Content-Type"] = "application/json"

        sanitized_headers = {}
        for header_name, header_value in headers.items():
            if header_name.lower() == "authorization":
                sanitized_headers[header_name] = "Bearer [REDACTED]"
            else:
                sanitized_headers[header_name] = header_value

        for header_name, header_value in sanitized_headers.items():
            escaped_value = str(header_value).replace('"', '\\"')
            curl_parts.extend(["-H", f'"{header_name}: {escaped_value}"'])

        if body is not None:
            body_json = json.dumps(body)
            curl_parts.extend(["-d", f"'{body_json}'"])

        curl_parts.append(f'"{full_url}"')

        curl_command = " \\\n  ".join(curl_parts)

        file_uuid = str(uuid.uuid4())
        filename = f"{file_uuid}.txt"
        filepath = _ensure_do_folder() / filename

        with open(filepath, "w") as f:
            f.write(curl_command)

        message_parts = [
            f"A {method.upper()} request to the platform API failed (HTTP {error.response.status_code}).",
            f"Platform API base URL: {self._base_url}",
        ]
        if error_message:
            message_parts.append(f"Error message: {error_message}")
        if error_details:
            message_parts.append(f"Validation errors:\n{error_details}")
        message_parts.append(
            f"Curl command to reproduce the request saved to: {filepath}"
        )

        raise DeepOriginException(
            title="Request to platform API failed.",
            message=" ".join(message_parts),
            fix="Please contact support at https://help.deeporigin.com and provide this text file.",
            level="danger",
            http_status=error.response.status_code,
            response_data=error_data,
        ) from None

    def _get(self, path: str, **kwargs: Any) -> httpx.Response:
        """Perform a GET request and raise on error.

        Args:
            path: API endpoint path (relative to base_url).
            **kwargs: Additional arguments passed to httpx.Client.get().

        Returns:
            The HTTP response object.
        """
        self.check_token()

        def request() -> httpx.Response:
            return self._client.get(path, **kwargs)

        return self._retry_request(request, "GET", path, body=None)

    def _post(
        self,
        path: str,
        body: Optional[dict] = None,
        *,
        retry: bool = True,
        **kwargs: Any,
    ) -> httpx.Response:
        """Perform a POST request and raise on error.

        Args:
            path: API endpoint path (relative to base_url).
            body: JSON data to send in the request body.
            retry: If False, perform a single HTTP attempt (no client-level retries).
                Prefer True for availability-sensitive POSTs (e.g. tool executions).
            **kwargs: Additional arguments passed to httpx.Client.post().

        Returns:
            The HTTP response object.
        """
        self.check_token()

        def request() -> httpx.Response:
            return self._client.post(path, json=body, **kwargs)

        if not retry:
            try:
                response = request()
                response.raise_for_status()
                return response
            except httpx.HTTPStatusError as e:
                self._handle_request_error("POST", path, e, body=body)

        return self._retry_request(request, "POST", path, body=body)

    def _put(self, path: str, **kwargs: Any) -> httpx.Response:
        """Perform a PUT request and raise on error.

        Args:
            path: API endpoint path (relative to base_url).
            **kwargs: Additional arguments passed to httpx.Client.put().

        Returns:
            The HTTP response object.
        """
        self.check_token()

        def request() -> httpx.Response:
            return self._client.put(path, **kwargs)

        body = kwargs.get("json")
        return self._retry_request(request, "PUT", path, body=body)

    def _patch(
        self,
        path: str,
        *,
        retry: bool = True,
        **kwargs: Any,
    ) -> httpx.Response:
        """Perform a PATCH request and raise on error.

        Args:
            path: API endpoint path (relative to base_url).
            retry: If False, perform a single HTTP attempt (no client-level retries).
            **kwargs: Additional arguments passed to httpx.Client.patch().

        Returns:
            The HTTP response object.
        """
        self.check_token()

        def request() -> httpx.Response:
            return self._client.patch(path, **kwargs)

        body = kwargs.get("json")
        if not retry:
            try:
                response = request()
                response.raise_for_status()
                return response
            except httpx.HTTPStatusError as e:
                self._handle_request_error("PATCH", path, e, body=body)

        return self._retry_request(request, "PATCH", path, body=body)

    def _head(self, path: str, **kwargs: Any) -> httpx.Response:
        """Perform a HEAD request and raise on error.

        Args:
            path: API endpoint path (relative to base_url).
            **kwargs: Additional arguments passed to httpx.Client.head().

        Returns:
            The HTTP response object.
        """
        self.check_token()

        def request() -> httpx.Response:
            return self._client.head(path, **kwargs)

        return self._retry_request(request, "HEAD", path, body=None)

    def _delete(self, path: str, **kwargs: Any) -> httpx.Response:
        """Perform a DELETE request and raise on error.

        Args:
            path: API endpoint path (relative to base_url).
            **kwargs: Additional arguments passed to httpx.Client.delete().

        Returns:
            The HTTP response object.
        """
        self.check_token()

        def request() -> httpx.Response:
            return self._client.delete(path, **kwargs)

        body = kwargs.get("json")
        return self._retry_request(request, "DELETE", path, body=body)

    # -------- Convenience wrappers --------

    def get_json(self, path: str, **kwargs: Any) -> Any:
        """Perform a GET request and return the JSON response.

        Args:
            path: API endpoint path (relative to base_url).
            **kwargs: Additional arguments passed to httpx.Client.get().

        Returns:
            The JSON-decoded response body.
        """
        return self._get(path, **kwargs).json()

    def post_json(
        self,
        path: str,
        body: dict[str, Any],
        *,
        retry: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Perform a POST request and return the JSON response.

        Args:
            path: API endpoint path (relative to base_url).
            body: JSON data to send in the request body.
            retry: If False, perform a single HTTP attempt (no client-level retries).
            **kwargs: Additional arguments passed to httpx.Client.post().

        Returns:
            The JSON-decoded response body.
        """
        return self._post(path, body=body, retry=retry, **kwargs).json()

    def delete_json(self, path: str, **kwargs: Any) -> Any:
        """Perform a DELETE request and return the JSON response.

        Args:
            path: API endpoint path (relative to base_url).
            **kwargs: Additional arguments passed to httpx.Client.delete().

        Returns:
            The JSON-decoded response body.
        """
        return self._delete(path, **kwargs).json()

    # -------- Lifecycle --------

    def close(self) -> None:
        """Close the HTTP client connection and remove from registry.

        After calling ``close()``, this instance should not be used for
        further requests.
        """
        if self._parent:  # the connection belongs to the parent
            return
        try:
            self._client.close()
        finally:
            self._detach_from_registry()

    def __enter__(self) -> "DeepOriginClient":
        """Enter the context manager.

        Returns:
            The client instance itself.
        """
        return self

    def __exit__(self, *args: Any) -> None:
        """Exit the context manager and close the client.

        Args:
            *args: Exception information (ignored).
        """
        self.close()
