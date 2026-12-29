"""Project scoping helpers for platform writes."""

from __future__ import annotations

from typing import Any, Iterator

from deeporigin.exceptions import DeepOriginException
from deeporigin.platform.client import DeepOriginClient


def require_client_project_id(
    client: DeepOriginClient,
    *,
    entity_project_id: str | None = None,
) -> str:
    """Return non-empty ``client.project_id`` for tool runs and entity sync.

    When ``entity_project_id`` is set, it must match the client's project.

    Args:
        client: Platform client that must be scoped to a project.
        entity_project_id: Optional project id already stored on an entity row.

    Returns:
        Stripped project id string from the client.

    Raises:
        DeepOriginException: If the client has no project or entity scope conflicts.
    """
    client_proj = client.project_id
    if client_proj is None or not str(client_proj).strip():
        raise DeepOriginException(
            title="Project required",
            message=(
                "Select a project with projects.load(...), or pass "
                "client=client.for_project(...), before running tools or "
                "syncing entities."
            ),
        )
    resolved = str(client_proj).strip()
    if entity_project_id is not None and str(entity_project_id).strip():
        entity = str(entity_project_id).strip()
        if entity != resolved:
            raise DeepOriginException(
                title="Project scope conflict",
                message=(
                    "entity project_id does not match client.project_id; "
                    "use a client scoped to the entity project instead of "
                    "mutating client.project_id."
                ),
            )
    return resolved


def stamp_execution_project_id(
    client: DeepOriginClient,
    payload: dict,
) -> None:
    """Set ``projectId`` on an execution create payload from the client.

    Rejects a non-empty ``projectId`` in ``payload`` that disagrees with the client.

    Args:
        client: Client supplying the authoritative project scope.
        payload: Execution create body (mutated in place).

    Raises:
        DeepOriginException: If the client has no project or payload conflicts.
    """
    resolved = require_client_project_id(client)
    explicit = payload.get("projectId")
    if explicit is not None and str(explicit).strip():
        if str(explicit).strip() != resolved:
            raise DeepOriginException(
                title="Project scope conflict",
                message=(
                    "execution payload projectId does not match client.project_id; "
                    "project scope is taken from the client only."
                ),
            )
    payload["projectId"] = resolved


def claim_execution_project(
    client: DeepOriginClient,
    dto: dict[str, Any],
) -> None:
    """Check *client* can restore an execution, before loading anything for it.

    A client with no project selected takes the execution's. A client on another
    project raises. A DTO without a ``projectId`` changes nothing.

    Args:
        client: Client the execution is being restored with.
        dto: Execution payload.

    Raises:
        DeepOriginException: If the client is on another project.
    """
    project_id = str(dto.get("projectId") or "").strip()
    if project_id:
        client.project_id = project_id


def _scoped_objects(value: Any) -> Iterator[Any]:
    """Yield every object with a project scope held in *value*, at any depth."""
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, (list, tuple, set)):
        for item in value:
            yield from _scoped_objects(item)
        return
    members = getattr(value, "ligands", None) or getattr(value, "poses", None)
    if isinstance(members, list):  # LigandSet, PoseSet
        yield from _scoped_objects(members)
        return
    if hasattr(value, "_client") and not isinstance(value, DeepOriginClient):
        yield value


def _object_project_id(obj: Any) -> str | None:
    """The project an object belongs to, from its row or the client that loaded it."""
    project_id = getattr(obj, "project_id", None)
    if not project_id and getattr(obj._client, "_bound", False) is True:
        project_id = obj._client.project_id
    return str(project_id).strip() if project_id else None


def refuse_cross_project(client: DeepOriginClient, project_id: str | None) -> None:
    """Refuse a write or a run on something that belongs to another project.

    Args:
        client: The client that would perform the action.
        project_id: Project of the thing acted on; ``None`` when it has none.

    Raises:
        DeepOriginException: If it is not the client's project.
    """
    if not project_id or project_id == client.project_id:
        return
    current = client.project_id or "none"
    raise DeepOriginException(
        title="Cross-project action refused",
        message=(
            f"This would act on data from project {project_id!r} with a client "
            f"on project {current!r}."
        ),
        fix=(
            f"Switch with projects.load({project_id!r}), or pass "
            f"client=client.for_project({project_id!r}) for this one task."
        ),
    )


def require_same_project(client: DeepOriginClient, *values: Any) -> None:
    """Refuse to write or run with objects from another project.

    Args:
        client: The client that would perform the action.
        *values: Entities, sets of them, or containers holding them.

    Raises:
        DeepOriginException: If any object belongs to another project.
    """
    for obj in _scoped_objects(list(values)):
        refuse_cross_project(client, _object_project_id(obj))


def assign_project(value: Any, project_id: str, *, keep: Any = ()) -> None:
    """Record that the objects in *value* belong to *project_id*.

    Args:
        value: Objects, possibly nested in containers.
        project_id: Their project.
        keep: Objects, possibly nested, whose project is left as it is.
    """
    kept = {id(obj) for obj in _scoped_objects(keep)}
    for obj in _scoped_objects(value):
        if id(obj) not in kept and hasattr(obj, "project_id"):
            obj.project_id = project_id


def adopt_scope(value: Any, client: DeepOriginClient) -> None:
    """Record the project of the objects a restored run holds.

    Each takes the run's project if it has none, and keeps *client* for reads
    when that client is bound.

    Args:
        value: The restored objects, possibly nested in containers.
        client: The client the run was restored with.
    """
    for obj in _scoped_objects(value):
        if getattr(obj, "project_id", "") is None and client.project_id:
            obj.project_id = client.project_id
        if getattr(client, "_bound", False) is True:
            obj._client = client
