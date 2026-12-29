"""Helpers for renamed keyword arguments."""

from __future__ import annotations

import warnings


def resolve_recompute(
    recompute: bool,
    force: bool | None,
    *,
    stacklevel: int = 3,
) -> bool:
    """Return the effective ``recompute`` flag, warning if the old ``force`` was used.

    ``force=`` was the name of this keyword before it became ``recompute=``; it
    still works for now and means the same thing.

    Args:
        recompute: The ``recompute`` argument.
        force: The deprecated ``force`` argument, or ``None`` when not passed.
        stacklevel: Passed to :func:`warnings.warn` so the warning names the
            caller's line.

    Returns:
        ``True`` if either argument asks to recompute.
    """
    if force is None:
        return recompute
    warnings.warn(
        "force= is deprecated, use recompute= instead.",
        FutureWarning,
        stacklevel=stacklevel,
    )
    return recompute or force
