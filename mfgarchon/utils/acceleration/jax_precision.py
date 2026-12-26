"""One owner for `jax_enable_x64`.

`jax.config.update("jax_enable_x64", ...)` is a **process-global** switch: the last writer wins, and which is last
depends on import and call order. A wrong setting raises nothing, it changes the precision of a result.

A write is one of two things: a requirement ("this computation needs float64") or a policy ("the user asked for
float32"). Neither may silently overwrite the other, and no order decides between them, since both are legitimate. So
the owner makes the conflict visible: a requirement that a policy forbids raises.
"""

from __future__ import annotations

from typing import Any

__all__ = ["require_x64", "set_x64_policy", "x64_state"]

_POLICY: bool | None = None  # what a backend last declared, None if none has
_POLICY_SOURCE: str | None = None


def _jax() -> Any:
    import jax

    return jax


def x64_state() -> tuple[bool, bool | None, str | None]:
    """`(effective, declared_policy, policy_source)` — for diagnostics and tests."""
    return bool(_jax().config.jax_enable_x64), _POLICY, _POLICY_SOURCE


def set_x64_policy(enabled: bool, source: str) -> None:
    """Declare the process precision policy. Called by a backend that a user configured.

    This is the only write that may turn x64 OFF, because it is the only one that represents
    something the user asked for.
    """
    global _POLICY, _POLICY_SOURCE
    _POLICY, _POLICY_SOURCE = bool(enabled), source
    _jax().config.update("jax_enable_x64", bool(enabled))


def require_x64(reason: str) -> None:
    """Declare that the caller needs float64, and fail loud if a policy forbids it.

    A silent ``update(..., True)`` inside a library routine would turn a user's float32 backend into a float64 one for
    the rest of the process.
    """
    if _POLICY is False:
        raise RuntimeError(
            f"{reason} requires float64, but jax_enable_x64 was explicitly disabled by "
            f"{_POLICY_SOURCE or 'an unknown caller'}. `jax_enable_x64` is PROCESS-GLOBAL, so this "
            f"cannot be resolved locally: either construct that backend with precision='float64', "
            f"or run this computation in a separate process. Silently enabling it here would change "
            f"the precision of everything else already running (Issue #1923)."
        )
    _jax().config.update("jax_enable_x64", True)
