"""
What ``problem.solve()`` reads from ``MFGSolverConfig.backend`` and ``.logging``.

It hands ``backend.type`` to ``FixedPointIterator``, the route ``problem.solve()`` builds. ``backend.device``,
``backend.precision`` and every field of ``logging`` reach no solver: a value other than the default raises
``NotImplementedError``, so that a setting is not dropped. A coupled route built directly, such as
``FixedPointIterator(config=...)``, calls neither function and reads neither section.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mfgarchon.config.core import BackendConfig, LoggingConfig


def backend_config_to_kwargs(backend_cfg: BackendConfig) -> dict[str, Any]:
    """Map BackendConfig to solver constructor kwargs.

    BackendConfig.type is threaded to FixedPointIterator, the route `problem.solve()` builds.
    BackendConfig.device and .precision are not yet mapped; non-default values
    raise NotImplementedError (Refs #1155).

    Parameters
    ----------
    backend_cfg : BackendConfig
        Validated backend configuration.

    Returns
    -------
    dict
        ``backend`` entry if type is non-default; otherwise empty.
    """

    from mfgarchon.config.core import BackendConfig as _BackendDef

    kwargs: dict[str, Any] = {}

    if "type" in backend_cfg.model_fields_set:
        kwargs["backend"] = backend_cfg.type

    _bk_d = _BackendDef()
    if backend_cfg.device != _bk_d.device:
        raise NotImplementedError(
            f"config.backend.device={backend_cfg.device!r} is not yet threaded to solvers. Refs #1155."
        )

    if backend_cfg.precision != _bk_d.precision:
        raise NotImplementedError(
            f"config.backend.precision={backend_cfg.precision!r} is not yet threaded to solvers. Refs #1155."
        )

    return kwargs


def check_logging_config(logging_cfg: LoggingConfig) -> None:
    """Raise NotImplementedError for non-default LoggingConfig fields.

    LoggingConfig is validated by Pydantic but its fields have no mapping in
    the current solver infrastructure (Refs #1155).  Calling this function
    ensures users get a clear error rather than silent discard.
    """

    from mfgarchon.config.core import LoggingConfig as _LogDef

    _log_d = _LogDef()
    non_default = [
        f"{name}={getattr(logging_cfg, name)!r}"
        for name in ("level", "progress_bar", "save_intermediate", "output_dir")
        if getattr(logging_cfg, name) != getattr(_log_d, name)
    ]
    if non_default:
        raise NotImplementedError(
            f"config.logging has non-default values ({', '.join(non_default)}) "
            "that are not yet threaded to solvers. Refs #1155."
        )
