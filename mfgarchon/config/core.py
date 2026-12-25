"""
Core solver configuration classes.

This module provides the unified solver configuration system for MFGarchon.
Configurations specify HOW to solve problems (algorithmic choices), not WHAT
problems to solve (mathematical definitions - those are MFGProblem instances).

Key Principle
-------------
- MFGProblem (Python code): Mathematical definition (g, H, ρ₀, geometry)
- SolverConfig (YAML/Python): Algorithmic choices (method, tolerance, backend)
"""

from __future__ import annotations

import functools
import math
import numbers
from typing import TYPE_CHECKING, Any, Literal, cast

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    InstanceOf,
    TypeAdapter,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)

import numpy as np

from .damping import DampingPolicy, damping_argument

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path


def validate_budget(budget: object, route: str, name: str = "max_iterations") -> int:
    """``budget`` as a count of sweeps a coupled solve may run, or a refusal naming ``route``, the route's class, and
    ``name``, the keyword that set it: the rule each coupled route applies to the budget it reads (#3002 class line 2).
    Every evaluation that is a sweep of the solve counts, every phase's, and 0 runs none. Newton's
    ``newton_max_iterations``, which bounds its phase within the budget, is read through it too (review 3's B2).
    `PicardConfig` applies it to the value pydantic converted, so it lives in the config layer, below every route
    (#2922)."""
    if not isinstance(budget, (int, np.integer)) or isinstance(budget, bool) or budget < 0:
        raise ValueError(f"{route}: {name} is a count of sweeps, an int >= 0, not {budget!r}")
    return int(budget)


def validate_tolerance(value: object, route: str, name: str = "tolerance", *, optional: bool = False) -> Any:
    """``value`` as a bound on the change one sweep makes, or a refusal naming ``route`` and ``name``, where it was given:
    a finite number greater than 0, on every coupled route and in `PicardConfig` (#2922). 0, a negative bound and NaN
    never let a sweep stop on it, and inf stops the first. ``optional`` admits None, an absolute tolerance's "compare
    no absolute change" (#2555)."""
    if optional and value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value) or value <= 0:
        raise ValueError(
            f"{route}: {name} is a bound on the change one sweep makes, a finite number > 0, not {value!r} (#2922)"
        )
    return float(value)


def validate_verbose(value: object, route: str, name: str = "verbose") -> object:
    """``value`` as whether a solve shows its progress, or a refusal naming ``route`` and ``name``: None is refused, the
    user's ruling of 2026-12-01 (#2922, 7313451735), since in ``PicardConfig.verbose``, whose type does not admit None, an
    assigned None was read as False with no word."""
    if value is None:
        raise ValueError(f"{route}: {name} is whether the solve shows its progress, True or False, not None (#2922)")
    return value


def _validate_absolute_tolerance(value: object, route: str, name: str) -> float | None:
    """``absolute_tolerance``: None compares no absolute change (#2555), any other value as `validate_tolerance`."""
    return validate_tolerance(value, route, name, optional=True)


#: Each setting's one validation owner, which `setting_given_once` applies to the value it returns (#2922). A setting
#: not listed has none.
_VALIDATION_OWNERS: dict[str, Callable[[Any, str, str], Any]] = {
    "max_iterations": validate_budget,
    "tolerance": validate_tolerance,
    "absolute_tolerance": _validate_absolute_tolerance,
    "damping": damping_argument,
    "verbose": validate_verbose,
}


def _admits_none(section: BaseModel, name: str) -> bool:
    """Whether ``name``'s type in ``section`` admits None: there None is the field's own "none given", such as
    ``PicardConfig.damping``'s, which leaves the route's own damping (#2997). Pydantic's validator for the field's
    annotation answers, so ``Optional[X]``, ``X | None`` and ``Any`` admit None (#2922 plan v4, review 2's R1)."""
    return _a_type_that_admits_none(type(section), name)


@functools.cache
def _a_type_that_admits_none(model: type[BaseModel], name: str) -> bool:
    try:
        TypeAdapter(cast("Any", model.model_fields[name].annotation)).validate_python(None)
    except ValidationError:
        return False
    return True


def setting_given_once(
    route: str,
    name: str,
    default: Any,
    *,
    given: Any = None,
    given_as: str | None = None,
    sections: Sequence[tuple[str, BaseModel | None]] = (),
) -> Any:
    """The value one solve reads for the setting ``name``: its one statement, or ``default`` when there is none (the
    user's ruling of 2026-12-01, #2922).

    A statement is ``given``, an explicit argument, when it is not None, named ``given_as``; and a field ``name`` of a
    config section the caller set (``model_fields_set``). None states nothing in an argument, and in a field whose type
    admits None, where it is the field's own "none given": ``PicardConfig.damping``'s None leaves the route's own damping
    (#2997), and ``absolute_tolerance``'s compares no absolute change. In a field whose type does not admit None, such as
    an assigned ``max_iterations = None``, it is a statement: the only one, its validation owner refuses it; beside
    another, it is refused as a second. ``sections`` are the sections the solve reads, each with where it came from, and
    one object read from two places states it once. Two statements are refused by name, equal or not. The value
    returned from a statement is validated by the setting's one validation owner, whichever source it came from, since a
    config does not validate a field assigned after it was built. It writes nothing."""
    statements: list[tuple[str, Any]] = []
    if given is not None:
        statements.append((given_as or f"{route}'s {name}=", given))
    seen: set[int] = set()
    for where, section in sections:
        if section is None or id(section) in seen:
            continue
        seen.add(id(section))
        if name in section.model_fields_set and (getattr(section, name) is not None or not _admits_none(section, name)):
            statements.append((f"{where}.{name}", getattr(section, name)))
    if len(statements) > 1:
        places = " and ".join(where for where, _ in statements)
        raise ValueError(f"{route}: {name} is given more than once, as {places}; give it in one place (#2922)")
    if not statements:
        return default
    where, value = statements[0]
    owner = _VALIDATION_OWNERS.get(name)
    return value if owner is None else owner(value, route, where)


class BaseConfig(BaseModel):
    """Base for every configuration model in this package: unknown fields are an error.

    Inherit from this, not from ``BaseModel``. Pydantic ignores extras by default, so a config
    class that inherited ``BaseModel`` would let ``PicardConfig(relaxation=0.2)``
    construct cleanly, drop the field, and leave ``damping`` unset -- the default damping while
    the caller just asked for another, nothing raised. Under ``BaseConfig`` it raises, which is what
    ``test_unknown_fields_are_rejected_1766.py`` pins. Same fail-fast rule as dead solver knobs
    (#1426, #1766).
    """

    def _forget_derived(self, *fields: str) -> None:
        """Un-record a field this model's own validator just assigned (#2266).

        ``model_fields_set`` means "supplied by the caller", and ``config/translator.py``
        reads it to decide which fields to thread to a solver. Pydantic records a
        ``model_validator(mode="after")`` assignment there exactly as it records a caller's
        value, so a validator that fills in a default makes the model lie about its own
        provenance: measured, a FRESH ``FEMConfig()`` reported ``{'quadrature_order'}``, a
        fresh ``HJBConfig()`` reported ``{'fdm'}``, and a fresh ``FPConfig()`` reported
        ``{'particle'}`` -- so the translator refused configurations nobody had configured,
        and FEM was unreachable through Safe and Auto mode.

        Call this immediately after such an assignment, naming only the fields the validator
        itself set. A field the caller supplied never reaches those branches (they are all
        guarded by ``is None``), so this cannot erase a real one.
        """
        for field in fields:
            self.__pydantic_fields_set__.discard(field)

    model_config = ConfigDict(extra="forbid")


class LoggingConfig(BaseConfig):
    """
    Configuration for logging and progress reporting.

    Attributes
    ----------
    level : Literal["DEBUG", "INFO", "WARNING", "ERROR"]
        Logging level (default: INFO)
    progress_bar : bool
        Show progress bar during solving (default: True)
    save_intermediate : bool
        Save intermediate results during iteration (default: False)
    output_dir : str | None
        Directory for saving intermediate results (default: None)
    """

    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    progress_bar: bool = True
    save_intermediate: bool = False
    output_dir: str | None = None

    @model_validator(mode="after")
    def validate_output_dir(self) -> LoggingConfig:
        """Validate that output_dir is provided if save_intermediate is True."""
        if self.save_intermediate and self.output_dir is None:
            raise ValueError("output_dir must be provided when save_intermediate is True")
        return self


class BackendConfig(BaseConfig):
    """
    Configuration for computational backend.

    Attributes
    ----------
    type : Literal["numpy", "jax", "pytorch"]
        Backend type (default: numpy)
    device : Literal["cpu", "gpu", "auto"]
        Compute device (default: cpu)
    precision : Literal["float32", "float64"]
        Floating point precision (default: float64)
    """

    type: Literal["numpy", "jax", "pytorch"] = "numpy"
    device: Literal["cpu", "gpu", "auto"] = "cpu"
    precision: Literal["float32", "float64"] = "float64"

    @model_validator(mode="after")
    def validate_device(self) -> BackendConfig:
        """Validate device compatibility with backend."""
        if self.type == "numpy" and self.device == "gpu":
            raise ValueError("NumPy backend does not support GPU device. Use JAX or PyTorch.")
        return self


class PicardConfig(BaseConfig):
    """
    Configuration for Picard (fixed-point) iteration with under-relaxation.

    **A field the caller does not set is not read** (the user's ruling of 2026-12-01, #2922). A solve reads each field
    through `setting_given_once`: a field set here decides; an unset one yields to the solve's explicit argument, or else
    to the route's own default, whatever this model's default reads; a setting given both here and as an argument, or in
    two configs, is refused by name. The defaults below are pydantic's, for a model built without the field.

    Attributes
    ----------
    max_iterations : int
        Maximum number of sweeps, an int >= 0, and 0 runs none (default: 100; `validate_budget`)
    tolerance : float
        Bound on the relative discrete L2 change one sweep makes, in the problem's spatial measure, a finite number > 0
        (default: 1e-6; docs/user/CONVENTIONS.md § 9; `validate_tolerance`).
    absolute_tolerance : float | None
        If set, the absolute L2 change must also fall below it. None (default) compares no absolute
        quantity (#2555).
    damping : DampingPolicy | None
        How U and M are damped (#2997): by a schedule for each, or by Aitken relaxation, one factor for both.
        ``mfgarchon.config.damping`` states the rules. It is read by the routes whose solve takes a config,
        ``FixedPointIterator`` and ``FictitiousPlayIterator``, and by ``problem.solve()``: unset, it leaves the route's
        own damping, its constructor's ``damping=`` or its default, which is Aitken relaxation for ``problem.solve()``
        and ``FixedPointIterator`` and the harmonic average for ``FictitiousPlayIterator``; a policy set here
        decides instead, and a damping given both here and at the constructor refuses the solve (the user's ruling of
        2026-11-24). The Block iterators and ``NewtonMFGSolver`` take no config; their damping is the constructor's alone.
    verbose : bool
        Print iteration progress (default: True)
    """

    max_iterations: int = 100
    tolerance: float = 1e-6
    absolute_tolerance: float | None = None
    damping: InstanceOf[DampingPolicy] | None = None
    verbose: bool = True

    @field_validator("max_iterations", "tolerance", "absolute_tolerance", mode="before")
    @classmethod
    def _not_a_bool(cls, value: object, info: ValidationInfo) -> object:
        """A bool, Python's or numpy's, which pydantic would convert to 0, 1 or 1.0 and YAML's ``off``, ``no`` and ``on``
        load as, is refused before conversion by the setting's validation owner, as an argument is (#2922 plan v4,
        review 2's M-a)."""
        if isinstance(value, (bool, np.bool_)):
            name = str(info.field_name)
            _VALIDATION_OWNERS[name](value, "PicardConfig", name)
        return value

    @field_validator("max_iterations", mode="after")
    @classmethod
    def _a_budget(cls, value: object) -> int:
        """`validate_budget`, applied to the value pydantic converted, such as YAML's ``1.0e+3``: an int >= 0, and 0
        runs none (#3002, #2922)."""
        return validate_budget(value, "PicardConfig", "max_iterations")

    @field_validator("tolerance", mode="after")
    @classmethod
    def _a_tolerance(cls, value: object) -> float:
        """`validate_tolerance`, applied to the value pydantic converted, such as YAML's ``1e-8``, which PyYAML reads as a
        string (#2922)."""
        return validate_tolerance(value, "PicardConfig", "tolerance")

    @field_validator("absolute_tolerance", mode="after")
    @classmethod
    def _an_absolute_tolerance(cls, value: object) -> float | None:
        """None, or `validate_tolerance` applied to the value pydantic converted (#2555, #2922)."""
        return _validate_absolute_tolerance(value, "PicardConfig", "absolute_tolerance")

    @field_validator("damping", mode="before")
    @classmethod
    def _damping_from_a_mapping(cls, value: object) -> object:
        """A YAML or dict config states the policy as the mapping ``to_yaml`` writes (#2997)."""
        return DampingPolicy.from_mapping(value) if isinstance(value, dict) else value


class MFGSolverConfig(BaseConfig):
    """
    Unified MFG solver configuration.

    This class specifies HOW to solve an MFG problem (algorithmic choices),
    not WHAT problem to solve (mathematical definition).

    The problem definition (terminal cost g, Hamiltonian H, initial density ρ₀)
    is specified via MFGProblem instances.

    Attributes
    ----------
    hjb : HJBConfig
        HJB solver configuration
    fp : FPConfig
        Fokker-Planck solver configuration
    picard : PicardConfig
        Picard iteration configuration
    backend : BackendConfig
        Computational backend configuration
    logging : LoggingConfig
        Logging configuration

    Examples
    --------
    >>> from mfgarchon.config import (
    ...     FPConfig, HJBConfig, MFGSolverConfig, ParticleConfig, PicardConfig,
    ... )

    >>> # From YAML file
    >>> config = MFGSolverConfig.from_yaml("config.yaml")

    >>> # Programmatically. Every field you name is honoured (#2266), so `hjb.method` and
    >>> # `fp.method` must agree with the scheme the solve uses -- in Safe and Auto mode the
    >>> # scheme selects the solver class, and naming a different method is a contradiction,
    >>> # not a preference. Auto mode picks an FDM pair for a plain grid.
    >>> config = MFGSolverConfig(
    ...     hjb=HJBConfig(method="fdm"),
    ...     fp=FPConfig(method="fdm"),
    ...     picard=PicardConfig(max_iterations=50, tolerance=1e-6)
    ... )

    """

    hjb: HJBConfig = Field(default_factory=lambda: HJBConfig())
    fp: FPConfig = Field(default_factory=lambda: FPConfig())
    picard: PicardConfig = Field(default_factory=PicardConfig)
    backend: BackendConfig = Field(default_factory=BackendConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    def to_yaml(self, path: str | Path) -> None:
        """
        Save configuration to YAML file.

        Parameters
        ----------
        path : str | Path
            Output file path

        Examples
        --------
        >>> config = MFGSolverConfig(...)
        >>> config.to_yaml("experiments/baseline.yaml")
        """
        from .io import save_solver_config

        save_solver_config(self, path)

    @classmethod
    def from_yaml(cls, path: str | Path) -> MFGSolverConfig:
        """
        Load configuration from YAML file.

        Parameters
        ----------
        path : str | Path
            Path to YAML configuration file

        Returns
        -------
        MFGSolverConfig
            Validated solver configuration

        Examples
        --------
        >>> config = MFGSolverConfig.from_yaml("experiments/baseline.yaml")
        """
        from .io import load_solver_config

        return load_solver_config(path)

    def model_dump_yaml(self) -> dict:
        """
        Dump configuration as dictionary suitable for YAML serialization.

        Returns
        -------
        dict
            Configuration as nested dictionary
        """
        # exclude_unset, not exclude_none: see save_solver_config (#2266). This dumps what the
        # caller supplied, so a to_yaml/from_yaml round trip preserves `model_fields_set`.
        return self.model_dump(exclude_unset=True, mode="json")


# Backward compatibility alias
SolverConfig = MFGSolverConfig

# Forward references will be resolved after HJBConfig and FPConfig are imported
from .mfg_methods import FPConfig, HJBConfig  # noqa: E402

# Update forward references
MFGSolverConfig.model_rebuild()
