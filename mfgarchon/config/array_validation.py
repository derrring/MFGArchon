"""
Pydantic models that check the arrays and settings of a 1-D space-time grid.

No solver reads them, and nothing in the library builds one: a caller hands them arrays to check. `MFGArrays` takes U
and M of shape (Nt+1, Nx+1) on the uniform grid that `MFGGridConfig` describes.
"""

from __future__ import annotations

import warnings
from typing import Any

from pydantic import ConfigDict, Field, field_validator, model_validator

import numpy as np

# Imported at runtime, not under TYPE_CHECKING: pydantic resolves the annotations of `MFGArrays` when it builds the
# model, and a name it cannot resolve raises ``class-not-fully-defined`` at the first instance.
from numpy.typing import NDArray  # noqa: TC002  (pydantic 2.12.5 needs runtime resolution)

from mfgarchon.config.core import BaseConfig
from mfgarchon.utils.mfg_logging import get_logger
from mfgarchon.utils.numpy_compat import trapezoid

logger = get_logger(__name__)


class ArrayValidationConfig(BaseConfig):
    """The tolerances of `MFGArrays`' checks. ``cfl_max`` is read by none of them: `MFGGridConfig` warns above 0.5."""

    mass_conservation_rtol: float = Field(1e-3, gt=0.0, description="Relative tolerance for mass conservation")
    smoothness_threshold: float = Field(1e3, gt=0.0, description="Threshold for smoothness checking")
    cfl_max: float = Field(0.5, gt=0.0, le=1.0, description="Maximum CFL number allowed")

    model_config = ConfigDict(validate_assignment=True)


class MFGGridConfig(BaseConfig):
    """
    A uniform grid of ``Nx`` intervals on [xmin, xmax] and ``Nt`` steps on [0, T], with a scalar volatility.

    It warns where the diffusive CFL number passes 0.5, the limit of an explicit step, when it is built with
    ``volatility`` given and when ``volatility`` is assigned; a grid built with the default volatility is not checked.
    The library's FDM steps are implicit, and that limit is not theirs.
    """

    Nx: int = Field(..., ge=10, le=2000, description="Number of spatial grid points")
    Nt: int = Field(..., ge=10, le=20000, description="Number of time grid points")
    xmin: float = Field(0.0, description="Spatial domain minimum")
    xmax: float = Field(1.0, description="Spatial domain maximum")
    T: float = Field(1.0, gt=0.0, le=100.0, description="Final time")
    volatility: float = Field(0.1, gt=0.0, le=10.0, description="SDE volatility sigma (PDE diffusion is D = sigma^2/2)")

    @field_validator("xmax")
    @classmethod
    def validate_domain(cls, v: float, info: Any) -> float:
        """Refuse xmax <= xmin."""
        if info.data and "xmin" in info.data:
            xmin = info.data["xmin"]
            if v <= xmin:
                raise ValueError(f"xmax ({v}) must be > xmin ({xmin})")
        return v

    @property
    def dx(self) -> float:
        """The spatial step, (xmax - xmin) / Nx."""
        return (self.xmax - self.xmin) / self.Nx

    @property
    def dt(self) -> float:
        """The time step, T / Nt."""
        return self.T / self.Nt

    @property
    def cfl_number(self) -> float:
        """The diffusive CFL number D dt / dx^2, with D = sigma^2 / 2: ``volatility`` is the SDE's sigma."""
        return 0.5 * self.volatility**2 * self.dt / (self.dx**2)

    @property
    def grid_shape(self) -> tuple[int, int]:
        """The shape of U and of M: (Nt+1, Nx+1)."""
        return (self.Nt + 1, self.Nx + 1)

    @field_validator("volatility")
    @classmethod
    def validate_cfl_stability(cls, v: float, info: Any) -> float:
        """Warn where the diffusive CFL number passes 0.5."""
        if info.data:
            Nx = info.data.get("Nx")
            Nt = info.data.get("Nt")
            xmin = info.data.get("xmin", 0.0)
            xmax = info.data.get("xmax", 1.0)
            T = info.data.get("T", 1.0)

            if Nx and Nt and xmax > xmin and T > 0:
                dx = (xmax - xmin) / Nx
                dt = T / Nt
                # D = sigma^2 / 2: v is the SDE's volatility.
                cfl = 0.5 * v**2 * dt / (dx**2)

                if cfl > 0.5:
                    warnings.warn(f"CFL number {cfl:.3f} > 0.5 may cause instability", UserWarning)

        return v

    model_config = ConfigDict(validate_assignment=True)


class MFGArrays(BaseConfig):
    """
    U and M on the grid of ``grid_config``, checked when the model is built and when a field is assigned.

    Refused: a shape other than (Nt+1, Nx+1), a dtype that is not floating point, NaN or inf, and a negative entry of
    M, at round-off size too. Warned of: a trapezoid mass of M away from 1 by more than ``mass_conservation_rtol``, at
    the first and the last time level only, and a second difference of U above ``smoothness_threshold``, or
    above 1e3 when U is assigned.
    """

    U_solution: NDArray[np.floating] = Field(..., description="HJB solution array")
    M_solution: NDArray[np.floating] = Field(..., description="FP density array")
    grid_config: MFGGridConfig = Field(..., description="Grid configuration")
    validation_config: ArrayValidationConfig = Field(
        default_factory=ArrayValidationConfig, description="Validation configuration"
    )

    @field_validator("U_solution")
    @classmethod
    def validate_U_solution(cls, v: NDArray[np.floating], info: Any) -> NDArray[np.floating]:
        """Runs its checks on an assignment only. At construction ``info.data`` holds the fields declared before this
        one, and ``grid_config`` is declared after it: `validate_all_arrays` checks there.
        """
        grid_config = info.data.get("grid_config") if info.data else None

        if grid_config:
            expected_shape = grid_config.grid_shape

            if v.shape != expected_shape:
                raise ValueError(f"U solution shape {v.shape} != expected {expected_shape}")

            if not np.issubdtype(v.dtype, np.floating):
                raise ValueError("U solution must be floating point array")

            if np.any(np.isnan(v)):
                raise ValueError("U solution contains NaN values")
            if np.any(np.isinf(v)):
                raise ValueError("U solution contains infinite values")

            if v.size > 4:  # 2x2 at least, for second differences
                try:
                    if v.ndim == 2 and min(v.shape) >= 3:
                        second_diff_x = np.diff(v, n=2, axis=1)
                        second_diff_t = np.diff(v, n=2, axis=0)

                        max_diff_x = np.max(np.abs(second_diff_x))
                        max_diff_t = np.max(np.abs(second_diff_t))

                        if max_diff_x > 1e3 or max_diff_t > 1e3:
                            warnings.warn(
                                f"U solution may be non-smooth (max second diff: x={max_diff_x:.2e}, t={max_diff_t:.2e})",
                                UserWarning,
                            )
                except Exception as e:
                    logger.warning(f"Smoothness check failed: {e}")

        return v

    @field_validator("M_solution")
    @classmethod
    def validate_M_solution(cls, v: NDArray[np.floating], info: Any) -> NDArray[np.floating]:
        """Runs its checks on an assignment only, as `validate_U_solution`."""
        if info.data:
            grid_config = info.data.get("grid_config")
            validation_config = info.data.get(
                "validation_config",
                ArrayValidationConfig(mass_conservation_rtol=1e-3, smoothness_threshold=1e3, cfl_max=0.5),
            )
        else:
            grid_config = None
            validation_config = ArrayValidationConfig(
                mass_conservation_rtol=1e-3, smoothness_threshold=1e3, cfl_max=0.5
            )

        if grid_config:
            expected_shape = grid_config.grid_shape

            if v.shape != expected_shape:
                raise ValueError(f"M solution shape {v.shape} != expected {expected_shape}")

            if not np.issubdtype(v.dtype, np.floating):
                raise ValueError("M solution must be floating point array")

            if np.any(np.isnan(v)):
                raise ValueError("M solution contains NaN values")
            if np.any(np.isinf(v)):
                raise ValueError("M solution contains infinite values")

            if np.any(v < 0):
                negative_count = np.sum(v < 0)
                min_value = np.min(v)
                raise ValueError(
                    f"Density M must be non-negative everywhere. "
                    f"Found {negative_count} negative values (min: {min_value:.2e})"
                )

            dx = grid_config.dx
            for t_idx in range(v.shape[0]):
                mass_at_t = trapezoid(v[t_idx], dx=dx)
                if not np.isclose(mass_at_t, 1.0, rtol=validation_config.mass_conservation_rtol):
                    if t_idx == 0:
                        warnings.warn(
                            f"Initial mass not normalized: {mass_at_t:.6f} (should be 1.0)",
                            UserWarning,
                        )
                    elif t_idx == v.shape[0] - 1:
                        warnings.warn(
                            f"Final mass not conserved: {mass_at_t:.6f} (should be 1.0)",
                            UserWarning,
                        )

        return v

    @model_validator(mode="after")
    def validate_all_arrays(self) -> MFGArrays:
        """
        The checks the class states. They run after the fields are set: at construction a field's own validator sees
        only the fields declared before it, and ``grid_config`` is declared after the arrays.
        """
        U_solution = self.U_solution
        M_solution = self.M_solution
        grid_config = self.grid_config
        validation_config = self.validation_config

        if U_solution is not None and grid_config is not None:
            expected_shape = grid_config.grid_shape

            if U_solution.shape != expected_shape:
                raise ValueError(f"U solution shape {U_solution.shape} != expected {expected_shape}")

            if not np.issubdtype(U_solution.dtype, np.floating):
                raise ValueError("U solution must be floating point array")

            if np.any(np.isnan(U_solution)):
                raise ValueError("U solution contains NaN values")
            if np.any(np.isinf(U_solution)):
                raise ValueError("U solution contains infinite values")

            if U_solution.size > 4 and U_solution.ndim == 2 and min(U_solution.shape) >= 3:
                second_diff_x = np.diff(U_solution, n=2, axis=1)
                second_diff_t = np.diff(U_solution, n=2, axis=0)

                max_diff_x = np.max(np.abs(second_diff_x))
                max_diff_t = np.max(np.abs(second_diff_t))

                if (
                    max_diff_x > validation_config.smoothness_threshold
                    or max_diff_t > validation_config.smoothness_threshold
                ):
                    warnings.warn(
                        f"U solution may be non-smooth (max second diff: x={max_diff_x:.2e}, t={max_diff_t:.2e})",
                        UserWarning,
                    )

        if M_solution is not None and grid_config is not None:
            expected_shape = grid_config.grid_shape

            if M_solution.shape != expected_shape:
                raise ValueError(f"M solution shape {M_solution.shape} != expected {expected_shape}")

            if not np.issubdtype(M_solution.dtype, np.floating):
                raise ValueError("M solution must be floating point array")

            if np.any(np.isnan(M_solution)):
                raise ValueError("M solution contains NaN values")
            if np.any(np.isinf(M_solution)):
                raise ValueError("M solution contains infinite values")

            if np.any(M_solution < 0):
                negative_count = np.sum(M_solution < 0)
                min_value = np.min(M_solution)
                raise ValueError(
                    f"Density M must be non-negative everywhere. "
                    f"Found {negative_count} negative values (min: {min_value:.2e})"
                )

            dx = grid_config.dx
            for t_idx in range(M_solution.shape[0]):
                mass_at_t = trapezoid(M_solution[t_idx], dx=dx)
                if not np.isclose(mass_at_t, 1.0, rtol=validation_config.mass_conservation_rtol):
                    if t_idx == 0:
                        warnings.warn(
                            f"Initial mass not normalized: {mass_at_t:.6f} (should be 1.0)",
                            UserWarning,
                        )
                    elif t_idx == M_solution.shape[0] - 1:
                        warnings.warn(
                            f"Final mass not conserved: {mass_at_t:.6f} (should be 1.0)",
                            UserWarning,
                        )

        if U_solution is not None and M_solution is not None:
            if U_solution.shape != M_solution.shape:
                raise ValueError(f"U and M shape mismatch: {U_solution.shape} vs {M_solution.shape}")

        return self

    def get_solution_statistics(self) -> dict[str, Any]:
        """Extrema and means of U and M, M's mass over time (trapezoid), and the grid's spacings and diffusive CFL
        number.
        """
        stats = {}

        stats["U"] = {
            "shape": self.U_solution.shape,
            "dtype": str(self.U_solution.dtype),
            "min": float(np.min(self.U_solution)),
            "max": float(np.max(self.U_solution)),
            "mean": float(np.mean(self.U_solution)),
            "std": float(np.std(self.U_solution)),
        }

        stats["M"] = {
            "shape": self.M_solution.shape,
            "dtype": str(self.M_solution.dtype),
            "min": float(np.min(self.M_solution)),
            "max": float(np.max(self.M_solution)),
            "mean": float(np.mean(self.M_solution)),
            "std": float(np.std(self.M_solution)),
        }

        dx = self.grid_config.dx
        mass_history = []
        for t_idx in range(self.M_solution.shape[0]):
            mass_at_t = trapezoid(self.M_solution[t_idx], dx=dx)
            mass_history.append(mass_at_t)

        stats["mass_conservation"] = {
            "initial_mass": mass_history[0],
            "final_mass": mass_history[-1],
            "mass_drift": mass_history[-1] - mass_history[0],
            "max_mass": max(mass_history),
            "min_mass": min(mass_history),
        }

        stats["numerical_stability"] = {
            "cfl_number": self.grid_config.cfl_number,
            "dx": self.grid_config.dx,
            "dt": self.grid_config.dt,
            "volatility": self.grid_config.volatility,
        }

        return stats

    model_config = ConfigDict(arbitrary_types_allowed=True, validate_assignment=True)


class CollocationConfig(BaseConfig):
    """
    Collocation points of a 1-D problem, shape (N, 1), checked against ``grid_config``'s interval.

    A point outside [xmin, xmax] is refused. Warned of: fewer than max(5, Nx // 20) points or more than Nx, a repeated
    point, and spacings whose ratio passes 10.
    """

    points: NDArray[np.floating] = Field(..., description="Collocation points array")
    grid_config: MFGGridConfig = Field(..., description="Grid configuration")

    @model_validator(mode="after")
    def validate_collocation_points(self) -> CollocationConfig:
        """
        The checks the class states, run after the model is built.
        """
        v = self.points
        grid_config = self.grid_config

        if v.ndim != 2 or v.shape[1] != 1:
            raise ValueError(f"Collocation points must be Nx1 array, got shape {v.shape}")

        if grid_config:
            xmin, xmax = grid_config.xmin, grid_config.xmax
            if np.any(v < xmin) or np.any(v > xmax):
                raise ValueError(f"Collocation points must be in [{xmin}, {xmax}]")

            num_points = len(v)
            min_points = max(5, grid_config.Nx // 20)
            max_points = grid_config.Nx

            if num_points < min_points:
                warnings.warn(
                    f"Few collocation points ({num_points} < {min_points}) may reduce accuracy",
                    UserWarning,
                )

            if num_points > max_points:
                warnings.warn(
                    f"Many collocation points ({num_points} > {max_points}) may be inefficient",
                    UserWarning,
                )

        if len(np.unique(v)) != len(v):
            warnings.warn("Duplicate collocation points detected", UserWarning)

        if len(v) > 1:
            spacing = np.diff(np.sort(v.flatten()))
            min_spacing = np.min(spacing)
            max_spacing = np.max(spacing)

            if max_spacing / min_spacing > 10:
                warnings.warn(
                    f"Irregular collocation point distribution (spacing ratio: {max_spacing / min_spacing:.1f})",
                    UserWarning,
                )

        return self

    model_config = ConfigDict(arbitrary_types_allowed=True, validate_assignment=True)


class ExperimentConfig(BaseConfig):
    """
    A record of one experiment: its grid, its arrays and its metadata.

    It saves nothing: ``output_dir``, ``save_arrays`` and ``save_plots`` are recorded for the caller to act on.
    """

    grid_config: MFGGridConfig = Field(..., description="Grid configuration")
    arrays: MFGArrays | None = Field(None, description="Solution arrays (if available)")
    collocation: CollocationConfig | None = Field(None, description="Collocation configuration")

    experiment_name: str = Field(..., min_length=1, description="Experiment name")
    description: str | None = Field(None, description="Experiment description")
    researcher: str = Field("", description="Researcher name")
    tags: list = Field(default_factory=list, description="Experiment tags")

    output_dir: str = Field("./results", description="Output directory")
    save_arrays: bool = Field(True, description="Whether to save solution arrays")
    save_plots: bool = Field(True, description="Whether to save visualization plots")

    @field_validator("experiment_name")
    @classmethod
    def validate_experiment_name(cls, v: str) -> str:
        """A name holds letters, digits, ``_``, ``-`` and ``.`` only, so that it can name a file."""
        import re

        if not re.match(r"^[a-zA-Z0-9_\-\.]+$", v):
            raise ValueError("Experiment name must contain only letters, numbers, _, -, and .")
        return v

    @model_validator(mode="after")
    def validate_experiment_consistency(self) -> ExperimentConfig:
        """Warn where the arrays or the collocation points were checked against another grid."""
        grid_config = self.grid_config
        arrays = self.arrays
        collocation = self.collocation

        if arrays and arrays.grid_config != grid_config:
            warnings.warn(
                "Array grid configuration differs from experiment grid configuration",
                UserWarning,
            )

        if collocation and collocation.grid_config != grid_config:
            warnings.warn(
                "Collocation grid configuration differs from experiment grid configuration",
                UserWarning,
            )

        return self

    def to_notebook_metadata(self) -> dict[str, Any]:
        """The metadata, the grid and the arrays' statistics, without the arrays."""
        metadata: dict[str, Any] = {
            "experiment_name": self.experiment_name,
            "description": self.description,
            "researcher": self.researcher,
            "tags": self.tags,
            "grid_config": self.grid_config.model_dump(),
        }

        if self.arrays:
            metadata["solution_statistics"] = self.arrays.get_solution_statistics()

        if self.collocation:
            metadata["collocation_points"] = len(self.collocation.points)

        return metadata

    model_config = ConfigDict(arbitrary_types_allowed=True, validate_assignment=True)
