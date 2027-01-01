"""
Enhanced exception classes for MFGarchon with helpful error messages and user guidance.

This module provides specialized exception classes that give users clear,
actionable error messages with suggested solutions.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np


def _as_it_was(cls: type[BaseException], args: tuple[Any, ...], state: dict[str, Any]) -> BaseException:
    made = cls.__new__(cls, *args)
    made.__dict__.update(state)
    return made


class MFGSolverError(Exception):
    """
    Base exception for MFG solver errors with helpful context and suggestions.

    This exception class provides structured error information including:
    - Clear error description
    - Solver context information
    - Suggested actions for resolution
    - Optional diagnostic data
    """

    def __init__(
        self,
        message: str,
        solver_name: str | None = None,
        suggested_action: str | None = None,
        error_code: str | None = None,
        diagnostic_data: dict[str, Any] | None = None,
    ):
        self.solver_name = solver_name or "Unknown Solver"
        self.suggested_action = suggested_action
        self.error_code = error_code
        self.diagnostic_data = diagnostic_data or {}

        # Format comprehensive error message
        full_message = f"[{self.solver_name}] {message}"

        if self.suggested_action:
            full_message += f"\nSuggestion: {self.suggested_action}"

        if self.error_code:
            full_message += f"\nError Code: {self.error_code}"

        if self.diagnostic_data:
            full_message += "\nDiagnostic Information:"
            for key, value in self.diagnostic_data.items():
                full_message += f"\n   • {key}: {value}"

        super().__init__(full_message)

    def __reduce__(self) -> tuple[Any, ...]:
        """Pickle rebuilds an exception by calling its class with the message alone, which no subclass here takes. So it
        is rebuilt without the constructor: a worker of a process pool can hand one back."""
        return _as_it_was, (type(self), self.args, self.__dict__)


class ConvergenceError(MFGSolverError, RuntimeError):
    """An iterative solve stopped without converging, so the iterate it reached is not the answer.

    The one convergence-failure class: ``mfgarchon.utils.ConvergenceError`` and
    ``mfgarchon.alg.numerical.hjb_solvers.ConvergenceError`` are this class. It is a ``RuntimeError`` too.

    Attributes:
        solver_type: The solve that stopped ("newton", "fixed_point", "policy_iteration", ...).
        iterations: Steps the returned iterate took.
        residual: That iterate's residual, in the solve's own measure.
    """

    def __init__(
        self,
        solver_type: str,
        iterations: int,
        residual: float,
        message: str = "",
        *,
        solver_name: str | None = None,
    ):
        self.solver_type = solver_type
        self.iterations = iterations
        self.residual = residual
        # MFGSolverError's fields, set here rather than through its __init__: that one decorates the message with
        # a solver prefix and an error-code line, and this class's message is what callers match and show.
        self.solver_name = solver_name or "Unknown Solver"
        self.suggested_action = None
        self.error_code = "CONVERGENCE_FAILURE"
        self.diagnostic_data = {}
        Exception.__init__(
            self,
            message
            or f"{solver_type} solver failed to converge after {iterations} iterations (residual: {residual:.2e})",
        )


@dataclass(frozen=True)
class InnerSolveFailure:
    """A time step whose solve stopped short of its tolerance.

    ``residual`` is the solver's own measure of where its solve stopped, compared with ``tolerance``, and
    ``measure`` names it: the solvers measure different quantities (a residual norm of the iterate returned, the
    size of the last step, a policy change), so a reader compares ``residual`` with its own ``tolerance`` and never
    with another solver's. ``steps`` is how many steps the solve took, which HJB-FDM reads from the iterates that
    its inner solver tested (`HJBStep.solved`), and ``reason`` says why the solve stopped.
    """

    t_idx: int
    residual: float
    tolerance: float
    steps: int
    reason: str
    measure: str


#: What a solver does when an inner solve stops without converging. "raise", the default, refuses the iterate.
#: "record" keeps it, appends the failure to the solver's record, and warns; a coupled solve sets it on its solvers for
#: its sweeps and reads the record at its verdict.
INNER_FAILURE_POLICIES: tuple[str, ...] = ("raise", "record")


def report_inner_failure(
    failure: object,
    message: str,
    *,
    solver: str,
    steps: int,
    residual: float,
    policy: str = "raise",
    record: list | None = None,
    on_raise: str = "",
    on_record: str = "",
    stacklevel: int = 2,
) -> None:
    """The one owner of an inner iteration that stopped without converging.

    A member hands its failure here and says nothing itself. The failure carries its own ``message``, and the owner
    decides by ``policy``:
    - "raise", the default: a ``ConvergenceError`` whose text is ``message`` and ``on_raise``, carrying ``solver``,
      ``steps`` and ``residual``;
    - "record": ``failure`` is appended to ``record``, a list its caller reads, and one ``RuntimeWarning`` says
      ``message`` and ``on_record``.

    ``residual`` is in the member's own measure, NaN for one that has none. ``stacklevel`` is ``warnings.warn``'s,
    counted from the caller of this function.
    """
    if policy == "raise":
        raise ConvergenceError(solver, steps, residual, message + on_raise)
    if policy != "record":
        raise ValueError(f"{solver}: an inner failure's policy is {policy!r}; it is 'raise' or 'record' (#2644).")
    if record is None:
        # Dropping it would leave the solve's record empty, so a coupler reading it would certify over this step.
        raise RuntimeError(
            f"{solver}: an inner failure to be recorded has no record to go to, because this solve began none. A "
            "solver whose inner solve iterates begins one on entry (#2644)."
        )
    record.append(failure)
    warnings.warn(message + on_record, RuntimeWarning, stacklevel=stacklevel + 1)


class ConfigurationError(MFGSolverError):
    """Exception raised when solver configuration is invalid."""

    def __init__(
        self,
        parameter_name: str,
        provided_value: Any,
        expected_type: type | None = None,
        valid_range: tuple | None = None,
        solver_name: str | None = None,
    ):
        diagnostic_data = {
            "parameter": parameter_name,
            "provided_value": str(provided_value),
            "provided_type": type(provided_value).__name__,
        }

        if expected_type:
            diagnostic_data["expected_type"] = expected_type.__name__

        if valid_range:
            diagnostic_data["valid_range"] = f"[{valid_range[0]}, {valid_range[1]}]"

        # Generate specific suggestions based on the configuration error
        suggested_action = _generate_configuration_suggestions(
            parameter_name, provided_value, expected_type, valid_range
        )

        message = f"Invalid configuration for parameter '{parameter_name}'"

        super().__init__(
            message=message,
            solver_name=solver_name,
            suggested_action=suggested_action,
            error_code="INVALID_CONFIGURATION",
            diagnostic_data=diagnostic_data,
        )


class SolutionNotAvailableError(MFGSolverError):
    """Exception raised when trying to access solution before solving."""

    def __init__(
        self,
        operation_attempted: str,
        solver_name: str | None = None,
        solver_state: str | None = None,
    ):
        diagnostic_data = {
            "attempted_operation": operation_attempted,
            "solver_state": solver_state or "not_solved",
        }

        suggested_action = f"Call solve() method first before attempting '{operation_attempted}'"

        message = f"Cannot perform '{operation_attempted}' - solver has not been run"

        super().__init__(
            message=message,
            solver_name=solver_name,
            suggested_action=suggested_action,
            error_code="SOLUTION_NOT_AVAILABLE",
            diagnostic_data=diagnostic_data,
        )


class DimensionMismatchError(MFGSolverError):
    """Exception raised when array dimensions don't match expected values."""

    def __init__(
        self,
        array_name: str,
        provided_shape: tuple,
        expected_shape: tuple,
        solver_name: str | None = None,
        context: str | None = None,
    ):
        diagnostic_data = {
            "array_name": array_name,
            "provided_shape": str(provided_shape),
            "expected_shape": str(expected_shape),
            "dimension_mismatch": _describe_dimension_mismatch(provided_shape, expected_shape),
        }

        if context:
            diagnostic_data["context"] = context

        suggested_action = _generate_dimension_suggestions(array_name, provided_shape, expected_shape)

        message = f"Dimension mismatch for {array_name}"

        super().__init__(
            message=message,
            solver_name=solver_name,
            suggested_action=suggested_action,
            error_code="DIMENSION_MISMATCH",
            diagnostic_data=diagnostic_data,
        )


class NumericalInstabilityError(MFGSolverError):
    """Exception raised when numerical instability is detected."""

    def __init__(
        self,
        instability_type: str,
        iteration_number: int | None = None,
        problematic_values: dict[str, Any] | None = None,
        solver_name: str | None = None,
    ):
        diagnostic_data = {"instability_type": instability_type}

        if iteration_number is not None:
            diagnostic_data["iteration"] = str(iteration_number)

        if problematic_values:
            diagnostic_data.update(problematic_values)

        suggested_action = _generate_stability_suggestions(instability_type, problematic_values)

        message = f"Numerical instability detected: {instability_type}"

        super().__init__(
            message=message,
            solver_name=solver_name,
            suggested_action=suggested_action,
            error_code="NUMERICAL_INSTABILITY",
            diagnostic_data=diagnostic_data,
        )


# Helper functions for generating specific suggestions


def _generate_configuration_suggestions(
    parameter_name: str,
    provided_value: Any,
    expected_type: type | None,
    valid_range: tuple | None,
) -> str:
    """Generate specific suggestions for configuration errors."""

    suggestions = []

    if expected_type and not isinstance(provided_value, expected_type):
        suggestions.append(f"Convert {parameter_name} to {expected_type.__name__}")

    if valid_range and isinstance(provided_value, int | float):
        if provided_value < valid_range[0]:
            suggestions.append(f"Increase {parameter_name} to at least {valid_range[0]}")
        elif provided_value > valid_range[1]:
            suggestions.append(f"Decrease {parameter_name} to at most {valid_range[1]}")

    # Common parameter-specific suggestions
    if "tolerance" in parameter_name.lower() and isinstance(provided_value, int | float):
        if provided_value <= 0:
            suggestions.append("Tolerance must be positive")
        elif provided_value > 1e-2:
            suggestions.append("Consider smaller tolerance for better accuracy")

    if "iteration" in parameter_name.lower() and isinstance(provided_value, int | float):
        if provided_value <= 0:
            suggestions.append("Number of iterations must be positive")
        elif provided_value < 5:
            suggestions.append("Consider at least 5 iterations for meaningful convergence")

    return " | ".join(suggestions) if suggestions else f"Check {parameter_name} value and try again"


def _describe_dimension_mismatch(provided_shape: tuple, expected_shape: tuple) -> str:
    """Describe the specific nature of dimension mismatch."""

    if len(provided_shape) != len(expected_shape):
        return f"Wrong number of dimensions: got {len(provided_shape)}, expected {len(expected_shape)}"

    mismatches = []
    for i, (provided, expected) in enumerate(zip(provided_shape, expected_shape, strict=False)):
        if provided != expected:
            mismatches.append(f"axis {i}: got {provided}, expected {expected}")

    return " | ".join(mismatches)


def _generate_dimension_suggestions(array_name: str, provided_shape: tuple, expected_shape: tuple) -> str:
    """Generate specific suggestions for dimension errors."""

    if "warm_start" in array_name.lower():
        return f"Ensure warm start data matches problem dimensions: reshape to {expected_shape}"

    if len(provided_shape) < len(expected_shape):
        return f"Add missing dimensions to {array_name}: reshape or expand to {expected_shape}"
    elif len(provided_shape) > len(expected_shape):
        return f"Remove extra dimensions from {array_name}: reshape to {expected_shape}"
    else:
        return f"Reshape {array_name} to match problem grid: {expected_shape}"


def _generate_stability_suggestions(instability_type: str, problematic_values: dict[str, Any] | None) -> str:
    """Generate suggestions for numerical stability issues."""

    if "nan" in instability_type.lower():
        return "Check for: 1) Division by zero, 2) Invalid initial conditions, 3) Too large time steps"
    elif "inf" in instability_type.lower():
        return "Reduce: 1) Time step size, 2) Parameter values, 3) Initial condition magnitudes"
    elif "oscillation" in instability_type.lower():
        return "Try: 1) Increase damping parameter, 2) Reduce time step, 3) Better initial guess"
    elif "divergence" in instability_type.lower():
        return "Consider: 1) Smaller time steps, 2) More conservative parameters, 3) Improved regularization"
    else:
        return "Check numerical parameters and consider using more stable solver settings"


# Convenience functions for common error scenarios


def validate_solver_state(solver, operation_name: str):
    """Validate that solver has been run before accessing results."""
    if not getattr(solver, "_solution_computed", False):
        raise SolutionNotAvailableError(
            operation_attempted=operation_name,
            solver_name=getattr(solver, "__class__", type(solver)).__name__,
        )


def validate_array_dimensions(
    array: np.ndarray, expected_shape: tuple, array_name: str, solver_name: str | None = None
):
    """Validate that array has expected dimensions."""
    if array.shape != expected_shape:
        raise DimensionMismatchError(
            array_name=array_name,
            provided_shape=array.shape,
            expected_shape=expected_shape,
            solver_name=solver_name,
        )


def validate_parameter_value(
    value: Any,
    parameter_name: str,
    expected_type: type | None = None,
    valid_range: tuple | None = None,
    solver_name: str | None = None,
):
    """Validate parameter value and type."""
    if expected_type and not isinstance(value, expected_type):
        raise ConfigurationError(
            parameter_name=parameter_name,
            provided_value=value,
            expected_type=expected_type,
            solver_name=solver_name,
        )

    if valid_range and isinstance(value, int | float):
        if not (valid_range[0] <= value <= valid_range[1]):
            raise ConfigurationError(
                parameter_name=parameter_name,
                provided_value=value,
                valid_range=valid_range,
                solver_name=solver_name,
            )


def check_numerical_stability(
    array: np.ndarray, array_name: str, iteration: int | None = None, solver_name: str | None = None
):
    """Check array for numerical stability issues."""
    problematic_values = {}

    if np.any(np.isnan(array)):
        problematic_values["nan_count"] = np.sum(np.isnan(array))
        instability_type = "NaN values detected"
    elif np.any(np.isinf(array)):
        problematic_values["inf_count"] = np.sum(np.isinf(array))
        instability_type = "Infinite values detected"
    elif np.any(np.abs(array) > 1e10):
        problematic_values["max_magnitude"] = f"{np.max(np.abs(array)):.2e}"
        instability_type = "Extremely large values detected"
    else:
        return  # All good

    problematic_values["array_name"] = array_name

    raise NumericalInstabilityError(
        instability_type=instability_type,
        iteration_number=iteration,
        problematic_values=problematic_values,
        solver_name=solver_name,
    )


# General library exceptions, for non-solver errors (I/O, configuration, dependencies)


class LibraryError(Exception):
    """Base exception for general library errors (not solver-specific).

    Use this for errors in:
    - File I/O operations
    - Configuration loading
    - Dependency management
    - General utilities

    For solver-specific errors, use MFGSolverError hierarchy instead.
    """


class FileOperationError(LibraryError):
    """Raised when file I/O operation fails.

    Examples:
        - Cannot read/write checkpoint file
        - Invalid file format
        - Permission denied
    """


class InvalidConfigurationError(LibraryError):
    """Raised when configuration file or parameters are invalid.

    This is for general configuration errors. For solver parameter
    validation, use ConfigurationError (from MFGSolverError hierarchy).

    Examples:
        - Missing required configuration file
        - Invalid YAML/JSON syntax
        - Missing required configuration keys
    """


class DependencyMissingError(LibraryError):
    """Raised when required dependency is unavailable.

    Examples:
        - JAX not installed when required
        - Incompatible library version detected
        - Missing optional dependency without fallback
    """
