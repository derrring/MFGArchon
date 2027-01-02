"""A coupled solve's result, built in one place for every coupled route.

Every coupling route returns one `SolverResult`. The fields every route has are decided here, from what the route
hands over:

- `SweepRecord`: each sweep's change, per component, as `sweep_change` measured it. The iteration count, the absolute
  histories, the relative histories in the metadata, and each component's own histories are read from it.
- `DensityRecord`: what produced the density a solve publishes, and so whether its drift is a measurement.
- `mass_conservation_error`: the drift of the mass the route's model conserves, per component and at the top level.
- `refuse_components_off_one_grid`: a route with a component axis pairs its components' levels step for step and
  holds one array per field, so its components share one time grid and one shape.
- `coupled_result`: the `SolverResult`, U and M with a leading component axis on a route that has one.

What only one route decides, such as Newton's counters or FixedPoint's damping schedules, it hands over as metadata
of its own.
"""

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING, Any

import numpy as np

from mfgarchon.geometry.boundary import BCType, BoundaryConditions
from mfgarchon.geometry.protocol import how_points_differ
from mfgarchon.utils.solver_result import SolverResult

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mfgarchon.config.damping import DampingPolicy

#: The walls that mass can cross in the FP equation
_OPEN_WALLS = frozenset({BCType.DIRICHLET, BCType.ROBIN, BCType.FLUX})

_KEYS = ("l2distu_abs", "l2distm_abs", "l2distu_rel", "l2distm_rel")


class MassInvariant(Enum):
    """Which mass a route's model conserves, which its `mass_conservation_error` measures the drift of."""

    EACH = "each"
    """Each component's own mass: the components exchange none, as MultiPopulation's populations. The top level is the
    worst component's drift, since a total can hide two drifts that cancel."""

    TOTAL = "total"
    """The total over components: the components exchange mass, as RegimeSwitching's regimes through Q, whose rows sum
    to zero (`RegimeSwitchingConfig.validate` refuses a Q whose rows do not), and Graph's nodes through a coupling whose
    FP sources sum to zero over the nodes. The default couplings' do on an adjacency whose weighted in-degree equals its
    out-degree at every node, a symmetric one or a directed cycle among them. An adjacency where the two differ at some
    node changes the total by design, as a custom ``coupling_fp`` can, and its drift is then the coupling's net source.
    A component's own drift is partly the exchange."""


class DensityRecord:
    """What produced the density a coupled solve publishes, and from it whether that density is measured: the one
    decider every coupled route asks. A route keeps one per solve and counts on it each event that hands the solve a
    density of its own making.
    """

    def __init__(self) -> None:
        #: FP outputs the FP-output rule published on a stop
        self.fp_outputs_published = 0
        #: Fixed-point updates carried forward
        self.updates = 0
        #: Newton steps that moved the iterate (`NewtonRun.steps_taken`)
        self.newton_steps = 0

    @property
    def measured(self) -> bool:
        """Whether the density the solve publishes is one it produced: an FP output it published, an iterate a
        fixed-point update carried forward, or one a Newton step moved. The start, cold or warm, is not, nor a density
        a stop publishes as it was handed before any of these."""
        return self.fp_outputs_published > 0 or self.updates > 0 or self.newton_steps > 0


class SweepRecord:
    """Each sweep's change, per component, as `sweep_change` measured it: what a coupled result's iteration count and
    histories are read from.

    A route records every sweep it runs: `measured` with the sweep's changes, or `diverged` for a sweep that stopped
    before its change was measured. The diverged sweep counts, and its entries are NaN, so a diverged solve's final
    change is not the last finite sweep's.
    """

    def __init__(self, components: int) -> None:
        self._components = components
        self._sweeps: list[list[dict[str, float]]] = []

    def measured(self, per_component: Sequence[Mapping[str, float]]) -> None:
        if len(per_component) != self._components:
            raise ValueError(f"SweepRecord: a sweep of {len(per_component)} components, of {self._components}")
        self._sweeps.append([{key: float(change[key]) for key in _KEYS} for change in per_component])

    def diverged(self) -> None:
        self._sweeps.append([dict.fromkeys(_KEYS, float("nan")) for _ in range(self._components)])

    @property
    def iterations(self) -> int:
        return len(self._sweeps)

    def history(self, key: str) -> np.ndarray:
        """Per sweep, the worst component's ``key``: the change the verdict reads (`worst_sweep_change`)."""
        if not self._sweeps:
            return np.zeros(0)
        return np.max(np.array([[change[key] for change in sweep] for sweep in self._sweeps]), axis=1)

    def per_component(self) -> list[dict[str, np.ndarray]]:
        """Each component's own histories."""
        return [
            {key: np.array([sweep[k][key] for sweep in self._sweeps]) for key in _KEYS} for k in range(self._components)
        ]


def _mass_history(M: Any, problem: Any) -> np.ndarray | None:
    """The total mass at each time level, on the problem's own measure, `MFGProblem.spatial_measure`, or None where that
    is no measure of the domain: a point average, or ``uniform-cell``, whose equal weights on scattered points no
    solver conserves."""
    measure = problem.spatial_measure()
    if measure.is_an_average or measure.name == "uniform-cell":
        return None
    return np.asarray(measure.integrate(M), dtype=float)


def _the_equation_can_change_the_mass(problem: Any, fp_solver: Any) -> bool:
    """Whether the problem has a ``source_term_fp``, or the walls declare an exit (DIRICHLET), a ROBIN or a FLUX: by their
    types, and not by what their data come to. The walls are those the solver was handed, else the problem's. A solver's
    own reading of the problem's is not asked for, since it can refuse, and the solve is over."""
    if problem.source_term_fp is not None:
        return True
    of_the_solver = (getattr(fp_solver, name, None) for name in ("boundary_conditions", "_boundary_conditions"))
    handed = [bc for bc in of_the_solver if isinstance(bc, BoundaryConditions)]
    bc = handed[0] if handed else problem.get_boundary_conditions()
    return bc is not None and not _OPEN_WALLS.isdisjoint([*(s.bc_type for s in bc.segments), bc.default_bc])


def _drift(mass: np.ndarray) -> float | None:
    initial = float(mass[0])
    return float(np.max(np.abs(mass / initial - 1.0))) if 0.0 < initial < np.inf else None


def mass_conservation_error(
    Ms: Sequence[Any],
    problems: Sequence[Any],
    fp_solvers: Sequence[Any],
    *,
    invariant: MassInvariant,
    measured: bool,
) -> tuple[float | None, list[float | None]]:
    """``(top level, per component)``: max over t of ``|mass(t) / mass(0) - 1|``, the drift from the initial mass.

    None means not measured, which is not 0.0:
    - ``measured`` is False when the density is not one this solve produced (`DensityRecord.measured`): M is then the
      cold start or a warm start;
    - a component whose equation can itself change the mass has a drift that need be no error
      (`_the_equation_can_change_the_mass`);
    - a component whose density is not finite has no drift to measure: a solve the FP-output rule or the post-update
      rule stopped publishes it with its bad values kept. That component's figure is None and the other components'
      stand; the top level is then None, since the worst drift, or the total's, is not known;
    - a published density of that kind can start from a level of no positive, finite mass, and there is no drift from it;
    - a problem whose measure is an average has no total mass (`_mass_history`).
    """
    if not measured:
        return None, [None] * len(Ms)
    histories = [
        None
        if _the_equation_can_change_the_mass(problem, solver) or not np.all(np.isfinite(np.asarray(M, dtype=float)))
        else _mass_history(M, problem)
        for M, problem, solver in zip(Ms, problems, fp_solvers, strict=True)
    ]
    per_component = [None if mass is None else _drift(mass) for mass in histories]
    if invariant is MassInvariant.EACH:
        if any(drift is None for drift in per_component):
            return None, per_component
        return max(per_component), per_component
    if any(mass is None for mass in histories):
        return None, per_component
    return _drift(np.sum(histories, axis=0)), per_component


def refuse_components_off_one_grid(
    problems: Sequence[Any], shapes: Sequence[tuple[int, ...]], *, reader: str, component: str
) -> None:
    """Refuse, by name and before the first sweep, components that do not share one time grid, one iterate shape and the
    points it is held at.

    - **The time grid, (T, Nt), compared exactly.** A route reads every other component's level at the step it is
      solving, by index: RegimeSwitching's sources read regime j's level ``round(t / dt_k)``, so regimes with
      different time steps would be coupled at different times.
    - **The shape.** The result holds every component's U and M in one array each, of shape ``(K, Nt + 1, *shape)``.
    - **The points** (`how_points_differ`). A route reads the other components at a point by its index.
    """
    times = [(problem.T, problem.Nt) for problem in problems]
    late = [k for k in range(1, len(times)) if times[k] != times[0]]
    if late:
        raise ValueError(
            f"{reader}: {component}(s) {late} step through time other than {component} 0's: (T, Nt) "
            f"{[times[k] for k in late]} against {times[0]}, compared exactly. The route reads every other {component}'s "
            f"level by its step index, so the {component}s of one solve share one time grid (#2997)."
        )
    differ = [k for k in range(1, len(shapes)) if shapes[k] != shapes[0]]
    if differ:
        raise ValueError(
            f"{reader}: {component}(s) {differ} have an iterate of shape {[shapes[k] for k in differ]} against "
            f"{component} 0's {shapes[0]}. The result holds every {component}'s U and M in one array each, of shape "
            f"(K, Nt + 1, *shape), so the {component}s of one solve share one grid size (#2997)."
        )
    for k in range(1, len(problems)):
        how = how_points_differ(problems[k].geometry, problems[0].geometry)
        if how is not None:
            raise ValueError(
                f"{reader}: {component} {k} and {component} 0 do not lie on the same points: {how}. The route reads the "
                f"other {component}s at a point by its index, so it would couple one place of {component} {k} to another "
                f"place of {component} 0. Build every {component}'s problem on one geometry."
            )


def coupled_result(
    *,
    U: Any,
    M: Any,
    record: SweepRecord,
    converged: bool,
    reason: str,
    solver_name: str,
    damping: DampingPolicy,
    problems: Sequence[Any],
    fp_solvers: Sequence[Any],
    fp_output_available: bool,
    component_names: Sequence[str] | None = None,
    invariant: MassInvariant | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> SolverResult:
    """The `SolverResult` of a coupled solve.

    A route with a component axis passes ``component_names``, its ``invariant``, and U and M as one array per
    component; its result's U and M are those arrays stacked, of shape ``(K, Nt + 1, *shape)``, and ``components`` is
    K. A single-pair route passes U and M as arrays, and its ``components`` is None.

    ``reason`` is the stop the route's verdict gave: `check_convergence_criteria`'s reason, a divergence, or the
    route's own stop. A refusal over failed inner steps replaces it afterwards, in `verdict_reads_inner_failures`.
    """
    components = None if component_names is None else len(component_names)
    if components is None:
        Us, Ms = [U], [M]
        invariant = MassInvariant.EACH
    else:
        if invariant is None:
            raise ValueError(f"{solver_name}: a route with a component axis declares the mass its model conserves")
        Us, Ms = list(U), list(M)
    top, per_component_mass = mass_conservation_error(
        Ms,
        problems,
        fp_solvers,
        invariant=invariant,
        measured=fp_output_available,
    )
    result_metadata: dict[str, Any] = {
        "convergence_reason": reason,
        "l2distu_rel": record.history("l2distu_rel"),
        "l2distm_rel": record.history("l2distm_rel"),
        "damping": damping,
    }
    if components is not None:
        result_metadata["component_names"] = list(component_names)
        result_metadata["per_component"] = [
            {**histories, "mass_conservation_error": drift}
            for histories, drift in zip(record.per_component(), per_component_mass, strict=True)
        ]
    for key, value in (metadata or {}).items():
        if key in result_metadata:
            raise ValueError(f"{solver_name}: metadata key {key!r} is the result owner's")
        result_metadata[key] = value
    return SolverResult(
        U=Us[0] if components is None else np.stack(Us),
        M=Ms[0] if components is None else np.stack(Ms),
        iterations=record.iterations,
        error_history_U=record.history("l2distu_abs"),
        error_history_M=record.history("l2distm_abs"),
        solver_name=solver_name,
        converged=converged,
        metadata=result_metadata,
        mass_conservation_error=top,
        components=components,
    )
