from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

    from mfgarchon.core.mfg_problem import MFGProblem
    from mfgarchon.geometry import BoundaryConditions
    from mfgarchon.geometry.implicit import ImplicitDomain

try:  # pragma: no cover - optional SciPy dependency
    from scipy.stats import gaussian_kde

    SCIPY_AVAILABLE = True
except ImportError:  # pragma: no cover - graceful fallback when SciPy missing
    gaussian_kde = None
    SCIPY_AVAILABLE = False

from mfgarchon.geometry.base import CartesianGrid
from mfgarchon.geometry.boundary.applicator_particle import CONTACT_EPS, ParticleApplicator
from mfgarchon.geometry.boundary.types import BCType
from mfgarchon.geometry.grids.tensor_grid import geometry_grid_axes
from mfgarchon.geometry.protocols.topology import periodic_axes
from mfgarchon.operators.differential.constructors import require_uniform_grid
from mfgarchon.types.callable_protocols import (
    COEFFICIENT_SLOTS,
    VOLATILITY_SLOTS,
    _remembered,
    coordinate_tuple,
    moving_points,
)
from mfgarchon.utils.mfg_logging import get_logger
from mfgarchon.utils.non_finite_read import refuse_a_non_finite_read
from mfgarchon.utils.numerical.particle import (
    interpolate_grid_to_particles,
    sample_from_density,
)
from mfgarchon.utils.numerical.quadrature import integrate_on_weights
from mfgarchon.utils.pde_coefficients import (
    resolve_volatility_override,
    scalar_volatility,
)

from .base_fp import BaseFPSolver, DriftConvention
from .fp_particle_bc import MAX_REFLECTIONS
from .fp_particle_bc import get_topology_per_dimension as _get_topology
from .fp_particle_bc import needs_segment_aware_bc as _needs_segment_bc
from .fp_particle_bc import reflect_at_first_contacts as _reflect_at_first_contacts
from .fp_particle_density import generate_brownian_increment as _gen_brownian
from .particle_result import FPParticleResult

logger = get_logger(__name__)


class KDENormalization(StrEnum):
    """Whether the reconstruction's own mass drift is corrected.

    A particle method carries no mass -- positions have no scale -- so the caller's mass is put back at every
    reconstruction, always. This chooses only whether the reconstruction's per-step drift is corrected as well:

    - ``NONE`` -- multiply every kernel slice by one factor, calibrated on the solve's first kernel slice. The
      reconstruction's own drift stays visible. A deposited slice has no drift and is pinned, as under ``ALL``.
      **The default.**
    - ``ALL`` -- pin every slice to the caller's mass times the surviving fraction N_t/N_0. On a closed domain the
      mass is then constant by construction, and says nothing about the reconstruction.
    """

    NONE = "none"  # One calibrated factor; the reconstruction's drift stays visible. DEFAULT.
    ALL = "all"  # Pin every slice to the caller's mass x N_t/N_0, see the class docstring.


class KDEMethod(StrEnum):
    """Density estimation method from particles.

    Different methods handle boundary bias differently:
    - STANDARD: No boundary correction (at a wall it reads about half the density)
    - REFLECTION: Ghost particles via reflection (has boundary/adjacent redistribution)
    - RENORMALIZATION: Truncated kernel normalization (has boundary spikes)
    - BETA: Beta kernel (Chen 1999) - smooth, optimal MSE, recommended
    - CIC: Cloud-in-Cell deposition - exact mass conservation, O(h^2) accuracy

    Reference:
        Chen, S. X. (1999). "Beta kernel estimators for density functions."
        Computational Statistics & Data Analysis, 31(2), 131-145.
        Hockney & Eastwood (1988). "Computer Simulation Using Particles", Ch. 5.
    """

    STANDARD = "standard"  # Standard KDE, no boundary correction
    REFLECTION = "reflection"  # Reflection/ghost particle method (Schuster 1985)
    RENORMALIZATION = "renormalization"  # Kernel renormalization method
    BETA = "beta"  # Beta kernel (Chen 1999) - recommended for bounded domains
    CIC = "cic"  # Cloud-in-Cell: exact mass conservation


def _box_slack(box: np.ndarray) -> float:
    """How far a domain's bounding box may be from the grid's ``box`` and still count as it, on the grid's scale."""
    return 1e-12 * max(1.0, float(np.abs(box).max()))


def _same_box(domain: ImplicitDomain, dimension: int, bounds: list[tuple[float, float]]) -> bool:
    """Whether ``domain``'s bounding box is the grid's box, to a slack relative to the grid's scale: the one comparison
    the contact loop's box refusal and its owner of the domain read."""
    box = np.asarray(domain.get_bounding_box(), dtype=float).reshape(dimension, 2)
    grid = np.asarray(bounds, dtype=float).reshape(dimension, 2)
    return not bool(np.any(np.abs(grid - box) > _box_slack(grid)))


class _IndexPreservingTrajectory:
    """The trajectory ``preserve_indices=True`` asks for: particle j keeps row j in every slice, NaN once absorbed.

    The step loop keeps compact arrays of the live particles. This keeps the original index of each live row and a
    full-size slice per step, which the solve returns as its trajectory. Every CPU particle path uses it; the GPU
    path refuses a segment-aware BC.
    """

    def __init__(self, initial: np.ndarray, n_slices: int) -> None:
        self._shape = initial.shape
        self._alive = np.arange(initial.shape[0])
        self.slices: list[np.ndarray] = [np.full(self._shape, np.nan) for _ in range(n_slices)]
        self.record(0, initial, None)

    def record(self, t: int, alive_particles: np.ndarray, absorbed_mask: np.ndarray | None) -> None:
        """Slice ``t`` from the live particles after a step; ``absorbed_mask`` marks the rows of the step's input that left."""
        if absorbed_mask is not None and np.any(absorbed_mask):
            self._alive = self._alive[~absorbed_mask]
        full = np.full(self._shape, np.nan)
        full[self._alive] = alive_particles
        self.slices[t] = full


class FPParticleSolver(BaseFPSolver):
    """
    Particle-based Fokker-Planck solver using Monte Carlo sampling and KDE.

    This solver samples particles from the initial distribution, evolves them
    using SDE dynamics, and reconstructs the density on a grid using KDE.

    Density Modes:
        - "grid_only" (default): Store only grid density M
        - "hybrid": Store both grid density M and particle positions for direct queries
        - "query_only": Store only particles (grid density computed on-demand)

        hybrid and query_only answer density queries at arbitrary points.

    Boundary Conditions:
        A BC passed as ``boundary_conditions`` is this solver's own. Otherwise the problem's shared BC, from its one
        owner (`MFGProblem.get_boundary_conditions`): the geometry's, a components BC on a geometry that declares
        none, an empty one on a torus, or a default the geometry answers of its own (a grid after
        ``set_boundary_conditions(None)``). A problem with none on any channel is otherwise refused by name.

    Geometry:
        A `CartesianGrid` with uniform spacing, or a geometry that is not a grid, such as a `Hyperrectangle`. A
        `CartesianGrid` with an uneven axis is refused at construction.
    """

    # Scheme family trait for duality validation
    from mfgarchon.alg.base_solver import SchemeFamily

    _scheme_family = SchemeFamily.GENERIC  # Particle methods don't fit standard families

    # The default is VALUE_FUNCTION: the solver takes U via `drift_field` and forms the drift from grad(U) in
    # `_advective_drift`. With `drift_is_precomputed=True` the nD path interpolates a velocity instead; the 1D CPU and
    # GPU paths refuse it.
    _drift_convention = DriftConvention.VALUE_FUNCTION

    # A particle wall reflects (no-flux, Neumann, reflecting: see reflective_types) or absorbs (Dirichlet: a particle
    # that crosses it is removed, or marked NaN under preserve_indices). Robin is refused. A periodic axis is the
    # geometry's, not a BC type.
    _SUPPORTED_BC_TYPES: frozenset = frozenset({BCType.NO_FLUX, BCType.NEUMANN, BCType.REFLECTING, BCType.DIRICHLET})

    #: No FP solver applies a Neumann value, so this stays False. It is not reached with one:
    #: BaseFPSolver reads a shared NEUMANN(0) as zero flux and refuses a shared NEUMANN(g != 0)
    #: and an explicit one.
    honors_inhomogeneous_neumann: bool = False

    def __init__(
        self,
        problem: MFGProblem,
        num_particles: int = 5000,
        kde_bandwidth: Any = "scott",
        kde_normalization: KDENormalization | str = KDENormalization.NONE,
        kde_method: KDEMethod | str = KDEMethod.REFLECTION,
        kde_boundary_smoothing: bool = True,
        density_mode: Literal["grid_only", "hybrid", "query_only"] = "grid_only",
        boundary_conditions: BoundaryConditions | None = None,
        implicit_domain: ImplicitDomain | None = None,
        backend: str | None = None,
        preserve_indices: bool = False,
        seed: int | None = None,
    ) -> None:
        super().__init__(problem)
        if isinstance(problem.geometry, CartesianGrid):
            require_uniform_grid(problem.geometry, "FPParticleSolver")

        self.num_particles = num_particles
        self.fp_method_name = "Particle"

        # `self._rng` is a private Generator or the global numpy state.
        #
        #   seed=<int> -> a private Generator, independent of anything else touching np.random. Every draw derives from
        #                 it, the initial sample through a seed taken from it.
        #   seed=None  -> `np.random`, the global stream, for the Brownian increments on every path. The initial sample
        #                 differs by path (#2620): np.random.seed reaches it only in 1-D, with an ndarray drift, or with
        #                 none and a scalar volatility. On the nD and callable-drift paths it is drawn from OS entropy,
        #                 and on the GPU from torch's global stream.
        #
        # `choice`, `uniform`, `normal` and `standard_normal` exist on both; `randn` does not exist on Generator.
        self.seed = seed
        self._rng = np.random.default_rng(seed) if seed is not None else np.random

        self.kde_bandwidth = kde_bandwidth
        self.kde_boundary_smoothing = kde_boundary_smoothing

        # Convert string to enum if needed
        if isinstance(kde_method, str):
            kde_method = KDEMethod(kde_method)
        self.kde_method = kde_method

        # Convert string to enum if needed
        if isinstance(kde_normalization, str):
            kde_normalization = KDENormalization(kde_normalization)
        self.kde_normalization = kde_normalization
        # Set per solve by `solve_fp_system`, read by `_to_caller_mass`: a reconstruction site has no `M_initial` in
        # scope.
        self._mass_target: float | None = None
        self._mass_weights: np.ndarray | None = None
        self._mass_factor: float | None = None
        self._n_particles_initial: int | None = None
        self.M_particles_trajectory: np.ndarray | list | None = None
        # The time levels of the last solve whose sample's kernel the grid could not read, which were deposited on the
        # grid's nodes instead (`_kernel_unresolved`). Reset and logged by `solve_fp_system`.
        self.deposited_levels: list[int] = []
        # The resolved scalar sigma of this solve, set by solve_fp_system, which leaves the shared problem as it is.
        # None => the problem's own volatility.
        self._effective_sigma_override: float | None = None
        # True while a solve handed no drift (pure diffusion), set by solve_fp_system.
        self._drift_free = False

        # Density mode for direct queries
        self.density_mode = density_mode
        self._particle_history: list[np.ndarray] | None = None  # Stored if density_mode != "grid_only"

        # Segment-aware BC applicator
        self._applicator = ParticleApplicator()

        # Exit flux tracking for absorbing BC analysis
        self.exit_flux_history: list[int] = []  # Number absorbed per timestep
        self.exit_positions_history: list[np.ndarray] = []  # Where particles exited
        self.total_absorbed: int = 0  # Cumulative absorbed count
        # Per step, the contact loop's counts: particles searched, contacts, reflections, corridors, offsets, fallbacks
        # and absorptions (`reflect_at_first_contacts`)
        self.obstacle_placement_history: list[dict[str, int]] = []

        # The domain every step's particles must end in: the problem's geometry when it is an ImplicitDomain, else the
        # implicit_domain= keyword (`_obstacle_domain`). Each step ends in `_finish_step` at its first contacts with the
        # particles' boundary, the domain's and the box's together. The initial particles are drawn navigable, and what
        # the loop cannot do -- a periodic outer boundary, the GPU path, initial mass inside an obstacle, an absorbing
        # condition placed off the box -- is refused.
        self._implicit_domain = self._obstacle_domain(implicit_domain)
        self._box_domain: tuple[bytes, ImplicitDomain] | None = None  # `_particle_domain`'s box, built once per box

        # preserve_indices marks absorbed particles NaN instead of removing them, so every slice of
        # M_particles_trajectory keeps its full size and particle j keeps row j. Under a BC that is not segment-aware
        # nothing is absorbed, and the trajectory already keeps them. The GPU path refuses a segment-aware BC.
        self._preserve_indices: bool = preserve_indices

        # Initialize backend (defaults to NumPy)
        from mfgarchon.backends import create_backend

        if backend is not None:
            self.backend = create_backend(backend)
        else:
            self.backend = create_backend("numpy")  # NumPy fallback

        # Initialize strategy selector for intelligent pipeline selection
        from mfgarchon.backends.strategies.strategy_selector import StrategySelector

        self.strategy_selector = StrategySelector(profiling_mode="silent")
        self.current_strategy = None  # Will be set in solve_fp_system

        # A BC passed here is this solver's own, so DIRICHLET(g) is a prescribed density and an absorbing wall refuses g
        # != 0. Otherwise the problem's shared BC, translated: there DIRICHLET(g) is an exit, u = g for the HJB and m =
        # 0 for this solver.
        if boundary_conditions is not None:
            self.boundary_conditions = self._fp_own_bc(boundary_conditions)
        else:
            self.boundary_conditions = self._fp_view_of_shared(problem.get_boundary_conditions())

        # Refuse a type this solver cannot honor.
        self._validate_bc_support(self.boundary_conditions)
        self._refuse_inhomogeneous_dirichlet(self.boundary_conditions)
        # The per-point path reads each particle at the box's faces by segment, so a segment it reads at no part of them
        # is refused. Both routes above end here, and this is the only assignment of the solver's BC. The fast path
        # applies one action per axis, taken where every condition in play takes it, so no segment's condition is
        # dropped there.
        from mfgarchon.geometry.boundary.conditions import BoundaryConditions

        # The off-box refusal first: it names the remedy, where the next check would refuse the same exit for crossing
        # no cell of the box.
        self._refuse_absorbing_off_the_box()
        if isinstance(self.boundary_conditions, BoundaryConditions) and self._needs_segment_aware_bc():
            self._applicator.refuse_segments_it_would_drop(
                self.boundary_conditions,
                self._get_grid_params()["bounds"],
                reader=type(self).__name__,
                domain=self._implicit_domain,
                geometry=self._owner_query_geometry(),
            )

    def _refuse_absorbing_off_the_box(self) -> None:
        """Refuse, at construction, an absorbing condition whose placement reaches the particles' boundary off the box.
        The contact loop reads the boundary owner at a contact on the box's boundary and reflects at every other
        contact, so an exit the owner would place on a disc's arc or an obstacle's surface would be admitted and
        reflected there: read only where the arc touches the box, so whether the BC absorbs would depend on where the
        drift aims.

        The owner never answers off the box a segment placed on one box face by name, ``boundary`` set and not
        ``"all"``: `BCSegment.matches_point` returns False with no face, and a point off the box lies on none. Every other
        placement can be answered there -- ``region``, ``sdf_region``, ``normal_direction``, ``region_name``,
        ``boundary="all"``, none at all, and ``default_bc`` -- so an absorbing one is refused, erring toward refusal:
        one placed on box faces only by other means is refused too. Reading the owner off the box is #2789."""
        from mfgarchon.geometry.boundary.applicator_particle import particle_action_for_bc_type, segment_particle_action
        from mfgarchon.geometry.boundary.conditions import BoundaryConditions, describe_placement

        bc = self.boundary_conditions
        if self._implicit_domain is None or not isinstance(bc, BoundaryConditions):
            return
        where = f"{type(self).__name__}'s off-box check"
        offending = [
            segment
            for segment in bc.segments_answered_off_box_faces()
            if segment_particle_action(segment, where) == "absorbing"
        ]
        default_absorbs = (
            bc.default_bc is not None
            and bc.default_bc != BCType.ROBIN
            and particle_action_for_bc_type(bc.default_bc) == "absorbing"
        )
        if not offending and not default_absorbs:
            return
        named = [f"{segment.name!r} ({segment.bc_type.name}, {describe_placement(segment)})" for segment in offending]
        if default_absorbs:
            named.append(f"default_bc={bc.default_bc.name}")
        raise ValueError(
            f"{type(self).__name__}: an absorbing condition is placed where it reaches the particles' boundary off the "
            f"grid's box -- {'; '.join(named)} -- and the particles' domain ({type(self._implicit_domain).__name__}) can "
            "have boundary there, an obstacle's surface or a curved outer boundary. Particles reflect at every contact off "
            "the box and read the boundary condition only on the box, so such an exit would be read only where the "
            "domain touches the box (#2733). A dirichlet_bc(...) or default_bc=DIRICHLET beside an obstacle is this "
            'case: give one exit per box face with boundary= (for example BCSegment(name="exit", '
            'bc_type=BCType.DIRICHLET, value=0.0, boundary="x_max")) and a reflecting default_bc '
            "(default_bc=BCType.NO_FLUX). Absorbing on an obstacle's surface or a curved boundary is #2789."
        )

    @staticmethod
    def _refuse_inhomogeneous_dirichlet(bc: Any) -> None:
        """A particle wall absorbs, which is the density condition m = 0. On a BC passed to this solver explicitly a
        nonzero Dirichlet value is a prescribed density, which particles cannot impose. A shared BC never reaches
        here with one: `fp_view_of_shared_bc` reads its Dirichlet as absorbing."""
        from mfgarchon.geometry.boundary.bc_utils import describe_inhomogeneous_bc_data

        ignored = describe_inhomogeneous_bc_data(bc, bc_types={BCType.DIRICHLET})
        if ignored:
            raise NotImplementedError(
                f"FPParticleSolver: a DIRICHLET wall absorbs particles, which is m = 0 there; the "
                f"value(s) {ignored} passed in boundary_conditions= are a prescribed density, which particles "
                f"cannot impose (#2519). For an exit, leave boundary_conditions unset: the shared BC's "
                f"Dirichlet value is the HJB's exit cost, and this solver absorbs there."
            )

    def _get_grid_params(self) -> dict:
        """
        Extract grid parameters from geometry (preferred) or legacy problem API.

        Returns dict with nD-aware parameters:
            - dimension: int, spatial dimension (1, 2, 3, ...)
            - grid_shape: tuple, shape of spatial grid (Nx+1,) or (Nx+1, Ny+1, ...)
            - spacings: list[float], grid spacing per dimension [Dx, Dy, ...]
            - bounds: list[tuple], bounds per dimension [(xmin, xmax), (ymin, ymax), ...]
            - coordinates: list[np.ndarray], 1D coordinate arrays per dimension
            - total_points: int, total number of grid points
            - Nt, Dt, sigma: time/physics parameters

        For 1D backward compatibility, also includes:
            - Nx, Dx, xmin, xmax, Lx, xSpace (aliased from nD params)

        Note: For implicit geometries (e.g., Hyperrectangle) used with initial_particles
        and density_mode="query_only", grid_shape may be estimated and coordinates
        generated from bounds. This is acceptable for meshfree workflows.
        """
        # Geometry first
        try:
            geom = self.problem.geometry
            if geom is None:
                raise AttributeError("geometry is None")

            # Get dimension first - needed for all paths
            dimension = getattr(geom, "dimension", None)
            if dimension is None:
                # Try to infer from grid_shape
                grid_shape = tuple(geom.get_grid_shape())
                dimension = len(grid_shape)
            else:
                grid_shape = tuple(geom.get_grid_shape())
                # For implicit geometry, get_grid_shape returns (N,) even for nD
                # Check if this is an implicit domain by comparing dimensions
                if len(grid_shape) == 1 and dimension > 1:
                    # Implicit geometry: create synthetic grid shape from dimension
                    # Use sqrt(N) per dimension for 2D, cbrt(N) for 3D, etc.
                    n_per_dim = round(grid_shape[0] ** (1.0 / dimension))
                    grid_shape = tuple([n_per_dim] * dimension)

            # Get bounds per dimension (with fallback chain for legacy interfaces)
            # NOTE: bounds needed before spacing for implicit geometry fallback
            try:
                # get_bounds() -> (min_coords, max_coords); build per-axis (min, max).
                min_coords, max_coords = geom.get_bounds()
                bounds = [(float(min_coords[d]), float(max_coords[d])) for d in range(len(min_coords))]
            except AttributeError:
                try:
                    # Legacy 1D geometry
                    bounds = [(geom.xmin, geom.xmax)]
                except AttributeError as _e:
                    # Refused rather than read as a unit cube.
                    raise TypeError(
                        f"FPParticleSolver._get_grid_params: cannot derive simulation bounds "
                        f"from {type(geom).__name__} (tried geom.get_bounds() and geom.xmin/.xmax, "
                        f"both raised AttributeError). Implement get_bounds() on your geometry class, "
                        f"or wrap with a Hyperrectangle bbox."
                    ) from _e

            # Get spacing per dimension
            # For implicit geometry (e.g., Hyperrectangle), get_grid_spacing() returns None
            # so compute from bounds and grid_shape
            spacing = geom.get_grid_spacing()
            if spacing is not None:
                spacings = list(spacing)
            else:
                # Compute spacing from bounds and grid_shape: dx = (xmax - xmin) / (N - 1)
                spacings = [(bounds[d][1] - bounds[d][0]) / max(grid_shape[d] - 1, 1) for d in range(dimension)]

            # Coordinate arrays per dimension: a grid's own node axes, from their one owner. A geometry with no tensor
            # grid has none, and its density is estimated on axes made up from its bounds (#2757).
            coordinates = geometry_grid_axes(geom)
            if coordinates is None:
                coordinates = [np.linspace(bounds[d][0], bounds[d][1], grid_shape[d]) for d in range(dimension)]

        except AttributeError as e:
            # Geometry is always available after MFGProblem initialization
            raise ValueError(
                "FPParticleSolver requires a geometry object. Create MFGProblem with geometry=TensorProductGrid(...)."
            ) from e

        # Compute derived quantities
        total_points = int(np.prod(grid_shape))
        domain_lengths = [b[1] - b[0] for b in bounds]

        # Time parameters (always from problem)
        # n_time_points = problem.Nt + 1 (number of time knots including t=0 and t=T)
        # problem.Nt = number of time intervals
        n_time_points = self.problem.Nt + 1
        Dt = (
            self.problem.dt
            if self.problem.dt is not None
            else (self.problem.T / self.problem.Nt if self.problem.Nt > 0 else 0.0)
        )
        # The volatility solve_fp_system installed for this solve. Without one, a scalar problem volatility is used as
        # is, and a field or a callable gives None: params["volatility"] is read by the grid-drift solves alone, which
        # run after a scalar is installed.
        from mfgarchon.core.hamiltonian import SeparableHamiltonian
        from mfgarchon.utils.pde_coefficients import (
            assert_quadratic_drift,
            resolve_diffusion_source,
        )

        if self._effective_sigma_override is not None:
            sigma = resolve_diffusion_source(self._effective_sigma_override)
        elif isinstance(self.problem.volatility, (int, float)):
            sigma = float(self.problem.volatility)
        else:
            sigma = None
        # A SeparableHamiltonian's particle drift is its own optimal_control (`_advective_drift`), so its quadratic
        # guard runs here. Any other Hamiltonian is refused where a drift is formed from U, and only there: a callable
        # or precomputed velocity, and pure diffusion, read no drift coefficient.
        if isinstance(getattr(self.problem, "hamiltonian_class", None), SeparableHamiltonian):
            assert_quadratic_drift(self.problem, context="FPParticleSolver")

        result = {
            # nD parameters
            "dimension": dimension,
            "grid_shape": grid_shape,
            "spacings": spacings,
            "bounds": bounds,
            "coordinates": coordinates,
            "total_points": total_points,
            "domain_lengths": domain_lengths,
            # Time/physics parameters
            "n_time_points": n_time_points,  # Nt + 1 (number of knots)
            "Nt": n_time_points,  # Alias
            "Dt": Dt,
            "volatility": sigma,
        }

        # 1D aliases
        if dimension == 1:
            result["Nx"] = grid_shape[0]
            result["Dx"] = spacings[0]
            result["xmin"] = bounds[0][0]
            result["xmax"] = bounds[0][1]
            result["Lx"] = domain_lengths[0]
            result["xSpace"] = coordinates[0]

        return result

    def _compute_gradient_nd(self, U_array: np.ndarray, use_backend: bool = False) -> list:
        """
        The spatial gradient of the value function on the grid's nodes, one array per axis, from which the drift is
        formed: `value_gradient` on the problem's geometry.

        An axis the geometry declares periodic wraps, and every other axis takes U's one-sided differences at its
        walls. No boundary condition is read. ``use_backend`` says that ``U_array`` lives on the solver's backend; the
        gradient is computed on the host and returned there.
        """
        from mfgarchon.operators.differential.gradient import value_gradient

        on_backend = use_backend and self.backend is not None
        u_host = self.backend.to_numpy(U_array) if on_backend else np.asarray(U_array)
        grads = list(value_gradient(self.problem.geometry, u_host, time=0.0))
        return [self.backend.from_numpy(g) for g in grads] if on_backend else grads

    # Helper Methods

    def _should_normalize_density(self) -> bool:
        """
        Determine if density should be normalized based on KDE normalization strategy.

        Returns True if normalization should be applied for the current time step.
        """
        return self.kde_normalization == KDENormalization.ALL

    def _kernel_widths(self, particles: np.ndarray) -> np.ndarray:
        """The per-axis widths of the kernel scipy builds for ``kde_bandwidth`` on ``particles`` (`kde_kernel_covariance`,
        CONVENTIONS.md § 9): what an estimator that reads an absolute width is handed."""
        from mfgarchon.utils.numerical.particle.interpolation import kde_kernel_covariance

        return np.sqrt(np.diag(kde_kernel_covariance(particles, self.kde_bandwidth)))

    def _reads_by_deposit(self, particles: np.ndarray, level: int) -> bool:
        """Whether a CPU reader's density for this level is the sample deposited on the grid's nodes (`_deposit`) rather
        than the ``kde_method`` estimate there: always for ``kde_method='cic'``, and for a kernel method whose kernel
        the grid cannot read (`_kernel_unresolved`)."""
        return self.kde_method == KDEMethod.CIC or self._kernel_unresolved(particles, level)

    def _kernel_unresolved(self, particles: np.ndarray, level: int) -> bool:
        """Whether the kernel of ``kde_bandwidth`` on this level's sample cannot be read on the grid's nodes: the sample
        has none, or its aliasing bound on the grid's lattice is over `KDE_LATTICE_ALIASING_TOL`
        (`kde_resolves_on_grid`). Such a level is deposited instead, and recorded in `deposited_levels`, which
        `solve_fp_system` logs once. The lattice is the spacing the grid parameters carry, whatever its nodes'
        rounding: the one a `TensorProductGrid` declares, or the one made up from a geometry's bounds (#2757)."""
        from mfgarchon.utils.numerical.particle.interpolation import kde_resolves_on_grid

        if kde_resolves_on_grid(particles, self.kde_bandwidth, self._get_grid_params()["spacings"]):
            return False
        self.deposited_levels.append(level)
        return True

    def _deposit(self, particles: np.ndarray, axes: list[np.ndarray], dtype: Any = np.float64) -> np.ndarray:
        """The sample deposited on the grid's nodes by their tents (`deposit_on_nodes`), on the problem's measure when
        the geometry has a grid (`MFGProblem.spatial_measure`). A geometry with no grid has its density on axes made
        up from its bounds (#2757), which no measure owns, so there the weights are those axes' own tensor quadrature
        (`quadrature_weights_nd`, which `TensorProductGrid.measure_weights` reads). ``dtype`` is the one the
        positions were computed in: a position past a wall by its spacing there lies on the wall, and one past it by
        more is refused by name."""
        from mfgarchon.utils.numerical.particle.interpolation import deposit_on_nodes
        from mfgarchon.utils.numerical.quadrature import quadrature_weights_nd

        on_the_grid = geometry_grid_axes(self.problem.geometry) is not None
        weights = self.problem.spatial_measure().weights if on_the_grid else quadrature_weights_nd(tuple(axes))
        return deposit_on_nodes(particles, list(axes), weights, dtype=dtype)

    def _apply_kde_method_1d(
        self,
        particles: np.ndarray,
        eval_points: np.ndarray,
        xmin: float,
        xmax: float,
    ) -> np.ndarray:
        """
        Apply selected KDE method for 1D density estimation.

        Args:
            particles: Particle positions, shape (N,)
            eval_points: Grid points for density evaluation, shape (M,)
            xmin: Left domain boundary
            xmax: Right domain boundary

        Returns:
            Density estimates at eval_points, shape (M,)
        """
        from mfgarchon.utils.numerical.particle.kde_boundary import (
            beta_kde,
            reflection_kde,
            renormalization_kde,
        )

        bounds_1d = [(xmin, xmax)]
        bounds_tuple = (xmin, xmax)

        if self.kde_method == KDEMethod.BETA:
            # beta_kde reads its smoothing parameter as an absolute width: hand it the Gaussian kernel's. The beta
            # kernel's spread is not that width (Chen's b).
            return beta_kde(
                particles,
                eval_points,
                bandwidth=float(self._kernel_widths(particles)[0]),
                bounds=bounds_tuple,
            )
        elif self.kde_method == KDEMethod.REFLECTION:
            density = reflection_kde(
                particles,
                eval_points,
                bandwidth=self.kde_bandwidth,
                bounds=bounds_1d,
            )
            # Boundary smoothing: average boundary and adjacent points, which reflection KDE redistributes
            if self.kde_boundary_smoothing and len(density) >= 2:
                # Left boundary: average density[0] and density[1]
                avg_left = 0.5 * (density[0] + density[1])
                density[0] = avg_left
                density[1] = avg_left
                # Right boundary: average density[-1] and density[-2]
                avg_right = 0.5 * (density[-1] + density[-2])
                density[-1] = avg_right
                density[-2] = avg_right
            return density
        elif self.kde_method == KDEMethod.RENORMALIZATION:
            return renormalization_kde(
                particles,
                eval_points,
                bandwidth=self.kde_bandwidth,
                bounds=bounds_1d,
            )
        else:  # KDEMethod.STANDARD; CIC is deposited before this is reached (`_reads_by_deposit`)
            kde = gaussian_kde(particles, bw_method=self.kde_bandwidth)
            density = kde(eval_points)
            density[eval_points < xmin] = 0
            density[eval_points > xmax] = 0
            return density

    def _apply_kde_method_nd(
        self,
        particles: np.ndarray,
        grid_points: np.ndarray,
        bounds: list[tuple[float, float]],
    ) -> np.ndarray:
        """
        Apply selected KDE method for nD density estimation.

        Args:
            particles: Particle positions, shape (N, d)
            grid_points: Grid points for density evaluation, shape (M, d)
            bounds: Domain bounds [(xmin, xmax), (ymin, ymax), ...]

        Returns:
            Density estimates at grid_points, shape (M,)
        """
        from mfgarchon.utils.numerical.particle.kde_boundary import (
            beta_kde,
            reflection_kde,
            renormalization_kde,
        )

        if self.kde_method == KDEMethod.BETA:
            # beta_kde reads absolute per-axis smoothing parameters: hand it the Gaussian kernel's widths. The beta
            # kernel's spread is not that width (Chen's b).
            return beta_kde(
                particles,
                grid_points,
                bandwidth=self._kernel_widths(particles),
                bounds=bounds,
            )
        elif self.kde_method == KDEMethod.REFLECTION:
            density = reflection_kde(
                particles,
                grid_points,
                bandwidth=self.kde_bandwidth,
                bounds=bounds,
            )
            # No boundary smoothing in nD: only _apply_kde_method_1d has it.
            return density
        elif self.kde_method == KDEMethod.RENORMALIZATION:
            return renormalization_kde(
                particles,
                grid_points,
                bandwidth=self.kde_bandwidth,
                bounds=bounds,
            )
        else:  # KDEMethod.STANDARD; CIC is deposited before this is reached (`_reads_by_deposit`)
            kde = gaussian_kde(particles.T, bw_method=self.kde_bandwidth)
            density = kde(grid_points.T)
            # Clip outside domain to zero
            for d in range(len(bounds)):
                xmin, xmax = bounds[d]
                outside_mask = (grid_points[:, d] < xmin) | (grid_points[:, d] > xmax)
                density[outside_mask] = 0
            return density

    def _finalize_particle_solve(
        self,
        M_density_on_grid: np.ndarray,
        particles_trajectory: np.ndarray | list,
        Nt: int,
        dimension: int,
        use_segment_aware_bc: bool = False,
    ) -> np.ndarray | FPParticleResult:
        """
        Finalize particle solve: store trajectory, build history, return result.

        Extracts common post-loop logic from all solve methods.

        Parameters
        ----------
        M_density_on_grid : np.ndarray
            Density evolution on grid
        particles_trajectory : np.ndarray or list
            Particle positions over time (array for uniform BC, list for segment-aware)
        Nt : int
            Number of time points in trajectory
        dimension : int
            Spatial dimension
        use_segment_aware_bc : bool
            Whether segment-aware BC was used (affects trajectory format)

        Returns
        -------
        np.ndarray or FPParticleResult
            Grid density or FPParticleResult with particle history
        """
        # Store trajectory
        self.M_particles_trajectory = particles_trajectory

        # Build particle history for direct query mode
        if self._particle_history is not None:
            if use_segment_aware_bc:
                # List of arrays with variable particle counts
                for t_particles in particles_trajectory:
                    if t_particles.ndim == 1:
                        self._particle_history.append(t_particles.reshape(-1, 1))
                    else:
                        self._particle_history.append(t_particles)
            elif dimension == 1 and particles_trajectory.ndim == 2:
                # 1D: 2D array (Nt, num_particles) -> List of (num_particles, 1)
                for t in range(Nt):
                    self._particle_history.append(particles_trajectory[t, :].reshape(-1, 1))
            else:
                # nD: 3D array (Nt, num_particles, dimension) -> List of (num_particles, dimension)
                for t in range(Nt):
                    self._particle_history.append(particles_trajectory[t, :, :])

        # Return FPParticleResult if particle history was stored
        if self._particle_history is not None:
            time_grid = np.linspace(0, self.problem.T, Nt)
            return FPParticleResult(
                M_grid=M_density_on_grid,
                time_grid=time_grid,
                particle_history=self._particle_history,
                bandwidth=self.kde_bandwidth,  # a factor or a rule, read through the owner at each query
                deposited_levels=tuple(self.deposited_levels),
            )

        # Return grid density only
        return M_density_on_grid

    def mass_conservation_error_override(self) -> float | None:
        """Fraction of particles absorbed, counted on `M_particles_trajectory`: `max_t |count_t / count_0 - 1|`. The
        grid density gives it only up to the reconstruction's bias at the walls.

        The survivors are counted by representation:

        1. Non-absorbing BC: a fixed-shape array (Nt, num_particles[, dim]), with no NaN. The answer is 0.0.
        2. Absorbing BC, `preserve_indices=False` (the default): a list of variable-length arrays, one per
           timestep. The array's length is the surviving count.
        3. Absorbing BC, `preserve_indices=True`: a list whose entries keep one length, with absorbed particles
           marked NaN. The count is the rows without NaN.
        """
        trajectory = self.M_particles_trajectory
        if trajectory is None:
            # No solve has run on this instance yet: None sends the caller to the generic measurement.
            return None
        slices = trajectory if isinstance(trajectory, list) else [trajectory[t] for t in range(trajectory.shape[0])]
        counts = np.array([self._surviving_particle_count(s) for s in slices], dtype=float)
        # `counts.size == 0` before indexing counts[0], so that an empty trajectory raises the ValueError below.
        initial_count = counts[0] if counts.size else 0.0
        if initial_count <= 0:
            # Raised, and not None: None sends the caller to the measurement on the grid's density, which returns a
            # plausible number for a solve that started with no particles.
            raise ValueError(
                f"the particle trajectory starts with {int(initial_count)} live particles, so mass "
                "conservation is undefined and the solve that produced it is already wrong "
                "(FPParticleSolver(num_particles=0), or every particle absorbed before the first "
                "recorded step)"
            )
        return float(np.max(np.abs(counts / initial_count - 1.0)))

    @staticmethod
    def _surviving_particle_count(particles_at_t: np.ndarray) -> int:
        """Live particles at one timestep: absorption either shrinks the array (compact removal)
        or marks a row NaN in place (`preserve_indices=True`) -- length alone sees only the
        first. A row counts as absorbed if ANY of its coordinates is NaN."""
        arr = np.asarray(particles_at_t)
        if arr.ndim <= 1:
            return int(np.sum(~np.isnan(arr)))
        return int(np.sum(~np.isnan(arr).any(axis=-1)))

    def _create_timestep_range(self, n_steps: int, desc: str = "FP Particle"):
        """
        Create timestep iterator with optional progress bar.

        Parameters
        ----------
        n_steps : int
            Number of time steps
        desc : str
            Progress bar description

        Returns
        -------
        Iterable[int]
            Iterator over timestep indices
        """
        from mfgarchon.utils.progress import create_progress_bar, should_show_progress

        return create_progress_bar(
            range(n_steps),
            verbose=should_show_progress(self._show_progress),
            desc=desc,
        )

    def _normalize_density(self, M_array, Dx: float, use_backend: bool = False, deposited: bool = False):
        """
        Put the caller's mass on one reconstructed slice; see `_to_caller_mass`. It does not normalise to 1.

        Serves the CPU and GPU pipelines. Respects the kde_normalization strategy: NONE or ALL.

        Parameters
        ----------
        M_array : np.ndarray or backend tensor
            Density array
        Dx : float
            Unused; the measure is the geometry's.
        use_backend : bool
            If True, use backend array module; if False, use NumPy

        Returns
        -------
        Normalized density array (same type as input)
        """
        return self._to_caller_mass(M_array, use_backend=use_backend, deposited=deposited)

    # =========================================================================
    # nD Helper Methods
    # =========================================================================

    def _sample_particles_from_density_nd(
        self,
        M_initial: np.ndarray,
        coordinates: list[np.ndarray],
        num_particles: int,
    ) -> np.ndarray:
        """
        Sample particles from nD density distribution.

        Delegates to utils.numerical.particle.sample_from_density() for the
        actual sampling. This method provides a consistent interface within
        the solver class.

        Parameters
        ----------
        M_initial : np.ndarray
            Initial density on grid, shape (N1, N2, ..., Nd)
        coordinates : list[np.ndarray]
            List of 1D coordinate arrays per dimension
        num_particles : int
            Number of particles to sample

        Returns
        -------
        particles : np.ndarray
            Particle positions, shape (num_particles, dimension)
        """
        return sample_from_density(
            density=M_initial,
            coordinates=coordinates,
            num_samples=num_particles,
            jitter=True,
            # Taken from this solver's stream, so the sampler follows `seed` too. 2**32 - 1 is the largest seed
            # np.random.RandomState takes, which sample_from_density builds.
            seed=None if self.seed is None else int(self._rng.integers(0, 2**32 - 1)),
            # A jitter that lands outside the particles' domain, the box included, is redrawn within its cell: the
            # contact loop starts every step inside it. The domain's own method, which takes points as an array by the
            # geometry's contract, on a subclass the user wrote too.
            navigable=lambda points, domain=self._particle_domain(): domain.contains(points),
        )

    def _leave_out_nodes_inside_an_obstacle(self, x_grid: np.ndarray, probs: np.ndarray) -> np.ndarray:
        """The 1-D grid path's node probabilities with the nodes outside the domain left out, or a refusal.

        This path places particles on the nodes it samples, so a node outside the domain that carries mass is mass
        outside it. Its share, over every node carrying any, goes to `mass_fabrication_gate.leave_out_or_raise`, as
        `sample_from_density`'s blocked cells do: above the threshold the solve is refused, at or below it those
        nodes are left out and the rest renormalised.
        """
        from mfgarchon.utils.numerical.mass_fabrication_gate import leave_out_or_raise

        inside = ~np.atleast_1d(np.asarray(self._particle_domain().contains(x_grid.reshape(-1, 1)), dtype=bool))
        blocked = (probs > 0) & inside
        if not blocked.any():
            return probs
        return leave_out_or_raise(
            probs,
            blocked,
            context="FPParticleSolver",
            why=(
                f"{int(blocked.sum())} grid node(s) carrying m_initial's mass are outside the particles' domain "
                f"(inside an obstacle, or beyond the domain's outer boundary) -- the first at {x_grid[blocked][0]} -- "
                "and this path places particles on the nodes it samples. That mass is not moved elsewhere, since that "
                "would change the measure the caller gave (#2688)."
            ),
            remedy=(
                "Set m_initial to zero at the nodes outside the domain, e.g. "
                "m_initial * domain.contains(x_grid.reshape(-1, 1))."
            ),
        )

    def _refuse_initial_particles_inside_an_obstacle(self, particles: np.ndarray, origin: str, advice: str) -> None:
        """Refuse initial particles outside the domain. Each later step starts where the one before it placed its
        particles, so every step starts inside the domain only if the first does. `sample_from_density(navigable=)`
        redraws a jitter that lands in an obstacle. What reaches here has no jitter to redraw: a grid node, a uniform
        fallback, or the caller's own particles."""
        points = np.asarray(particles, dtype=float).reshape(len(particles), -1)
        inside = ~np.atleast_1d(np.asarray(self._particle_domain().contains(points), dtype=bool))
        if np.any(inside):
            raise ValueError(
                f"FPParticleSolver: of {origin}, {int(inside.sum())} of {len(points)} are outside the particles' "
                f"domain (inside an obstacle, or beyond the domain's outer boundary) -- the first at "
                f"{points[inside][0]}. They are not moved: the first step would start outside the domain, and moving "
                f"them changes the measure the caller gave (#2688). {advice}"
            )

    def _generate_brownian_increment_nd(
        self,
        num_particles: int,
        dimension: int,
        Dt: float,
        volatility: float,
    ) -> np.ndarray:
        """
        Generate d-dimensional Brownian increment for SDE evolution.

        Delegates to unified generate_brownian_increment() from fp_particle_density module.

        Parameters
        ----------
        num_particles : int
            Number of particles
        dimension : int
            Spatial dimension
        Dt : float
            Time step size
        volatility : float
            SDE volatility σ (the diffusion is D = σ²/2)

        Returns
        -------
        dW : np.ndarray
            Brownian increments, shape (num_particles, dimension)
        """
        # rng=, so that this branch draws from the solver's stream as the varying-sigma branch below does.
        result = _gen_brownian(num_particles, dimension, Dt, volatility, rng=self._rng)
        # This method always returns 2D
        if result.ndim == 1:
            return result[:, np.newaxis]
        return result

    def _needs_segment_aware_bc(self) -> bool:
        """Whether this solver's BC takes the per-point path: `needs_segment_aware_bc` -- True unless one reflecting or
        periodic condition covers the boundary (`uniform_segment`), or no segment is placed by more than a face label
        and every condition in play, default_bc whenever it is set, reflects a particle."""
        return _needs_segment_bc(self.boundary_conditions, self.problem.geometry)

    def _owner_query_geometry(self) -> Any:
        """The geometry the per-point owner decides on: none where this solver's BC is bound, so its binding reads its
        region names, box and periodic axes, as for every reader of a bound BC; the problem's where it is bound to
        none -- a shared BC translated for the FP, or one handed unbound -- so the problem's periodic axes wrap."""
        return self.problem.geometry if self.boundary_conditions._query_geometry(None) is None else None

    def _get_topology_per_dimension(
        self,
        dimension: int,
    ) -> list[str]:
        """
        Get grid topology for each dimension from the problem's geometry.

        Delegates to unified get_topology_per_dimension() from fp_particle_bc module.

        This determines the INDEXING STRATEGY for particles, not the physical BC:
        - "periodic": Space wraps around (particles use modular arithmetic)
        - "bounded": Space has walls (particles reflect at boundaries)

        Parameters
        ----------
        dimension : int
            Number of spatial dimensions

        Returns
        -------
        topologies : list[str]
            Topology per dimension: ["periodic", "bounded", ...]
        """
        return _get_topology(self.problem.geometry, dimension)

    def _finish_step(
        self,
        raw: np.ndarray,
        previous: np.ndarray,
        bounds: list[tuple[float, float]],
        use_segment_aware_bc: bool,
    ) -> tuple[np.ndarray, np.ndarray | None, int]:
        """The one end of a particle step, for every forward path on the CPU.

        Each step ends at its first contacts with the particles' boundary (`reflect_at_first_contacts`): one search
        over the particles' domain -- the problem's ImplicitDomain or implicit_domain= (`_obstacle_domain`), else the
        box -- reads the boundary owner at a contact on the box and reflects at every other. A periodic face wraps
        the rest of the step to its image on the opposite face, so a step is read by its path and not by where it
        ended. The step's counts go to ``obstacle_placement_history``.

        Parameters
        ----------
        raw : np.ndarray
            Positions after the Euler-Maruyama step, shape (N, d)
        previous : np.ndarray
            Positions before it, shape (N, d)
        bounds : list of (float, float)
            The outer box, per dimension
        use_segment_aware_bc : bool
            Whether the boundary condition is segment-aware (it may absorb)

        Returns
        -------
        recorded : np.ndarray
            The survivors' positions, shape (M, d)
        absorbed_mask : np.ndarray or None
            Which of the N were absorbed, or None when nothing can be
        n_absorbed : int
        """
        box = np.asarray(bounds, dtype=float).reshape(-1, 2)
        domain = self._particle_domain(box)
        stepped = _reflect_at_first_contacts(
            np.asarray(previous, dtype=float).reshape(raw.shape),
            np.asarray(raw, dtype=float),
            domain,
            box,
            self.boundary_conditions,
            reader=type(self).__name__,
            geometry=self._owner_query_geometry(),
        )
        self.obstacle_placement_history.append(stepped.counts)
        absorbed = stepped.absorbed
        n_absorbed = int(absorbed.sum())
        if n_absorbed > 0:
            self.exit_flux_history.append(n_absorbed)
            self.exit_positions_history.append(stepped.positions[absorbed])
            self.total_absorbed += n_absorbed
        if not use_segment_aware_bc and n_absorbed:
            raise RuntimeError(
                f"FPParticleSolver: internal error -- {n_absorbed} particle(s) absorbed under a BC routed as one that "
                "absorbs nowhere (`needs_segment_aware_bc`), so preserve_indices and the exit counts would miss them."
            )
        recorded = stepped.positions if n_absorbed == 0 else stepped.positions[~absorbed]
        # The domain's bounding box is this box to `_box_slack`, and a contact is placed to CONTACT_EPS.
        past = np.maximum(box[:, 0] - recorded, recorded - box[:, 1]).max(axis=1, initial=-np.inf)
        past_the_box = past > CONTACT_EPS * float(np.linalg.norm(box[:, 1] - box[:, 0])) + _box_slack(box)
        if past_the_box.any():
            raise RuntimeError(
                f"FPParticleSolver: {int(past_the_box.sum())} particle(s) ended a step outside the box {box.tolist()}, "
                f"up to {past.max():.3g} from it, the first at {recorded[past_the_box][0].tolist()}. The particles' "
                f"domain, a {type(domain).__name__}, did not stop them there. If it contains points outside its own "
                "bounding box, as a ComplementDomain can, intersect it with Hyperrectangle(grid bounds) (#2911)."
            )
        return recorded, (absorbed if use_segment_aware_bc else None), n_absorbed

    def _particle_domain(self, box: np.ndarray | None = None) -> ImplicitDomain:
        """The domain every particle must be in, at every step and at t = 0: the problem's ImplicitDomain or
        implicit_domain= (`_obstacle_domain`), else the box, ``box`` or the grid's. The contact loop searches it, and
        the initial sampling and the caller's initial particles are held to it."""
        if self._implicit_domain is not None:
            return self._implicit_domain
        from mfgarchon.geometry.implicit import Hyperrectangle

        if box is None:
            box = np.asarray(self._get_grid_params()["bounds"], dtype=float).reshape(-1, 2)
        key = np.asarray(box, dtype=float).tobytes()
        if self._box_domain is None or self._box_domain[0] != key:
            # Built once per box, not once per step.
            self._box_domain = (key, Hyperrectangle(np.asarray(box, dtype=float)))
        return self._box_domain[1]

    def _obstacle_domain(self, implicit_domain: ImplicitDomain | None) -> ImplicitDomain | None:
        """The one owner of the domain the particles must end in. Two channels declare it: the problem's geometry, when
        it is an `ImplicitDomain` (an obstacle, a curved outer boundary, or a box), and the ``implicit_domain=``
        keyword, the only channel for a grid geometry with a separate obstacle domain.

        A domain that is exactly a `Hyperrectangle` on the grid's box, in either channel, carries nothing the outer
        boundary condition does not already place, so no domain reaches the placement: a periodic box is a torus, and
        a box geometry beside an obstacle keyword leaves the keyword to declare the domain. A box that declares a
        periodic axis the problem's geometry does not is refused, since nothing would read it. A `Hyperrectangle`
        subclass, or a box that is not the grid's, does reach it, and the second is refused
        (`_refuse_what_the_obstacle_placement_cannot_do`).

        Both channels may name the same object. Two different objects that both reach the placement are refused: the
        particles would solve on the keyword's domain while the problem, and so the HJB, solves on the geometry's,
        and two equal domains built twice are not told apart. The keyword is for a geometry that cannot carry an
        obstacle, a grid; on an implicit geometry the obstacle belongs in the geometry, as
        ``DifferenceDomain(geometry, obstacle)``. A grid-box `Hyperrectangle` in one channel reaches none, so beside it
        the other channel declares the domain.
        """
        from mfgarchon.geometry.implicit import Hyperrectangle, ImplicitDomain

        def placing(domain: ImplicitDomain | None) -> ImplicitDomain | None:
            if domain is None or type(domain) is not Hyperrectangle:
                return domain
            params = self._get_grid_params()
            if not _same_box(domain, params["dimension"], params["bounds"]):
                return domain
            unread = sorted(set(periodic_axes(domain)) - set(periodic_axes(self.problem.geometry)))
            if unread:
                raise ValueError(
                    f"FPParticleSolver: the particles' domain is the grid's box, periodic in axes {unread}, and the "
                    "problem's geometry has walls there. The particles read the geometry's axes, so this declaration "
                    "would be ignored: declare the axes on the geometry (periodic_dims=) (#2911)."
                )
            return None

        geometry = self.problem.geometry
        geometric = placing(geometry) if isinstance(geometry, ImplicitDomain) else None
        keyword = placing(implicit_domain)
        if geometric is None:
            return keyword
        if keyword is None or keyword is geometric:
            return geometric
        raise ValueError(
            f"FPParticleSolver: the problem's geometry is an ImplicitDomain ({type(geometry).__name__}), and "
            f"implicit_domain= names a different object ({type(implicit_domain).__name__}). If the two differ, the "
            "particles would solve on implicit_domain= while the problem, and so the HJB, solves on the geometry: one "
            "coupled problem on two domains. Two equal domains built twice are not told apart. If they are one "
            "domain, drop implicit_domain= or pass the geometry object. If implicit_domain= carries more -- an "
            "obstacle inside the geometry -- make the geometry minus that obstacle the problem's geometry, "
            "DifferenceDomain(geometry, obstacle), and drop implicit_domain= (#2708)."
        )

    def _refuse_what_the_obstacle_placement_cannot_do(self, dimension: int, bounds: list[tuple[float, float]]) -> None:
        """What the contact loop cannot do, refused at the start of a solve: an implicit_domain whose bounding box is
        not the grid's box; and one whose boundary meets a periodic face, since there the rest of a wrapped step
        would start inside the domain's complement, in d >= 3 any one under a periodic face (#2807); and one built on
        a box with a periodic axis."""
        # `Hyperrectangle.signed_distance` has no wall on such an axis: a step across it meets no contact.
        wrapped = self._implicit_domain._axes_a_leaf_wraps()
        if wrapped:
            raise NotImplementedError(
                f"FPParticleSolver: the particles' domain, a {type(self._implicit_domain).__name__}, holds a box periodic "
                f"in axes {wrapped}. The solver wraps a particle on the axes the grid declares, not on those. Build the "
                "domain on boxes without periodic axes, and declare them on the grid (periodic_dims=) (#2911)."
            )
        # A step ends at its contacts with the implicit_domain, and a contact reads the BC only on the grid's box. A
        # domain reaching past the grid's box lets a particle leave the box with no contact; one inside it has no
        # surface on the box, so its BC is read nowhere and every contact reflects. Equal boxes give neither.
        if not _same_box(self._implicit_domain, dimension, bounds):
            box = np.asarray(self._implicit_domain.get_bounding_box(), dtype=float).reshape(dimension, 2)
            grid = np.asarray(bounds, dtype=float).reshape(dimension, 2)
            raise ValueError(
                f"FPParticleSolver: the implicit_domain's bounding box {box.tolist()} is not the grid's box "
                f"{grid.tolist()}. A particle's step ends at its contacts with the implicit_domain, and a contact "
                "reads the boundary condition only on the grid's box: where the domain's box reaches further, a "
                "particle can leave the grid's box with no contact, and where the grid's does, the domain has no "
                "surface the condition is read on (#2706, #2733). Build the implicit_domain on the grid's box, e.g. "
                "DifferenceDomain(Hyperrectangle(grid bounds), obstacle)."
            )
        # A wrapped step goes on from its image on the opposite face. Where the domain's trace on a face of an axis that
        # wraps, read just inside it, is not the whole face, an obstacle meets the face and the image of a wrap through
        # the face, or through its partner, can lie inside it.
        periodic_axes_declared = periodic_axes(self.problem.geometry)
        if periodic_axes_declared:
            # In d >= 3 `face_trace` returns the longest piece over midpoint lines, and a line clear of the obstacle
            # reads the whole face: a ball touching x_max of the unit cube reads 1.0 (#2807).
            if dimension >= 3:
                raise NotImplementedError(
                    "FPParticleSolver: a domain for the particles -- an ImplicitDomain geometry or implicit_domain= "
                    f"-- in {dimension}-D on a grid with a periodic axis is not supported. A step that wraps through "
                    "a periodic face goes on from its image on the opposite face, so an obstacle touching a face of a "
                    "periodic axis is refused, and in d >= 3 that touch cannot yet be told from the domain's face "
                    "trace (#2807)."
                )
            box = np.asarray(bounds, dtype=float).reshape(dimension, 2)
            inside = CONTACT_EPS * float(np.linalg.norm(box[:, 1] - box[:, 0]))
            for axis in range(dimension):
                if axis not in periodic_axes_declared:
                    continue
                along = [t for t in range(dimension) if t != axis]
                whole = float("inf") if not along else float(box[along[-1], 1] - box[along[-1], 0])
                for side in (0, 1):
                    trace = self._implicit_domain.face_trace(axis, side, box, inside)
                    if trace < whole - inside:
                        raise NotImplementedError(
                            f"FPParticleSolver: the particles' domain meets the {('min', 'max')[side]} face of axis "
                            f"{axis}, an axis with a periodic face: its trace there, read {inside:.1e} inside the "
                            f"face, is {trace:.6g} long against the face's {whole:.6g}. A step that wraps through a "
                            "periodic face goes on from its image on the opposite face, and an obstacle touching "
                            "either face can hold that image, which the contact loop does not place (#2704). Keep "
                            "obstacles off the faces of a periodic axis."
                        )

    def _infer_reflect_bounds(self, bounds: list[tuple[float, float]]) -> list[tuple[float, float]] | None:
        """
        Whether KDE reflection applies, from the solver's BC.

        Returns ALL of `bounds` if there is no explicit BC (no `boundary_conditions` or no segments) OR if ANY segment
        is reflective (NO_FLUX / REFLECTING / NEUMANN); returns None only when segments exist and NONE is reflective
        (the caller then uses standard KDE without ghosts).

        LIMITATION (#1557): where reflective and non-reflective faces are mixed (reflecting walls with a Dirichlet
        exit or a periodic axis, say), the ghosts are made on the non-reflective faces too. Their mass is mirrored back
        within about one bandwidth, and flattens the density dip that an absorbing exit should produce.
        """
        bc = self.boundary_conditions
        if bc is None or not getattr(bc, "segments", None):
            # No explicit BC: reflecting on all axes
            return list(bounds)

        # All axes if any segment is reflective (the limitation above).
        from mfgarchon.geometry.boundary import BCType

        reflective_types = {BCType.NO_FLUX, BCType.REFLECTING, BCType.NEUMANN}
        has_reflective = any(getattr(seg, "bc_type", None) in reflective_types for seg in bc.segments)
        if has_reflective:
            return list(bounds)
        return None

    def _interpolate_grid_to_particles_nd(
        self,
        grid_values: np.ndarray,
        coordinates: list[np.ndarray],
        bounds: list[tuple[float, float]],
        particles: np.ndarray,
    ) -> np.ndarray:
        """
        Interpolate grid values to particle positions.

        Delegates to utils.numerical.particle.interpolate_grid_to_particles().

        Parameters
        ----------
        grid_values : np.ndarray
            Values on grid, shape (N1, N2, ..., Nd)
        coordinates : list[np.ndarray]
            The grid's node axes, so a graded grid is read on its own nodes
        bounds : list[tuple[float, float]]
            Domain bounds per dimension
        particles : np.ndarray
            Particle positions, shape (num_particles, dimension)

        Returns
        -------
        values_at_particles : np.ndarray
            Interpolated values, shape (num_particles,)
        """
        # Convert bounds to format expected by utils: tuple of tuples
        grid_bounds = tuple(bounds)
        return interpolate_grid_to_particles(
            grid_values=grid_values,
            grid_bounds=grid_bounds,
            particle_positions=particles,
            method="linear",
            grid_axes=coordinates,
        )

    def _estimate_density_from_particles_nd(
        self,
        particles: np.ndarray,
        coordinates: list[np.ndarray],
        bounds: list[tuple[float, float]],
        *,
        level: int,
    ) -> np.ndarray:
        """
        The density of one time level's particles on the nD grid: the ``kde_method`` estimate at the grid's nodes, or
        the sample deposited on them (`_reads_by_deposit`).

        Parameters
        ----------
        particles : np.ndarray
            Particle positions, shape (num_particles, dimension)
        coordinates : list[np.ndarray]
            List of 1D coordinate arrays per dimension
        bounds : list[tuple[float, float]]
            Bounds per dimension
        level : int
            The time level, which `deposited_levels` records if the level is deposited.

        Returns
        -------
        density : np.ndarray
            Density on grid, shape (N1, N2, ..., Nd)
        """
        dimension = len(coordinates)
        grid_shape = tuple(len(c) for c in coordinates)

        # Edge case: no particles
        if self.num_particles == 0 or len(particles) == 0:
            return np.zeros(grid_shape)

        if self._reads_by_deposit(particles, level):
            return self._deposit(particles, coordinates)

        try:
            # Select KDE method for boundary correction
            meshes = np.meshgrid(*coordinates, indexing="ij")
            grid_points = np.column_stack([m.ravel() for m in meshes])

            density_flat = self._apply_kde_method_nd(particles, grid_points, list(bounds))

            density_reshaped = density_flat.reshape(grid_shape)

            # Mass conservation diagnostic
            spacings = [(bounds[d][1] - bounds[d][0]) / max(len(coordinates[d]) - 1, 1) for d in range(dimension)]
            dV = float(np.prod(spacings))
            raw_mass = float(np.sum(density_reshaped) * dV)
            if abs(raw_mass - 1.0) > 0.05:
                logger.warning(
                    "KDE mass deviation: %.1f%% (method=%s, raw_mass=%.4f). "
                    "Consider kde_method='cic' for exact mass conservation.",
                    (raw_mass - 1.0) * 100,
                    self.kde_method.value,
                    raw_mass,
                )

            return density_reshaped

        except Exception as e:
            # Raised, as the 1D path raises for the same failure: no other estimator is taken in its place.
            raise RuntimeError(
                f"KDE density estimation failed in FPParticleSolver (nD): {e}\n"
                f"Number of particles: {len(particles)}\n"
                f"Bandwidth: {self.kde_bandwidth}\n"
                "Possible causes:\n"
                "  1. Too few particles for reliable KDE (need at least 10-20)\n"
                "  2. Bandwidth selection failed (try fixed bandwidth like 0.1)\n"
                "  3. Particles outside domain bounds\n"
                "Suggestions:\n"
                "  - Increase number of particles (Np > 100 recommended)\n"
                "  - Use fixed bandwidth: kde_bandwidth=0.1"
            ) from e

    def _estimate_density_from_particles(self, particles_at_time_t: np.ndarray, *, level: int) -> np.ndarray:
        """The density of one time level's particles on the 1D grid: the ``kde_method`` estimate at the grid's nodes, or
        the sample deposited on them (`_reads_by_deposit`); ``level`` is what `deposited_levels` records."""
        # Use geometry-aware parameter extraction
        params = self._get_grid_params()
        Nx = params["Nx"]
        xSpace = params["xSpace"]
        xmin = params["xmin"]
        xmax = params["xmax"]

        if self.num_particles == 0 or len(particles_at_time_t) == 0:
            return np.zeros(Nx)

        if self._reads_by_deposit(particles_at_time_t, level):
            m_density_estimated = self._deposit(particles_at_time_t, [xSpace])
        else:
            try:
                # The GPU KDE has no boundary correction, so 1D takes the CPU path
                if SCIPY_AVAILABLE and gaussian_kde is not None:
                    m_density_estimated = self._apply_kde_method_1d(particles_at_time_t, xSpace, xmin, xmax)
                else:
                    raise RuntimeError("SciPy not available for KDE")

            except Exception as e:
                error_msg = (
                    f"KDE density estimation failed in FPParticleSolver: {e}\n"
                    f"Number of particles: {len(particles_at_time_t)}\n"
                    f"Grid size: {Nx}\n"
                    f"Bandwidth: {self.kde_bandwidth}\n"
                    "Possible causes:\n"
                    "  1. Too few particles for reliable KDE (need at least 10-20)\n"
                    "  2. Bandwidth selection failed (try fixed bandwidth like 0.1)\n"
                    "  3. Particles outside domain bounds\n"
                    "  4. GPU/SciPy library issues\n"
                    "Suggestions:\n"
                    "  - Increase number of particles (Np > 100 recommended)\n"
                    "  - Use fixed bandwidth: kde_bandwidth=0.1\n"
                    "  - Check particle initialization and drift/diffusion"
                )
                raise RuntimeError(error_msg) from e

        # This slice is handed to the drift callable, so its mass has to be right HERE and not on
        # the returned history -- see `_to_caller_mass`.
        return self._to_caller_mass(
            m_density_estimated, particles=particles_at_time_t, deposited=level in self.deposited_levels
        )

    def _measure(self, density, use_backend: bool = False) -> float | None:
        """This slice's mass, on the problem's measure (`MFGProblem.spatial_measure`). Measured on the host, a backend
        tensor's too: the weights are a numpy array, and torch multiplies no CPU tensor by a device tensor.

        `None` means "cannot measure", and the caller then leaves the slice alone.
        """
        w = self._mass_weights
        if w is None:
            return None
        raw = self.backend.to_numpy(density) if (use_backend and self.backend is not None) else density
        arr = np.asarray(raw, dtype=float)
        if arr.shape != w.shape:
            return None
        mass = float(integrate_on_weights(arr, w))
        return mass if np.isfinite(mass) and mass > 0.0 else None

    def _to_caller_mass(
        self, density: Any, use_backend: bool = False, particles: Any = None, deposited: bool = False
    ) -> Any:
        """Put the caller's mass on one reconstructed slice. The survivor scaling N_t/N_0 goes on top
        (`_scale_by_survivors`).

        A particle method carries no mass: sampling keeps the density's SHAPE, positions have no scale, and the
        reconstruction returns whatever constant its kernel happens to conserve. Two modes of putting it back:
        `kde_normalization` chooses for a kernel slice, and a deposited slice (``deposited``) is always pinned, since
        a deposit has no drift to keep:

        - **pinned** -- divide by this slice's own mass and multiply by the target, so the slice
          carries the target exactly and the reconstruction's drift is corrected;
        - **carried** -- multiply by ONE factor, calibrated on the first kernel slice of this solve
          and reused, so the reconstruction's drift stays visible at the caller's scale.

        One history can hold pinned and carried slices, so both use the same measure and the same target. The measure
        is the problem's, on which `problem.initial_mass` is read: `sum(m) * dx`, the rectangle rule, is not the mass
        on an endpoint-inclusive grid. A deposit (`kde_method='cic'`, or a level `_kernel_unresolved`) is divided by
        this measure's weights, so its raw reconstruction integrates to 1 on it exactly.
        """
        return self._scale_by_survivors(self._restore_mass(density, use_backend, deposited), particles)

    def _scale_by_survivors(self, density: Any, particles: Any) -> Any:
        """Multiply by N_t / N_0, the fraction of this solve's particles still alive.

        The reconstruction integrates to about 1 whatever particle count built it. Each particle carries mass/N_0;
        the slice's mass is the survivors' share. N_0 is the count behind the first slice of the solve, deposited or
        not. A row with any NaN coordinate is absorbed (the `preserve_indices` representation)."""
        if particles is None:
            return density
        alive = self._count_alive(particles)
        if self._n_particles_initial is None:
            self._n_particles_initial = alive
        if not self._n_particles_initial:
            return density
        return density * (alive / self._n_particles_initial)

    @staticmethod
    def _count_alive(particles: Any) -> int:
        arr = np.asarray(particles, dtype=float)
        if arr.shape[0] == 0:
            return 0
        return int(np.isfinite(arr.reshape(arr.shape[0], -1)).all(axis=1).sum())

    def _restore_mass(self, density: Any, use_backend: bool = False, deposited: bool = False) -> Any:
        """The target's mass on one slice: pinned under ALL, carried by one factor under NONE. A deposited level
        (`_kernel_unresolved`) is put on the target through its own mass, which is 1 on the measure, and calibrates
        nothing: the carried factor corrects a kernel reconstruction's drift, which a deposit does not have, so the
        first kernel level of the solve calibrates it whichever order the two come in."""
        if self._mass_target is None:
            return density
        if deposited or self._should_normalize_density():
            mass = self._measure(density, use_backend)
            if mass is None:
                return density
            # The first kernel slice of the solve sets the factor.
            if self._mass_factor is None and not deposited:
                self._mass_factor = self._mass_target / mass
            return density * (self._mass_target / mass)
        if self._mass_factor is None:
            mass = self._measure(density, use_backend)
            if mass is None:
                return density
            self._mass_factor = self._mass_target / mass
        return density * self._mass_factor

    def _caller_mass(self, M_initial: np.ndarray | None) -> float | None:
        """The mass of ``M_initial`` on `MFGProblem.spatial_measure`, which every slice is put back on; None where
        none was given, particles having been handed instead. A density whose mass is not one positive finite
        number is refused."""
        if M_initial is None:
            return None
        weights = self.problem.spatial_measure().weights
        mass = np.asarray(integrate_on_weights(M_initial, weights, "the problem's measure"))
        if mass.ndim != 0 or not (np.isfinite(mass) and mass > 0.0):
            raise ValueError(
                f"FPParticleSolver.solve_fp_system: M_initial, of shape {np.shape(M_initial)}, has mass {mass}. Pass "
                f"one density on the grid's nodes, of shape {weights.shape}, with a positive mass."
            )
        return float(mass)

    def _refuse_arrays_on_nodes_without_a_grid(
        self, M_initial: Any, drift_field: Any, potential_field: Any, volatility: Any, volatility_kind: str | None
    ) -> None:
        """Refuse, by name, each input that is an array on nodes when the geometry has no grid of nodes to place it on
        (`geometry_grid_axes`). A constant ``(d, d)`` volatility is on no nodes."""
        geometry = self.problem.geometry
        if geometry_grid_axes(geometry) is not None:
            return
        volatility, volatility_kind = resolve_volatility_override(
            volatility, volatility_kind, problem=self.problem, consumer="FPParticleSolver.solve_fp_system"
        )
        constant = volatility_kind == "tensor" and np.shape(volatility) == (geometry.dimension, geometry.dimension)
        on_nodes = {
            "M_initial": M_initial is not None,
            "drift_field": isinstance(drift_field, np.ndarray),
            "potential_field": isinstance(potential_field, np.ndarray),
            "volatility": isinstance(volatility, np.ndarray) and not constant,
        }
        handed = [name for name, is_on_nodes in on_nodes.items() if is_on_nodes]
        if handed:
            raise TypeError(
                f"FPParticleSolver.solve_fp_system: {', '.join(handed)} given as an array on a grid's nodes, and a "
                f"{type(geometry).__name__} has no such nodes. Pass initial_particles= with a callable drift_field and "
                f"a scalar, constant (d, d) or callable volatility, or pose the problem on a TensorProductGrid."
            )

    def solve_fp_system(
        self,
        M_initial: np.ndarray | None = None,
        drift_field: np.ndarray | Callable | None = None,
        volatility: float | np.ndarray | Callable | None = None,
        show_progress: bool | None = None,
        drift_is_precomputed: bool = False,
        initial_particles: np.ndarray | None = None,
        drift_needs_density: bool = True,
        potential_field: np.ndarray | None = None,
        source_term: Callable | None = None,
        volatility_kind: str | None = None,
    ) -> np.ndarray:
        """Solve the FP system, and return it at the mass the caller handed in.

        A particle method does not carry mass. `sample_from_density` draws N particles from the density's shape,
        and the reconstruction returns a density integrating to about 1 whatever went in. So the caller's mass,
        measured on `problem.spatial_measure()`, is put back at each reconstruction by `_to_caller_mass`, before
        the density reaches the drift: a drift callable may depend on the density, and scaling the returned history
        instead would solve another problem.

        `kde_normalization` chooses how a kernel slice is put back (`KDENormalization`). It makes no difference to
        `kde_method='cic'`, or to a level that a kernel method deposits. The GPU path calls
        `gaussian_kde_gpu_internal` on every level it does not deposit (`_gpu_density`) and never reads
        `kde_method`.

        On a geometry with no grid of nodes, such as a `Hyperrectangle`, only ``initial_particles`` with a callable
        drift is solved: every array on nodes is refused (`_refuse_arrays_on_nodes_without_a_grid`).
        """
        # The solution's row handed at the door, its terminal value or its initial density, is read before any work and
        # refused here if it is not finite; every other array is judged by the step that reads it.
        refuse_a_non_finite_read(
            f"{type(self).__name__}.solve_fp_system",
            "its door",
            {"M_initial": M_initial, "initial_particles": initial_particles},
        )
        if source_term is not None:
            raise NotImplementedError(
                "FPParticleSolver: `source_term` is not wired here, and the reason is a "
                "missing mechanism rather than an impossibility (#2020). This scheme evolves "
                "particle POSITIONS and reconstructs the density by KDE, so there is no cell to "
                "which `dt * S` can be added -- but that only rules out an additive cell update. "
                "For a manufactured m bounded away from zero an additive S is exactly the "
                "multiplicative reaction term c = S/m, which a particle method carries through "
                "per-particle Feynman-Kac weights w_i *= exp(dt * c(t, X_i)); "
                "`_estimate_density_at_particles` already supplies m at the particle locations, "
                "`scipy.stats.gaussian_kde` accepts `weights=`, and this package already calls it "
                "that way in `operators/interpolation/projection.py`. What is missing is a weight "
                "carried on the particle state, `reflection_kde` accepting weights, and a decision "
                "about how that interacts with the caller-mass restoration in `_to_caller_mass`. "
                "Refusing is a behaviour and an absent signature is not, so this raises rather "
                "than binding nothing."
            )

        self._refuse_arrays_on_nodes_without_a_grid(
            M_initial, drift_field, potential_field, volatility, volatility_kind
        )
        self._mass_target = self._caller_mass(M_initial)
        # The weights the target was measured on, as an array, so the backend path weights a tensor with the numbers the
        # CPU path uses.
        self._mass_weights = None if self._mass_target is None else self.problem.spatial_measure().weights
        self._mass_factor = None  # calibrated on the first KDE reconstruction of THIS solve
        self._n_particles_initial = None  # likewise: the count behind the first slice
        # Per solve, and reset here: every path goes through this method.
        self.obstacle_placement_history = []
        self.deposited_levels = []
        if self._implicit_domain is not None:
            params = self._get_grid_params()
            self._refuse_what_the_obstacle_placement_cannot_do(params["dimension"], params["bounds"])
        M = self._solve_fp_system_unscaled(
            M_initial=M_initial,
            drift_field=drift_field,
            volatility=volatility,
            volatility_kind=volatility_kind,
            show_progress=show_progress,
            drift_is_precomputed=drift_is_precomputed,
            initial_particles=initial_particles,
            drift_needs_density=drift_needs_density,
            potential_field=potential_field,
        )
        fallbacks = sum(counts.get("fallbacks", 0) for counts in self.obstacle_placement_history)
        if fallbacks:
            logger.warning(
                "FPParticleSolver: %d particle step(s) in this solve returned to their start: reflected more than %d "
                "times in one step, or still outside the domain after the offset (#2733 D5, D6). A wedge narrower "
                "than the reflections allow, or a step much longer than the features it crosses, does this; a smaller "
                "dt reduces it. Counts per step: obstacle_placement_history.",
                fallbacks,
                MAX_REFLECTIONS,
            )
        if self.deposited_levels:
            from mfgarchon.utils.numerical.particle.interpolation import KDE_LATTICE_ALIASING_TOL

            logger.warning(
                "FPParticleSolver: at %d time level(s) of this solve the sample had no kernel the grid can read for "
                "kde_bandwidth=%r: no spread in some direction, or a bound over %g on its estimate's aliasing on the "
                "grid's lattice (#2556). Those levels are the sample deposited on the grid's nodes, by their tents. "
                "Levels (deposited_levels): %s.",
                len(self.deposited_levels),
                self.kde_bandwidth,
                KDE_LATTICE_ALIASING_TOL,
                self.deposited_levels,
            )
        return M

    def _solve_fp_system_unscaled(
        self,
        M_initial: np.ndarray | None = None,
        drift_field: np.ndarray | Callable | None = None,
        volatility: float | np.ndarray | Callable | None = None,
        volatility_kind: str | None = None,
        show_progress: bool | None = None,
        drift_is_precomputed: bool = False,
        initial_particles: np.ndarray | None = None,
        drift_needs_density: bool = True,
        # This solver consumes U (DriftConvention.VALUE_FUNCTION), so potential_field is the name and drift_field the
        # alias.
        potential_field: np.ndarray | None = None,  # value function U (VALUE_FUNCTION channel)
    ) -> np.ndarray:
        """
        Solve FP system using particle method with unified API.

        Uses KDE-based particle method: sample own particles, output to grid via KDE.
        Strategy Selection: Automatically selects CPU/GPU/Hybrid based on problem size.

        Args:
            M_initial: Initial density m0(x) on grid. Required unless initial_particles provided.
            drift_field: Drift field specification (optional):
                - None: Zero drift (pure diffusion)
                - np.ndarray: If drift_is_precomputed=False (default), this is U(t,x) and gradient will be computed.
                             If drift_is_precomputed=True, this is α(t,x,d) vector field (Nt, *grid_shape, d).
                - Callable: Function alpha(t, x, m) -> drift
            drift_is_precomputed: If True, drift_field is treated as precomputed drift vector α(t,x).
                                  If False (default), drift_field is treated as value function U(t,x) and
                                  drift is the Hamiltonian's optimal control at ∇U.
                                  Use True to preserve high-precision gradients from GFDM or other meshfree methods.
            volatility: Volatility specification for SDE noise (optional). The SDE is dX = v dt + Σ dW with dW ~ N(0,
                dt·I_d), giving diffusion tensor D = (1/2) Σ Σ^T, the FDM tensor-diffusion convention; a scalar σ is Σ
                = σ·I (isotropic D = σ²/2). Read by its declared kind:
                - None: Use problem.volatility, with the problem's kind
                - float: Constant isotropic volatility σ
                - array, volatility_kind="field", shape == grid_shape: isotropic σ(x)
                - array, volatility_kind="tensor", (d, d): constant anisotropic noise matrix Σ
                - array, volatility_kind="tensor", (*grid_shape, d, d): anisotropic Σ(x)
                - Callable: state-dependent scalar volatility σ(t,x,m) -> per-particle σ
            volatility_kind: "field" or "tensor" for an array volatility.
                The (d, d) and (*grid_shape, d, d) anisotropic matrix forms are implemented on
                the nD CPU path (drift_field None for pure diffusion, or a callable drift);
                an anisotropic Σ with an ndarray (grid) drift_field is unsupported and raises.
                Note: This is the SDE noise coefficient, NOT the PDE diffusion D = σ²/2.
            initial_particles: Pre-sampled initial particles, shape (num_particles, dimension).
                              If provided, M_initial is not required (meshfree initialization).
                              Useful with density_mode="query_only" for fully meshfree workflow.
            drift_needs_density: If False, skip density estimation at particle positions during time evolution. Use
                                 when drift_callable doesn't depend on m. Default True.
            show_progress: Display progress bar

        Returns:
            M_solution: Density evolution on grid, shape (Nt+1, *grid_shape), and (Nt+2, *grid_shape) with a callable
                drift or a volatility that is not a scalar (#2412)
        """
        # potential_field is the name here and drift_field the alias, as in solve_fp_system.
        if potential_field is not None:
            if drift_field is not None:
                raise ValueError(
                    "Cannot specify both drift_field and potential_field. This solver consumes "
                    "the value function U, so potential_field is the name for it here; "
                    "drift_field is accepted as an alias for the same slot. Pass one."
                )
            drift_field = potential_field

        # Validate required parameter - either M_initial or initial_particles
        if M_initial is None and initial_particles is None:
            raise ValueError("Either M_initial or initial_particles is required")

        # Handle drift_field parameter. No drift handed forms none: its zero U reads no drift coefficient.
        self._drift_free = drift_field is None
        if drift_field is None:
            # Zero drift (pure diffusion): create zero U field for internal use
            params = self._get_grid_params()
            Nt = params["Nt"]
            grid_shape = params["grid_shape"]
            effective_U = np.zeros((Nt, *grid_shape))
        elif isinstance(drift_field, np.ndarray):
            # Precomputed drift field (including MFG drift = -∇U/λ)
            effective_U = drift_field
        elif callable(drift_field):
            # Custom drift function
            return self._solve_fp_system_callable_drift(
                M_initial=M_initial,
                drift_callable=drift_field,
                volatility=volatility,
                volatility_kind=volatility_kind,
                show_progress=show_progress,
                initial_particles=initial_particles,
                drift_needs_density=drift_needs_density,
            )
        else:
            raise TypeError(f"drift_field must be None, np.ndarray, or Callable, got {type(drift_field)}")

        # The volatility (SDE noise coefficient σ or Σ) and its kind. None is the problem's own, taken through the same
        # dispatch as an override.
        volatility, volatility_kind = resolve_volatility_override(
            volatility, volatility_kind, problem=self.problem, consumer="FPParticleSolver.solve_fp_system"
        )
        if isinstance(volatility, (int, float)):
            # Constant isotropic volatility σ
            effective_sigma = float(volatility)
        elif isinstance(volatility, np.ndarray) or callable(volatility):
            # Spatially varying or state-dependent volatility
            # Route to callable drift solver which supports this
            # Note: If drift_field is None, we need to handle pure diffusion case
            if drift_field is None:
                # Pure diffusion with spatially varying coefficient
                # Use callable drift path with zero drift
                def zero_drift(t, x, m):
                    return 0.0  # a constant holds at every particle

                return self._solve_fp_system_callable_drift(
                    M_initial=M_initial,
                    drift_callable=zero_drift,
                    volatility=volatility,
                    volatility_kind=volatility_kind,
                    show_progress=show_progress,
                )
            else:
                # The ndarray-drift CPU and GPU paths consume one scalar sigma, installed below, so a field or a tensor
                # is refused by name rather than averaged.
                effective_sigma = scalar_volatility(
                    volatility,
                    consumer=(
                        "FPParticleSolver's grid-drift path (an ndarray drift_field; a callable "
                        "drift_field, or drift_field=None, reads the volatility per particle)"
                    ),
                )
        else:
            raise TypeError(f"volatility must be None, float, np.ndarray, or Callable, got {type(volatility)}")

        # Install this solve's volatility on the solver (`_get_grid_params` reads it), not on the shared problem.
        self._effective_sigma_override = effective_sigma

        # Reset time step counter for normalization logic

        # Store show_progress and drift_is_precomputed for use in methods
        self._show_progress = show_progress
        self._drift_is_precomputed = drift_is_precomputed

        # Initialize particle history for direct query modes. preserve_indices does not force it here: a history makes
        # the solve return an FPParticleResult, and the coupling iterators read the grid paths' return as the density
        # array. The preserved trajectory is M_particles_trajectory.
        if self.density_mode in ("hybrid", "query_only"):
            self._particle_history = []

        try:
            # Hybrid mode: particles -> grid (with strategy selection)
            # Determine problem size for strategy selection
            params = self._get_grid_params()
            Nt = params["Nt"]
            dimension = params["dimension"]
            grid_shape = params["grid_shape"]
            total_points = params["total_points"]
            problem_size = (self.num_particles, total_points, Nt)

            # Route based on dimension
            if dimension == 1:
                # The 1D paths differentiate drift_field as the value function U, so a precomputed velocity is refused.
                if self._drift_is_precomputed:
                    raise NotImplementedError(
                        "drift_is_precomputed=True is not supported for dimension=1. "
                        "The 1D CPU/GPU paths always differentiate drift_field as the "
                        "value function U; a precomputed velocity array would be "
                        "silently differentiated producing wrong drift. "
                        "For precomputed drift with 1D problems use a callable: "
                        "drift_field=lambda t, x, m: alpha_array[t_index] (callable-drift "
                        "path). Refs #1256."
                    )
                # 1D: solvers with strategy selection
                self.current_strategy = self.strategy_selector.select_strategy(
                    backend=self.backend if (self.backend is not None and self.backend.name != "numpy") else None,
                    problem_size=problem_size,
                    strategy_hint="auto",
                )

                if self.current_strategy.name == "cpu":
                    return self._solve_fp_system_cpu(M_initial, effective_U)
                else:
                    return self._solve_fp_system_gpu(M_initial, effective_U)
            else:
                # nD (d >= 2): CPU only
                return self._solve_fp_system_cpu_nd(M_initial, effective_U)
        finally:
            # Clear this solve's volatility.
            self._effective_sigma_override = None

    def _advective_drift(
        self,
        positions: np.ndarray,
        grad_at_particles: np.ndarray,
        t: float,
        m_at_particles: np.ndarray,
    ) -> np.ndarray:
        """FP advective drift alpha* at the particles: ``H.optimal_control(t, x, p, m)`` on the problem's
        ``hamiltonian_class``.

        ``assert_quadratic_drift``, at param-build time, leaves only a quadratic cost to a ``SeparableHamiltonian``
        that reaches a solver. ``t`` is the step's time and ``m_at_particles`` the density the step holds, read at
        the particles by ``_estimate_density_at_particles``: a subclass's own ``optimal_control`` may read either
        (docs/user/CONVENTIONS.md, "What the Fokker–Planck solver receives").

        For any other Hamiltonian, or none, ``fp_drift_coefficient`` refuses by name: it reads c only from a
        quadratic ``SeparableHamiltonian``, which took the branch above, so the last line is a refusal and never
        multiplies. This is the one place a particle drift is formed from U, so the refusal reaches no other route.
        """
        from mfgarchon.core.hamiltonian import SeparableHamiltonian, checked_control
        from mfgarchon.utils.pde_coefficients import fp_drift_coefficient

        H = getattr(self.problem, "hamiltonian_class", None)
        if isinstance(H, SeparableHamiltonian):
            return checked_control(
                H.optimal_control(
                    x=coordinate_tuple(positions, self.problem.dimension), m=m_at_particles, p=grad_at_particles, t=t
                ),
                grad_at_particles,
                reader="FPParticleSolver",
                source=H,
                m=m_at_particles,
            )
        if self._drift_free:
            return np.zeros_like(np.asarray(grad_at_particles, dtype=float))
        return -fp_drift_coefficient(self.problem, context="FPParticleSolver") * grad_at_particles

    def _solve_fp_system_cpu(self, m_initial_condition: np.ndarray, U_solution_for_drift: np.ndarray) -> np.ndarray:
        """CPU pipeline - existing NumPy implementation."""
        # Use geometry-aware parameter extraction
        params = self._get_grid_params()
        Nx = params["Nx"]
        Nt = params["Nt"]
        Dx = params["Dx"]
        Dt = params["Dt"]
        sigma = params["volatility"]

        # SDE: dX = alpha*dt + sigma*dW
        # Convention: params["volatility"] is the SDE volatility, used directly
        sigma_sde = sigma
        x_grid = params["xSpace"]
        xmin = params["xmin"]
        Lx = params["Lx"]

        if Nt == 0:
            return np.zeros((0, Nx))

        # Check if segment-aware BC is needed
        use_segment_aware_bc = self._needs_segment_aware_bc()

        # Reset exit flux tracking for this solve
        if use_segment_aware_bc:
            self.exit_flux_history = []
            self.exit_positions_history = []
            self.total_absorbed = 0

        M_density_on_grid = np.zeros((Nt, Nx))

        # For segment-aware BC with absorption, use list storage (variable particle count)
        # For uniform BC, use fixed array (all particles preserved)
        if use_segment_aware_bc:
            particles_list: list[np.ndarray] = [None] * Nt  # type: ignore
            current_M_particles_t = None  # Will be built at end
        else:
            current_M_particles_t = np.zeros((Nt, self.num_particles))
            particles_list = None

        # Sample initial particles. A density with negative entries is refused here, not replaced by a uniform sample.
        # solve_fp_system refuses a non-finite one, and one with no positive mass, before this.
        if Dx > 1e-14 and np.sum(m_initial_condition * Dx) > 1e-9:
            m0_probs_unnormalized = m_initial_condition * Dx
            m0_probs = m0_probs_unnormalized / np.sum(m0_probs_unnormalized)
            if self._implicit_domain is not None:
                m0_probs = self._leave_out_nodes_inside_an_obstacle(x_grid, m0_probs)
            try:
                initial_particle_positions = self._rng.choice(x_grid, size=self.num_particles, p=m0_probs, replace=True)
            except ValueError as e:
                # m0_probs is non-normalizable (e.g. negative entries) — the density is invalid.
                raise ValueError(
                    "FPParticleSolver: m_initial produced invalid sampling probabilities "
                    f"(e.g. negative entries): {e}. Provide a non-negative initial density; it "
                    "will not be silently replaced by a uniform sample (Issue #1071, fail-fast)."
                ) from e
        else:
            initial_particle_positions = (
                self._rng.uniform(xmin, xmin + Lx, self.num_particles)
                if Lx > 1e-14
                else np.full(self.num_particles, xmin)
            )
            self._refuse_initial_particles_inside_an_obstacle(
                initial_particle_positions,
                "the initial particles, drawn uniformly over the interval because m_initial carries no mass",
                "Give an m_initial with its mass inside the domain.",
            )

        # Store initial particles
        if use_segment_aware_bc:
            particles_list[0] = initial_particle_positions
            init_particles = particles_list[0]
        else:
            current_M_particles_t[0, :] = initial_particle_positions
            init_particles = current_M_particles_t[0, :]

        M_density_on_grid[0, :] = self._estimate_density_from_particles(init_particles, level=0)
        # preserve_indices under a segment-aware BC; otherwise nothing is absorbed, and the trajectory already keeps
        # every row
        preserved = (
            _IndexPreservingTrajectory(init_particles, Nt) if use_segment_aware_bc and self._preserve_indices else None
        )

        if Nt == 1:
            if preserved is not None:
                self.M_particles_trajectory = preserved.slices
            elif use_segment_aware_bc:
                self.M_particles_trajectory = particles_list
            else:
                self.M_particles_trajectory = current_M_particles_t
            return M_density_on_grid

        # Progress bar for forward particle timesteps (n_time_points - 1 steps)
        timestep_range = self._create_timestep_range(Nt - 1, desc="FP (forward)")

        for n_time_idx in timestep_range:
            # Get current particles from appropriate storage
            if use_segment_aware_bc:
                particles_t = particles_list[n_time_idx]
                n_particles_t = len(particles_t)
            else:
                particles_t = current_M_particles_t[n_time_idx, :]
                n_particles_t = self.num_particles

            # Skip if no particles remain (all absorbed)
            if n_particles_t == 0:
                if use_segment_aware_bc:
                    particles_list[n_time_idx + 1] = np.array([])
                if preserved is not None:
                    preserved.record(n_time_idx + 1, particles_list[n_time_idx + 1], None)
                M_density_on_grid[n_time_idx + 1, :] = np.zeros(Nx)
                continue

            U_at_tn = U_solution_for_drift[n_time_idx, :]

            # Use shared nD gradient method (works for 1D too)
            if Nx > 1:
                gradients = self._compute_gradient_nd(U_at_tn)
                dUdx_grid = gradients[0]  # First (and only) dimension
            else:
                dUdx_grid = np.zeros(Nx)

            if Nx > 1:
                # Interpolate gradient to particle positions using utils
                particles_1d = particles_t.reshape(-1, 1)
                dUdx_at_particles = interpolate_grid_to_particles(
                    grid_values=dUdx_grid,
                    grid_bounds=(xmin, xmin + Lx),
                    particle_positions=particles_1d,
                    method="linear",
                    grid_axes=[x_grid],
                )
            else:
                dUdx_at_particles = np.zeros(n_particles_t)

            # FP advective drift (see _advective_drift), at the step's time and the density this step holds, read at the
            # particles.
            m_at_particles = self._estimate_density_at_particles(
                particles_t.reshape(-1, 1), M_density_on_grid[n_time_idx], [x_grid], [(xmin, xmin + Lx)]
            )
            alpha_optimal_at_particles = self._advective_drift(
                particles_t, dUdx_at_particles, n_time_idx * Dt, m_at_particles
            )

            # Generate Brownian motion for current particle count
            dW = self._rng.normal(0.0, np.sqrt(Dt), n_particles_t) if Dt > 1e-14 else np.zeros(n_particles_t)

            # Euler-Maruyama update
            new_particles = particles_t + alpha_optimal_at_particles * Dt + sigma_sde * dW

            # Each step ends at its first contacts with the particles' boundary: see `_finish_step`.
            recorded_2d, _absorbed_mask, _n_absorbed = self._finish_step(
                new_particles.reshape(-1, 1), particles_t.reshape(-1, 1), [(xmin, xmin + Lx)], use_segment_aware_bc
            )
            new_particles = recorded_2d[:, 0]
            if use_segment_aware_bc:
                particles_list[n_time_idx + 1] = new_particles
                if preserved is not None:
                    preserved.record(n_time_idx + 1, new_particles, _absorbed_mask)
            else:
                current_M_particles_t[n_time_idx + 1, :] = new_particles

            M_density_on_grid[n_time_idx + 1, :] = self._estimate_density_from_particles(
                new_particles, level=n_time_idx + 1
            )

        # Finalize: store trajectory, build history, return result
        trajectory: list[np.ndarray] | np.ndarray
        if preserved is not None:
            trajectory = preserved.slices
        else:
            trajectory = particles_list if use_segment_aware_bc else current_M_particles_t
        return self._finalize_particle_solve(
            M_density_on_grid, trajectory, Nt, dimension=1, use_segment_aware_bc=use_segment_aware_bc
        )

    def _solve_fp_system_cpu_nd(self, m_initial_condition: np.ndarray, U_solution_for_drift: np.ndarray) -> np.ndarray:
        """
        nD CPU pipeline - particle evolution for dimension >= 2.

        Uses the nD helper methods:
        - _sample_particles_from_density_nd() for initial sampling
        - _compute_gradient_nd() for gradient computation
        - _interpolate_grid_to_particles_nd() for drift interpolation
        - _generate_brownian_increment_nd() for vector Brownian motion
        - _finish_step() for the end of each step at its first contacts with the particles' boundary
        - _estimate_density_from_particles_nd() for KDE

        Args:
            m_initial_condition: Initial density on nD grid, shape (N1, N2, ..., Nd)
            U_solution_for_drift: Value function, shape (Nt, N1, N2, ..., Nd)

        Returns:
            Density evolution, shape (Nt, N1, N2, ..., Nd)
        """
        # Extract nD grid parameters
        params = self._get_grid_params()
        dimension = params["dimension"]
        grid_shape = params["grid_shape"]
        spacings = params["spacings"]
        bounds = params["bounds"]
        coordinates = params["coordinates"]
        Nt = params["Nt"]
        Dt = params["Dt"]
        sigma = params["volatility"]

        if Nt == 0:
            return np.zeros((0, *tuple(grid_shape)))

        # SDE: dX = alpha*dt + sigma*dW
        # Convention: params["volatility"] is the SDE volatility, used directly
        sigma_sde = sigma

        # Check if we need segment-aware BC (for absorbing boundaries)
        use_segment_aware_bc = self._needs_segment_aware_bc()

        # Reset exit flux tracking for this solve
        self.exit_flux_history = []
        self.exit_positions_history = []
        self.total_absorbed = 0

        # Allocate arrays
        M_density_on_grid = np.zeros((Nt, *tuple(grid_shape)))

        # For segment-aware BC with absorption, use list storage (variable particle count)
        # For uniform BC, use fixed array (all particles preserved)
        if use_segment_aware_bc:
            # List storage: each timestep may have different particle count
            particles_list: list[np.ndarray] = [None] * Nt  # type: ignore
            particles_list[0] = self._sample_particles_from_density_nd(
                m_initial_condition, coordinates, self.num_particles
            )
            current_particles = None  # Will be built at end
        else:
            # Particle positions: (Nt, num_particles, dimension)
            current_particles = np.zeros((Nt, self.num_particles, dimension))
            particles_list = None  # Not used

            # Sample initial particles from density
            current_particles[0] = self._sample_particles_from_density_nd(
                m_initial_condition, coordinates, self.num_particles
            )

        # Get initial particles for density estimation
        init_particles = particles_list[0] if use_segment_aware_bc else current_particles[0]

        # Estimate initial density using KDE
        M_density_on_grid[0] = self._estimate_density_from_particles_nd(init_particles, coordinates, bounds, level=0)

        # Restore the caller's mass ALWAYS; the KDE-drift correction stays conditional.
        M_density_on_grid[0] = self._normalize_density_nd(
            M_density_on_grid[0], spacings, particles=init_particles, deposited=0 in self.deposited_levels
        )
        # preserve_indices under a segment-aware BC; otherwise nothing is absorbed, and the trajectory already keeps
        # every row
        preserved = (
            _IndexPreservingTrajectory(init_particles, Nt) if use_segment_aware_bc and self._preserve_indices else None
        )

        if Nt == 1:
            if preserved is not None:
                self.M_particles_trajectory = preserved.slices
            elif use_segment_aware_bc:
                self.M_particles_trajectory = particles_list  # List of arrays
            else:
                self.M_particles_trajectory = current_particles
            return M_density_on_grid

        # Progress bar for forward particle timesteps (n_time_points - 1 steps)
        timestep_range = self._create_timestep_range(Nt - 1, desc=f"FP {dimension}D (forward)")

        # Main time evolution loop
        for t_idx in timestep_range:
            # Get drift field at current time
            drift_or_U_t = U_solution_for_drift[t_idx]

            # Get particles at current timestep
            if use_segment_aware_bc:
                particles_t = particles_list[t_idx]
            else:
                particles_t = current_particles[t_idx]

            n_particles_t = len(particles_t)

            # Skip if no particles remain (all absorbed)
            if n_particles_t == 0:
                if use_segment_aware_bc:
                    particles_list[t_idx + 1] = np.array([]).reshape(0, dimension)
                if preserved is not None:
                    preserved.record(t_idx + 1, particles_list[t_idx + 1], None)
                M_density_on_grid[t_idx + 1] = np.zeros(grid_shape)
                continue

            # Check if drift is precomputed or needs to be computed from U
            if self._drift_is_precomputed:
                # Drift is already computed (e.g., from GFDM: α = -D_p H(x,m,∇u))
                # drift_or_U_t has shape (*grid_shape, dimension)
                # Need to interpolate vector field to particle positions
                drift_at_particles = np.zeros((n_particles_t, dimension))

                for d in range(dimension):
                    # Extract d-th component of drift vector field
                    drift_d = drift_or_U_t[..., d]  # Shape: (*grid_shape,)
                    drift_at_particles[:, d] = self._interpolate_grid_to_particles_nd(
                        drift_d, coordinates, bounds, particles_t
                    )

                # Use precomputed drift directly
                drift = drift_at_particles

            else:
                # drift_or_U_t is the value function U: compute its gradient
                U_t = drift_or_U_t  # For clarity

                # Compute gradient of U on the grid (list of d arrays, one per dimension)
                gradients = self._compute_gradient_nd(U_t)

                # Interpolate gradients to particle positions
                grad_at_particles = np.zeros((n_particles_t, dimension))

                for d in range(dimension):
                    grad_at_particles[:, d] = self._interpolate_grid_to_particles_nd(
                        gradients[d], coordinates, bounds, particles_t
                    )

                # Compute drift alpha* via H.optimal_control, at the step's time and the density this step holds, read
                # at the particles.
                m_at_particles = self._estimate_density_at_particles(
                    particles_t, M_density_on_grid[t_idx], coordinates, bounds
                )
                drift = self._advective_drift(particles_t, grad_at_particles, t_idx * Dt, m_at_particles)

            # Generate Brownian increments
            dW = self._generate_brownian_increment_nd(n_particles_t, dimension, Dt, sigma_sde)

            # Euler-Maruyama step: X_{t+1} = X_t + drift * dt + sigma * dW
            new_particles = particles_t + drift * Dt + dW

            # Each step ends at its first contacts with the particles' boundary: see `_finish_step`.
            new_particles, _absorbed_mask, _n_absorbed = self._finish_step(
                new_particles, particles_t, bounds, use_segment_aware_bc
            )
            if use_segment_aware_bc:
                particles_list[t_idx + 1] = new_particles
                if preserved is not None:
                    preserved.record(t_idx + 1, new_particles, _absorbed_mask)
            else:
                current_particles[t_idx + 1] = new_particles

            # Estimate density from particles
            M_density_on_grid[t_idx + 1] = self._estimate_density_from_particles_nd(
                new_particles, coordinates, bounds, level=t_idx + 1
            )

            # Restore the caller's mass ALWAYS; correct the KDE's own drift only if asked.
            M_density_on_grid[t_idx + 1] = self._normalize_density_nd(
                M_density_on_grid[t_idx + 1],
                spacings,
                particles=new_particles,
                deposited=t_idx + 1 in self.deposited_levels,
            )

        # Finalize: store trajectory, build history, return result
        trajectory: list[np.ndarray] | np.ndarray
        if preserved is not None:
            trajectory = preserved.slices
        else:
            trajectory = particles_list if use_segment_aware_bc else current_particles
        return self._finalize_particle_solve(
            M_density_on_grid, trajectory, Nt, dimension=dimension, use_segment_aware_bc=use_segment_aware_bc
        )

    def _normalize_density_nd(
        self, density: np.ndarray, spacings: list[float], particles: Any = None, deposited: bool = False
    ) -> np.ndarray:
        """
        Put the caller's mass on one reconstructed nD slice; see `_to_caller_mass`. It does not normalise to 1.

        Args:
            density: Density array, shape (N1, N2, ..., Nd)
            spacings: Unused; the measure is the problem's.

        Returns:
            Normalized density array
        """
        return self._to_caller_mass(density, particles=particles, deposited=deposited)

    def _gpu_density(self, positions_gpu: Any, x_grid: np.ndarray, x_grid_gpu: Any, *, level: int) -> Any:
        """One level's density on the GPU path: the internal GPU KDE at the grid's nodes with the 1-D kernel width scipy
        builds for ``kde_bandwidth`` (`kde_kernel_covariance`, CONVENTIONS.md § 9), or, for a sample whose kernel the
        grid cannot read (`_kernel_unresolved`), its deposit on the nodes, moved to the device. Both are decided on
        the step's positions on the host, one transfer per step. The width is recomputed every step, since the
        sample's spread changes."""
        from mfgarchon.utils.numerical.particle.density_estimation import gaussian_kde_gpu_internal
        from mfgarchon.utils.numerical.particle.interpolation import kde_kernel_covariance

        backend = self.backend
        assert backend is not None, "the GPU path is selected only with a backend (strategy_selector)"
        on_device = np.asarray(backend.to_numpy(positions_gpu))
        positions = on_device.astype(float)
        if self._kernel_unresolved(positions, level):
            return backend.from_numpy(self._deposit(positions, [x_grid], dtype=on_device.dtype))
        width = float(np.sqrt(kde_kernel_covariance(positions, self.kde_bandwidth)[0, 0]))
        return gaussian_kde_gpu_internal(positions_gpu, x_grid_gpu, width, backend)

    def _solve_fp_system_gpu(self, m_initial_condition: np.ndarray, U_solution_for_drift: np.ndarray) -> np.ndarray:
        """
        GPU pipeline - full particle evolution on GPU.

        Keeps the evolution on the device; one transfer per step takes the positions to the host for the KDE kernel's
        width.

        The GPU solver runs a BC that takes the fast path -- one reflecting or periodic condition everywhere, or
        reflecting conditions on face labels alone -- and refuses one that routes per point, an absorbing wall
        included.
        """
        if self._needs_segment_aware_bc():
            raise NotImplementedError(
                "FPParticleSolver: the GPU path applies one particle action, reflect or wrap, on every wall; it "
                "implements no segment-aware absorbing boundary and no per-point boundary (#1910, #2764). This BC "
                "routes per point (needs_segment_aware_bc): one condition covers its boundary and absorbs; or its "
                "conditions differ and one of them does not reflect a particle, such as an exit or a periodic "
                "condition declared face by face; or its conditions differ and a segment is placed by region, "
                "sdf_region, region_name or normal_direction, even where every condition reflects; or default_bc is "
                "set to a condition that does not reflect and no global segment covers the boundary, which counts even "
                "where the face segments leave it no wall. The GPU evolution loop never consults "
                "`_needs_segment_aware_bc()`, so it would apply one action everywhere and report a plausible density. "
                "Use backend='numpy' for this BC; an axis periodic on one face only is refused on every path (#2713). "
                "On the GPU path, declare one reflecting or periodic condition everywhere, as one global segment or "
                "as default_bc with no other segment, or reflecting conditions on face labels alone (boundary=)."
            )
        if self._implicit_domain is not None:
            raise NotImplementedError(
                "FPParticleSolver: the GPU path does not place particles that end a step outside the particles' "
                "domain (#2688). Its particles live on the device, and neither its initial sampling nor its step "
                "consults the domain -- an ImplicitDomain geometry or implicit_domain= -- so it would record them "
                "outside. Use backend='numpy' with such a domain."
            )

        from mfgarchon.utils.particle_utils import (
            apply_boundary_conditions_gpu,
            interpolate_1d_gpu,
            sample_from_density_gpu,
        )

        # Use geometry-aware parameter extraction
        params = self._get_grid_params()
        Nx = params["Nx"]
        Nt = params["Nt"]
        Dx = params["Dx"]
        Dt = params["Dt"]
        sigma_sde = params["volatility"]
        x_grid = params["xSpace"]
        xmin = params["xmin"]
        xmax = params["xmax"]
        Lx = params["Lx"]

        if Nt == 0:
            return np.zeros((0, Nx))

        # Convert inputs to GPU ONCE at start
        x_grid_gpu = self.backend.from_numpy(x_grid)
        U_drift_gpu = self.backend.from_numpy(U_solution_for_drift)

        # Allocate arrays on GPU
        X_particles_gpu = self.backend.zeros((Nt, self.num_particles))
        M_density_gpu = self.backend.zeros((Nt, Nx))

        # Sample initial particles on GPU
        m_initial_gpu = self.backend.from_numpy(m_initial_condition)
        X_particles_gpu[0, :] = sample_from_density_gpu(
            m_initial_gpu,
            x_grid_gpu,
            self.num_particles,
            self.backend,
            seed=None if self.seed is None else int(self._rng.integers(0, 2**32 - 1)),
        )

        # Initial density: the internal GPU KDE, or the deposit (`_gpu_density`)
        M_density_gpu[0, :] = self._gpu_density(X_particles_gpu[0, :], x_grid, x_grid_gpu, level=0)

        # Unconditional: the caller's mass is put back under NONE too.
        M_density_gpu[0, :] = self._normalize_density(
            M_density_gpu[0, :], Dx, use_backend=True, deposited=0 in self.deposited_levels
        )

        if Nt == 1:
            self.M_particles_trajectory = self.backend.to_numpy(X_particles_gpu)
            return self.backend.to_numpy(M_density_gpu)

        # Main evolution loop - ALL GPU
        for t in range(Nt - 1):
            U_t_gpu = U_drift_gpu[t, :]

            # Compute gradient on grid (use shared nD method)
            if Nx > 1:
                gradients_gpu = self._compute_gradient_nd(U_t_gpu, use_backend=True)
                dUdx_gpu = gradients_gpu[0]  # First (and only) dimension
            else:
                dUdx_gpu = self.backend.zeros((Nx,))

            # Interpolate gradient to particle positions (GPU)
            if Nx > 1:
                dUdx_particles_gpu = interpolate_1d_gpu(X_particles_gpu[t, :], x_grid_gpu, dUdx_gpu, self.backend)
            else:
                dUdx_particles_gpu = self.backend.zeros((self.num_particles,))

            # Drift via H.optimal_control, which runs on host NumPy: computed there once and uploaded.
            dUdx_host = self.backend.to_numpy(dUdx_particles_gpu)
            x_host = self.backend.to_numpy(X_particles_gpu[t, :])
            # The step's density, on the host as the positions are, read at the particles.
            m_host = self._estimate_density_at_particles(
                x_host.reshape(-1, 1), self.backend.to_numpy(M_density_gpu[t, :]), [x_grid], [(xmin, xmin + Lx)]
            )
            drift_host = self._advective_drift(x_host, dUdx_host, t * Dt, m_host)
            drift_gpu = self.backend.from_numpy(np.asarray(drift_host, dtype=dUdx_host.dtype))

            # Random noise (GPU native RNG)
            if Dt > 1e-14:
                # Generated on the CPU and transferred
                noise_scale = sigma_sde * np.sqrt(Dt)
                # standard_normal, not randn: Generator has no `randn`.
                noise_np = self._rng.standard_normal(self.num_particles) * noise_scale
                noise_gpu = self.backend.from_numpy(noise_np)
            else:
                noise_gpu = self.backend.zeros((self.num_particles,))

            # Euler-Maruyama update (GPU)
            X_particles_gpu[t + 1, :] = X_particles_gpu[t, :] + drift_gpu * Dt + noise_gpu

            # Apply boundary handling (GPU, supports mixed BCs)
            # Map topology to GPU bc_type: "bounded" -> "no_flux" for GPU function
            topology_1d = self._get_topology_per_dimension(1)[0]
            gpu_bc_type = "periodic" if topology_1d == "periodic" else "no_flux"
            if Lx > 1e-14:
                X_particles_gpu[t + 1, :] = apply_boundary_conditions_gpu(
                    X_particles_gpu[t + 1, :], xmin, xmax, gpu_bc_type, self.backend
                )

            # Estimate density using internal GPU KDE, or the deposit. One transfer per step: the step's positions go to
            # the host for the kernel's width and the gate (`_gpu_density`).
            M_density_gpu[t + 1, :] = self._gpu_density(X_particles_gpu[t + 1, :], x_grid, x_grid_gpu, level=t + 1)

            # Unconditional, as at t=0 above.
            M_density_gpu[t + 1, :] = self._normalize_density(
                M_density_gpu[t + 1, :], Dx, use_backend=True, deposited=t + 1 in self.deposited_levels
            )

        # Store trajectory and convert to NumPy ONCE at end
        X_particles_np = self.backend.to_numpy(X_particles_gpu)
        M_density_np = self.backend.to_numpy(M_density_gpu)

        # Finalize: store trajectory, build history, return result
        # GPU solver is 1D only, uses Nt time points
        return self._finalize_particle_solve(M_density_np, X_particles_np, Nt, dimension=1)

    def _solve_fp_system_callable_drift(
        self,
        M_initial: np.ndarray | None,
        drift_callable: Callable,
        volatility: float | np.ndarray | Callable | None = None,
        show_progress: bool | None = None,
        initial_particles: np.ndarray | None = None,
        drift_needs_density: bool = True,
        volatility_kind: str | None = None,
    ) -> np.ndarray:
        """
        Solve FP equation with callable (state-dependent) drift using particles.

        Evaluates drift at particle positions at each timestep, enabling
        nonlinear PDEs with state-dependent advection.

        Parameters
        ----------
        M_initial : np.ndarray or None
            Initial density on grid. Not required if initial_particles provided.
        drift_callable : callable
            Function α(t, x, m) -> drift velocity
            - t: time (scalar)
            - x: particle positions, shape (N_particles, d)
            - m: density at particle positions, shape (N_particles,)
            Returns: drift velocity, shape (N_particles, d) for nD or (N_particles,) for 1D
        volatility : float, np.ndarray, Callable, or None
            Volatility (SDE noise coefficient). SDE: dX = v dt + Σ dW, dW ~ N(0, dt·I_d), so D = (1/2) Σ Σ^T; a scalar
            σ is Σ = σ·I. Uses problem.volatility, with its kind, if None. Read by the declared kind:
            - float: constant isotropic volatility σ
            - "field", (*grid_shape,) array: spatially varying isotropic σ(x)
            - "tensor", (d, d) array: constant anisotropic noise matrix Σ
            - "tensor", (*grid_shape, d, d) array: spatially varying anisotropic Σ(x)
            - Callable: state-dependent scalar volatility σ(t, x, m) -> per-particle σ
        volatility_kind : str or None
            "field" or "tensor" for an array volatility; a tensor-valued callable is refused.
        show_progress : bool
            Show progress bar
        initial_particles : np.ndarray or None
            Pre-sampled initial particles, shape (num_particles, dimension).
            If provided, M_initial is not used for sampling (meshfree initialization).

        Returns
        -------
        np.ndarray
            Density evolution on grid, shape (Nt+2, *grid_shape), one level more than the grid-drift path's (#2412)
        """
        from mfgarchon.types.pde_coefficients import DriftCallable

        # Validate callable
        if not isinstance(drift_callable, DriftCallable):
            raise TypeError(
                "drift_field callable does not match DriftCallable protocol. A drift is a function read by "
                "the names it declares, of t, x and m, with x a coordinate tuple."
            )

        # Get parameters
        params = self._get_grid_params()
        Nt = params["Nt"]
        Dt = params["Dt"]
        dimension = params["dimension"]
        grid_shape = params["grid_shape"]
        bounds = params["bounds"]
        spacings = params["spacings"]
        coordinates = params["coordinates"]

        # Initialize the particle history here: this path returns before solve_fp_system's own. preserve_indices keeps
        # it too.
        if self.density_mode in ("hybrid", "query_only") or self._preserve_indices:
            self._particle_history = []

        # Get volatility - supports constant, array, or callable
        # For SDE: dX = drift*dt + σ*dW (volatility = σ). One dispatch on the declared kind, for an override and for the
        # problem's own volatility alike: a (d, d) field on a d x d grid and a (d, d) tensor have the same shape, so the
        # shape cannot decide.
        volatility, volatility_kind = resolve_volatility_override(
            volatility, volatility_kind, problem=self.problem, consumer="FPParticleSolver.solve_fp_system"
        )
        volatility_is_callable = callable(volatility)
        drift_bound = _remembered(drift_callable, COEFFICIENT_SLOTS, "drift_field")  # one state across solves
        volatility_bound = _remembered(volatility, VOLATILITY_SLOTS, "volatility") if volatility_is_callable else None
        volatility_is_array = isinstance(volatility, np.ndarray)
        if volatility_kind == "tensor" and volatility_is_callable:
            raise NotImplementedError(
                "FPParticleSolver evaluates a callable volatility as one sigma per particle, and this "
                "one is declared volatility_kind='tensor', whose Sigma(t, x, m) this path does not "
                "apply (#2378). Pass the tensor as a constant (d, d) or per-point (*grid, d, d) array."
            )

        # The array forms, by kind: dX = v dt + Σ dW, dW ~ N(0, dt·I_d)  =>  D = (1/2) Σ Σ^T, as on the FDM tensor path.
        # A scalar σ is Σ = σ·I, D = σ²/2.
        volatility_is_matrix = False
        matrix_is_spatial = False
        if volatility_is_array:
            vf_shape = volatility.shape
            if volatility_kind == "tensor":
                if vf_shape == (dimension, dimension):
                    # Constant anisotropic noise matrix Σ
                    volatility_is_matrix = True
                elif vf_shape == (*grid_shape, dimension, dimension):
                    # Spatially varying anisotropic noise matrix Σ(x) on the grid
                    volatility_is_matrix = True
                    matrix_is_spatial = True
                else:
                    raise ValueError(
                        f"A volatility_kind='tensor' volatility has shape {vf_shape}. Pass a constant "
                        f"matrix ({dimension}, {dimension}) or a spatial matrix field of shape "
                        f"{(*grid_shape, dimension, dimension)}."
                    )
            elif vf_shape != grid_shape:
                # A field is one σ per grid point, so it matches the grid exactly
                raise ValueError(
                    f"A volatility_kind='field' volatility has shape {vf_shape} but the spatial grid "
                    f"shape is {grid_shape}: a field is one σ per grid point. For anisotropic noise, "
                    f"pass a ({dimension}, {dimension}) or {(*grid_shape, dimension, dimension)} "
                    "matrix with volatility_kind='tensor'."
                )

        if isinstance(volatility, (int, float)):
            base_sigma = float(volatility)
        elif volatility_is_array or volatility_is_callable:
            # Spatially varying or state-dependent volatility
            # Will be evaluated per timestep at particle positions
            base_sigma = None  # Evaluated dynamically
        else:
            raise TypeError(f"volatility must be None, float, np.ndarray, or Callable, got {type(volatility)}")

        # Pre-compute sigma_sde if the volatility is constant. It is the SDE volatility σ, used directly.
        if base_sigma is not None:
            sigma_sde_constant = base_sigma  # Direct use: σ_sde = σ
        else:
            sigma_sde_constant = None

        # A segment-aware BC (Dirichlet absorbing exits, say) takes the absorbing-particle path instead of the
        # uniform-topology one.
        use_segment_aware_bc = self._needs_segment_aware_bc()
        if use_segment_aware_bc:
            # Reset exit-flux tracking for this solve
            self.exit_flux_history = []
            self.exit_positions_history = []
            self.total_absorbed = 0

        # Initialize particles - either from pre-sampled or from density grid.
        # Storage choice: segment-aware BC may absorb particles → variable count per
        # step → list. Uniform BC preserves count → fixed (Nt+1, N, d) array.
        if use_segment_aware_bc:
            particles_list: list[np.ndarray] | None = [None] * (Nt + 1)  # type: ignore[list-item]
            current_particles = None
        else:
            particles_list = None
            current_particles = np.zeros((Nt + 1, self.num_particles, dimension))

        if initial_particles is not None:
            # Meshfree initialization: use pre-sampled particles directly
            if initial_particles.shape[0] != self.num_particles:
                raise ValueError(
                    f"initial_particles has {initial_particles.shape[0]} particles, expected {self.num_particles}"
                )
            if initial_particles.shape[1] != dimension:
                raise ValueError(f"initial_particles has dimension {initial_particles.shape[1]}, expected {dimension}")
            self._refuse_initial_particles_inside_an_obstacle(
                initial_particles, "the particles given as initial_particles", "Pass positions inside the domain."
            )
            init_p = initial_particles
        else:
            # Standard: sample from grid density
            init_p = self._sample_particles_from_density_nd(M_initial, coordinates, self.num_particles)

        if use_segment_aware_bc:
            particles_list[0] = init_p
        else:
            current_particles[0] = init_p
        # Slice 0 here is the caller's array and never reaches `_to_caller_mass`, so N_0 is taken
        # from the particles directly; otherwise the first KDE slice, one absorbing step later, would.
        self._n_particles_initial = self._count_alive(init_p)

        # preserve_indices under a segment-aware BC; otherwise nothing is absorbed, and the trajectory already keeps
        # every row. The step loop keeps compact arrays of the live particles; the full-size NaN-marked slices are for
        # storage.
        preserved = (
            _IndexPreservingTrajectory(init_p, Nt + 1) if use_segment_aware_bc and self._preserve_indices else None
        )

        # Allocate density array (only used if density_mode != "query_only")
        M_density_on_grid = np.zeros((Nt + 1, *grid_shape))
        if M_initial is not None:
            # The caller's own array, used as it stands: it is no reconstruction, so there is no drift to correct and no
            # factor to apply. `m_at_particles` interpolates from `M_density_on_grid[t_idx]`, so this slice is the
            # density the drift callable sees on the first step.
            M_density_on_grid[0] = M_initial.copy()

        # Progress bar
        from mfgarchon.utils.progress import create_progress_bar, should_show_progress

        timestep_range = create_progress_bar(
            range(Nt),
            verbose=should_show_progress(show_progress),
            desc="FP Particle (callable drift)",
        )

        # Time evolution with callable drift
        for t_idx in timestep_range:
            t_current = t_idx * Dt
            # Fetch particles at this step (variable count under segment-aware BC)
            particles_t = particles_list[t_idx] if use_segment_aware_bc else current_particles[t_idx]
            n_particles_t = len(particles_t)
            # Skip if all particles absorbed
            if n_particles_t == 0:
                if use_segment_aware_bc:
                    particles_list[t_idx + 1] = np.empty((0, dimension), dtype=particles_t.dtype)
                if preserved is not None:
                    preserved.record(t_idx + 1, particles_list[t_idx + 1], None)
                if self.density_mode != "query_only":
                    M_density_on_grid[t_idx + 1] = np.zeros(grid_shape)
                continue

            # Estimate density at particle positions for state-dependent drift
            # Skip if drift_needs_density=False (optimization for drifts that don't use m)
            if not drift_needs_density:
                # Drift doesn't depend on density - pass dummy zeros
                m_at_particles = np.zeros(n_particles_t)
            elif M_initial is not None:
                # Standard: interpolate from grid density
                m_at_particles = self._estimate_density_at_particles(
                    particles_t, M_density_on_grid[t_idx], coordinates, bounds
                )
            else:
                # Meshfree: use KDE on current particles (for initial_particles mode)
                # This provides self-consistent density estimate without grid
                # reflect_bounds makes ghosts at the walls, without which the density there reads about half.
                from mfgarchon.alg.numerical.fp_solvers.particle_density_query import ParticleDensityQuery

                reflect_bounds = self._infer_reflect_bounds(bounds)
                query = ParticleDensityQuery(
                    particles_t,
                    bandwidth_rule="scott",
                    reflect_bounds=reflect_bounds,
                )
                m_at_particles = query.query_density(particles_t, method="hybrid", k=min(50, len(particles_t) - 1))

            # Evaluate drift callable
            # For 1D: x is (N,) and returns (N,)
            # For nD: x is (N, d) and returns (N, d)
            x_for_callable = moving_points(particles_t, dimension)
            drift_values = np.asarray(drift_bound(t=t_current, x=x_for_callable, m=m_at_particles), dtype=float)
            if dimension == 1:
                # Ensure shape is (N, 1) for consistent processing
                if drift_values.ndim == 1:
                    drift = drift_values[:, np.newaxis]
                else:
                    drift = drift_values
            else:
                drift = drift_values
                if drift.ndim == 1:
                    # Scalar drift applied to all dimensions
                    drift = np.tile(drift[:, np.newaxis], (1, dimension))

            # Generate Brownian increments with per-particle diffusion support
            # n_particles_t and not self.num_particles: the count varies under a segment-aware BC.
            if sigma_sde_constant is not None:
                # Constant diffusion - use pre-computed value
                dW = self._generate_brownian_increment_nd(n_particles_t, dimension, Dt, sigma_sde_constant)
            elif volatility_is_matrix:
                # Anisotropic noise matrix Σ. Draw a UNIT Brownian increment dW_p ~ N(0, dt·I_d) (σ=1, no
                # double-application of σ), then apply the per-particle increment ΔX_diff = Σ(x_p) @ dW_p. Per-step
                # covariance = dt·Σ Σ^T ⇒ diffusion tensor D = (1/2) Σ Σ^T, the FDM tensor-diffusion convention.
                dW_unit = self._generate_brownian_increment_nd(n_particles_t, dimension, Dt, 1.0)
                if matrix_is_spatial:
                    # Σ(x): interpolate each matrix entry to particles (same linear
                    # grid-to-particle path used for spatial scalar volatility).
                    sigma_matrix_at_particles = self._interpolate_matrix_field_at_particles(
                        particles_t, volatility, coordinates, bounds, dimension
                    )
                    dW = np.einsum("pij,pj->pi", sigma_matrix_at_particles, dW_unit)
                else:
                    # Constant Σ: (Σ @ dW_p^T)^T == dW_unit @ Σ^T
                    dW = dW_unit @ volatility.T
            else:
                # Spatially varying or callable volatility - evaluate at particle positions
                if volatility_is_callable:
                    # Callable: sigma(t, x, m) -> per-particle sigma
                    sigma_at_particles = volatility_bound(t=t_current, x=x_for_callable, m=m_at_particles)
                else:
                    # Array: interpolate from grid
                    sigma_at_particles = self._interpolate_field_at_particles(
                        particles_t, volatility, coordinates, bounds
                    )

                # Ensure sigma_at_particles is 1D array of shape (n_particles_t,)
                sigma_at_particles = np.atleast_1d(sigma_at_particles).ravel()
                if sigma_at_particles.shape[0] == 1:
                    # Broadcast scalar to all particles
                    sigma_at_particles = np.full(n_particles_t, sigma_at_particles[0])

                # Generate per-particle Brownian increments
                # sigma_at_particles is the SDE volatility σ. SDE: dX = v dt + σ dW, so dW_i = σ_i * N(0, sqrt(dt))
                sigma_sde_particles = sigma_at_particles  # Direct use
                dW = sigma_sde_particles[:, np.newaxis] * self._rng.normal(0, np.sqrt(Dt), (n_particles_t, dimension))

            # Euler-Maruyama step
            new_particles = particles_t + drift * Dt + dW

            # Each step ends at its first contacts with the particles' boundary, a periodic face's included: see
            # `_finish_step`.
            new_particles, absorbed_mask, _n_absorbed = self._finish_step(
                new_particles, particles_t, bounds, use_segment_aware_bc
            )
            if use_segment_aware_bc:
                particles_list[t_idx + 1] = new_particles
                if preserved is not None:
                    preserved.record(t_idx + 1, new_particles, absorbed_mask)
            else:
                current_particles[t_idx + 1] = new_particles

            # Estimate density from particles, except under density_mode="query_only": there it is queried at arbitrary
            # points via the particle history.
            if self.density_mode != "query_only":
                M_density_on_grid[t_idx + 1] = self._estimate_density_from_particles_nd(
                    new_particles, coordinates, bounds, level=t_idx + 1
                )

                # Restore the caller's mass ALWAYS; correct the KDE's own drift only if asked.
                M_density_on_grid[t_idx + 1] = self._normalize_density_nd(
                    M_density_on_grid[t_idx + 1],
                    spacings,
                    particles=new_particles,
                    deposited=t_idx + 1 in self.deposited_levels,
                )

        # Finalize: store trajectory, build history, return result
        # Note: callable drift uses Nt+1 time points (0 to Nt inclusive)
        # With preserve_indices=True under a segment-aware BC the trajectory is the NaN-marked full-size history, of
        # fixed shape (Nt+1, N, d).
        trajectory: list[np.ndarray] | np.ndarray
        if preserved is not None:
            trajectory = preserved.slices
        else:
            trajectory = particles_list if use_segment_aware_bc else current_particles
        return self._finalize_particle_solve(
            M_density_on_grid,
            trajectory,
            Nt + 1,
            dimension=dimension,
            use_segment_aware_bc=use_segment_aware_bc,
        )

    def _interpolate_field_at_particles(
        self,
        particles: np.ndarray,
        field: np.ndarray,
        coordinates: list[np.ndarray],
        bounds: list[tuple[float, float]],
        fill_value: float = 0.0,
    ) -> np.ndarray:
        """
        Interpolate a grid field to particle positions.

        Delegates to _interpolate_grid_to_particles_nd() which uses the
        utils.numerical.particle.interpolate_grid_to_particles() function.

        Parameters
        ----------
        particles : np.ndarray
            Particle positions, shape (N_particles, dimension)
        field : np.ndarray
            Field values on grid, shape (*grid_shape)
        coordinates : list of np.ndarray
            The grid's node axes, on which the field is read
        bounds : list of tuple
            Domain bounds per dimension
        fill_value : float
            Value for out-of-bounds particles (default: 0.0, handled by utils)

        Returns
        -------
        np.ndarray
            Field values at particle positions, shape (N_particles,)
        """
        return self._interpolate_grid_to_particles_nd(field, coordinates, bounds, particles)

    def _interpolate_matrix_field_at_particles(
        self,
        particles: np.ndarray,
        matrix_field: np.ndarray,
        coordinates: list[np.ndarray],
        bounds: list[tuple[float, float]],
        dimension: int,
    ) -> np.ndarray:
        """
        Interpolate a spatial anisotropic volatility matrix field Σ(x) to particles.

        Each component ``matrix_field[..., i, j]`` is a scalar grid field of shape ``grid_shape``; it is interpolated
        to particle positions with the same linear grid-to-particle path used for scalar volatility fields.

        Parameters
        ----------
        particles : np.ndarray
            Particle positions, shape (N_particles, dimension).
        matrix_field : np.ndarray
            Volatility matrix field Σ(x), shape (*grid_shape, dimension, dimension).
        coordinates : list[np.ndarray]
            The grid's node axes.
        bounds : list[tuple[float, float]]
            Domain bounds per dimension.
        dimension : int
            Spatial dimension d.

        Returns
        -------
        np.ndarray
            Σ at each particle position, shape (N_particles, dimension, dimension).
        """
        n_particles = particles.shape[0]
        sigma_matrix = np.empty((n_particles, dimension, dimension))
        for i in range(dimension):
            for j in range(dimension):
                sigma_matrix[:, i, j] = self._interpolate_grid_to_particles_nd(
                    matrix_field[..., i, j], coordinates, bounds, particles
                )
        return sigma_matrix

    def _estimate_density_at_particles(
        self,
        particles: np.ndarray,
        grid_density: np.ndarray,
        coordinates: list[np.ndarray],
        bounds: list[tuple[float, float]],
    ) -> np.ndarray:
        """
        Estimate density at particle positions by interpolating grid density.

        Parameters
        ----------
        particles : np.ndarray
            Particle positions, shape (N_particles, dimension)
        grid_density : np.ndarray
            Density on grid, shape (*grid_shape)
        coordinates : list of np.ndarray
            Grid coordinates per dimension
        bounds : list of tuple
            Domain bounds per dimension

        Returns
        -------
        np.ndarray
            Density at particle positions, shape (N_particles,)
        """
        # Use general interpolation with fill_value=0 for out-of-bounds
        return self._interpolate_field_at_particles(particles, grid_density, coordinates, bounds, fill_value=0.0)
