"""Conservative Finite Volume Method (FVM) solver for the Fokker-Planck equation.

The FVM solver is **vertex-centred**: the unknowns sit on the grid's nodes and each node owns its dual cell.
`TensorProductGrid` builds `linspace(lo, hi, N)`, so the wall lies ON the end node and that node owns ``h/2`` while
an interior node owns ``h``. Those volumes are the trapezoid weights, which is why `grid.integrate` is the measure
this scheme conserves. The semi-discrete update is the flux-difference form over the control volume ``V_i``

.. math::

    \\frac{d m_i}{dt} = -\\frac{F_{i+1/2} - F_{i-1/2}}{V_i},
    \\qquad
    F_{i+1/2} = \\alpha_{i+1/2}\\, m_{i+1/2} - D\\,\\frac{m_{i+1} - m_i}{\\Delta x}.

The interface velocity ``alpha_{i+1/2}`` is *shared* by the two cells that touch the face, so the divergence
telescopes and the total mass ``grid.integrate(m)`` is conserved to machine precision for no-flux / periodic
boundaries, unless the positivity gate below clips. This is the higher-order extension of the conservative
divergence-upwind FDM stencil (:mod:`fp_fdm_alg_divergence_upwind`), and equals it on pure diffusion.

Reconstruction (``reconstruction`` ctor arg):

- ``"upwind"`` -- 1st-order upwind face value ``m_{i+1/2}`` (robust, ``O(dx)``).
- ``"muscl"`` [default] -- 2nd-order MUSCL with a ``minmod`` slope limiter
  (``O(dx^2)`` in smooth regions). The limiter alone does not make it positive: the sub-step bound below does.

Interface velocity source (one of, mirroring the divergence-upwind FDM options):

- ``potential_field`` ``U`` -> ``alpha_{i+1/2} = -coupling*(U_{i+1} - U_i)/dx`` (the MFG-coupling entry point; the
  FDM divergence-upwind stencil).
- ``drift_field`` ``alpha`` (the SDE/optimal-control velocity) -> averaged to the face,
  ``alpha_{i+1/2} = 1/2 (alpha_i + alpha_{i+1})``.

Time stepping: IMEX by Strang operator splitting -- explicit (sub-cycled) MUSCL/upwind advection on each half step,
implicit (backward-Euler) central diffusion in the middle. Each advection sub-step is a fraction of the forward-Euler
positivity bound ``dt * rate_i <= 1``, where ``rate_i`` is cell ``i``'s total outflow speed over its own control
volume, summed over axes (`advective_outflow_rate`). On a periodic axis that repeats its endpoint the bound also
needs the repeated node to equal node 0. `MFGProblem` refuses an ``m_initial`` that breaks this beyond rounding; a
``source_term_fp`` and what this solver is handed are not checked (#2336). After each time step the shared positivity
gate clips negative density below 1e-8 of the mass present and stops the solve above it; a clip adds the clipped mass.

Both sub-operators are individually mass-conserving (advection telescopes; the implicit diffusion uses the
conservative finite-volume Laplacian, whose weighted column sums vanish, ``w^T L = 0``), so the composite step
conserves mass exactly. The diffusion solve is an M-matrix, so positivity is preserved.

Diffusion ``D`` comes from the single-source converter ``diffusion_from_volatility`` (``D =
sigma^2/2``), matching the other FP solvers.

Boundary conditions: one uniform no-flux condition, or a grid periodic on every axis. Dirichlet, Robin and mixed
conditions are refused at construction.

Scope: ``TensorProductGrid``, scalar diffusion; tested in 1D and 2D. A volatility that varies in space, a tensor or a
callable is refused.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from mfgarchon.alg.base_solver import SchemeFamily
from mfgarchon.alg.numerical.fp_solvers.base_fp import BaseFPSolver, DriftConvention
from mfgarchon.alg.numerical.fp_solvers.fp_fvm_flux import advective_divergence, advective_outflow_rate
from mfgarchon.geometry.boundary.conditions import wrapped_axes
from mfgarchon.geometry.boundary.types import BCType
from mfgarchon.geometry.grids.tensor_grid import geometry_grid_axes, periodic_axis_spans
from mfgarchon.operators.differential.constructors import laplacian_operator, require_uniform_grid
from mfgarchon.types.callable_protocols import coordinate_tuple, evaluate_solver_source, grid_coordinates, point_tuple
from mfgarchon.utils.mfg_logging import get_logger
from mfgarchon.utils.non_finite_read import refuse_a_non_finite_read, refuse_the_first_read_that_entered
from mfgarchon.utils.numerical import clip_nonnegative_or_raise
from mfgarchon.utils.numerical.volatility import diffusion_from_volatility
from mfgarchon.utils.pde_coefficients import assert_quadratic_drift, resolve_volatility_override

if TYPE_CHECKING:
    from collections.abc import Callable

    from mfgarchon.geometry import TensorProductGrid
    from mfgarchon.geometry.boundary import BoundaryConditions

logger = get_logger(__name__)

Reconstruction = Literal["upwind", "muscl"]

# Fractions of the forward-Euler positivity bound `dt * advective_outflow_rate <= 1` for the explicit advection
# sub-steps. A minmod MUSCL face value is at most 1.5 times its cell's density, so MUSCL's bound is 2/3.
_CFL_TARGET = {"upwind": 0.8, "muscl": 0.4}


def _from_the_handed_field(handed: np.ndarray | None, name: str, i: int, face_shape: tuple[int, ...]) -> str:
    """Where a face velocity formed from ``potential_field`` came from, as the caller handed it: the two nodes along the
    face's axis, and their values. A face between nodes j and j + 1 of axis d is formed from U at both; a seam face,
    from the axis' last node and its first. Empty for a velocity the caller handed as such."""
    if handed is None:
        return ""
    axis = int(name.rsplit("axis ", 1)[1])
    face = tuple(int(j) for j in np.unravel_index(i, face_shape))
    U = np.asarray(handed, dtype=float)
    if "seam" in name:  # the seam holds one face per transverse index; its two nodes are the axis' last and first
        low = (*face[:axis], U.shape[axis] - 1, *face[axis:])
        high = (*face[:axis], 0, *face[axis:])
    else:
        low = face
        high = (*face[:axis], face[axis] + 1, *face[axis + 1 :])
    return (
        f", formed from potential_field at nodes {low} and {high}, handed as {float(U[low])!r} and {float(U[high])!r}"
    )


class FPFVMSolver(BaseFPSolver):
    """Conservative finite-volume Fokker-Planck solver (1D/2D, upwind or MUSCL).

    Experimental: docs/user/numerical_methods.md has its known limits, under `FVM_UPWIND` and
    `FVM_MUSCL`.

    Parameters
    ----------
    problem : MFGProblem
        Problem definition (provides geometry, ``dt``, ``Nt``, ``sigma``). Its geometry is a `CartesianGrid` with uniform
        spacing; any other is refused at construction.
    boundary_conditions : BoundaryConditions | None
        Explicit BC override. If ``None``, resolved from the problem/geometry (default no-flux).
    reconstruction : {"upwind", "muscl"}
        Face reconstruction. ``"muscl"`` (default) is 2nd order with a minmod limiter;
        ``"upwind"`` is 1st order.
    """

    _scheme_family = SchemeFamily.FVM

    # No-flux and Neumann walls. Dirichlet is refused by its own guard below; Robin, Reflecting and Extrapolation are
    # not represented. A periodic axis is the geometry's, not a BC type.
    _SUPPORTED_BC_TYPES: frozenset = frozenset({BCType.NO_FLUX, BCType.NEUMANN})

    #: No FP solver applies a Neumann value, so this stays False. It is not reached with one:
    #: BaseFPSolver reads a shared NEUMANN(0) as zero flux and refuses a shared NEUMANN(g != 0)
    #: and an explicit one.
    honors_inhomogeneous_neumann: bool = False

    # The FP equation consumes the advective velocity alpha directly via ``drift_field``; a
    # value function ``U`` may instead be passed via ``potential_field`` (the solver then forms
    # alpha = -coupling*grad(U) at the faces). Default convention is VELOCITY.
    _drift_convention: DriftConvention = DriftConvention.VELOCITY

    def __init__(
        self,
        problem: Any,
        boundary_conditions: BoundaryConditions | None = None,
        reconstruction: Reconstruction = "muscl",
    ) -> None:
        super().__init__(problem)
        self.fp_method_name = "FVM"

        if reconstruction not in ("upwind", "muscl"):
            raise ValueError(f"Invalid reconstruction: {reconstruction!r}. Use 'upwind' or 'muscl'.")
        self.reconstruction: Reconstruction = reconstruction

        self.dimension = self._detect_dimension()

        require_uniform_grid(problem.geometry, "FPFVMSolver")

        self.boundary_conditions = self._resolve_boundary_conditions(boundary_conditions)
        self._bc_types = self._resolve_bc_types(self.boundary_conditions, problem.geometry, self.dimension)

        # Refused at construction and not at the solve: the advective flux has no Dirichlet inflow.
        if any(seg.bc_type == BCType.DIRICHLET for seg in self.boundary_conditions.segments):
            raise NotImplementedError(
                "FP FVM (v1) does not support Dirichlet BC (Issue #422 scope); use no_flux/neumann/periodic."
            )
        # The other types FVM cannot honor (Robin, Reflecting, Extrapolation).
        self._validate_bc_support(self.boundary_conditions)

    # ------------------------------------------------------------------
    # Setup helpers
    # ------------------------------------------------------------------
    def _resolve_boundary_conditions(self, boundary_conditions: BoundaryConditions | None) -> BoundaryConditions:
        """The FP's own BC when it was handed one, else the problem's shared BC (`MFGProblem.get_boundary_conditions`),
        as FPFDMSolver reads it."""
        return self._boundary_conditions_source(boundary_conditions)

    def _boundary_conditions_source(self, boundary_conditions: BoundaryConditions | None) -> BoundaryConditions:
        """Which object supplies the BC.

        A BC passed here is the FP's own, and a NEUMANN in it is refused; the problem's shared BC is translated, so a
        NEUMANN there is zero flux.
        """
        if boundary_conditions is not None:
            return self._fp_own_bc(boundary_conditions)
        return self._fp_view_of_shared(self.problem.get_boundary_conditions())

    @staticmethod
    def _resolve_bc_types(bc: BoundaryConditions, geometry: Any, ndim: int) -> list[str]:
        """Per-axis BC type strings: "periodic" on every axis of a grid periodic on every axis, else the type of a
        uniform BC on every axis. Only these two are supported."""
        periodic = wrapped_axes(bc, geometry)
        if len(periodic) == ndim:
            return ["periodic"] * ndim
        if periodic:
            raise NotImplementedError(
                f"FP FVM solver supports a grid periodic on every axis or on none in v1 (Issue #422), and this grid "
                f"declares axes {sorted(periodic)} of {ndim} periodic."
            )
        try:
            bc_type = bc.type
        except ValueError as exc:
            raise NotImplementedError(
                "FP FVM solver supports only uniform boundary conditions in v1 (Issue #422). "
                "Mixed/per-segment BCs are deferred."
            ) from exc
        return [bc_type] * ndim

    def _scalar_diffusion(
        self, volatility: float | np.ndarray | Callable | None, volatility_kind: str | None = None
    ) -> float:
        """Resolve the scalar diffusion coefficient D = sigma^2/2 (single source).

        ``None`` is the problem's own volatility, taken through the same checks as an override, and both are read by
        their declared kind.
        """
        volatility, volatility_kind = resolve_volatility_override(
            volatility, volatility_kind, problem=self.problem, consumer="FPFVMSolver.solve_fp_system"
        )
        if isinstance(volatility, (int, float)):
            sigma = float(volatility)
        elif isinstance(volatility, np.ndarray):
            # A tensor is refused before the constancy check below, which an all-equal matrix such as np.full((2, 2), s)
            # would pass as the scalar s.
            if volatility_kind == "tensor":
                raise NotImplementedError(
                    "FP FVM solver supports only a scalar volatility, and this one is a tensor "
                    "(volatility_kind='tensor')."
                )
            arr = np.asarray(volatility, dtype=float)
            if float(np.ptp(arr)) > 1e-12:
                raise NotImplementedError(
                    "FP FVM solver supports only scalar (constant) volatility in v1 (Issue #422). "
                    "Spatially-varying / tensor volatility is deferred."
                )
            sigma = float(arr.reshape(-1)[0])
        else:
            raise NotImplementedError(
                "FP FVM solver supports only scalar/None volatility in v1 (Issue #422). "
                f"Callable volatility is deferred (got {type(volatility).__name__})."
            )
        return float(diffusion_from_volatility(sigma))

    def _build_diffusion_lu(self, shape: tuple[int, ...], dt: float, diffusion: float):
        """Prefactor the backward-Euler diffusion matrix B = I - dt*D*L (conservative L).

        Returns ``None`` when D == 0 (no diffusion solve needed).
        """
        if diffusion == 0.0:
            return None
        # The grid's periodic axes wrap, each over the nodes its layout makes distinct; the BC governs the faces of the
        # others.
        laplacian = laplacian_operator(self.problem.geometry, bc=self.boundary_conditions).as_scipy_sparse()
        n_total = int(np.prod(shape))
        system = sparse.eye(n_total, format="csc") - dt * diffusion * laplacian
        return splu(system.tocsc())

    # ------------------------------------------------------------------
    # Interface velocity
    # ------------------------------------------------------------------
    def _seam_faces(self, shape: tuple[int, ...]) -> list[bool]:
        """Per axis, whether it wraps across a face of its own, from the last node to node 0. It does where the two are
        distinct nodes; where the last node repeats node 0, that face is the last interior one."""
        spans = periodic_axis_spans(self.problem.geometry)
        return [span == n for span, n in zip(spans, shape, strict=True)]

    def _face_velocity_from_potential(self, u_slice: np.ndarray, m_slice: np.ndarray, t: float):
        """alpha_{i+1/2} = H.optimal_control(x_{i+1/2}, m_{i+1/2}, (U_{i+1}-U_i)/dx, t) per axis.

        The forward-difference face gradient is the one ``compute_fp_velocity_field`` uses. A Hamiltonian that is
        not separable, or whose optimal control is not ``-c*grad(U)``, is refused.
        """
        H = getattr(self.problem, "hamiltonian_class", None)
        if H is None:
            raise ValueError(
                "FP FVM potential_field path needs problem.hamiltonian_class to source the "
                "advective drift alpha* = H.optimal_control(...); the problem has none. Pass a "
                "precomputed drift_field, or set a Hamiltonian on the problem (Issue #1528)."
            )
        # A Hamiltonian that is not separable has an optimal control that depends on the state or the density. It is
        # refused here, before `assert_quadratic_drift`, which passes over it.
        from mfgarchon.core.hamiltonian import HEvalState, SeparableHamiltonian, checked_control

        if not isinstance(H, SeparableHamiltonian):
            raise NotImplementedError(
                f"FP FVM potential_field drift routes through H.optimal_control(t, x, p, m), which is "
                f"single-valued in p only for a SeparableHamiltonian; got {type(H).__name__} (non-separable), "
                f"whose optimal control is density/state-dependent. Provide a SeparableHamiltonian, or pass the "
                f"precomputed optimal-control velocity alpha* through the drift_field channel instead "
                f"(Issue #1528 / RFC #1574 Phase 1)."
            )
        # A separable Hamiltonian whose optimal control is not -c*grad(U) is refused.
        assert_quadratic_drift(self.problem, context="FP FVM potential_field")
        spacing = list(self.problem.geometry.get_grid_spacing())
        ndim = u_slice.ndim
        shape = u_slice.shape
        # The grid's own node axes, from their one owner.
        axes = geometry_grid_axes(self.problem.geometry)
        if axes is None or tuple(axis.size for axis in axes) != tuple(shape):
            raise ValueError(
                f"FP FVM: the value slice has shape {tuple(shape)}, and the problem's geometry "
                f"({type(self.problem.geometry).__name__}) has no tensor grid of that shape to place it on (#2756)."
            )
        seams = self._seam_faces(shape)
        alpha_faces: list[np.ndarray] = []
        alpha_wrap: list[np.ndarray | None] = []
        for d in range(ndim):
            dx = spacing[d]
            # The forward difference at each interior face
            p_d = np.diff(u_slice, axis=d) / dx
            nodes_d = axes[d]
            face_coord = 0.5 * (nodes_d[:-1] + nodes_d[1:])
            x_faces = grid_coordinates([*axes[:d], face_coord, *axes[d + 1 :]])
            lo = [slice(None)] * ndim
            hi = [slice(None)] * ndim
            lo[d] = slice(0, shape[d] - 1)
            hi[d] = slice(1, shape[d])
            m_faces = 0.5 * (m_slice[tuple(lo)] + m_slice[tuple(hi)])
            alpha_d = checked_control(
                H.evaluate_optimal_control(HEvalState(x=x_faces, m=m_faces, p=p_d, t=t)),
                p_d,
                reader="FPFVMSolver",
                source=H,
                m=m_faces,
            )
            alpha_faces.append(alpha_d)
            if seams[d]:
                wrap = np.take(u_slice, 0, axis=d) - np.take(u_slice, -1, axis=d)
                p_wrap = wrap / dx
                # Seam face between x[-1] and x[0]+L; position is unused by a separable H but kept
                # face-consistent for a general (x-dependent) control cost.
                seam = np.squeeze(
                    np.stack(np.meshgrid(*axes[:d], [nodes_d[-1] + 0.5 * dx], *axes[d + 1 :], indexing="ij"), axis=-1),
                    axis=d,
                )
                x_wrap = point_tuple(seam) if ndim == 1 else coordinate_tuple(seam, ndim)
                m_wrap = 0.5 * (np.take(m_slice, 0, axis=d) + np.take(m_slice, -1, axis=d))
                alpha_w = checked_control(
                    H.evaluate_optimal_control(HEvalState(x=x_wrap, m=m_wrap, p=p_wrap, t=t)),
                    p_wrap,
                    reader="FPFVMSolver",
                    source=H,
                    m=m_wrap,
                )
                alpha_wrap.append(alpha_w)
            else:
                alpha_wrap.append(None)
        return alpha_faces, alpha_wrap

    def _face_velocity_from_drift(self, drift_slice: np.ndarray, shape: tuple[int, ...]):
        """Average node-centered velocity to faces, the seam face included where the axis has one (`_seam_faces`).

        Accepts a node-centered velocity (shape ``shape`` in 1D, or ``(*shape, ndim)`` in nD) or,
        in 1D, a face-centered velocity of length ``Nx-1`` (used directly), unless the axis has a seam face besides.
        """
        ndim = len(shape)
        seams = self._seam_faces(shape)
        alpha_faces: list[np.ndarray] = []
        alpha_wrap: list[np.ndarray | None] = []

        if ndim == 1:
            n = shape[0]
            if drift_slice.shape == (n - 1,):
                # Already face-centered.
                alpha_faces.append(np.asarray(drift_slice, dtype=float))
                if seams[0]:
                    raise NotImplementedError(
                        f"FPFVMSolver: this periodic grid's last node is distinct from node 0, so it has {n} faces, and "
                        f"a face-centered drift_field of {n - 1} leaves out the one between them. Pass the velocity at "
                        f"the {n} nodes, shape (Nt + 1, {n})."
                    )
                alpha_wrap.append(None)
                return alpha_faces, alpha_wrap
            if drift_slice.shape != (n,):
                raise ValueError(
                    f"1D drift_field slice has shape {drift_slice.shape}; expected node-centered "
                    f"({n},) or face-centered ({n - 1},)."
                )
            vd = np.asarray(drift_slice, dtype=float)
            alpha_faces.append(0.5 * (vd[:-1] + vd[1:]))
            if seams[0]:
                alpha_wrap.append(np.asarray(0.5 * (vd[-1] + vd[0])))
            else:
                alpha_wrap.append(None)
            return alpha_faces, alpha_wrap

        # nD: vector velocity, shape (*shape, ndim).
        if drift_slice.shape != (*shape, ndim):
            raise ValueError(
                f"nD drift_field slice has shape {drift_slice.shape}; expected node-centered "
                f"vector field {(*shape, ndim)}."
            )
        for d in range(ndim):
            comp = np.asarray(drift_slice[..., d], dtype=float)
            lo = [slice(None)] * ndim
            hi = [slice(None)] * ndim
            lo[d] = slice(0, shape[d] - 1)
            hi[d] = slice(1, shape[d])
            alpha_faces.append(0.5 * (comp[tuple(lo)] + comp[tuple(hi)]))
            if seams[d]:
                alpha_wrap.append(0.5 * (np.take(comp, -1, axis=d) + np.take(comp, 0, axis=d)))
            else:
                alpha_wrap.append(None)
        return alpha_faces, alpha_wrap

    # ------------------------------------------------------------------
    # Sub-operators
    # ------------------------------------------------------------------
    def _name_a_non_finite_outflow_rate(
        self,
        reads: dict[str, Any],
        origin: str,
        shape: tuple[int, ...],
        spacing: list[float],
        k: int,
        n_steps: int,
        dt: float,
        handed: np.ndarray | None = None,
    ) -> None:
        """The advection's sub-step count (`_advect`) reads every cell's outflow rate, a decision a non-finite face
        velocity enters before the step has a result. It is read here, ahead of that decision, on the same rates, and
        the first face velocity whose NaN or infinity reaches a rate is named. ``handed`` is the ``potential_field``
        row the face velocities were formed from, named beside them as the caller handed it."""
        faces = [reads[f"{origin} at the faces of axis {d}"] for d in range(len(shape))]
        if not any(bool(np.any(a != 0.0)) for a in faces):
            return
        spans = list(periodic_axis_spans(self.problem.geometry))

        def rates(read: dict[str, Any]) -> np.ndarray:
            return advective_outflow_rate(
                [read[f"{origin} at the faces of axis {d}"] for d in range(len(shape))],
                [read.get(f"{origin} at the seam of axis {d}") for d in range(len(shape))],
                spacing,
                self._bc_types,
                shape,
                spans,
            )

        velocities = {name: value for name, value in reads.items() if name != "source_term"}
        if np.all(np.isfinite(rates(velocities))):
            return
        refuse_the_first_read_that_entered(
            "FPFVMSolver's advection sub-step count",
            velocities,
            rates,
            lambda name, i: (
                f"time step {k + 1} of {n_steps}, t={k * dt:g}, "
                f"face {tuple(int(j) for j in np.unravel_index(i, np.shape(velocities[name])))}"
                + _from_the_handed_field(handed, name, i, np.shape(velocities[name]))
            ),
        )

    def _advect(self, m, alpha_faces, alpha_wrap, dt_adv, spacing):
        """Explicit (CFL-bounded, sub-cycled forward Euler) advection over ``dt_adv``."""
        spans = list(periodic_axis_spans(self.problem.geometry))
        # The bound sums the outflow over the axes, over each cell's own control volume, which is half a cell at a
        # no-flux wall.
        rate = float(np.max(advective_outflow_rate(alpha_faces, alpha_wrap, spacing, self._bc_types, m.shape, spans)))
        if rate == 0.0:
            return m
        n_sub = max(1, math.ceil(dt_adv * rate / _CFL_TARGET[self.reconstruction]))
        dt_sub = dt_adv / n_sub
        for _ in range(n_sub):
            div = advective_divergence(
                m,
                alpha_faces,
                alpha_wrap,
                spacing,
                self.reconstruction,
                self._bc_types,
                spans=spans,
            )
            m = m - dt_sub * div
        return m

    # ------------------------------------------------------------------
    # Main solve
    # ------------------------------------------------------------------
    def solve_fp_system(
        self,
        M_initial: np.ndarray | None = None,
        drift_field: np.ndarray | Callable | None = None,
        volatility: float | np.ndarray | Callable | None = None,
        show_progress: bool | None = None,
        progress_callback: Callable[[int], None] | None = None,
        potential_field: np.ndarray | None = None,
        source_term: Callable[[float, Any], np.ndarray] | None = None,
        volatility_kind: str | None = None,
    ) -> np.ndarray:
        """Evolve the FP density forward in time with the conservative FVM scheme.

        Parameters
        ----------
        M_initial : np.ndarray
            Initial density ``m(0, x)`` at the nodes, shape ``(*spatial_shape)``.
        drift_field : np.ndarray | None
            Advective velocity ``alpha(t, x)`` (node-centered). 1D shape ``(Nt+1, Nx)``;
            nD shape ``(Nt+1, *spatial, ndim)``. Averaged to faces. In 1D also face-centered, ``(Nt+1, Nx-1)``,
            except on a periodic grid whose last node is distinct from node 0. Mutually exclusive with
            ``potential_field``.
        volatility : float | np.ndarray | None
            SDE volatility ``sigma`` (``D = sigma^2/2``). ``None`` uses ``problem.volatility``. Only a scalar, or a
            constant field (``volatility_kind="field"``), is supported.
        volatility_kind : str | None
            ``"field"`` or ``"tensor"`` for an array volatility; a tensor is refused.
        potential_field : np.ndarray | None
            Value function ``U(t, x)``, shape ``(Nt+1, *spatial)``. The face velocity is
            ``alpha = -coupling*grad(U)`` (MFG coupling entry point). Mutually exclusive with
            ``drift_field``.
        source_term : Callable | None
            Optional MMS source ``S(t, x_grid)``, applied explicitly, at the level a step starts from. A source adds
            mass.

        Returns
        -------
        np.ndarray
            Density evolution, shape ``(Nt+1, *spatial_shape)``.
        """
        # The solution's row handed at the door, its terminal value or its initial density, is read before any work and
        # refused here if it is not finite; every other array is judged by the step that reads it.
        refuse_a_non_finite_read(
            f"{type(self).__name__}.solve_fp_system",
            "its door",
            {"M_initial": M_initial},
        )
        if M_initial is None:
            M_initial = self.problem.get_m_initial()
        m0 = np.asarray(M_initial, dtype=float)
        shape = tuple(self.problem.geometry.get_grid_shape())
        if m0.shape != shape:
            raise ValueError(f"M_initial shape {m0.shape} does not match grid shape {shape}.")

        if drift_field is not None and potential_field is not None:
            raise ValueError(
                "Specify at most one of drift_field (velocity) or potential_field (value function U), not both."
            )
        if callable(drift_field):
            raise NotImplementedError(
                "FP FVM solver supports only array/None drift_field in v1 (Issue #422). Callable drift is deferred."
            )

        spacing = list(self.problem.geometry.get_grid_spacing())
        diffusion = self._scalar_diffusion(volatility, volatility_kind)

        # Number of time points: from the provided field, else from the problem.
        if potential_field is not None:
            field = np.asarray(potential_field, dtype=float)
            n_time = field.shape[0]
            velocity_mode = "potential"
        elif drift_field is not None:
            field = np.asarray(drift_field, dtype=float)
            n_time = field.shape[0]
            velocity_mode = "drift"
        else:
            field = None
            n_time = self.problem.Nt + 1
            velocity_mode = "zero"

        dt = self.problem.dt
        n_steps = max(0, n_time - 1)

        # CFL diagnostic for the implicit-diffusion accuracy (stability is unconditional).
        if diffusion > 0.0:
            cfl_diff = 2.0 * diffusion * dt / (min(spacing) ** 2)
            if cfl_diff > 1.0:
                logger.debug(
                    "FVM diffusive CFL=%.2f (implicit, stable; accuracy may degrade for CFL>>1).",
                    cfl_diff,
                )

        lu = self._build_diffusion_lu(shape, dt, diffusion)

        m_solution = np.empty((n_time, *shape), dtype=float)
        m_solution[0] = m0
        m = m0.copy()

        # (N, d) points, as every caller of `evaluate_solver_source` hands it, and not a (d, *shape) meshgrid.
        source_grid = self.problem.geometry.get_spatial_grid() if source_term is not None else None
        # The measure this scheme conserves, so the positivity gate below weighs negative mass the same way.
        # TensorProductGrid only (module docstring), which the problem's GeometryProtocol does not say.
        grid = cast("TensorProductGrid", self.problem.geometry)
        control_volumes = grid.measure_weights()

        # What a step's face velocities are named by.
        origin = {"potential": "the optimal control", "drift": "drift_field", "zero": "the zero drift"}[velocity_mode]
        for k in range(n_steps):
            idx = min(k, field.shape[0] - 1) if field is not None else 0
            if velocity_mode == "potential":
                # t = k*dt, the level the step starts from, and m that level's density.
                alpha_faces, alpha_wrap = self._face_velocity_from_potential(field[idx], m, k * dt)
            elif velocity_mode == "drift":
                alpha_faces, alpha_wrap = self._face_velocity_from_drift(field[idx], shape)
            else:
                alpha_faces = [np.zeros(_face_shape(shape, d), dtype=float) for d in range(len(shape))]
                alpha_wrap = [None] * len(shape)

            # What step k reads, in the order it reads it: the face velocities and the seams the Strang step advances,
            # then the source. The step takes them from this mapping, so a non-finite result can be traced to the first
            # of them that entered it.
            reads: dict[str, Any] = {f"{origin} at the faces of axis {d}": a for d, a in enumerate(alpha_faces)}
            reads.update({f"{origin} at the seam of axis {d}": w for d, w in enumerate(alpha_wrap) if w is not None})

            if source_term is not None:
                # One value per point, in any shape: raveled here, and reshaped by the step. The source is read at t_k,
                # where FPFDMSolver reads it at t_{k+1}.
                s_vals = np.asarray(
                    evaluate_solver_source(source_term, t=k * dt, x=source_grid, dimension=self.problem.dimension),
                    dtype=float,
                ).ravel()
                if s_vals.size != m.size:
                    raise ValueError(
                        f"source_term returned {s_vals.size} values for {m.size} cells. It is "
                        f"called with an (N, d) point array from geometry.get_spatial_grid() and "
                        f"must return one value per point (#2019)."
                    )
                reads["source_term"] = s_vals

            def step(read: dict[str, Any], m: np.ndarray = m) -> np.ndarray:
                """Step k on ``read``: the Strang step on its face velocities and seams, then the source."""
                faces = [read[f"{origin} at the faces of axis {d}"] for d in range(len(shape))]
                seams = [read.get(f"{origin} at the seam of axis {d}") for d in range(len(shape))]
                m_next = self._strang_step(m, faces, seams, dt, spacing, lu)
                if source_term is not None:
                    m_next = m_next + dt * read["source_term"].reshape(shape)
                return m_next

            handed = field[idx] if velocity_mode == "potential" else None
            self._name_a_non_finite_outflow_rate(reads, origin, m.shape, spacing, k, n_steps, dt, handed)
            m_before = m
            m = step(reads)

            if not np.all(np.isfinite(m)):
                # A non-finite read that entered the step is named first; what is left is computed from finite reads.
                def rerun(read: dict[str, Any], m_before: np.ndarray = m_before) -> np.ndarray:
                    return step(read, m_before)

                def where(name: str, i: int, k: int = k, reads: dict[str, Any] = reads, handed: Any = handed) -> str:
                    at = np.unravel_index(i, shape if name == "source_term" else np.shape(reads[name]))
                    kind = "node" if name == "source_term" else "face"
                    return f"time step {k + 1} of {n_steps}, t={k * dt:g}, {kind} {tuple(int(j) for j in at)}" + (
                        "" if name == "source_term" else _from_the_handed_field(handed, name, i, np.shape(reads[name]))
                    )

                refuse_the_first_read_that_entered("FPFVMSolver", reads, rerun, where)
                n_bad = int(np.sum(~np.isfinite(m)))
                raise ValueError(
                    f"FP FVM solver produced {n_bad} non-finite values at timestep {k + 1}/{n_steps}. "
                    "Check the CFL/velocity magnitude."
                )

            # The positivity gate the FP solvers share. It measures negative mass as a fraction of the mass present:
            # below MAX_CLIP_MASS_FABRICATION it clips, above it the solve stops.
            m = clip_nonnegative_or_raise(
                m,
                context=f"FP FVM solver ({self.reconstruction}): at timestep {k + 1}/{n_steps}",
                remedy=(
                    "The advection sub-steps are sized to keep a non-negative density non-negative and the implicit "
                    "diffusion is an M-matrix (Issue #2323). Known causes: a source_term sink that removes more mass "
                    "than a cell holds in one step; and, on a periodic grid that repeats its endpoint, any input whose "
                    "repeated node differs from node 0 -- the initial density, source_term, or in 2-D and up "
                    "potential_field or drift_field (Issue #2336)."
                ),
                weights=control_volumes,
            )
            m_solution[k + 1] = m
            if progress_callback is not None:
                progress_callback(1)

        return m_solution

    def _strang_step(self, m, alpha_faces, alpha_wrap, dt, spacing, lu):
        """One Strang split step: 1/2 advection, full implicit diffusion, 1/2 advection."""
        # No non-finite velocity reaches here: the sub-step count reads every face before the step and names it.
        amax = max((float(np.max(np.abs(a))) for a in alpha_faces), default=0.0)
        has_advection = amax > 0.0

        if lu is not None and has_advection:
            m = self._advect(m, alpha_faces, alpha_wrap, 0.5 * dt, spacing)
            m = lu.solve(m.ravel()).reshape(m.shape)
            m = self._advect(m, alpha_faces, alpha_wrap, 0.5 * dt, spacing)
        elif lu is not None:
            m = lu.solve(m.ravel()).reshape(m.shape)
        elif has_advection:
            m = self._advect(m, alpha_faces, alpha_wrap, dt, spacing)
        return m


def _face_shape(shape: tuple[int, ...], axis: int) -> tuple[int, ...]:
    """Shape of the interior-face velocity array along ``axis`` (``shape`` with axis-1 reduced)."""
    return tuple(n - 1 if d == axis else n for d, n in enumerate(shape))
