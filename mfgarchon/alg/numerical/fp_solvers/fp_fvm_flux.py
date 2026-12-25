"""Conservative finite-volume flux kernels for the Fokker-Planck FVM solver (Issue #422).

These helpers implement the *advective* numerical flux of a cell-centered finite-volume
discretization on a structured (tensor-product) grid. They are the higher-order extension
of the conservative divergence-upwind FDM stencil in
:mod:`fp_fdm_alg_divergence_upwind`: the flux at an interface ``(i+1/2)`` is shared by the two
cells that touch it, so the divergence telescopes and mass is conserved to machine precision.

Two reconstructions are provided:

- **1st-order upwind**: ``m_{i+1/2} = m_i`` if ``alpha_{i+1/2} >= 0`` else ``m_{i+1}``.
- **2nd-order MUSCL**: piecewise-linear with a ``minmod`` slope limiter,
  ``m_{i+1/2} = m_i + sigma_i*dx/2`` from the upwind side, where
  ``sigma_i = minmod((m_i - m_{i-1})/dx, (m_{i+1} - m_i)/dx)``. The minmod limiter is TVD,
  which buys positivity (no negative-density ringing) *and* second order in smooth regions.

The diffusion flux is handled separately by the solver via the conservative finite-volume
:class:`~mfgarchon.operators.differential.laplacian.LaplacianOperator` (single source for the
no-flux/periodic zero-column-sum closure), so only advection lives here.

Boundary closure (per axis):

- ``no_flux`` / ``neumann`` / ``reflecting``: zero flux at the two wall faces -> exact mass
  conservation.
- ``periodic``: the wrap face flux is shared by cell ``N-1`` and cell ``0`` -> exact mass
  conservation.

Mathematical background: LeVeque, *Finite Volume Methods for Hyperbolic Problems* (2002),
ch. 6 (REA algorithm, slope limiters); Toro, *Riemann Solvers* (2009).
"""

from __future__ import annotations

import numpy as np

from mfgarchon.utils.numerical.quadrature import quadrature_weights_1d

ZERO_FLUX_BC = frozenset({"no_flux", "neumann", "reflecting"})


def minmod(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    r"""Elementwise minmod limiter.

    ``minmod(a, b) = 0`` if ``a`` and ``b`` have opposite signs (or either is zero),
    otherwise ``sign(a) * min(|a|, |b|)``. This is the TVD slope limiter that prevents
    new extrema (hence negative densities) in the MUSCL reconstruction.
    """
    same_sign = a * b > 0.0
    return np.where(same_sign, np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)


def _muscl_limited_increments(mm: np.ndarray, periodic: bool) -> np.ndarray:
    r"""Per-cell limited linear increments ``delta_i = sigma_i * dx`` along the last axis.

    ``mm`` has shape ``(..., N)``; the limited increment uses the cell's left/right first
    differences. Interior cells use ``minmod(m_i - m_{i-1}, m_{i+1} - m_i)``. For a periodic
    axis the two end cells wrap; otherwise their increment is set to zero (the reconstruction
    degrades to first order at the wall cell, which keeps the scheme TVD and positive there).
    """
    delta = np.zeros_like(mm)
    dm_left = mm[..., 1:-1] - mm[..., :-2]
    dm_right = mm[..., 2:] - mm[..., 1:-1]
    delta[..., 1:-1] = minmod(dm_left, dm_right)
    if periodic:
        delta[..., 0] = minmod(mm[..., 0] - mm[..., -1], mm[..., 1] - mm[..., 0])
        delta[..., -1] = minmod(mm[..., -1] - mm[..., -2], mm[..., 0] - mm[..., -1])
    return delta


def _interior_face_states(mm: np.ndarray, alpha_int: np.ndarray, scheme: str, periodic: bool):
    """Reconstruct upwind face densities at the ``N-1`` interior faces along the last axis.

    Returns the reconstructed face density ``m_{i+1/2}`` (shape ``(..., N-1)``) selected from
    the upwind side according to the sign of ``alpha_int``.
    """
    if scheme == "upwind":
        return np.where(alpha_int >= 0.0, mm[..., :-1], mm[..., 1:])
    if scheme == "muscl":
        delta = _muscl_limited_increments(mm, periodic)
        m_left = mm[..., :-1] + 0.5 * delta[..., :-1]
        m_right = mm[..., 1:] - 0.5 * delta[..., 1:]
        return np.where(alpha_int >= 0.0, m_left, m_right), delta
    raise ValueError(f"Unknown FVM reconstruction scheme: {scheme!r}. Use 'upwind' or 'muscl'.")


class _AxisLayout:
    """The cells, face velocities and control volumes one axis's fluxes telescope over.

    The single owner of that layout for both the flux divergence and the sub-step bound (#2323): a bound
    computed over a different set of faces or volumes than the fluxes it bounds is not a bound.
    """

    def __init__(self, cells, faces, volumes, periodic, axis, n_full):
        self.cells = cells  # (..., n): the distinct cells, along the last axis
        self.faces = faces  # (..., n + 1): the velocity at every face, walls and wrap included
        self.volumes = volumes  # (n,) or a scalar: each cell's control volume
        self.periodic = periodic
        self._axis = axis
        self._n_full = n_full

    def restore(self, per_cell: np.ndarray) -> np.ndarray:
        """Back to the caller's shape and axis order."""
        n = per_cell.shape[-1]
        if n < self._n_full:
            # Restore the caller's shape: the repeated cell carries cell 0's value, because it
            # IS cell 0. Written back rather than left stale so the field stays periodic by
            # construction instead of by a later copy nobody can see from here.
            per_cell = np.concatenate([per_cell, per_cell[..., : self._n_full - n]], axis=-1)
        return np.moveaxis(per_cell, -1, self._axis)


def _axis_layout(
    m: np.ndarray,
    alpha_int: np.ndarray,
    axis: int,
    dx: float,
    bc_type: str,
    alpha_wrap: np.ndarray | None,
    span: int | None,
) -> _AxisLayout:
    mm = np.moveaxis(m, axis, -1)
    ai = np.moveaxis(alpha_int, axis, -1)
    periodic = bc_type == "periodic"
    n_full = mm.shape[-1]
    repeats = periodic and span is not None and span < n_full
    if periodic and repeats != (alpha_wrap is None):
        raise ValueError(
            "a periodic axis takes alpha_wrap exactly where its last cell is distinct from cell 0: where it repeats "
            f"cell 0, the wrap face is the last of alpha_int. Here the last cell {'repeats' if repeats else 'is distinct from'} "
            f"cell 0, and alpha_wrap is {'missing' if alpha_wrap is None else 'given'}."
        )
    if repeats:
        # Drop the repeated cell; the face that leads to it is the wrap face.
        alpha_wrap = ai[..., span - 1]
        mm = mm[..., :span]
        ai = ai[..., : span - 1]
    n = mm.shape[-1]

    faces = np.zeros((*mm.shape[:-1], n + 1), dtype=float)
    faces[..., 1:n] = ai
    if periodic:
        aw = np.moveaxis(alpha_wrap, axis, -1) if alpha_wrap.ndim == m.ndim else alpha_wrap
        # alpha_wrap has the axis removed; broadcast onto the leading dims of mm[..., 0].
        aw = np.asarray(aw, dtype=float)
        faces[..., 0] = aw
        faces[..., n] = aw
    elif bc_type in ZERO_FLUX_BC:
        # Zero wall flux: the two wall faces stay 0.
        pass
    else:
        raise NotImplementedError(
            f"FVM advection boundary closure not implemented for bc_type={bc_type!r}. "
            "Supported: no_flux/neumann/reflecting (zero-flux) and periodic. "
            "Dirichlet advection is deferred (Issue #422 scope note)."
        )

    volumes: float | np.ndarray
    if periodic:
        # Every cell on the torus is dx wide. #1822 already removed the repeated cell above, which
        # is the same "one cell too long" error the zero-flux branch carries -- fixed on this side
        # in 2026-07 and not on the other.
        volumes = dx
    else:
        # ZERO FLUX: the wall lies ON the end nodes, because `TensorProductGrid` is
        # endpoint-inclusive. So nodes 0 and n-1 own HALF a cell each and the control volumes are
        # the trapezoid weights (#2145) -- which is what `quadrature_weights_1d` returns, and the
        # reason `grid.integrate` is the measure these fluxes telescope against.
        #
        # Dividing all n by dx tiles a domain of length n*dx = L + dx instead of L. Measured before
        # this change, on pure diffusion to equilibrium at no-flux, the uniform steady value read
        # back an effective domain of exactly 1 + h at every resolution (1.050000 / 1.025000 /
        # 1.012500 / 1.006250 for h = 0.05 / 0.025 / 0.0125 / 0.00625), and the L-inf error against
        # `1 + 0.5 cos(pi x) exp(-D pi^2 t)` converged at order 0.91/0.96 -- first order, in a
        # scheme documented second order -- with the error maximal at the wall (8.85e-03 against
        # the FDM's 8.67e-05, 102x) and decaying inward, the signature of a wall control volume
        # rather than an interior truncation error.
        volumes = quadrature_weights_1d(np.arange(n, dtype=float) * dx)
    return _AxisLayout(mm, faces, volumes, periodic, axis, n_full)


def axis_flux_divergence(
    m: np.ndarray,
    alpha_int: np.ndarray,
    axis: int,
    dx: float,
    scheme: str,
    bc_type: str,
    alpha_wrap: np.ndarray | None = None,
    span: int | None = None,
) -> np.ndarray:
    r"""Advective flux divergence ``(F_{i+1/2} - F_{i-1/2})/dx`` along one axis.

    Parameters
    ----------
    m : np.ndarray
        Cell averages, shape ``(*spatial_shape)``.
    alpha_int : np.ndarray
        Interface velocity at the ``N-1`` interior faces along ``axis`` (shape = ``m`` with the
        ``axis`` length reduced by one). Sharing this per-face velocity between neighbouring cells
        is what makes the fluxes telescope. What they telescope AGAINST is the control volumes, so
        the vanishing statement is ``wᵀ(divergence) = 0`` with ``w`` the trapezoid weights, not
        ``1ᵀ(divergence) = 0`` (#2145): on an endpoint-inclusive grid the two end nodes own half a
        cell each, and the uniform-weight version is a statement about ``sum(m)``, which is a
        different functional from the mass.
    axis : int
        Axis along which to compute the flux divergence.
    dx : float
        Grid spacing along ``axis``.
    scheme : str
        ``"upwind"`` (1st order) or ``"muscl"`` (2nd order, minmod-limited).
    bc_type : str
        Uniform BC type along this axis: a zero-flux type (``no_flux``/``neumann``/
        ``reflecting``) or ``periodic``.
    alpha_wrap : np.ndarray | None
        Interface velocity at the periodic wrap face (between cell ``N-1`` and cell ``0``);
        required iff ``bc_type == "periodic"`` on an endpoint-exclusive axis, and refused when
        ``span < N``: see below. Shape = ``m`` with ``axis`` removed.
    span : int | None
        Number of DISTINCT cells along ``axis`` (Issue #1822). ``None`` or ``N`` is the
        endpoint-exclusive layout this module was written for. On an endpoint-inclusive axis
        ``span = N - 1``, because cell ``N-1`` is cell ``0`` under another index -- and then the
        wrap face is already one of the supplied interior faces (``alpha_int[..., span-1]`` sits
        between cell ``span-1`` and cell ``N-1``, which IS cell 0), so there is no
        ``alpha_wrap``. Treating the repeat as its own cell puts the solve on a torus one cell
        too long and the duplicated pair drifts apart.

    Returns
    -------
    np.ndarray
        Flux-divergence contribution of this axis, shape ``(*spatial_shape)``.
    """
    layout = _axis_layout(m, alpha_int, axis, dx, bc_type, alpha_wrap, span)
    mm, ai = layout.cells, layout.faces[..., 1:-1]

    if scheme == "muscl":
        m_face, delta = _interior_face_states(mm, ai, scheme, layout.periodic)
    else:
        m_face = _interior_face_states(mm, ai, scheme, layout.periodic)
        delta = None

    f_full = np.zeros_like(layout.faces)
    f_full[..., 1:-1] = ai * m_face
    if layout.periodic:
        aw = layout.faces[..., 0]
        if scheme == "muscl":
            m_left_wrap = mm[..., -1] + 0.5 * delta[..., -1]
            m_right_wrap = mm[..., 0] - 0.5 * delta[..., 0]
            m_wrap = np.where(aw >= 0.0, m_left_wrap, m_right_wrap)
        else:
            m_wrap = np.where(aw >= 0.0, mm[..., -1], mm[..., 0])
        f_full[..., 0] = aw * m_wrap
        f_full[..., -1] = aw * m_wrap

    return layout.restore((f_full[..., 1:] - f_full[..., :-1]) / layout.volumes)


def advective_divergence(
    m: np.ndarray,
    alpha_faces: list[np.ndarray],
    alpha_wrap: list[np.ndarray | None],
    spacing: list[float],
    scheme: str,
    bc_types: list[str],
    spans: list[int | None] | None = None,
) -> np.ndarray:
    """Total advective flux divergence ``sum_d (F^d_{+} - F^d_{-})/dx_d`` over all axes.

    The per-axis contributions are summed (dimension-by-dimension reconstruction on the
    structured grid). Each axis telescopes independently, so the global cell-sum of the result
    is zero for zero-flux/periodic boundaries -> mass is conserved exactly.
    """
    ndim = m.ndim
    div = np.zeros_like(m, dtype=float)
    for d in range(ndim):
        div += axis_flux_divergence(
            m,
            alpha_faces[d],
            d,
            spacing[d],
            scheme,
            bc_types[d],
            alpha_wrap[d],
            span=None if spans is None else spans[d],
        )
    return div


def advective_outflow_rate(
    alpha_faces: list[np.ndarray],
    alpha_wrap: list[np.ndarray | None],
    spacing: list[float],
    bc_types: list[str],
    shape: tuple[int, ...],
    spans: list[int | None] | None = None,
) -> np.ndarray:
    r"""Each cell's total outflow speed over its own control volume, summed over axes (#2323).

    ``sum_d (max(alpha_{i+1/2}, 0) + max(-alpha_{i-1/2}, 0)) / V_{i,d}``. A forward-Euler upwind step of
    length ``dt`` keeps every cell non-negative when ``dt`` times this is at most 1 in every cell: the cell
    keeps ``(1 - dt * rate)`` of its own mass and receives non-negative inflow. A minmod MUSCL face value is at
    most ``1.5 m_i``, so the same holds for MUSCL at ``dt * rate <= 2/3``.

    The sub-step used to be sized from the largest single-axis speed over the smallest spacing, which misses
    both the sum over axes (an unsplit 2-D step runs up to twice that CFL) and the half control volume a
    no-flux wall node owns.
    """
    m_dummy = np.zeros(shape, dtype=float)
    rate = np.zeros(shape, dtype=float)
    for d in range(len(shape)):
        layout = _axis_layout(
            m_dummy, alpha_faces[d], d, spacing[d], bc_types[d], alpha_wrap[d], None if spans is None else spans[d]
        )
        outflow = np.maximum(layout.faces[..., 1:], 0.0) + np.maximum(-layout.faces[..., :-1], 0.0)
        rate += layout.restore(outflow / layout.volumes)
    return rate
