"""Conservative finite-volume flux kernels for the Fokker-Planck FVM solver.

These helpers implement the *advective* numerical flux of a vertex-centred finite-volume discretization on a
structured (tensor-product) grid. They are the higher-order extension of the conservative divergence-upwind FDM
stencil in :mod:`fp_fdm_alg_divergence_upwind`: the flux at an interface ``(i+1/2)`` is shared by the two cells that
touch it, so the divergence telescopes and mass is conserved to machine precision.

Two reconstructions are provided:

- **1st-order upwind**: ``m_{i+1/2} = m_i`` if ``alpha_{i+1/2} >= 0`` else ``m_{i+1}``.
- **2nd-order MUSCL**: piecewise-linear with a ``minmod`` slope limiter, ``m_{i+1/2} = m_i + sigma_i*dx/2`` from the
  upwind side, where ``sigma_i = minmod((m_i - m_{i-1})/dx, (m_{i+1} - m_i)/dx)``. Second order in smooth regions.
  The density stays non-negative under the sub-step bound of `advective_outflow_rate`.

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

    The single owner of that layout for both the flux divergence and the sub-step bound: a bound computed over a
    different set of faces or volumes than the fluxes it bounds is not a bound.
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
            # Restore the caller's shape: the repeated cell carries cell 0's value.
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
        # Every cell on the torus is dx wide; the repeated cell is removed above.
        volumes = dx
    else:
        # Zero flux: `TensorProductGrid` puts the wall on the end nodes, so nodes 0 and n-1 own half a cell each. The
        # control volumes are the trapezoid weights, against which `grid.integrate` measures the mass.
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
    r"""Advective flux divergence ``(F_{i+1/2} - F_{i-1/2})/V_i`` along one axis.

    Parameters
    ----------
    m : np.ndarray
        Cell averages, shape ``(*spatial_shape)``.
    alpha_int : np.ndarray
        Interface velocity at the ``N-1`` interior faces along ``axis`` (shape = ``m`` with the ``axis`` length
        reduced by one). Neighbouring cells share it, so the fluxes telescope against the control volumes:
        ``wᵀ(divergence) = 0``, with ``w`` the trapezoid weights where the wall flux is zero.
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
        Number of DISTINCT cells along ``axis``. ``None`` or ``N`` is the endpoint-exclusive layout. On an
        endpoint-inclusive axis ``span = N - 1``, because cell ``N-1`` is cell ``0`` under another index -- and then
        the wrap face is already one of the supplied interior faces (``alpha_int[..., span-1]`` sits between cell
        ``span-1`` and cell ``N-1``, which IS cell 0), so there is no ``alpha_wrap``.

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
    """Total advective flux divergence ``sum_d (F^d_{+} - F^d_{-})/V_d`` over all axes.

    The per-axis contributions are summed (dimension-by-dimension reconstruction on the structured grid). Each axis
    telescopes independently, so the sum of the result over the distinct cells, weighted by their control volumes, is
    zero for zero-flux/periodic boundaries -> mass is conserved exactly.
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
    r"""Each cell's total outflow speed over its own control volume, summed over axes.

    ``sum_d (max(alpha_{i+1/2}, 0) + max(-alpha_{i-1/2}, 0)) / V_{i,d}``. A forward-Euler upwind step of
    length ``dt`` keeps every cell non-negative when ``dt`` times this is at most 1 in every cell: the cell
    keeps ``(1 - dt * rate)`` of its own mass and receives non-negative inflow. A minmod MUSCL face value is at
    most ``1.5 m_i``, so the same holds for MUSCL at ``dt * rate <= 2/3``.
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
