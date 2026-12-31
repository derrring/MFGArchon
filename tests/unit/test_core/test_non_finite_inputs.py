"""A NaN or an infinite value of an input is refused where the input enters, by the input's name (#2974).

A function is read at the times and nodes that every scheme hands it: here it is NaN at one time alone, or at one node.
"""

from __future__ import annotations

import inspect

import pytest

import numpy as np
from scipy.sparse.linalg import LinearOperator

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.core.coupling_costs import PotentialCost
from mfgarchon.core.hamiltonian import (
    CongestionHamiltonian,
    QuadraticControlCost,
    QuadraticMFGHamiltonian,
    SeparableHamiltonian,
    SeparableLagrangian,
)
from mfgarchon.core.mfg_components import MFGComponents
from mfgarchon.extensions.topology import NetworkHamiltonian
from mfgarchon.geometry import Hyperrectangle, TensorProductGrid
from mfgarchon.geometry.boundary import (
    BCSegment,
    BCType,
    dirichlet_bc,
    flux_bc,
    neumann_bc,
    no_flux_bc,
    robin_bc,
)
from mfgarchon.geometry.boundary.applicator_graph import GraphBCConfig, NodeBC
from mfgarchon.geometry.graph.network_geometry import GridNetwork
from mfgarchon.operators.interaction import kernels
from mfgarchon.utils.non_finite_read import NonFiniteReadError
from mfgarchon.utils.validation import ValidationError

pytestmark = pytest.mark.filterwarnings("ignore")

NAN, INF = np.nan, np.inf
COST = QuadraticControlCost(1.0)
FIELD = {"volatility_kind": "field"}


def ones(x):
    return np.ones(np.shape(x[0]))


def everywhere(value):
    return lambda x: value * ones(x)


def rising(x):
    """No two nodes of the grid in 2-D have one value of it."""
    return 2.0 + x[0] + (7.0 * x[1] if len(x) > 1 else 0.0)


def problem(d=1, bc=None, domain=None, m_initial=ones, u_terminal=ones, T=0.5, model=None, **inputs):
    shape = {1: [11], 2: [6, 6]}[d]
    grid = TensorProductGrid(
        bounds=[(0.0, 1.0)] * d, Nx_points=shape, boundary_conditions=bc or no_flux_bc(dimension=d)
    )
    return MFGProblem(
        model=Model(**{"hamiltonian": SeparableHamiltonian(COST), "volatility": 0.2, **(model or {})}),
        domain=domain or grid,
        conditions=Conditions(m_initial=m_initial, u_terminal=u_terminal, T=T),
        Nt=5,
        **inputs,
    )


def hamiltonian(kind=SeparableHamiltonian, **terms):
    return {
        "model": {"hamiltonian": kind(**({} if kind is QuadraticMFGHamiltonian else {"control_cost": COST}), **terms)}
    }


def by_lagrangian(potential):
    grid = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[11], boundary_conditions=no_flux_bc(dimension=1))
    lagrangian = SeparableLagrangian(COST, potential=potential)
    given = MFGComponents(lagrangian=lagrangian, m_initial=ones, u_terminal=ones)
    return MFGProblem(geometry=grid, components=given, T=0.5, Nt=5, volatility=0.2)


def on_a_network(node_bcs=(), T=0.5, **terms):
    network = GridNetwork(width=3, height=3)
    network.create_network()
    if node_bcs:
        network.set_boundary_conditions(GraphBCConfig(node_bcs=tuple(node_bcs)))
    return MFGProblem(
        model=Model(hamiltonian=NetworkHamiltonian(**terms), volatility=0.0),
        domain=network,
        conditions=Conditions(m_initial=lambda x: 1.0 / 9.0, u_terminal=lambda x: 0.0, T=T),
        Nt=5,
    )


class OwnValue(SeparableHamiltonian):
    """NaN at the node nearest the middle."""

    def __call__(self, t, x, p, m):
        value = np.asarray(super().__call__(t=t, x=x, p=p, m=m), dtype=float)
        return np.where(np.isclose(x[0], 0.4) & np.isclose(x[1], 0.4), NAN, value)


def at_time(n, value=0.0):
    """NaN at t_n alone."""
    return lambda t: NAN if abs(t - 0.1 * n) < 1e-12 else value


def in_time(n):
    return lambda t, x: at_time(n)(t) * ones(x)


def none_at_a_node(t, x):
    """An array of objects, whose None reads as a NaN."""
    values = [None if np.isclose(v, 0.6) else 0.0 for v in np.atleast_1d(np.asarray(x[0], dtype=float))]
    return np.array(values, dtype=object) if np.ndim(x[0]) else values[0]


def near(value, m):
    """NaN at the density of one node."""
    return np.where(np.isclose(m, value), NAN, 0.5 * np.asarray(m, dtype=float))


def functional(value):
    return PotentialCost(everywhere(value))


def nonlocal_operator(value):
    return LinearOperator((11, 11), matvec=lambda v: np.full(np.shape(v), value), dtype=float)


WALL = {"state_penalty": lambda x: 0.0 * x[0]}

REFUSED = {
    # the Hamiltonian's and the Lagrangian's terms
    **{
        f"potential, NaN at t_{n}": ("SeparableHamiltonian's potential", lambda n=n: problem(**hamiltonian(potential=in_time(n))))
        for n in (0, 1, 2, 4)
    },
    "potential, NaN at one node": (
        "SeparableHamiltonian's potential",
        lambda: problem(**hamiltonian(potential=lambda t, x: np.where(np.isclose(x[0], 0.9), NAN, 0.0))),
    ),
    "potential, None at one node": ("SeparableHamiltonian's potential", lambda: problem(**hamiltonian(potential=none_at_a_node))),
    "potential, infinite": ("SeparableHamiltonian's potential", lambda: problem(**hamiltonian(potential=lambda t, x: INF * ones(x)))),
    "coupling, NaN at one density": (
        "SeparableHamiltonian's coupling", lambda: problem(m_initial=rising, **hamiltonian(coupling=lambda m: near(2.5, m)))
    ),
    "coupling, NaN at one density, 2-D": (
        "SeparableHamiltonian's coupling", lambda: problem(2, m_initial=rising, **hamiltonian(coupling=lambda m: near(5.2, m)))
    ),
    "a Lagrangian's potential": ("SeparableLagrangian's potential", lambda: by_lagrangian(lambda t, x: NAN * ones(x))),
    "potential, another Hamiltonian's": (
        "QuadraticMFGHamiltonian's potential",
        lambda: problem(**hamiltonian(QuadraticMFGHamiltonian, potential=lambda t, x: NAN * ones(x))),
    ),
    "congestion_factor": (
        "CongestionHamiltonian's congestion_factor",
        lambda: problem(**hamiltonian(CongestionHamiltonian, congestion_factor=lambda m: NAN * m)),
    ),
    "a Hamiltonian's own value": ("hamiltonian", lambda: problem(2, model={"hamiltonian": OwnValue(COST)})),
    "a potential off a grid": (
        "hamiltonian",
        lambda: problem(domain=Hyperrectangle(np.array([[0.0, 1.0]])), **hamiltonian(potential=lambda t, x: NAN * ones(x))),
    ),
    # the problem's own inputs
    "volatility": ("volatility", lambda: problem(model={"volatility": NAN})),
    "volatility, infinite": ("volatility", lambda: problem(model={"volatility": INF})),
    "volatility, an array": ("volatility", lambda: problem(model={"volatility": np.where(np.arange(11) == 4, NAN, 0.2), **FIELD})),
    "volatility, NaN at t_2": ("volatility", lambda: problem(model={"volatility": lambda t, x, m: 0.2 + in_time(2)(t, x)})),
    "diffusion": ("volatility", lambda: MFGProblem(
        spatial_bounds=[(0.0, 1.0)], T=0.5, Nt=5, diffusion=INF,
        components=MFGComponents(hamiltonian=SeparableHamiltonian(COST), m_initial=ones, u_terminal=ones),
    )),
    "coupling_cost": ("coupling_cost", lambda: problem(model={"coupling_cost": functional(NAN)})),
    "terminal_coupling": ("terminal_coupling", lambda: problem(model={"terminal_coupling": functional(INF)})),
    "m_initial": ("m_initial", lambda: problem(m_initial=everywhere(NAN))),
    "u_terminal": ("u_terminal", lambda: problem(u_terminal=everywhere(INF))),
    "T": ("T", lambda: problem(T=NAN)),
    "T, infinite": ("T", lambda: problem(T=INF)),
    **{
        f"source_term_hjb, NaN at t_{n}": ("source_term_hjb", lambda n=n: problem(source_term_hjb=in_time(n)))
        for n in (1, 2, 4)
    },
    "source_term_hjb of v": ("source_term_hjb", lambda: problem(source_term_hjb=lambda t, x, v: NAN * v)),
    "source_term_fp": ("source_term_fp", lambda: problem(source_term_fp=in_time(2))),
    "source_term_fp, None at one node": ("source_term_fp", lambda: problem(source_term_fp=none_at_a_node)),
    "state_penalty": ("state_penalty", lambda: problem(state_penalty=everywhere(NAN))),
    "state_penalty, None": ("state_penalty", lambda: problem(state_penalty=lambda x: None)),
    "state_penalty_scale": ("state_penalty_scale", lambda: problem(state_penalty_scale=INF, **WALL)),
    "nonlocal_operator": ("nonlocal_operator", lambda: problem(nonlocal_operator=nonlocal_operator(NAN))),
    # the walls
    "a Dirichlet value": ("BCSegment 'uniform'", lambda: dirichlet_bc(value=NAN, dimension=1)),
    "a slope": ("BCSegment 'uniform'", lambda: neumann_bc(value=NAN, dimension=1)),
    "a flux": ("BCSegment 'uniform'", lambda: flux_bc(value=INF, dimension=1)),
    "Robin's value": ("BCSegment 'uniform'", lambda: robin_bc(value=NAN, alpha=1.0, beta=1.0, dimension=1)),
    "Robin's alpha": (r"BCSegment 'uniform'.*\balpha", lambda: robin_bc(value=0.0, alpha=NAN, beta=1.0, dimension=1)),
    "Robin's beta": (r"BCSegment 'uniform'.*\bbeta", lambda: robin_bc(value=0.0, alpha=1.0, beta=NAN, dimension=1)),
    **{
        f"a Dirichlet value, NaN at t_{n}": (
            "BCSegment 'uniform'", lambda n=n: problem(bc=dirichlet_bc(value=lambda t: at_time(n)(t), dimension=1))
        )
        for n in (0, 2)
    },
    # a network
    "a network's potential": (
        "NetworkHamiltonian's node_potential_func", lambda: on_a_network(node_potential_func=lambda t, node: INF)
    ),
    "a network's potential at a held node": (
        "NetworkHamiltonian's node_potential_func",
        lambda: on_a_network([NodeBC(nodes=[8], value=0.5)], node_potential_func=lambda t, node: NAN if node == 8 else 0.0),
    ),
    "a network's T": ("T", lambda: on_a_network(T=NAN)),
    **{
        f"a held node's value, NaN at t_{n}": (
            "NodeBC 'exit'.*node 8",
            lambda n=n: on_a_network([NodeBC(nodes=[8], value=lambda t, node: at_time(n, 0.5)(t), name="exit")]),
        )
        for n in (0, 2)
    },
}  # fmt: skip


@pytest.mark.parametrize("name", REFUSED)
def test_a_value_that_is_not_finite_is_refused_where_it_enters(name):
    said, build = REFUSED[name]
    at_a_wall = "BC" in said
    with pytest.raises(
        NonFiniteReadError if at_a_wall else ValidationError, match=said if at_a_wall else rf"\b{said}\b"
    ):
        build()


def test_a_value_that_a_wall_does_not_read_may_be_anything():
    for kind in (BCType.NO_FLUX, BCType.REFLECTING):
        BCSegment(name="wall", bc_type=kind, boundary="x_max", value=NAN)


# ------------------------------------------------------------------------------------------------------ kernels

KERNELS = {
    kernel: [name for name, p in inspect.signature(kernel).parameters.items() if isinstance(p.default, float)]
    for kernel in (
        kernels.GaussianKernel,
        kernels.TentKernel,
        kernels.WendlandKernel,
        kernels.DipoleKernel,
        kernels.PowerLawKernel,
    )
}
#: The profile that a kernel tends to as a length grows without bound.
LIMITS = {
    (kernels.GaussianKernel, "length_scale"): lambda r: 1.0 + 0.0 * r,
    (kernels.TentKernel, "length_scale"): lambda r: 1.0 + 0.0 * r,
    (kernels.WendlandKernel, "length_scale"): lambda r: 1.0 + 0.0 * r,
    (kernels.DipoleKernel, "rep_scale"): lambda r: 1.0 + kernels.DipoleKernel(rep_amplitude=0.0).profile(r),
    (kernels.DipoleKernel, "att_scale"): lambda r: kernels.DipoleKernel(att_amplitude=0.0).profile(r) - 0.5,
    (kernels.PowerLawKernel, "softening"): lambda r: 0.0 * r,
}


@pytest.mark.parametrize(
    ("kernel", "name"), [(kernel, name) for kernel in KERNELS for name in KERNELS[kernel]], ids=lambda v: getattr(v, "__name__", v)
)  # fmt: skip
def test_a_kernels_parameter_is_a_number_and_an_infinite_length_is_a_limit(kernel, name):
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        kernel(**{name: NAN})
    if (kernel, name) in LIMITS:
        r = np.linspace(0.0, 2.0, 9)
        np.testing.assert_array_equal(kernel(**{name: INF}).profile(r), LIMITS[kernel, name](r))
    else:
        with pytest.raises(ValueError, match=rf"\b{name}\b"):
            kernel(**{name: INF})
