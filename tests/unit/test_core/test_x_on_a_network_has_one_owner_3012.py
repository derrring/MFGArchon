"""#3012: the form of the node the library hands a network Hamiltonian as ``x`` has one owner, the network geometry's
``node_x`` (#1472 plan v1, #1472 comment 7224953131, approved in 7224969065, item 1; stage 1's plan v2, 7226702955,
approved in 7226717273).

A recording `NetworkHamiltonian` subclass takes the type of each ``x`` the three network solvers hand it.
And `NetworkHamiltonian`'s read of a node takes an ``int``, a numpy integer, or a one-entry array of integer dtype, one of
the graph's nodes: it unwraps such an array, refuses any other, and reads the rest through ``node_x``. It refuses by name
each other form in the cases below.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pytest

import numpy as np

import mfgarchon
from mfgarchon.extensions.topology import NetworkHamiltonian
from tests.conftest import network_model_form

PACKAGE = Path(mfgarchon.__file__).resolve().parent
FILES = [
    *sorted(str(p.relative_to(PACKAGE)) for p in (PACKAGE / "alg/numerical/network_solvers").glob("*.py")),
    "extensions/topology.py",
]


def _network():
    pytest.importorskip("igraph")
    from mfgarchon.geometry.graph.network_geometry import GridNetwork

    network = GridNetwork(width=3, height=2)
    network.create_network()
    return network


def _recording_problem():
    class Recording(NetworkHamiltonian):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.forms = set()

        def __call__(self, t, x, p, m):
            self.forms.add(type(x))
            return super().__call__(t=t, x=x, p=p, m=m)

        def source_term(self, t, x, m):
            self.forms.add(type(x))
            return super().source_term(t=t, x=x, m=m)

        def optimal_control(self, t, x, p, m):
            self.forms.add(type(x))
            return super().optimal_control(t=t, x=x, p=p, m=m)

    network = _network()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        problem = network_model_form(network, T=0.2, Nt=4, volatility=0.0)
    # Planted after the build, past its refusal of a NetworkHamiltonian subclass (#2901): the instrument reads only x.
    # The backing field of MFGProblem.hamiltonian_class, set by a deliberate write, which #3018's stage 2 excludes (line 65)
    H = Recording().bind(network)
    object.__setattr__(problem, "_hamiltonian", H)
    assert problem.hamiltonian_class is H
    return problem, H


@pytest.mark.parametrize("solver", ["FPNetworkSolver", "NetworkHJBSolver", "NetworkPolicyIterationHJBSolver"])
def test_each_network_solver_hands_its_hamiltonian_the_node_as_an_int(solver):
    """Mutant: a door hands ``np.array([i])`` again, as main did at FP's and policy iteration's rates."""
    from mfgarchon.alg.numerical.network_solvers.fp_network import FPNetworkSolver
    from mfgarchon.alg.numerical.network_solvers.hjb_network import NetworkHJBSolver, NetworkPolicyIterationHJBSolver

    problem, H = _recording_problem()
    n, nt = problem.geometry.num_nodes, problem.Nt
    U = np.stack([np.linspace(0.0, 1.0, n) * (1 + 0.1 * k) for k in range(nt + 1)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if solver == "FPNetworkSolver":
            FPNetworkSolver(problem, scheme="explicit").solve_fp_system(np.full(n, 1.0 / n), U, show_progress=False)
        else:
            hjb = {
                "NetworkHJBSolver": NetworkHJBSolver,
                "NetworkPolicyIterationHJBSolver": NetworkPolicyIterationHJBSolver,
            }
            hjb[solver](problem).solve_hjb_system(M_density=np.full((nt + 1, n), 1.0 / n), U_terminal=np.zeros(n))
    assert H.forms == {int}, f"{solver}: {sorted(t.__name__ for t in H.forms)}"


@pytest.mark.parametrize(
    "x", [2, np.int64(2), np.array([2]), np.array([[2]])], ids=["int", "numpy int", "one-entry array", "1x1 array"]
)
def test_a_node_the_contract_names_is_read_as_that_node(x):
    """Mutant: the read refuses a one-entry array, a form main read and the contract names."""
    assert NetworkHamiltonian().bind(_network())._node(x, "__call__") == 2


@pytest.mark.parametrize(
    ("x", "refused_as", "message"),
    [
        (np.array([1, 2]), TypeError, r"\b2\b.*\bint64\b"),
        (np.array([], dtype=int), TypeError, r"\b0\b.*\bint64\b"),
        (np.array([2.0]), TypeError, r"\bfloat64\b"),
        (2.5, TypeError, r"\b2\.5\b"),
        (2.0, TypeError, r"\b2\.0\b"),
        (np.float64(2.0), TypeError, r"\bfloat64\b"),
        (True, TypeError, r"\bbool\b"),
        (np.bool_(True), TypeError, r"\bbool\b"),
        ("2", TypeError, "'2'"),
        (2 + 0j, TypeError, r"\bcomplex\b"),
        ([2], TypeError, r"\blist\b"),
        ((2,), TypeError, r"\btuple\b"),
        (np.array([2], dtype=object), TypeError, r"\bobject\b"),
        (-1, ValueError, r"(?<![\w-])-1\b"),
        (6, ValueError, r"(?<![\w-])6\b"),
    ],
    ids=[
        "two entries",
        "no entry",
        "float array",
        "not an integer",
        "integral float",
        "numpy float",
        "bool",
        "numpy bool",
        "string",
        "complex",
        "list",
        "tuple",
        "object array",
        "negative",
        "off the graph",
    ],
)
def test_a_node_the_contract_does_not_name_is_refused_by_name(x, refused_as, message):
    """Main took the node through ``int(np.asarray(x).flat[0])``, which read each of these but the empty array as a node
    (the empty array raised ``IndexError``). An index off the graph reached the user's callables as itself and raised
    ``IndexError`` where a read indexes the graph, ``optimal_control`` among them. Mutants: the array's size check, its
    dtype check (the object array then reads as node 2), ``node_x``'s type check, and its range check, each removed."""
    with pytest.raises(refused_as, match=message):
        NetworkHamiltonian().bind(_network())._node(x, "optimal_control")


def test_the_geometry_refuses_an_index_off_the_graph():
    """S2 of #3014's review 1: ``node_x`` refuses an index that is not one of the graph's nodes. Mutant: its range check
    removed."""
    network = _network()
    assert network.node_x(5) == 5
    for index in (-1, 6):
        with pytest.raises(ValueError, match=rf"(?<![\w-]){index}\b"):
            network.node_x(index)
