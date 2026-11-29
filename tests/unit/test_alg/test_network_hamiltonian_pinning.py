"""Issue #1470 / #910 / #1474: pin ``NetworkHamiltonian`` as the one source of a network's Hamiltonian, the value H,
the optimal control and the source term forming one finite-state MFG, and the two network HJB solvers agreeing on it.

The problem binds the ``NetworkHamiltonian`` it is given to its network geometry (#1472), and every network solver reads
that bound object.
"""

import pytest

import numpy as np

from mfgarchon.alg.numerical.network_solvers.hjb_network import (
    NetworkHJBSolver,
    NetworkPolicyIterationHJBSolver,
)
from mfgarchon.extensions.topology import NetworkHamiltonian
from mfgarchon.geometry.graph.network_geometry import GridNetwork
from tests.conftest import network_model_form

igraph = pytest.importorskip("igraph")


# THREE MAXIMIZE TESTS WERE RETIRED HERE BY #2373, and one of them took a diagnostic with it.
#
# `test_network_hamiltonian_maximize_consistency` and
# `test_network_maximize_policy_iteration_equals_rk45_and_physical` asserted that MAXIMIZE mirrors
# MINIMIZE. With one direction there is nothing to mirror, and both have surviving MINIMIZE
# counterparts in this file -- `test_network_hamiltonian_minimize_consistency` and
# `test_network_policy_iteration_converges_to_rk45` -- so no coverage moved.
#
# `test_network_maximize_running_reward_attracts` is the one that matters. It pinned that the
# SOURCE (node potential V + congestion) does NOT flip with the optimisation direction, and it is
# the only case here driven by a spatially NON-UNIFORM source. Its own docstring records why that
# matters: the bug it caught scaled the source by the direction sign, and every V=0 test passed
# anyway -- policy iteration even agreed with RK45, because both carried the same error.
#
# #2378 phase 2 rebuilt it under the cost-signed convention: see
# `test_a_non_uniform_running_cost_reaches_the_right_nodes_with_the_cost_sign` at the end of this file.


def test_network_hamiltonian_minimize_consistency():
    """Issue #1474: the NetworkHamiltonian value H, optimal control, and dp form ONE consistent
    finite-state MFG (controlled CTMC), replacing the previous mismatch (full
    quadratic __call__ vs upwind-uphill optimal_control) that made RK45 and FP solve different HJBs.

    Invariants on a line graph with a strictly increasing value ``u = [0,1,2,3,4]``:
    - control is DOWNHILL: at node 2, ``alpha* > 0`` toward the lower neighbour 1, ``== 0`` toward the
      higher neighbour 3 (the old code had it backwards);
    - rates are non-negative (valid conservative generator);
    - the control part of H is one-sided and equals the envelope ``0.5 * sum(alpha*^2)`` (unit weights).
    """
    net = GridNetwork(width=5, height=1)
    net.create_network()
    prob = network_model_form(net, T=0.5, Nt=20, volatility=0.0)
    H = prob.hamiltonian_class
    assert H is not None
    N = net.num_nodes
    u = np.arange(N, dtype=float)
    m = np.ones(N) / N
    t = 0.1

    alpha2 = np.atleast_1d(H.optimal_control(x=np.array([2]), m=m, p=u, t=t))
    assert alpha2[1] > 0, f"control must flow to the lower neighbour (MINIMIZE); got {alpha2}"
    assert alpha2[3] == 0, f"control must not flow to the higher neighbour (MINIMIZE); got {alpha2}"

    for i in range(N):
        ai = np.atleast_1d(H.optimal_control(x=np.array([i]), m=m, p=u, t=t))
        assert (ai >= -1e-12).all(), f"rates must be >= 0 at node {i}: {ai}"

    coupling2 = 0.5 * m[2] ** 2  # default node congestion at node 2
    control2 = float(H(x=np.array([2]), m=m, p=u, t=t)) + coupling2  # H = control - (V + f), V = 0 here
    envelope2 = 0.5 * float(np.sum(alpha2**2))
    assert abs(control2 - 0.5) < 1e-9, f"one-sided control at node2 should be 0.5, got {control2}"
    assert abs(control2 - envelope2) < 1e-9, f"H control != envelope 0.5*sum(alpha^2): {control2} vs {envelope2}"


def test_network_policy_iteration_converges_to_rk45():
    """Issue #1474 (N15 decisive): policy iteration and the RK45 value ODE now solve the SAME
    finite-state MFG.

    Before the fix they converged to *different* continuous equations (the gap plateaued at ~0.708
    under dt-refinement, ratio ~1.0). After reconciling the Hamiltonian (value = control), fixing the
    base-solver integration sign + source separation, and rewriting policy evaluation to the full-rate
    M-matrix ``A = I/dt + L^pi``, the remaining difference is pure time discretization (backward-Euler
    vs RK45): it roughly halves with each dt refinement, i.e. first-order convergence to zero.

    THE NODE POTENTIAL IS NON-UNIFORM ON PURPOSE (#2373). A constant source is symmetric under a
    permutation of the nodes, so it pins the sign and cannot see a source applied to the WRONG
    nodes. This file's only non-uniform case retired with the MAXIMIZE tests, and three
    discriminations went with it -- measured, all three are invisible to a uniform source and all
    three are restored by this one: the RK45 right-hand side indexing its source in reverse, the
    policy-evaluation vector doing the same, and the policy-evaluation source flipping sign.

    None of the three is an assertion about what a positive V does to u, so none is affected by
    ruling 3/4 of #2375 -- this test asserts only that PI and RK45 agree and that the gap shrinks
    with dt, which survives a global sign convention change untouched.
    """
    net = GridNetwork(width=5, height=1)
    net.create_network()
    g = np.array([0.0, 0.0, 0.0, 0.0, 10.0])
    errs = []
    for nt in (20, 40, 80):
        H = NetworkHamiltonian(node_potential_func=lambda t, node: 2.0 * node - 0.4 * node * node)
        prob = network_model_form(net, T=0.5, Nt=nt, volatility=0.0, hamiltonian=H)
        n = net.num_nodes
        m = np.ones((nt + 1, n)) / n
        # ENFORCES THE PARAGRAPH ABOVE, which was prose and nothing else. Measured: deleting
        # the node potential from the line above -- one token, and it reads as a simplification --
        # left this file FULLY GREEN while ALL THREE discriminations disappeared -- RK45 source
        # reversed, PI source reversed and PI source sign-flipped each reddened it with the
        # potential wired, and each passed without it.
        #
        # ASSERTED ON WHAT THE SOLVER READS, not on the field. The obvious form --
        # the field's value at each node varying over i -- is one indirection short: the
        # local stays non-uniform whether or not it is wired into `prob`, so it passes on the
        # flattened fixture too. Measured: it did. This reads the source vector the rhs actually
        # consumes, which is the object the claim is about.
        src = NetworkHJBSolver(prob)._source_terms(m[0], 0.0)
        assert np.ptp(src) > 0, (
            "the node source must be spatially NON-UNIFORM: a constant source is symmetric under "
            "a permutation of the nodes, so it cannot see a source applied to the wrong ones"
        )
        u_rk = NetworkHJBSolver(prob, scheme="RK45").solve_hjb_system(M_density=m, U_terminal=g)
        u_pi = NetworkPolicyIterationHJBSolver(prob).solve_hjb_system(M_density=m, U_terminal=g)
        assert np.isfinite(u_pi).all(), "policy-iteration value must be finite"
        assert np.isfinite(u_rk).all(), "RK45 value must be finite"
        errs.append(float(np.max(np.abs(u_pi[0] - u_rk[0]))))
    assert errs[0] < 0.2, f"PI and RK45 must agree closely (same HJB), got {errs[0]:.3f}"
    assert errs[-1] < 0.55 * errs[0], f"gap must shrink under dt-refinement (N15 plateau closed): {errs}"


def test_source_term_single_source_and_multipop_slice():
    """Issue #1470 Strand A: ``NetworkHamiltonian.source_term`` (V + f_m) is the SINGLE source consumed
    by both ``__call__`` (as control - source, #2375 ruling 3) and ``hjb_network._source_terms``. Single-population it is
    ``V + 0.5*m[node]^2``; for stacked multi-population ``m`` it reads the OWN slice
    (``_extract_own_density``), matching ``__call__`` — the fork the HJB used to carry when it
    re-derived ``density_coupling`` on the raw stacked ``m``.
    """
    net = GridNetwork(width=3, height=3)
    net.create_network()
    H = NetworkHamiltonian(node_potential_func=lambda t, node: 0.2 * node).bind(net)  # default congestion
    N = net.num_nodes
    m = np.linspace(0.1, 0.9, N)
    p = 0.1 * np.arange(N, dtype=float)

    for node in range(N):
        src = H.source_term(x=node, m=m, t=0.0)
        assert src == pytest.approx(0.2 * node + 0.5 * m[node] ** 2)
        # Decomposition: control = __call__ + source is p-dependent but m-INDEPENDENT (all m-dependence
        # is in the source), so scaling m does not change (__call__ + source).
        assert H(x=node, m=m, p=p, t=0.0) + src == pytest.approx(
            H(x=node, m=2 * m, p=p, t=0.0) + H.source_term(x=node, m=2 * m, t=0.0)
        )

    # Multi-population: population 1's source reads its OWN slice (0.9), not the raw stacked m[node] (0.1).
    H1 = NetworkHamiltonian(population_index=1).bind(net)
    m_stacked = np.concatenate([np.full(N, 0.1), np.full(N, 0.9)])
    for node in range(N):
        assert H1.source_term(x=node, m=m_stacked, t=0.0) == pytest.approx(
            0.5 * 0.9**2
        )  # own slice; V=0 (no potential)


def test_hamiltonian_dm_single_sourced_analytic():
    """Issue #1470 Strand A: the object's ``dm`` owns the EXACT analytic default-congestion derivative. H = control - f with
    f = 0.5*m_own^2, so ``dH/dm = -m_own[node]`` (own-population slice) — replacing the finite-difference default and the removed
    ``_default_density_coupling_derivative``.
    """
    net = GridNetwork(width=3, height=3)
    net.create_network()
    H = NetworkHamiltonian().bind(net)
    N = net.num_nodes
    m = np.linspace(0.1, 0.9, N)
    p = np.zeros(N)
    for node in range(N):
        assert H.dm(x=node, m=m, p=p, t=0.0) == pytest.approx(-m[node])  # the analytic default derivative

    # Multi-population: population 1's dm reads its OWN slice (0.9), not the raw stacked m[node] (0.1).
    H1 = NetworkHamiltonian(population_index=1).bind(net)
    m_stacked = np.concatenate([np.full(N, 0.1), np.full(N, 0.9)])
    for node in range(N):
        assert H1.dm(x=node, m=m_stacked, p=p, t=0.0) == pytest.approx(-0.9)


def test_hamiltonian_dm_custom_interaction_finite_difference():
    """Issue #1470 Strand A (#1537 review regression): for a custom ``node_interaction_func``, ``dm``
    uses a node-wise central finite difference of the coupling — NOT the base ``_finite_diff_dm``, which
    collapses ``m`` to a scalar (``np.mean``) and raised ``IndexError`` on node-indexed interaction funcs
    (``m[node]`` on a length-1 array). ``dH/dm[node] = -d/dm[node] (0.3*m[node]^2) = -0.6*m[node]``.
    """
    net = GridNetwork(width=5, height=1)
    net.create_network()
    H = NetworkHamiltonian(node_interaction_func=lambda t, node, m: 0.3 * m[node] ** 2).bind(net)
    m = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    p = np.zeros(5)
    for node in range(5):
        # no crash for any node, and matches the analytic derivative -0.6*m[node]
        assert H.dm(x=node, m=m, p=p, t=0.0) == pytest.approx(-0.6 * m[node], abs=1e-4)


def test_a_custom_dm_receives_each_argument_by_its_name():
    """#2378 phase 5 part 3b: `hamiltonian_dm_func` is bound like the other network callables, time first; no other
    test binds it (#2405 review)."""
    net = GridNetwork(width=3, height=1)
    net.create_network()
    seen = {}

    def dm(t, node, neighbors, p, m):
        seen["dm"] = (t, node, list(neighbors), p[0], m[1])
        return 0.0

    m, p = np.array([0.1, 0.2, 0.3]), np.array([7.0, 8.0, 9.0])
    NetworkHamiltonian(hamiltonian_dm_func=dm).bind(net).dm(t=0.25, x=1, p=p, m=m)
    assert seen == {"dm": (0.25, 1, list(net.get_neighbors(1)), 7.0, 0.2)}


def test_a_non_uniform_running_cost_reaches_the_right_nodes_with_the_cost_sign():
    """#2378 phase 2 (#2375 rulings 3-4): the network source is cost-signed and lands node by node.

    A uniform V pins only the sign. It is symmetric under every permutation of the nodes, so a source
    applied to the wrong nodes, averaged across them, or dropped at a boundary leaves it unchanged, and
    solver-against-solver agreement cannot see an error both solvers share. So the oracle here is the
    ODE ``du/ds = -H(u) = -control(u) + V + f`` integrated independently, with the source written out
    by hand rather than read from ``source_term``, compared node by node.
    """
    from scipy.integrate import solve_ivp

    net = GridNetwork(width=5, height=1)
    net.create_network()
    H = NetworkHamiltonian(node_potential_func=lambda t, node: 2.0 * node)  # a running COST, rising with n
    prob = network_model_form(net, T=0.5, Nt=40, volatility=0.0, hamiltonian=H)
    n = net.num_nodes
    m = np.ones((41, n)) / n
    u_rk = NetworkHJBSolver(prob, scheme="RK45").solve_hjb_system(M_density=m, U_terminal=np.zeros(n))
    u_pi = NetworkPolicyIterationHJBSolver(prob).solve_hjb_system(M_density=m, U_terminal=np.zeros(n))

    data = net.network_data

    def rhs(_s, u):
        out = np.empty(n)
        for i in range(n):
            control = sum(0.5 * data.get_edge_weight(i, j) * max(u[i] - u[j], 0.0) ** 2 for j in data.get_neighbors(i))
            out[i] = -control + 2.0 * i + 0.5 * (1.0 / n) ** 2  # V(i) + default congestion f = m_i^2 / 2
        return out

    u_hand = solve_ivp(rhs, [0.0, 0.5], np.zeros(n), rtol=1e-10, atol=1e-12).y[:, -1]
    u0 = np.asarray(u_rk)[0]

    # Measured 4.05e-08 against the hand ODE; u(0) = [0.01, 0.93, 1.93, 2.93, 3.93]; PI vs RK45 3.2e-03.
    assert np.max(np.abs(u0 - u_hand)) < 1e-6, f"library {u0} against the hand-assembled ODE {u_hand}"
    assert np.all(np.diff(u0) > 0), f"the cost-to-go must rise toward the expensive nodes; got {u0}"
    assert np.max(np.abs(np.asarray(u_pi)[0] - u0)) < 2e-2, "policy iteration must agree with RK45"
