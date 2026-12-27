"""
Model and Conditions classes: the model/domain/conditions form of MFGProblem.

These dataclasses separate the mathematical description of an MFG problem
into orthogonal components:

- Model: Game rules (Hamiltonian/Lagrangian + diffusion + coupling)
- Conditions: Problem data (time horizon + initial/terminal conditions)

Design doc: mfg-research/docs/archon-notes/development/API_V1_DESIGN.md
Issue: derrring/MFGArchon#875
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol, runtime_checkable

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from mfgarchon.core.hamiltonian import HamiltonianBase
    from mfgarchon.core.mfg_problem import MFGProblem
    from mfgarchon.geometry.graph.network_geometry import NetworkGeometry
    from mfgarchon.operators.interaction.energy_functionals import EnergyFunctional

# What Model(drift_field=) and MFGProblem(drift=) are told, one text for both. Each route it names has a row in
# tests/unit/test_core/test_unread_inputs_refused_2678.py.
UNREAD_DRIFT = (
    "No solver reads a problem-level drift (#2678). To prescribe one, pass a callable to solve_fp_system(drift_field=) "
    "on FPFDMSolver or FPParticleSolver, or to FixedPointIterator(drift_field=) over FPFDMSolver. It replaces the drift "
    "the Hamiltonian gives, and is read by position as (t, x, m), with x in the form that solver hands it (#2864). On "
    "FPFDMSolver its density at a no-flux wall does not converge at fixed velocity * dt / dx (#2878). On FPParticleSolver that "
    "route returns Nt+2 slices (#2412). An array means different things by solver: a velocity on "
    "FPFDMSolver, and a value function on FPParticleSolver. A number has no route."
)


# The mark a problem's construction sets on the walled Hamiltonian and the composed potential (#3028)
_COMPOSED_BY_A_PROBLEM = "_composed_by_a_problem"
# What a door given neither description advises, one example per door
_ONE_DESCRIPTION_EXAMPLE = {
    "Model": "Model(hamiltonian=H, volatility=...)",
    "MFGComponents": "MFGComponents(hamiltonian=H, m_initial=..., u_terminal=...)",
}


def mark_as_composed_by_a_problem(operator: object) -> None:
    """Mark what a problem's construction composed with its soft wall, the walled Hamiltonian and the composed potential
    function, which `refuse_what_does_not_describe_one_game` refuses as an input (#3028). The Lagrangian is not marked:
    it holds the composed potential, so it is found through the potential's mark, as an operator another method builds
    around it (``as_hamiltonian``, ``regularize``) is."""
    operator.__dict__[_COMPOSED_BY_A_PROBLEM] = True


def _composed_by_a_problem(given: object) -> bool:
    """Whether ``given`` carries a problem's composition: it is marked, or an operator it holds is, transitively, or a
    callable one of them holds, a composed potential among them (`mark_as_composed_by_a_problem`). The walk descends into
    every Hamiltonian and Lagrangian held as an attribute (a dual's ``lagrangian`` or ``hamiltonian``), with a cycle
    guard, and reads the mark on each callable they hold, without descending into it."""
    from mfgarchon.core.hamiltonian import MFGOperatorBase

    seen: set[int] = set()
    stack = [given]
    while stack:
        item = stack.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        if getattr(item, "__dict__", {}).get(_COMPOSED_BY_A_PROBLEM):
            return True
        if not isinstance(item, MFGOperatorBase):
            continue
        for value in vars(item).values():
            if isinstance(value, MFGOperatorBase) or (callable(value) and not isinstance(value, type)):
                stack.append(value)
    return False


#: Where each door's refusal of a composed operator advises the description that problem was given (#3028): the model form
#: takes no Lagrangian (#2429), so a problem given one is built in the components= form
_DESCRIPTION_GIVEN = {
    "MFGComponents": "problem.components.hamiltonian or problem.components.lagrangian, whichever is not None",
    "Model": (
        "problem.components.hamiltonian, or, for a problem given a Lagrangian, which this form does not take (#2429), "
        "MFGComponents(lagrangian=problem.components.lagrangian) in the components= form"
    ),
}


def refuse_what_does_not_describe_one_game(hamiltonian: object, lagrangian: object, door: str) -> None:
    """The refusals of what does not describe one game, read by each door a Hamiltonian or Lagrangian is given at:
    ``Model``, ``MFGComponents``, and a problem's construction, which derives from its own components' fields as they
    are then (`derive_the_hamiltonian_and_lagrangian`, #3028). ``door`` names it.

    - **Neither** is given.
    - **Both** are given (#2901): each reader would take one of them, and nothing would compare the two.
    - **One a problem composed** with its soft wall, as ``problem.hamiltonian_class`` and ``problem.lagrangian_class``
      hand it out (`mark_as_composed_by_a_problem`, #3028).
    - **A Hamiltonian that is not a** ``HamiltonianBase``.
    """
    from mfgarchon.core.hamiltonian import HamiltonianBase

    if hamiltonian is None and lagrangian is None:
        raise ValueError(
            f"{door} requires a hamiltonian or a lagrangian. For example:\n\n"
            "  from mfgarchon.core.hamiltonian import SeparableHamiltonian, QuadraticControlCost\n\n"
            "  H = SeparableHamiltonian(\n"
            "      control_cost=QuadraticControlCost(control_cost=1.0),\n"
            "      coupling=lambda m: m**2,\n"
            "  )\n"
            f"  {_ONE_DESCRIPTION_EXAMPLE.get(door, _ONE_DESCRIPTION_EXAMPLE['MFGComponents'])}"
        )
    if hamiltonian is not None and lagrangian is not None:
        raise ValueError(
            "Provide hamiltonian OR lagrangian, not both. They are dual descriptions of the same game; supply one."
        )
    for name, given in (("hamiltonian", hamiltonian), ("lagrangian", lagrangian)):
        if given is not None and _composed_by_a_problem(given):
            raise ValueError(
                f"{door}({name}=...) was given a {type(given).__name__} that carries what a problem composed with its "
                "soft wall: an operator problem.hamiltonian_class or problem.lagrangian_class hands out, or one built "
                "from it (as_hamiltonian, regularize, legendre_transform). A problem built from it carries that "
                "problem's wall, and composes its own on top where it is given one (#3028). Give the description that "
                f"problem was given, {_DESCRIPTION_GIVEN.get(door, _DESCRIPTION_GIVEN['MFGComponents'])}, and its wall "
                "as state_penalty=."
            )
    if hamiltonian is not None and not isinstance(hamiltonian, HamiltonianBase):
        raise TypeError(f"hamiltonian must be a HamiltonianBase instance, got {type(hamiltonian).__name__}.")


class Derived(NamedTuple):
    """What `derive_the_hamiltonian_and_lagrangian` returns: the Hamiltonian every route of the problem solves, the
    Lagrangian a route may price beside it or ``None``, and, where a soft wall was composed, the Hamiltonian before the
    wall, which the construction reads the wall back against (#2901), else ``None``."""

    hamiltonian: Any
    lagrangian: Any
    unwalled: Any


def derive_the_hamiltonian_and_lagrangian(
    hamiltonian: Any,
    lagrangian: Any,
    *,
    network: NetworkGeometry | None = None,
    state_penalty: Callable[..., Any] | None = None,
    state_penalty_scale: float = 1.0,
) -> Derived:
    """The Hamiltonian and Lagrangian a problem's routes read, derived from the one description it was given: the one
    derivation (#3028, #3092). ``MFGProblem``'s one deriver, `_derive_what_the_routes_read`, alone calls it, for a
    problem built and for one unpickled or copied, with the fields its own components hold then, its geometry where it
    is a network (``MFGProblem.is_network``), and its soft wall. The fields are judged here first
    (`refuse_what_does_not_describe_one_game`), so a field assigned after ``MFGComponents.__post_init__`` and before the
    problem is built is read, and judged, as it is then.

    - **The Hamiltonian:** the one given; for a ``LagrangianBase``, the one the library builds from it
      (`the_hamiltonian_of`), which reads none of its methods; for another Lagrangian, none. On a network it is bound
      to the network (`_bound_to_its_network`), and with a soft wall it is a copy with the wall composed into its
      potential (`_walled`).
    - **The Lagrangian a route may price beside it** (`_what_a_route_may_price_beside`): one built on that
      Hamiltonian's own control cost, potential and coupling, where the cost stands for it as the library ships both;
      the given ``LagrangianBase`` where the Hamiltonian is the owner's numerical step over its own ``__call__`` and
      box; otherwise none.
    """
    from mfgarchon.core.hamiltonian import LagrangianBase, the_hamiltonian_of

    refuse_what_does_not_describe_one_game(hamiltonian, lagrangian, "MFGProblem")
    if hamiltonian is None and isinstance(lagrangian, LagrangianBase):
        hamiltonian = the_hamiltonian_of(lagrangian)
    if network is not None:
        hamiltonian = _bound_to_its_network(hamiltonian, network)
    unwalled = None
    if state_penalty is not None:
        unwalled, hamiltonian = hamiltonian, _walled(hamiltonian, state_penalty, state_penalty_scale)
    return Derived(hamiltonian, _what_a_route_may_price_beside(hamiltonian, lagrangian), unwalled)


def _what_a_route_may_price_beside(hamiltonian: Any, lagrangian: Any) -> Any:
    """The Lagrangian a route may price beside ``hamiltonian``, the one a problem solves, or ``None`` (#3092): one rule
    for both descriptions.

    - **A separable game**, given as a ``SeparableHamiltonian`` or as a ``SeparableLagrangian``: a ``SeparableLagrangian``
      built on the Hamiltonian's own control cost, potential and coupling, where the cost stands for it as the library
      ships both (`why_the_cost_is_not_the_hamiltonians`, user ruling 2026-11-11). A subclass of either, or a user's
      cost, would have HJB-SL's DPP solve another Hamiltonian.
    - **Another** ``LagrangianBase``: the given one, where neither its class nor its instance overrides
      ``conjugate_argmax`` or ``evaluate_hamiltonian``, so that its Hamiltonian, ``DualHamiltonian(lagrangian)``, is
      the owner's step over the ``__call__`` and box a route prices.
    - **Otherwise** none.
    """
    from mfgarchon.core.hamiltonian import (
        LagrangianBase,
        SeparableLagrangian,
        why_the_cost_is_not_the_hamiltonians,
    )

    if why_the_cost_is_not_the_hamiltonians(hamiltonian) is None:
        return SeparableLagrangian(
            control_cost=hamiltonian.control_cost, potential=hamiltonian._potential, coupling=hamiltonian._coupling
        )
    if not isinstance(lagrangian, LagrangianBase) or isinstance(lagrangian, SeparableLagrangian):
        return None
    own = getattr(lagrangian, "__dict__", {})
    for name in ("conjugate_argmax", "evaluate_hamiltonian"):
        if getattr(type(lagrangian), name) is not getattr(LagrangianBase, name) or name in own:
            return None
    return lagrangian


def _bound_to_its_network(hamiltonian: Any, network: NetworkGeometry) -> Any:
    """On a network, the problem's Hamiltonian is the `NetworkHamiltonian` it is given, bound to its network geometry
    (#1472); a Hamiltonian that is not a network's is refused by name, since the network solvers read a
    `NetworkHamiltonian`'s methods, and so is a subclass of it, until #2901 states which of its methods they read. The
    components' field is left as given, as with a composed Hamiltonian (#2702, #3028)."""
    from mfgarchon.extensions.topology import NetworkHamiltonian

    if not isinstance(hamiltonian, NetworkHamiltonian):
        what = "none" if hamiltonian is None else type(hamiltonian).__name__
        raise TypeError(
            f"A problem on a {type(network).__name__} takes a NetworkHamiltonian, whose methods the network "
            f"solvers read, and was given {what} (#1472)."
        )
    if type(hamiltonian) is not NetworkHamiltonian:
        raise TypeError(
            f"A problem on a {type(network).__name__} takes a NetworkHamiltonian, and was given "
            f"{type(hamiltonian).__name__}, a subclass of it. The network solvers read some of a NetworkHamiltonian's "
            "methods and not others, and which is not yet stated (#2901), so a method a subclass overrides would be "
            "read by some solvers and not others. Pass a NetworkHamiltonian built from its fields (#1472)."
        )
    return hamiltonian.bind(network)


def _walled(hamiltonian: Any, state_penalty: Callable[..., Any], scale: float) -> Any:
    """A copy of ``hamiltonian`` with ``state_penalty`` folded into its potential, with the layer's sign (#2002).

    ``state_penalty`` is COST-signed: positive where the region is expensive. So is the Hamiltonian's ``potential``
    (#2375 ruling 3), so the composition **adds**::

        V_new(x, t) = V_old(x, t) + scale * state_penalty(x)

    Measured on a Gaussian wall at x = 0.5 with no coupling: a potential amplitude of ``+5`` raises ``u(0, mid)`` to
    ``+0.524`` while ``-5`` lowers it to ``-1.319``. The composition exists in one place so the sign is written once.

    COPIES rather than rebuilds. An earlier version constructed a fresh ``SeparableHamiltonian`` from five of its six
    constructor parameters, which silently dropped ``population_index`` and downgraded a ``QuadraticMFGHamiltonian`` to
    its base class. ``copy.copy`` preserves the type and every attribute, and leaves the caller's own object unmutated;
    the composed potential is written by the class's own writer (`SeparableHamiltonian._hold_a_composed_potential`),
    past its write refusal (#3092). The Lagrangian a route prices is then built on the walled Hamiltonian's objects
    (`_what_a_route_may_price_beside`), so no second holder of the potential is kept in step.

    The problem holds the composed Hamiltonian, as ``_hamiltonian`` (#3028); the components' PUBLIC field is left as
    given (user ruling, 2026-11-12, #2702), and nothing is written into them. A copy of ``problem.components`` then
    carries the Hamiltonian the user gave, and a problem built from it composes its own wall once. The composed
    Hamiltonian is marked as a problem's composition (`mark_as_composed_by_a_problem`), so a door given one, as
    ``hamiltonian_class`` hands it out, refuses it (#3028, M2).

    SHAPE. The composed closure returns exactly what the base potential returns, so a vectorised base stays vectorised
    -- ``SeparableHamiltonian`` probes the potential on a batch to decide whether it can call it that way, and a
    composition that changed the returned shape defeated that probe. With no base there is nothing to match, so the
    wall alone is squeezed: the per-point call sites wrap it in ``float()``, and in 1-D ``x`` arrives as
    ``array([0.3])``.

    Raises rather than silently skipping when the Hamiltonian cannot carry a potential.
    """
    import copy

    import numpy as np

    from mfgarchon.core.hamiltonian import SeparableHamiltonian
    from mfgarchon.core.mfg_problem import wall_values
    from mfgarchon.types.callable_protocols import POTENTIAL_SLOTS, REGION_SLOTS, _remembered

    if not isinstance(hamiltonian, SeparableHamiltonian):
        raise NotImplementedError(
            f"state_penalty needs a Hamiltonian that carries a potential; this problem has "
            f"{type(hamiltonian).__name__}. A soft wall is a potential term V(x), so it can "
            f"only be composed where V lives. Either build the problem with a "
            f"SeparableHamiltonian, or fold the penalty into your own Hamiltonian's potential "
            f"directly: `potential` is cost-signed, so the penalty is added to it (#2002, "
            f"#2375 ruling 3)."
        )

    previous = hamiltonian._potential
    if previous is not None:
        previous = _remembered(previous, POTENTIAL_SLOTS, "potential")
    penalty = _remembered(state_penalty, REGION_SLOTS, "state_penalty")

    def composed_potential(t: float, x: Any) -> Any:
        wall = scale * wall_values(penalty, x)
        if previous is None:
            squeezed = wall.squeeze()
            return float(squeezed) if squeezed.ndim == 0 else squeezed
        base = previous(t=t, x=x)
        # Match the base's own contract exactly -- it decides the shape, not this wrapper.
        if np.size(wall) == np.size(base):
            wall = np.reshape(wall, np.shape(base))
        return base + wall

    mark_as_composed_by_a_problem(composed_potential)
    composed = copy.copy(hamiltonian)
    composed._hold_a_composed_potential(composed_potential)
    mark_as_composed_by_a_problem(composed)
    return composed


@runtime_checkable
class CouplingCost(Protocol):
    """A coupling cost F[m], the value of ``Model.coupling_cost``: a specification free of any discretization, which
    the library binds to a problem (#1642, the user's ruling 1 of 2026-10-14).

    ``bind(problem)`` returns the ``EnergyFunctional`` of F on that problem's nodes and measure, whose flat derivative
    the HJB source composes. The shipped specifications are ``InteractionCost(kernel)`` and ``PotentialCost(V)`` in
    ``mfgarchon.core.coupling_costs``, and their sum.
    """

    def bind(self, problem: MFGProblem) -> EnergyFunctional: ...


@dataclass(frozen=True)
class Model:
    """The game rules -- agent dynamics and cost structure.

    Provide EITHER hamiltonian OR lagrangian (dual descriptions of the same game). Only the
    Hamiltonian form can be solved today: ``MFGProblem`` refuses a ``Model`` given a Lagrangian
    (#2429; docs/user/CONVENTIONS.md § Component ownership).

    The Hamiltonian formulation H(t, x, p, m) enters the HJB equation:
        -du/dt + H(t, x, grad(u), m) - tr(A D^2 u) = 0,  A = 1/2 Sigma Sigma^T
    The Lagrangian formulation L(t, x, alpha, m) enters the variational problem:
        min_alpha integral L(t, x, alpha, m) dt

    Args:
        hamiltonian: H(t, x, p, m) -- Hamiltonian formulation.
        lagrangian: L(t, x, alpha, m) -- Lagrangian formulation.
        volatility: The SDE volatility Sigma in dX = alpha dt + Sigma dW -- a float, an array
            (which needs ``volatility_kind``), or a callable; ``None`` is refused. Not the PDE
            diffusion, which is A = 1/2 Sigma Sigma^T and is derived from it (#2375 ruling 6).
        volatility_kind: For an array volatility, ``"field"`` (isotropic per-point sigma) or
            ``"tensor"`` (a square ``(d, d)`` matrix, or ``(*grid, d, d)`` per point; a non-square
            matrix is refused). Required for an array.
        drift_field: Refused when given: no solver reads a problem-level drift (#2678). A solver's and an iterator's own
            ``drift_field=`` are the routes, and the refusal names them.
        coupling_cost: The coupling cost F[m], a `CouplingCost` -- ``InteractionCost(kernel)``,
            ``PotentialCost(V)`` or their sum (``mfgarchon.core.coupling_costs``). ``MFGProblem`` binds it to its grid
            and measure, and the HJB carries its flat derivative ``delta F / delta m`` as a source, cost-signed, summed
            with the Hamiltonian's own coupling ``f`` (#1642). Bound on a ``TensorProductGrid``; HJB-GFDM, which
            evaluates its source at its collocation points, reads ``delta F / delta m`` there. Off a grid the HJB solver
            that evaluates it binds it on its own points and weights: HJB-FEM P1 on its dofs with the mesh's own
            measure, on a triangle, quad, tetrahedron or hexahedron mesh or a generated ``Mesh1D`` (#1642 stage 1b-2,
            #3065). There a solver or a loop that binds none refuses it by name at solve time, the meshless Galerkin
            solver at construction. Refused on a network, where no solve takes a ``Model`` (#2045).
            In a multi-population problem each population's own ``Model`` carries
            its own F_k, which reads that population's density m_k alone; coupling across populations belongs in each
            H_k, through the stacked densities (#2173). The same holds per regime of a regime-switching problem and per
            node problem of a graph solve, on a grid: each composes its own F on its own density. A plain
            ``F[m] -> float`` is refused: it would carry its own quadrature, so it is bound to one grid (#1642, the
            user's ruling 3).
        terminal_coupling: The terminal coupling cost G[m(T)], a `CouplingCost` like ``coupling_cost``. ``MFGProblem``
            binds it to its grid and measure, and the terminal condition is ``u(T, x) = g(x) + delta G / delta m`` at the
            density m(T) the HJB solve uses (`MFGProblem.terminal_value`, #1642 stage 2). Bound on a
            ``TensorProductGrid``. Off a grid the HJB solver binds it beside F, on the same points and weights: HJB-FEM
            P1 on its dofs (#1642, stage 1b's G line). HJB-FEM P2 and the meshless Galerkin solver refuse it at
            construction, and a solver or loop that binds none refuses it by name where it reads u(T). Refused on a
            network (#2568), and in `MultiPopulationIterator`, which with more than one population couples them through
            their stacked densities (#1642).
    """

    hamiltonian: HamiltonianBase | None = None
    lagrangian: Callable | None = None
    volatility: float | NDArray | Callable = 0.1
    volatility_kind: str | None = None
    drift_field: Callable | None = None
    coupling_cost: CouplingCost | None = None
    terminal_coupling: CouplingCost | None = None

    def __post_init__(self) -> None:
        self.refuse_what_is_not_bound()
        refuse_what_does_not_describe_one_game(self.hamiltonian, self.lagrangian, "Model")

    def refuse_what_is_not_bound(self) -> None:
        """The refusals of what a problem cannot bind, read at construction (#1642): a ``coupling_cost`` or
        ``terminal_coupling`` that is not a `CouplingCost`, a ``drift_field``, which no solver reads (#2678), and a
        ``volatility`` of ``None``, which states none (#3218). A ``Model`` is frozen, so a problem binds the fields these
        refusals read (#3018 stage 2, line 67)."""
        if self.volatility is None:
            raise TypeError(
                "Model(volatility=None) states no volatility. Give a real number, an array with volatility_kind=, or a "
                "callable; volatility=0 is deterministic dynamics, and leaving the argument out takes the default, "
                f"{type(self).volatility}."
            )
        if self.drift_field is not None:
            raise ValueError(f"Model(drift_field=...) is refused. {UNREAD_DRIFT}")
        for field in ("coupling_cost", "terminal_coupling"):
            _refuse_unbindable_cost(field, getattr(self, field))


@dataclass(frozen=True)
class Conditions:
    """Problem data: time horizon + initial/terminal conditions.

    Both u_terminal and m_initial MUST be callables (not arrays).
    This preserves orthogonality with Domain -- the same conditions
    work on any grid resolution.

    The conversion is one-way and it already happens: `MFGProblem` evaluates the
    callable once at construction and stores an array on `problem.m_initial`,
    while `conditions.m_initial` keeps the callable. Measured, a callable and the
    equivalent array produce element-wise identical internal state -- so this rule
    is not about the representation the solvers see. It is about what THIS object
    holds: a callable is `m_0(x)` on the continuum, an array is already a
    projection onto one grid, and a Conditions holding a grid is a Conditions that
    is no longer orthogonal to Domain.

    A density with no closed form -- a KDE, a measured histogram, a previous
    solve's output -- currently has no expression on `Conditions`. `lambda x: snapshot` does
    NOT work: its read of one point returns the whole array, which holds no entry per point,
    so it is refused. That gap is real and wants a constructor that ADMITS it is grid-bound,
    not a relaxation of this rule.

    Callable signature: read by the names it declares, on the grid's points at once, with ``x`` a
    coordinate tuple and one number per point returned; on a network, at each node, with ``x`` the node as an int
    (#1472). A body that also names ``t`` is read at ``T``
    (``u_terminal``) or ``0`` (``m_initial``), wherever it writes it
    (docs/user/CONVENTIONS.md § Callable signatures).

    Args:
        u_terminal: Terminal cost u_T(x). None for variational (u is derived).
        m_initial: Initial density m_0(x).
        T: Time horizon (physics, not discretization).
    """

    u_terminal: Callable | None = None
    m_initial: Callable | None = None
    T: float = 1.0

    def __post_init__(self) -> None:
        if self.m_initial is not None and not callable(self.m_initial):
            raise TypeError(
                f"m_initial must be callable, got {type(self.m_initial).__name__}. "
                "Conditions holds m_0(x) on the continuum; an array is already a projection onto "
                "one grid, and holding one here would make Conditions grid-bound. "
                "Use a function: m_initial=lambda x: np.exp(-5*(x[0]-0.5)**2). "
                "The library validates and reports its mass but does not rescale it (#1887); a "
                "mass of 1 is your modelling decision, not a requirement. If you do want one, "
                "compute the constant yourself against the grid you will solve on: on a TensorProductGrid, "
                "`c = float(domain.integrate(f(domain.meshgrid(indexing='ij'))))`, run at d = 1, 2, 3, then "
                "divide your closed form by `c`. "
                "If your density has no closed form (a KDE, a histogram, a previous solve), there "
                "is no way to pass it to Conditions yet: `lambda x: array` is refused, since it holds "
                "no entry per point."
            )
        if self.u_terminal is not None and not callable(self.u_terminal):
            raise TypeError(
                f"u_terminal must be callable, got {type(self.u_terminal).__name__}. "
                "Use a function: u_terminal=lambda x: (x[0]-0.5)**2"
            )
        if self.T <= 0:
            raise ValueError(f"T must be positive, got {self.T}")


def _refuse_unbindable_cost(field: str, cost: object) -> None:
    """Refuse a ``Model.coupling_cost`` or ``Model.terminal_coupling`` the library cannot bind: a class, an
    ``EnergyFunctional`` already bound to a grid, or anything that is not a `CouplingCost` (#1642). None passes."""
    if cost is None or (not isinstance(cost, type) and isinstance(cost, CouplingCost)):
        return
    from mfgarchon.operators.interaction.energy_functionals import missing_energy_functional_members

    bound = not isinstance(cost, type) and not missing_energy_functional_members(cost)
    if isinstance(cost, type):
        what = f"the class {cost.__name__}, not an instance of it"
    elif bound and field == "coupling_cost":
        what = (
            f"{type(cost).__name__}, an EnergyFunctional -- F already bound to a grid. Give the specification "
            "it was bound from, or, on the grid it was bound on, pass create_lions_source(energy) as source_term_hjb"
        )
    elif bound:
        what = f"{type(cost).__name__}, an EnergyFunctional -- G already bound to a grid. Give the specification it was bound from"
    else:
        what = type(cost).__name__
    if field == "terminal_coupling":
        raise TypeError(
            f"Model(terminal_coupling=...) takes a coupling cost the library binds to the problem's grid and measure -- "
            f"InteractionCost(kernel), PotentialCost(V) or their sum, from mfgarchon.core.coupling_costs, or an "
            f"instance of a class of your own whose bind(problem) returns an EnergyFunctional -- not {what}. The "
            f"problem adds its flat derivative delta G / delta m at m(T) to u(T) (#1642). A terminal cost that does not "
            f"depend on m(T) is Conditions(u_terminal=...)."
        )
    raise TypeError(
        f"Model(coupling_cost=...) takes a coupling cost the library binds to the problem's grid and measure -- "
        f"InteractionCost(kernel), PotentialCost(V) or their sum, from mfgarchon.core.coupling_costs, or an "
        f"instance of a class of your own whose bind(problem) returns an EnergyFunctional -- not {what}. A plain F[m] -> float carries its own quadrature, so it is bound to one grid (#1642). Give "
        f"such an F to the problem's HJB source explicitly, on that grid: MFGProblem(..., domain=grid, "
        f"source_term_hjb=create_lions_source(F, FiniteDifferenceFunctionalDerivative(), "
        f"weights=grid.measure_weights().ravel())), with create_lions_source from "
        f"mfgarchon.alg.numerical.coupling.lions_correction and FiniteDifferenceFunctionalDerivative from "
        f"mfgarchon.utils.functional_calculus; or pass its flat derivative delta F / delta m as source_term_hjb "
        f"directly."
    )
