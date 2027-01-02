"""Which route reads which of a problem's inputs.

A problem declares the inputs it holds that some route does not read, or that none reads
(`MFGProblem._inputs_some_route_refuses`), from its state when a route is built, each with the advice a refusal gives.
Every route reads that declaration at its entry through `refuse_what_this_route_does_not_read`, so an input that would
be dropped is refused by name before anything is solved.
"""

from __future__ import annotations

import inspect
from typing import Any, NamedTuple


class Refused(NamedTuple):
    """Which routes refuse one input a problem holds, and ``advice``, what a refusal tells the user to do.
    ``not_read_by`` names the routes that do not read an input every other route reads, each by the module and
    qualified name of its class. None marks an input that the constructor was not given, an override of the problem's
    own, which every route refuses."""

    advice: str
    not_read_by: frozenset[str] | None = None


# The routes that do not read a problem's `components.boundary_conditions` set after construction: the network solvers.
# In the model/domain/conditions form, a domain that holds no boundary conditions is given none by Model or Conditions
# (#2684), so setting them on the components after construction is allowed, and read by the other routes; these refuse
# it, and so do `with_model`, `with_domain`, `with_conditions` and `solve(Nt=)`, since their rebuild drops it.
NOT_READING_A_LATE_BOUNDARY_CONDITION: frozenset[str] = frozenset(
    {
        "mfgarchon.alg.numerical.network_solvers.hjb_network.NetworkHJBSolver",
        "mfgarchon.alg.numerical.network_solvers.hjb_network.NetworkPolicyIterationHJBSolver",
        "mfgarchon.alg.numerical.network_solvers.fp_network.FPNetworkSolver",
    }
)
_REFUSING_A_LATE_BOUNDARY_CONDITION = ", ".join(
    sorted(name.rpartition(".")[2] for name in NOT_READING_A_LATE_BOUNDARY_CONDITION)
)
LATE_BOUNDARY_CONDITION_ADVICE = (
    "Give the boundary conditions to the constructor, on the domain or in the components. In the "
    "model/domain/conditions form a domain that holds none is given none by Model or Conditions (#2684), so until "
    "#2684 and the 'BC data in Conditions' plan give them an input, the components' boundary_conditions set after "
    f"construction is allowed, and {_REFUSING_A_LATE_BOUNDARY_CONDITION}, with_model, with_domain, with_conditions and "
    "solve(Nt=) refuse it"
)


# Each public name of an MFGProblem that gives a solve what it computes, an input, with the kind of what it gives. A
# subclass's or an instance's own of an input is refused by name on every route, with its kind's advice in
# `INPUT_ADVICE`: a route would read the override in one place and the input in another. The names are drawn from the
# public ones of MFGProblem's classes and the ones route code reads off a problem by getattr.
INPUTS: dict[str, str] = {
    "H": "the Hamiltonian",
    "hamiltonian_class": "the Hamiltonian",
    "lagrangian_class": "the Hamiltonian",
    "dH_dp": "the Hamiltonian",
    "running_cost": "the Hamiltonian",
    "declared_coupling_cost": "the coupling costs",
    "coupling_energy": "the coupling costs",
    "declared_terminal_coupling": "the coupling costs",
    "terminal_energy": "the coupling costs",
    "get_m_initial": "the initial density",
    "get_u_terminal": "the terminal condition",
    "terminal_value": "the terminal condition",
    "get_boundary_conditions": "the domain",
    "spatial_measure": "the domain",
    "domain_type": "the domain",
    "is_network": "the domain",
    "get_diffusion_coefficient_field": "the volatility",
    "volatility": "the volatility",
    "volatility_kind": "the volatility",
    "nu": "the volatility",
    "diffusion": "the volatility",
    "discount_rate": "the discount",
    "validate_solver_type": "the choice of solver",
}

# For each kind of input, the input that gives it, as a refusal of a subclass's or an instance's own advises
INPUT_ADVICE: dict[str, str] = {
    "the Hamiltonian": "give it in Model(hamiltonian=) in the model/domain/conditions form, or in the components' "
    "hamiltonian or lagrangian",
    "the coupling costs": "give it as Model(coupling_cost=) or Model(terminal_coupling=)",
    "the initial density": "give it as Conditions(m_initial=), or as the components' m_initial",
    "the terminal condition": "give it as Conditions(u_terminal=), or as the components' u_terminal",
    "the domain": "give it through domain= or geometry=, with its boundary conditions",
    "the volatility": "give it as Model(volatility=, volatility_kind=), or as volatility= and volatility_kind=",
    "the discount": "give it as Model(discount_rate=)",
    "the choice of solver": "choose the solver with problem.solve(scheme=), or with hjb_solver= and fp_solver=",
    "the running cost": "give it in the Hamiltonian, as its potential= for a cost in (t, x) or its coupling= for one in "
    "m, in Model(hamiltonian=) or the components' hamiltonian",
    "the components": "give them to the constructor: components= in the components= form, or model=, domain= and "
    "conditions=",
}

# The advice for one name of a kind where the kind's does not reach it: the boundary conditions, which an implicit
# domain or a point cloud does not take
ADVICE_BY_NAME: dict[str, str] = {
    "get_boundary_conditions": "give the boundary conditions on a domain that takes them, as "
    "TensorProductGrid(boundary_conditions=) or a mesh's boundary_conditions, or as the components' boundary_conditions "
    "in the components= form; on an implicit domain or a point cloud in the model/domain/conditions form, set the "
    "components' boundary_conditions after construction, which #2684 and the 'BC data in Conditions' plan retire",
}

# Names that no route reads and that a problem of the user's may define, taking them for inputs, each with the kind of
# what it would give. A problem's own of one that is not None, a subclass's or an instance's, is refused by name on
# every route, with its kind's advice. No class of the library defines one.
RETIRED_NAMES: dict[str, str] = {
    "terminal_cost": "the terminal condition",
    "hamiltonian": "the Hamiltonian",
    "g": "the terminal condition",
    "rho0": "the initial density",
    "initial_density": "the initial density",
    "f": "the running cost",
    "sigma": "the volatility",
    "setup_components": "the components",
    "Dx": "the domain",
    "get_hjb_residual_m_coupling_term": "the Hamiltonian",
    "dH_dm": "the Hamiltonian",
}


def advice_for(declared: dict[str, Refused]) -> str:
    """The advice for the inputs ``declared`` lists, each input's own, each distinct advice once and in order: what a
    refusal of them tells the user to do."""
    return "; ".join(dict.fromkeys(refused.advice for refused in declared.values()))


def refuse_what_this_route_does_not_read(problem: Any, route: str | type) -> None:
    """Refuse by name each input ``problem`` holds that ``route`` does not read.

    ``route`` is the route's class, or the name of a route that is not a class, ``"problem.solve()"``. A class does not
    read an input declared not read by it or by one of its bases, compared by module and qualified name, so a subclass
    of such a route refuses what it refuses, and a class that only shares its name does not. The problem's declaration
    is read now, so an input carried through pickling, or boundary conditions set after construction, is seen. An
    object that is not an `MFGProblem`, such as a test's stand-in, declares nothing.
    """
    from mfgarchon.core.mfg_problem import MFGProblem  # mfg_problem imports this module

    if not isinstance(problem, MFGProblem):
        return
    if isinstance(route, type):
        name, reads_as = route.__name__, {f"{cls.__module__}.{cls.__qualname__}" for cls in route.__mro__}
    else:
        name, reads_as = route, {route}
    declared = problem._inputs_some_route_refuses()
    outside = {held: refused for held, refused in declared.items() if refused.not_read_by is None}
    dropped = {
        held: refused for held, refused in declared.items() if refused.not_read_by and refused.not_read_by & reads_as
    }
    if not (outside or dropped):
        return
    holder = type(problem).__name__
    said = []
    if dropped:
        said.append(
            f"{name} does not read {', '.join(dropped)}, which this {holder} holds: each would be dropped from the solve. "
            f"{advice_for(dropped)}"
        )
    if outside:
        said.append(
            f"{name} refuses {', '.join(outside)}, which this {holder} holds: a problem's inputs are given to its "
            f"constructor. {advice_for(outside)}"
        )
    raise NotImplementedError(f"{'. '.join(said)} (#3018).")


def refuse_a_solver_that_drops_the_discount(problem: Any, hjb_solver: Any) -> None:
    """Refuse ``hjb_solver`` where ``problem`` has a discount and the solver's ``solve_hjb_system`` does not name
    ``discount_rate``: it would return the value function of a problem without one, and nothing would say so.
    `BaseHJBSolver` asks where it is built, and every coupling loop asks for a solver written to the protocol alone.
    """
    if getattr(problem, "discount_rate", None) is None:
        return
    step = getattr(hjb_solver, "solve_hjb_system", None)
    if step is not None and "discount_rate" in inspect.signature(step).parameters:
        return
    raise NotImplementedError(
        f"{type(hjb_solver).__name__} does not read the problem's Model(discount_rate=): it would solve the HJB "
        "equation without the term rho u. Of the library's solvers, all but HJBSemiLagrangianSolver read it. With a "
        "solver that takes a source, a coupled solve can have the term as source_term_hjb=lambda t, x, v, m: -rho * v "
        "in place of the rate. A solver of your own defines solve_hjb_system with a parameter discount_rate=None, and "
        "solves with that rate, or with its problem's where it is None (#3362)."
    )
