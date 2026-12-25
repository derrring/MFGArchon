"""Which route reads which of a problem's inputs (#3018).

A problem declares the inputs it holds that only one route reads, or that no route reads as it stands
(`MFGProblem._inputs_read_by_one_route`), from its state when a route is built, each with the advice a route that does
not read it gives. Every route reads that declaration at its entry through `refuse_what_this_route_does_not_read`, so an
input that would be dropped is refused by name, naming the route that reads it, before anything is solved.
"""

from __future__ import annotations

from typing import Any, NamedTuple


class ReadBy(NamedTuple):
    """Which route reads one input a problem holds (#3018): ``route``, the module and qualified name of the class of the
    one route that reads it, or None where no route #3018 ran reads it as the problem stands; and ``advice``, what a
    route that does not read it tells the user to do. ``not_read_by``, where given, names the routes that do not read
    an input every other route reads (the allowance below), and ``route`` is then None. ``outside_the_constructor``
    marks an input the problem holds that its constructor was not given, an override of its own or a value set after
    construction, which every route refuses (#3018 stage 2), and ``route`` is then None."""

    route: str | None
    advice: str
    not_read_by: frozenset[str] | None = None
    outside_the_constructor: bool = False


# The routes that do not read a problem's `components.boundary_conditions` set after construction (#3018 stage 2, the
# approver's ruling of 2026-11-30 on line 51): of the routes #3018's census ran, the network solvers (7270339907, part
# C). In the model/domain/conditions form, a domain that holds no boundary conditions is given none by Model or
# Conditions (#2684), so setting them on the components after construction is allowed, and read by the other routes,
# until #2684 and the "BC data in Conditions" plan give them an input; these routes refuse it, and so do `with_model`,
# `with_domain`, `with_conditions` and `solve(Nt=)`, since their rebuild drops it.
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


# Each public name of an MFGProblem that gives a solve what it computes, an input, with the kind of what it gives (#3018
# stage 2, the user's ruling Q-2 of 2026-11-30). A subclass's or an instance's own of an input is retired: every route
# refuses it by name, with its kind's advice in `INPUT_ADVICE` (Q-1). The names are drawn at 6d7ac116 (#3018,
# 7270339907 and 7271433459): each public name a class of MFGProblem's MRO defines and each name route code reads off a
# problem by getattr, run on each route in both construction forms; the names a route uses, the per-point methods, a
# subclass's `running_cost`, and the hooks `CommonNoiseMFGSolver` calls on a plain MFGProblem. Drawn again at the head
# that deletes `mfgarchon.meta`, which held the only getattr read of `hamiltonian`: no route reads it, and it is a
# retired name now (the approver's ruling, #1919 7346783248).
INPUTS: dict[str, str] = {
    "H": "the Hamiltonian",
    "hamiltonian_class": "the Hamiltonian",
    "lagrangian_class": "the Hamiltonian",
    "dH_dp": "the Hamiltonian",
    "dH_dm": "the Hamiltonian",
    "get_hjb_residual_m_coupling_term": "the Hamiltonian",
    "get_hjb_hamiltonian_jacobian_contrib": "the Hamiltonian",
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
    "validate_solver_type": "the choice of solver",
    "has_common_noise": "the common noise",
    "sample_noise_path": "the common noise",
    "create_conditional_problem": "the common noise",
}

# For each kind of input, the input that gives it, as a refusal of a subclass's or an instance's own advises (#3018).
INPUT_ADVICE: dict[str, str] = {
    "the Hamiltonian": "give it in Model(hamiltonian=) in the model/domain/conditions form, or in the components' "
    "hamiltonian or lagrangian",
    "the coupling costs": "give it as Model(coupling_cost=) or Model(terminal_coupling=)",
    "the initial density": "give it as Conditions(m_initial=), or as the components' m_initial",
    "the terminal condition": "give it as Conditions(u_terminal=), or as the components' u_terminal",
    "the domain": "give it through domain= or geometry=, with its boundary conditions",
    "the volatility": "give it as Model(volatility=, volatility_kind=), or as volatility= and volatility_kind=",
    "the choice of solver": "choose the solver with problem.solve(scheme=), or with hjb_solver= and fp_solver=",
    "the common noise": "build a StochasticMFGProblem with noise_process= and conditional_hamiltonian=, and solve it "
    "with CommonNoiseMFGSolver",
    "the running cost": "give it in the Hamiltonian, as its potential= for a cost in (t, x) or its coupling= for one in "
    "m, in Model(hamiltonian=) or the components' hamiltonian",
    "the components": "give them to the constructor: components= in the components= form, or model=, domain= and "
    "conditions=",
}

# The advice for one name of a kind where the kind's does not reach it: the boundary conditions, which an implicit
# domain or a point cloud does not take (#3018 stage 2, review 1's M1)
ADVICE_BY_NAME: dict[str, str] = {
    "get_boundary_conditions": "give the boundary conditions on a domain that takes them, as "
    "TensorProductGrid(boundary_conditions=) or a mesh's boundary_conditions, or as the components' boundary_conditions "
    "in the components= form; on an implicit domain or a point cloud in the model/domain/conditions form, set the "
    "components' boundary_conditions after construction, which #2684 and the 'BC data in Conditions' plan retire",
}

# The names a library subclass of MFGProblem defined, or the library taught a problem to define, at 6d7ac116, and that
# no route reads, each with the kind of what it gave (#3018 stage 2, amendment line 55, the approver's ruling of
# 2026-11-30). A problem's own of one that is not None, a subclass's or an instance's, is retired: every route refuses
# it by name, with its kind's advice. No class of the library defines one. `hamiltonian` joined it from `INPUTS` when
# `mfgarchon.meta` was deleted (the approver's ruling, #1919 7346783248), so one that is None is not refused.
RETIRED_NAMES: dict[str, str] = {
    "terminal_cost": "the terminal condition",  # MFGProblemProtocol, the two benchmarks and the HJB solver guide
    "hamiltonian": "the Hamiltonian",  # MFGProblemProtocol
    "g": "the terminal condition",  # the CLI's sample problem
    "rho0": "the initial density",  # the CLI's sample problem
    "initial_density": "the initial density",  # MFGProblemProtocol, the two benchmarks and the HJB solver guide
    "f": "the running cost",  # the CLI's sample problem
    "sigma": "the volatility",  # the CLI's sample problem
    "setup_components": "the components",  # the two benchmarks and the HJB solver guide
    "Dx": "the domain",  # HJB-WENO's 1-D step bound, its only reader, until #3174
}

# Each public name of an MFGProblem that is not an input: an accessor, whose override is the user's own and no route
# reads (#3018 stage 2, Q-2). `solve` is the route itself (the approver's ruling 2, #3018 7266092263). `xmin`, `xmax`
# and `periodic` left it when `mfgarchon.meta` was deleted, which held the only getattr read of each (the approver's
# ruling, #1919 7346783248).
ACCESSORS: frozenset[str] = frozenset(
    {
        "get_problem_info", "get_solver_info", "get_computational_cost_estimate", "has_state_dependent_coefficients",
        "is_cartesian", "is_implicit", "Nt_points", "Nx", "x_min", "x_max", "y_min",
        "y_max", "z_min", "z_max", "with_model", "with_domain", "with_conditions", "solve",
    }
)  # fmt: skip


def _reads(read_by: ReadBy, reads_as: set[str]) -> bool:
    """Whether a route that reads as ``reads_as`` (its class and its bases, or its name) reads the input ``read_by``
    describes."""
    if read_by.not_read_by is not None:
        return not read_by.not_read_by & reads_as
    return read_by.route in reads_as


def _readers(read_by: ReadBy) -> str:
    """Which routes read the input ``read_by`` describes, as a refusal names them."""
    if read_by.not_read_by is not None:
        names = ", ".join(sorted(name.rpartition(".")[2] for name in read_by.not_read_by))
        return f"read by the routes #3018 ran but {names}"
    if read_by.route:
        return f"read by {read_by.route.rpartition('.')[2]}"
    return "no route #3018 ran reads it"


def advice_for(declared: dict[str, ReadBy]) -> str:
    """The advice for the inputs ``declared`` lists, each input's own, each distinct advice once and in order (#3018):
    what a refusal of them tells the user to do."""
    return "; ".join(dict.fromkeys(read_by.advice for read_by in declared.values()))


def refuse_what_this_route_does_not_read(problem: Any, route: str | type) -> None:
    """Refuse by name each input ``problem`` holds that ``route`` does not read (#3018).

    ``route`` is the route's class, or the name of a route that is not a class, ``"problem.solve()"``. A class reads an
    input declared read by it or by one of its bases, compared by module and qualified name, so a subclass of the
    reading route reads what it reads, and a class that only shares the reading route's name does not. The problem's
    declaration is read now, so an input carried through pickling, or line 51's late boundary conditions, is seen. An
    object that is not an `MFGProblem`, such as a test's stand-in, declares nothing.
    """
    from mfgarchon.core.mfg_problem import MFGProblem  # mfg_problem imports this module

    if not isinstance(problem, MFGProblem):
        return
    if isinstance(route, type):
        name, reads_as = route.__name__, {f"{cls.__module__}.{cls.__qualname__}" for cls in route.__mro__}
    else:
        name, reads_as = route, {route}
    unread = {
        held: read_by for held, read_by in problem._inputs_read_by_one_route().items() if not _reads(read_by, reads_as)
    }
    if not unread:
        return
    holder = type(problem).__name__
    outside = {held: read_by for held, read_by in unread.items() if read_by.outside_the_constructor}
    dropped = {held: read_by for held, read_by in unread.items() if not read_by.outside_the_constructor}
    said = []
    if dropped:
        named = ", ".join(f"{held} ({_readers(read_by)})" for held, read_by in dropped.items())
        said.append(
            f"{name} does not read {named}, which this {holder} holds: each would be dropped from the solve. "
            f"{advice_for(dropped)}"
        )
    if outside:
        said.append(
            f"{name} refuses {', '.join(outside)}, which this {holder} holds: a problem's inputs are given to its "
            f"constructor. {advice_for(outside)}"
        )
    raise NotImplementedError(f"{'. '.join(said)} (#3018).")
