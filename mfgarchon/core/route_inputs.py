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
    route that does not read it tells the user to do."""

    route: str | None
    advice: str


# Each name an MFGProblem route reads off the problem it solves, with what it gives the solve (#3018). Drawn at 8e355244
# (#3018, 7266038817, parts H2 and H3): each public name a class of MFGProblem's MRO defines, and each name route code
# reads off a problem by getattr, overridden in a subclass to raise once the problem is built, and reached by one of
# problem.solve(), scheme=SL_LINEAR, scheme=FVM_UPWIND, GFDM with FP-FDM, or WENO with FP-FDM. `solve` is the route
# itself. A subclass's override of one of these is read where an MFGProblem's would be; with a noise process, a
# StochasticMFGProblem declares it read by no route, since CommonNoiseMFGSolver reaches none of them on it.
READ_OFF_A_PROBLEM: dict[str, str] = {
    "H": "the Hamiltonian",
    "hamiltonian_class": "the Hamiltonian",
    "lagrangian_class": "the Hamiltonian",
    "declared_coupling_cost": "the Hamiltonian",
    "get_m_initial": "the initial density",
    "get_u_terminal": "the terminal condition",
    "terminal_value": "the terminal condition",
    "get_boundary_conditions": "the domain",
    "spatial_measure": "the domain",
    "domain_type": "the domain",
    "is_network": "the domain",
    "Dx": "the domain",
    "get_diffusion_coefficient_field": "the volatility",
    "volatility": "the volatility",
    "volatility_kind": "the volatility",
    "nu": "the volatility",
    "validate_solver_type": "the choice of solver",
}


def advice_for(declared: dict[str, ReadBy]) -> str:
    """The advice for the inputs ``declared`` lists, each input's own, each distinct advice once and in order (#3018):
    what a refusal of them tells the user to do."""
    return "; ".join(dict.fromkeys(read_by.advice for read_by in declared.values()))


def refuse_what_this_route_does_not_read(problem: Any, route: str | type) -> None:
    """Refuse by name each input ``problem`` holds that ``route`` does not read (#3018).

    ``route`` is the route's class, or the name of a route that is not a class, ``"problem.solve()"``. A class reads an
    input declared read by it or by one of its bases, compared by module and qualified name, so a subclass of the
    reading route, and the class `meta.create_optimized_solver` builds from it, read what it reads, and a class that only
    shares the reading route's name does not. The problem's declaration is read now, so an input
    set after the problem was built, or carried through pickling, is seen. An object that is not an `MFGProblem`, such
    as a test's stand-in, declares nothing.
    """
    from mfgarchon.core.mfg_problem import MFGProblem  # mfg_problem imports this module

    if not isinstance(problem, MFGProblem):
        return
    if isinstance(route, type):
        name, reads_as = route.__name__, {f"{cls.__module__}.{cls.__qualname__}" for cls in route.__mro__}
    else:
        name, reads_as = route, {route}
    unread = {
        held: read_by for held, read_by in problem._inputs_read_by_one_route().items() if read_by.route not in reads_as
    }
    if not unread:
        return
    named = ", ".join(
        f"{held} (read by {read_by.route.rpartition('.')[2]})"
        if read_by.route
        else f"{held} (no route #3018 ran reads it)"
        for held, read_by in unread.items()
    )
    raise NotImplementedError(
        f"{name} does not read {named}, which this {type(problem).__name__} holds: each would be dropped from the "
        f"solve. {advice_for(unread)} (#3018)."
    )
