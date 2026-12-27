"""
A mean-field game with a common noise θ_t, which every agent sees.

    Noise:         dθ_t = μ(θ_t, t) dt + σ_θ(θ_t, t) dB_t

    HJB, given θ:  -∂u/∂t + H(x, ∇u, m, θ_t) - σ²/2 Δu = 0,          u(T, x) = g(x, θ_T)
    FP, given θ:   ∂m/∂t - div(m ∇_p H(x, ∇u, m, θ_t)) - σ²/2 Δm = 0,  m(0, x) = m_0(x)

References:
    - Carmona & Delarue (2018): Probabilistic Theory of Mean Field Games
    - Carmona, Fouque, & Sun (2015): Mean Field Games and Systemic Risk
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from mfgarchon.core.hamiltonian import HamiltonianBase
from mfgarchon.core.mfg_problem import MFGComponents, MFGProblem
from mfgarchon.core.route_inputs import INPUTS, RETIRED_NAMES, ReadBy
from mfgarchon.types.callable_protocols import (
    CONDITION_SLOTS,
    CONDITIONAL_HAMILTONIAN_SLOTS,
    CONDITIONAL_TERMINAL_SLOTS,
    bound_attribute,
    coordinate_tuple,
)
from mfgarchon.utils.validation import ValidationError, validate_field_shape

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from mfgarchon.core.stochastic.noise_processes import NoiseProcess

# The route that reads a common-noise problem's noise inputs, by module and qualified name, as the refusal compares a
# route's class and its bases; a name rather than the class, since this layer does not import `alg`
_COMMON_NOISE_SOLVER = "mfgarchon.alg.numerical.stochastic.common_noise_solver.CommonNoiseMFGSolver"

# The methods of this class `CommonNoiseMFGSolver` calls on the problem it solves, each with the input that gives what
# it computes. The inputs are the one way to give it, so every route refuses a subclass's or an instance's own by name,
# with that input as its advice.
_RETIRED_OVERRIDES: dict[str, str] = {
    "H_conditional": "Give it as conditional_hamiltonian=",
    "g_conditional": "Give it as conditional_terminal_cost=",
    "sample_noise_path": "Give it as noise_process=, an object whose sample_path(T, Nt, theta0, seed) draws the path",
    "create_conditional_problem": "Give its inputs to the constructor, from which CommonNoiseMFGSolver builds each "
    "conditional problem",
    "has_common_noise": "Give noise_process=, or build the problem without one",
}
# A terminal source of the problem's own, a method of its class or set on it, which no route reads; held where it is not
# None.
_RETIRED_TERMINAL_SOURCES = ("terminal_cost", "g")
_RETIRED_TERMINAL_ADVICE = (
    "Give it as the components' u_terminal, or as conditional_terminal_cost= where it reads the noise's final value"
)
# The terminal coupling's names: with a noise process no input takes one
_TERMINAL_COUPLING = ("declared_terminal_coupling", "terminal_energy")
_NO_TERMINAL_COUPLING_UNDER_NOISE = (
    "With a noise process, no input takes a terminal coupling: CommonNoiseMFGSolver solves each conditional problem "
    "with conditional_terminal_cost=, or the components' u_terminal, as its terminal condition. Build the problem "
    "without the noise process, or give a terminal cost in (x, theta) through conditional_terminal_cost="
)
# With a noise process, the input that gives what each kind of input in `route_inputs.INPUTS` gives the solve, where
# `CommonNoiseMFGSolver` builds the conditional problems from this problem's inputs
_UNDER_NOISE_GIVE: dict[str, str] = {
    "the Hamiltonian": "give it in conditional_hamiltonian=",
    "the coupling costs": "give it in conditional_hamiltonian=",
    "the initial density": "give it as the components' m_initial",
    "the terminal condition": "give it as conditional_terminal_cost=, or as the components' u_terminal",
    "the domain": "give it through geometry=",
    "the volatility": "give it as volatility= and volatility_kind=",
    "the choice of solver": "choose the conditional solver with CommonNoiseMFGSolver's conditional_solver_factory=",
    "the running cost": "give it in conditional_hamiltonian=",
    "the components": "give them to the constructor as components=",
}


class StochasticMFGProblem(MFGProblem):
    """
    A mean-field game with a common noise, solved by `CommonNoiseMFGSolver`.

    That solver draws paths of the noise, solves a deterministic game for each, and averages. Each game knows its
    whole path, so the mean is over perfect-foresight equilibria: in general it is not the value of the game with
    common noise, whose agents know θ up to the present only (#3202).

    With a noise process, each conditional problem has ``conditional_hamiltonian`` in place of the components'
    Hamiltonian or Lagrangian, and ``conditional_terminal_cost`` in place of their ``u_terminal``, or, where that is
    not given, the components' ``u_terminal`` as the problem was built. The components still need both, which every
    route reads without a noise process. The constructor's inputs are the one way to give the conditional problem: a
    ``terminal_cost`` or ``g`` of the problem's own, and a subclass's or an instance's own `H_conditional`,
    `g_conditional`, `sample_noise_path`, `create_conditional_problem` or `has_common_noise`, are refused by name by
    every route, as an MFGProblem's own of any input is (`route_inputs.INPUTS`); with a noise process the advice names
    the input `CommonNoiseMFGSolver` reads instead.

    Attributes:
        noise_process: The common noise θ_t
        conditional_hamiltonian: H(x, p, m, theta), or H(t, x, p, m, theta)
        conditional_terminal_cost: g(x, theta_T), or None
        theta_initial: Initial value of the noise, or None

    Example:
        >>> noise = OrnsteinUhlenbeckProcess(kappa=2.0, mu=1.0, sigma=0.4)
        >>>
        >>> def H(x, p, m, theta):  # a control cost scaled by the noise, and a cost of crowding
        ...     return 0.5 * theta * np.sum(p**2, axis=-1) - 0.1 * m
        >>>
        >>> components = MFGComponents(
        ...     hamiltonian=SeparableHamiltonian(control_cost=QuadraticControlCost(lambda_=1.0)),
        ...     m_initial=lambda x: 1.0 + 0 * x[0],
        ...     u_terminal=lambda x: x[0] ** 2,
        ... )
        >>> problem = StochasticMFGProblem(
        ...     xmin=0.0, xmax=1.0, Nx=100, T=1.0, Nt=100, volatility=0.3, components=components,
        ...     noise_process=noise, conditional_hamiltonian=H,
        ... )
    """

    # The names its constructor writes, and only there, each with its advice
    _assigned_by_the_constructor: ClassVar[dict[str, str]] = {
        "xmin": "Give it as StochasticMFGProblem(xmin=), or give the geometry as geometry=",
        "xmax": "Give it as StochasticMFGProblem(xmax=), or give the geometry as geometry=",
        "Nx": "Give it as StochasticMFGProblem(Nx=), or give the geometry as geometry=",
        "noise_process": "Give it as StochasticMFGProblem(noise_process=)",
        "conditional_hamiltonian": "Give it as StochasticMFGProblem(conditional_hamiltonian=)",
        "conditional_terminal_cost": "Give it as StochasticMFGProblem(conditional_terminal_cost=)",
        "theta_initial": "Give it as StochasticMFGProblem(theta_initial=)",
        "problem_type": "It is the class's own, 'stochastic_mfg', which StochasticMFGProblem.__init__ sets",
        "_terminal_cost_normalized": "It is the components' u_terminal as built: give it as the components' u_terminal",
    }
    # Written through `_hold`, which a type checker does not read as an assignment
    noise_process: NoiseProcess
    conditional_hamiltonian: Callable[..., Any]
    conditional_terminal_cost: Callable[..., Any]
    theta_initial: float
    problem_type: str
    _terminal_cost_normalized: Callable[..., Any] | NDArray

    def __init__(
        self,
        xmin: float | None = None,
        xmax: float | None = None,
        Nx: int | None = None,
        T: float = 1.0,
        Nt: int = 51,
        volatility: Any = 1.0,
        volatility_kind: str | None = None,
        noise_process: NoiseProcess | None = None,
        conditional_hamiltonian: Callable | None = None,
        conditional_terminal_cost: Callable | None = None,
        theta_initial: float | None = None,
        components: MFGComponents | None = None,
        **kwargs: Any,
    ) -> None:
        """
        Args:
            xmin, xmax, Nx: Spatial domain [xmin, xmax] with Nx intervals, so Nx + 1 grid points; [0, 1] with 51 where
                none is given. Refused beside ``geometry=``, which they would not reach.
            T, Nt: Time horizon [0, T] with Nt time steps
            volatility: The agents' own SDE volatility Sigma, as on MFGProblem -- not the common noise's, which
                belongs to ``noise_process``. The PDE diffusion is 1/2 Sigma Sigma^T.
            volatility_kind: How an array volatility is read, as on MFGProblem.
            noise_process: Common noise process θ_t (e.g., OrnsteinUhlenbeckProcess)
            conditional_hamiltonian: H(x, p, m, theta) or H(t, x, p, m, theta), the Hamiltonian given the noise's
                value. On a batch p is (N, d) and m is (N,), and it returns one value per point: write it to reduce
                over p's last axis, as ``np.sum(p**2, axis=-1)``.
            conditional_terminal_cost: g(x, theta_T), the terminal cost given the noise's final value. Where it is not
                given, the components' ``u_terminal`` as the problem was built.
            theta_initial: Initial value θ_0 of the noise (default: the process's own)
            components: The MFGComponents, which give the initial density, and the Hamiltonian and terminal condition
                that a route reads without a noise process
            **kwargs: Other MFGProblem parameters

        Raises:
            ValueError: If noise_process is given and conditional_hamiltonian is not
        """
        # Its own attributes, set before MFGProblem.__init__ runs, which refuses a public attribute set once it has
        # returned
        if noise_process is not None and conditional_hamiltonian is None:
            raise ValueError("If noise_process is provided, conditional_hamiltonian must also be specified")
        self._hold("noise_process", noise_process)
        self._hold("conditional_hamiltonian", conditional_hamiltonian)
        if conditional_hamiltonian is not None:  # bound at acceptance
            bound_attribute(
                self, "conditional_hamiltonian", CONDITIONAL_HAMILTONIAN_SLOTS, role="conditional_hamiltonian"
            )
        self._hold("conditional_terminal_cost", conditional_terminal_cost)
        self._hold("theta_initial", theta_initial)
        self._hold("problem_type", "stochastic_mfg")
        # The components' terminal condition as given, which `g_conditional` reads where no conditional_terminal_cost=
        # is given, as `problem.solve()` reads the terminal values built from it at construction. The problem's own copy
        # of the components holds the same object (`own_copy_for_a_problem`), and it is written here, before the build
        # marks the problem. The attribute keeps this name so that a pickled problem carries it.
        self._hold("_terminal_cost_normalized", components.u_terminal if components is not None else None)

        if "geometry" in kwargs:
            given = [f"{name}=" for name, value in (("xmin", xmin), ("xmax", xmax), ("Nx", Nx)) if value is not None]
            if given:
                raise ValueError(
                    f"StochasticMFGProblem was given {', '.join(given)} beside geometry=, and with geometry= given "
                    "they are not read: they would be dropped. Give one or the other (#3018)."
                )
            super().__init__(
                T=T,
                Nt=Nt,
                volatility=volatility,
                volatility_kind=volatility_kind,
                components=components,
                **kwargs,
            )
        else:
            from mfgarchon.geometry import TensorProductGrid
            from mfgarchon.geometry.boundary import no_flux_bc

            geometry = TensorProductGrid(
                bounds=[(0.0 if xmin is None else xmin, 1.0 if xmax is None else xmax)],
                Nx_points=[(51 if Nx is None else Nx) + 1],  # Nx intervals -> Nx + 1 grid points
                boundary_conditions=no_flux_bc(dimension=1),
            )
            super().__init__(
                geometry=geometry,
                T=T,
                Nt=Nt,
                volatility=volatility,
                volatility_kind=volatility_kind,
                components=components,
                **kwargs,
            )

    def _inputs_read_by_one_route(self) -> dict[str, ReadBy]:
        """What this problem holds now that one route reads, or none, with the advice a route that does not read it
        gives. Read when a route is built, so an input carried through pickling is the one declared.

        - Its noise inputs are read by `CommonNoiseMFGSolver` alone, and only with a noise process, in the components=
          form, off a network: without a noise process that solver refuses the problem; it builds its conditional
          problems from the components, not from a model, domain and conditions; and on a network the network solvers
          refuse the Hamiltonian of each conditional problem it builds.
        - A ``terminal_cost`` or ``g`` of the problem's own, and its own `H_conditional`, `g_conditional`,
          `sample_noise_path`, `create_conditional_problem` or `has_common_noise`, are read by no route: they are
          retired, and the constructor's inputs are the one way to give what they gave.
        - What an MFGProblem declares: its own of each input, and boundary conditions set after construction. With a
          noise process, the advice for its own of an input names the input `CommonNoiseMFGSolver` reads, since it
          solves each conditional problem as an MFGProblem built from this problem's inputs.
        """
        noisy = self.noise_process is not None
        if self.is_network:
            reads = ReadBy(
                None,
                "Build it without them: on a network, the conditional problems CommonNoiseMFGSolver builds are refused, "
                "since their Hamiltonian is not a NetworkHamiltonian",
            )
        elif self._v1_model is not None:
            reads = ReadBy(
                None,
                "Build it in the components= form with noise_process= and conditional_hamiltonian=, and solve it with "
                "CommonNoiseMFGSolver, which builds its conditional problems from the components and not from a model, "
                "domain and conditions; or build it without them",
            )
        elif noisy:
            reads = ReadBy(_COMMON_NOISE_SOLVER, "Solve it with CommonNoiseMFGSolver")
        else:
            reads = ReadBy(
                None,
                "Build it with noise_process= and conditional_hamiltonian= and solve it with CommonNoiseMFGSolver, or "
                "build it without them",
            )
        held = {
            "noise_process=": self.noise_process,
            "conditional_hamiltonian=": self.conditional_hamiltonian,
            "conditional_terminal_cost=": self.conditional_terminal_cost,
            "theta_initial=": self.theta_initial,
        }
        declared = {name: reads for name, value in held.items() if value is not None}
        for name in _RETIRED_TERMINAL_SOURCES:
            if getattr(self, name, None) is not None:
                declared[f"its own {name}"] = ReadBy(None, _RETIRED_TERMINAL_ADVICE, outside_the_constructor=True)
        for name, advice in _RETIRED_OVERRIDES.items():
            if self._holds_its_own(name):
                declared[f"its own {name}"] = ReadBy(None, advice, outside_the_constructor=True)
        for held_name, read_by in super()._inputs_read_by_one_route().items():
            declared.setdefault(held_name, read_by)
        if noisy:
            for name, gives in {**INPUTS, **RETIRED_NAMES}.items():
                if f"its own {name}" not in declared or name in _RETIRED_OVERRIDES or name in _RETIRED_TERMINAL_SOURCES:
                    continue
                if name in _TERMINAL_COUPLING:
                    advice = _NO_TERMINAL_COUPLING_UNDER_NOISE
                elif gives in _UNDER_NOISE_GIVE:
                    advice = (
                        "With a noise process, CommonNoiseMFGSolver solves each conditional problem as an MFGProblem "
                        f"built from this problem's inputs, and reads no override of what gives {gives}: "
                        f"{_UNDER_NOISE_GIVE[gives]}"
                    )
                else:
                    continue
                declared[f"its own {name}"] = ReadBy(None, advice, outside_the_constructor=True)
        return declared

    def has_common_noise(self) -> bool:
        """
        Whether the problem has a noise process.
        """
        return self.noise_process is not None

    def sample_noise_path(self, seed: int | None = None) -> np.ndarray:
        """
        Draw a path of the common noise on the problem's time grid.

        Args:
            seed: Seed of the draw

        Returns:
            Array of shape (Nt+1,) with noise values θ_0, ..., θ_T

        Raises:
            ValueError: If no noise process is defined
        """
        if self.noise_process is None:
            raise ValueError("Cannot sample noise path: noise_process is None")

        return self.noise_process.sample_path(
            T=self.T,
            Nt=self.Nt,
            theta0=self.theta_initial,
            seed=seed,
        )

    def H_conditional(
        self,
        t: float,
        x: tuple[Any, ...],
        p: float | np.ndarray,
        m: float | np.ndarray,
        theta: float | np.ndarray,
    ) -> float | np.ndarray:
        """
        The conditional Hamiltonian H(t, x, p, m, θ).

        Args:
            t: Current time
            x: Position, a coordinate tuple
            p: Momentum (∇u)
            m: Density value
            theta: Current noise value θ_t

        Raises:
            ValueError: If conditional_hamiltonian not defined
        """
        if self.conditional_hamiltonian is None:
            raise ValueError("Conditional Hamiltonian not defined for this problem")

        # Through its binding: a callable that declares no time is not passed one
        bound = bound_attribute(
            self, "conditional_hamiltonian", CONDITIONAL_HAMILTONIAN_SLOTS, role="conditional_hamiltonian"
        )
        return bound(x=x, p=p, m=m, theta=theta, t=t)

    def g_conditional(self, x: tuple[Any, ...], theta_T: float | np.ndarray) -> float | np.ndarray:
        """
        The terminal cost g(x, θ_T): conditional_terminal_cost, or the components' u_terminal where that is not given.

        Args:
            x: Position, a coordinate tuple
            theta_T: The noise's final value
        """
        x = coordinate_tuple(x, self.dimension)  # a point or a batch a caller passes as it holds it, or a tuple
        if self.conditional_terminal_cost is not None:
            bound = bound_attribute(
                self, "conditional_terminal_cost", CONDITIONAL_TERMINAL_SLOTS, role="conditional_terminal_cost"
            )
            return bound(x=x, theta=theta_T)
        if self._terminal_cost_normalized is None:
            return 0.0
        bound = bound_attribute(self, "_terminal_cost_normalized", CONDITION_SLOTS, role="u_terminal")
        return bound(x=x, t=self.T)

    def create_conditional_problem(self, noise_path: np.ndarray) -> MFGProblem:
        """
        The deterministic problem whose Hamiltonian and terminal cost read θ from one path of the noise.

        Its agents know the whole path, so its value function depends on the noise after t. The mean of such solutions
        over paths is over perfect-foresight equilibria, in general not the value of the game with common noise
        (#3202).

        Args:
            noise_path: Array of shape (Nt+1,), one value per time level; another length is refused

        Returns:
            An MFGProblem

        Example:
            >>> noise_path = problem.sample_noise_path(seed=42)
            >>> conditional_problem = problem.create_conditional_problem(noise_path)
            >>> result = conditional_problem.solve()
        """
        # Refused here rather than at the rebuild below, whose guard would name a private class: a state penalty is
        # composed into a SeparableHamiltonian's potential, and each conditional problem's Hamiltonian is the user's
        # conditional_hamiltonian, which has none.
        if self.state_penalty is not None:
            raise NotImplementedError(
                "This common-noise problem declares state_penalty, which its conditional problems cannot carry: each "
                "one solves with conditional_hamiltonian, frozen along the noise path, and that has no potential to "
                "compose the penalty into (#2700). Fold the penalty into conditional_hamiltonian as the potential it "
                "is -- H subtracts a potential, H = H_control - V - f (docs/user/CONVENTIONS.md section 2) -- by "
                "returning H(x, p, m, theta) - state_penalty_scale * state_penalty(x), and construct the problem "
                "without state_penalty."
            )

        # theta is read from the path here, so the conditional problem is an ordinary deterministic one to every solver
        path = np.asarray(noise_path, dtype=float)
        levels = validate_field_shape(path, (), "noise_path", n_time_levels=self.Nt + 1)
        if not levels.is_valid:
            raise ValidationError(levels)

        class _FrozenNoiseHamiltonian(HamiltonianBase):
            """H(t, x, p, m) with theta read from one path of the noise, at the time level nearest t."""

            def __init__(self, problem: StochasticMFGProblem, realisation: np.ndarray) -> None:
                super().__init__()
                self._problem = problem
                self._path = realisation

            def _theta(self, t: float) -> float:
                idx = round(t / self._problem.dt)
                return float(self._path[min(max(idx, 0), len(self._path) - 1)])

            def __call__(self, t, x, p, m):
                value = self._problem.H_conditional(x=x, p=p, m=m, theta=self._theta(t), t=t)
                # At one point the result is a scalar, and a user's H that broadcasts returns shape (1,) there. On a
                # batch, x and p are (N, d) and m is (N,), and a pointwise `0.5*p**2 + theta*m` broadcasts to (N, N), so
                # the size is checked: one value per point. The problem's own check compares the batch with its point
                # reads, and refuses such an H before a solve.
                array = np.asarray(value)
                if array.size == 1:
                    return array.item()
                expected = np.shape(m)[0] if np.ndim(m) >= 1 else np.shape(x)[0] if np.ndim(x) >= 1 else 1
                if array.size != expected:
                    raise ValueError(
                        f"conditional_hamiltonian returned {array.size} values for a batch of "
                        f"{expected} points (shape {array.shape}). A pointwise H such as "
                        f"`0.5*p**2 + theta*m` broadcasts (N,1) against (N,) to (N,N) when the "
                        f"caller passes x, p as (N, d) and m as (N,). Write it to reduce over the "
                        f"control axis -- e.g. `0.5*np.sum(p**2, axis=-1) + theta*m` -- or accept "
                        f"only point evaluations. (#2197: this used to pass through untouched, and "
                        f"HamiltonianBase.dm then returned N^2 values with no error.)"
                    )
                return value

            def is_smooth(self) -> bool:
                # Not known: `conditional_hamiltonian` is the user's
                return False

        def conditional_g(x):
            """The terminal cost at the noise's final value."""
            return self.g_conditional(x, path[-1])

        component_kwargs: dict[str, Any] = {
            "hamiltonian": _FrozenNoiseHamiltonian(self, path),
            "u_terminal": conditional_g,
            "description": "Conditional MFG with noise path (seed dependent)",
            "problem_type": "conditional_mfg",
        }
        # The conditional problem is this problem with its Hamiltonian and terminal cost frozen at the path, so it is
        # rebuilt from everything this problem was given, through the one owner of a rebuild, and `replace` carries
        # every MFGComponents field. The Lagrangian is cleared, because the frozen Hamiltonian replaces the one it
        # described.
        conditional_components = dataclasses.replace(
            self.components,
            lagrangian=None,
            parameters=dict(self.components.parameters),
            **component_kwargs,
        )
        # The three inputs `problem.solve()` reads where the problem holds them, read here where the problem holds them
        # now: `_rebuilt` replays them as given at construction.
        return self._rebuilt(
            components=conditional_components,
            source_term_hjb=self.source_term_hjb,
            source_term_fp=self.source_term_fp,
            nonlocal_operator=self.nonlocal_operator,
        )

    def __repr__(self) -> str:
        """The domain, the time grid, the volatility and the noise."""
        noise_info = "None" if self.noise_process is None else str(self.noise_process)
        b = self.geometry.get_bounds()
        return (
            f"StochasticMFGProblem(\n"
            f"  domain=[{b[0][0]}, {b[1][0]}], Nx={self.geometry.num_spatial_points - 1},\n"
            f"  time=[0, {self.T}], Nt={self.Nt},\n"
            f"  volatility={self.volatility!r},\n"
            f"  noise_process={noise_info}\n"
            f")"
        )
