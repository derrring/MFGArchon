"""
Stochastic MFG problem definitions.

This module extends the base MFG problem class to support stochastic formulations
with common noise processes and conditional dynamics.

Mathematical Background:
    Stochastic MFG with common noise involves:

    HJB Equation (Conditional on noise θ_t):
        ∂u/∂t + H(x, ∇u, m^θ, θ_t) + σ²/2 Δu = 0
        u(T, x, θ_T) = g(x, θ_T)

    Fokker-Planck Equation (Conditional):
        ∂m^θ/∂t - div(m^θ ∇_p H(x, ∇u, m^θ, θ)) - σ²/2 Δm^θ = 0
        m^θ(0, x) = m_0(x)

    Common Noise Process:
        dθ_t = μ(θ_t, t) dt + σ_θ(θ_t, t) dB_t
        θ_0 given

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
# route's class and its bases (#3018); a name rather than the class, since this layer does not import `alg` (#2938)
_COMMON_NOISE_SOLVER = "mfgarchon.alg.numerical.stochastic.common_noise_solver.CommonNoiseMFGSolver"

# The methods of this class `CommonNoiseMFGSolver` calls on the problem it solves (#3018, 7266038817, part H), each with
# the input that gives what it computes. A subclass's or an instance's own is retired: the inputs are the one way to
# give it, and every route refuses one by name, with that input as its advice (#3018).
_RETIRED_OVERRIDES: dict[str, str] = {
    "H_conditional": "Give it as conditional_hamiltonian=",
    "g_conditional": "Give it as conditional_terminal_cost=",
    "sample_noise_path": "Give it as noise_process=, an object whose sample_path(T, Nt, theta0, seed) draws the path",
    "create_conditional_problem": "Give its inputs to the constructor, from which CommonNoiseMFGSolver builds each "
    "conditional problem",
    "has_common_noise": "Give noise_process=, or build the problem without one",
}
# A terminal source of the problem's own, a method of its class or set on it, which `g_conditional` read before #3018
# retired it; held where it is not None.
_RETIRED_TERMINAL_SOURCES = ("terminal_cost", "g")
_RETIRED_TERMINAL_ADVICE = (
    "Give it as the components' u_terminal, or as conditional_terminal_cost= where it reads the noise's final value"
)
# The terminal coupling's names: with a noise process no input takes one (#3018 stage 2, review 1's B3)
_TERMINAL_COUPLING = ("declared_terminal_coupling", "terminal_energy")
_NO_TERMINAL_COUPLING_UNDER_NOISE = (
    "With a noise process, no input takes a terminal coupling: CommonNoiseMFGSolver solves each conditional problem "
    "with conditional_terminal_cost=, or the components' u_terminal, as its terminal condition. Build the problem "
    "without the noise process, or give a terminal cost in (x, theta) through conditional_terminal_cost="
)
# With a noise process, the input that gives what each kind of input in `route_inputs.INPUTS` gives the solve, where
# `CommonNoiseMFGSolver` builds the conditional problems from this problem's inputs (#3018)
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
    Stochastic MFG problem with common noise process.

    Extends the base MFG problem to support:
    - Common noise process θ_t affecting all agents
    - Conditional Hamiltonians H(x, p, m^θ, θ)
    - Noise-dependent terminal conditions g(x, θ_T)
    - Stochastic coupling terms

    The problem is solved by:
    1. Sampling K paths of the common noise process θ_t
    2. Solving conditional MFG for each noise realization
    3. Aggregating solutions via Monte Carlo averaging

    With a noise process, `CommonNoiseMFGSolver` solves each conditional problem with ``conditional_hamiltonian`` in
    place of the components' Hamiltonian or Lagrangian, and with ``conditional_terminal_cost`` in place of their
    ``u_terminal``, or, where that is not given, with the components' ``u_terminal`` as the problem was built (#3018).
    The components still need both, which every route reads without a noise process. The constructor's inputs are the
    one way to give the conditional problem: a ``terminal_cost`` or ``g`` of the problem's own, and a subclass's or an
    instance's own `H_conditional`, `g_conditional`, `sample_noise_path`, `create_conditional_problem` or
    `has_common_noise`, are refused by name by every route, as an MFGProblem's own of any input is
    (`route_inputs.INPUTS`); with a noise process the advice names the input `CommonNoiseMFGSolver` reads instead.

    Attributes:
        noise_process: Common noise process θ_t
        conditional_hamiltonian: H(x, p, m, θ) depending on noise
        noise_coupling: Additional coupling through noise
        theta_initial: Initial value of noise process

    Example:
        >>> from mfgarchon.core.stochastic import (
        ...     StochasticMFGProblem,
        ...     OrnsteinUhlenbeckProcess
        ... )
        >>>
        >>> # Define common noise (market volatility)
        >>> vix_process = OrnsteinUhlenbeckProcess(
        ...     kappa=2.0, mu=20.0, sigma=8.0
        ... )
        >>>
        >>> # Define conditional Hamiltonian
        >>> def market_hamiltonian(x, p, m, theta):
        ...     # Control cost adjusted by market volatility
        ...     risk_premium = 0.5 * (theta / 20.0) * p**2
        ...     congestion = 0.1 * m
        ...     return risk_premium + congestion
        >>>
        >>> # Create stochastic MFG problem
        >>> problem = StochasticMFGProblem(
        ...     xmin=0.0, xmax=10.0, Nx=100,
        ...     T=1.0, Nt=100,
        ...     noise_process=vix_process,
        ...     conditional_hamiltonian=market_hamiltonian,
        ... )
    """

    # The names its constructor writes, and only there, each with its advice (#3018 stage 2, line 66)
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
    # Written through `_hold`, which a type checker does not read as an assignment: each declared with the type it was
    # inferred to have at 6d7ac116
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
        Initialize stochastic MFG problem.

        Args:
            xmin, xmax, Nx: Spatial domain [xmin, xmax] with Nx intervals, so Nx + 1 grid points; [0, 1] with 51
                where none is given. Refused beside ``geometry=``, which they would not reach (#3018).
            T, Nt: Time horizon [0, T] with Nt time steps
            volatility: The agents' own SDE volatility Sigma, as on MFGProblem -- not the common
                noise's, which belongs to ``noise_process``. The PDE diffusion is 1/2 Sigma Sigma^T.
            volatility_kind: How an array volatility is read, as on MFGProblem.
            noise_process: Common noise process θ_t (e.g., OrnsteinUhlenbeck)
            conditional_hamiltonian: H(x, p, m, theta) - Hamiltonian depending on noise. With a noise process,
                `CommonNoiseMFGSolver` solves with it in place of the components' Hamiltonian or Lagrangian (#3018).
            conditional_terminal_cost: g(x, theta_T) - Terminal cost depending on final noise. With a noise process,
                `CommonNoiseMFGSolver` solves with it in place of the components' ``u_terminal``, and where it is not
                given, with that ``u_terminal`` as the problem was built (#3018).
            theta_initial: Initial value θ_0 of noise process (default: process-dependent)
            components: Optional MFGComponents for additional customization
            **kwargs: Additional problem parameters

        Raises:
            ValueError: If noise_process provided but conditional_hamiltonian is None
        """
        # Its own attributes, set before MFGProblem.__init__ runs, which refuses a public attribute set once it has
        # returned (#3018 stage 2, line 61)
        if noise_process is not None and conditional_hamiltonian is None:
            raise ValueError("If noise_process is provided, conditional_hamiltonian must also be specified")
        self._hold("noise_process", noise_process)
        self._hold("conditional_hamiltonian", conditional_hamiltonian)
        if conditional_hamiltonian is not None:  # bound at acceptance (#2375 ruling 8)
            bound_attribute(
                self, "conditional_hamiltonian", CONDITIONAL_HAMILTONIAN_SLOTS, role="conditional_hamiltonian"
            )
        self._hold("conditional_terminal_cost", conditional_terminal_cost)
        self._hold("theta_initial", theta_initial)
        self._hold("problem_type", "stochastic_mfg")
        # The components' terminal condition as given, which `g_conditional` reads where no conditional_terminal_cost= is
        # given, as `problem.solve()` reads the terminal values built from it at construction (#3018). The problem's own
        # copy of the components holds the same object (`own_copy_for_a_problem`), and it is written here, before the
        # build marks the problem (#3092). The attribute keeps the name it had before #3018, so a problem pickled then
        # carries it.
        self._hold("_terminal_cost_normalized", components.u_terminal if components is not None else None)

        # Initialize base MFG problem.
        # Issue #1363: MFGProblem no longer accepts legacy xmin/xmax/Nx kwargs;
        # translate this subclass's 1D domain spec to the geometry-first API.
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
        gives (#3018). Read when a route is built, so an input carried through pickling is the one declared.

        - Its noise inputs are read by `CommonNoiseMFGSolver` alone, and only with a noise process, in the components=
          form, off a network: without a noise process that solver refuses the problem; it builds its conditional
          problems from the components, not from a model, domain and conditions; and on a network the network solvers
          refuse the Hamiltonian of each conditional problem it builds.
        - A ``terminal_cost`` or ``g`` of the problem's own, and its own `H_conditional`, `g_conditional`,
          `sample_noise_path`, `create_conditional_problem` or `has_common_noise`, are read by no route: they are
          retired, and the constructor's inputs are the one way to give what they gave.
        - What an MFGProblem declares (#3018 stage 2): its own of each input, and line 51's late boundary conditions. With
          a noise process, the advice for its own of an input names the input `CommonNoiseMFGSolver` reads, since it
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
        Check if problem has common noise component.

        Returns:
            True if noise process is defined, False otherwise
        """
        return self.noise_process is not None

    def sample_noise_path(self, seed: int | None = None) -> np.ndarray:
        """
        Sample a path of the common noise process.

        Args:
            seed: Random seed for reproducibility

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
        Evaluate conditional Hamiltonian H(t, x, p, m, θ) (#2375 ruling 8: θ is a further
        parameter, after the measure).

        Args:
            t: Current time
            x: Position, a coordinate tuple
            p: Momentum (∇u)
            m: Density value
            theta: Current noise value θ_t

        Returns:
            Hamiltonian value H(t, x, p, m, θ)

        Raises:
            ValueError: If conditional_hamiltonian not defined
        """
        if self.conditional_hamiltonian is None:
            raise ValueError("Conditional Hamiltonian not defined for this problem")

        # Through its binding: a callable that declares no time is not passed one (#2375 ruling 8)
        bound = bound_attribute(
            self, "conditional_hamiltonian", CONDITIONAL_HAMILTONIAN_SLOTS, role="conditional_hamiltonian"
        )
        return bound(x=x, p=p, m=m, theta=theta, t=t)

    def g_conditional(self, x: tuple[Any, ...], theta_T: float | np.ndarray) -> float | np.ndarray:
        """
        Evaluate conditional terminal cost g(x, θ_T).

        Args:
            x: Position, a coordinate tuple
            theta_T: Terminal noise value

        Returns:
            Terminal cost value g(x, θ_T)
        """
        x = coordinate_tuple(x, self.dimension)  # a point or a batch a caller passes as it holds it, or a tuple
        # In place of the components' terminal condition where it is given (#3018)
        if self.conditional_terminal_cost is not None:
            bound = bound_attribute(
                self, "conditional_terminal_cost", CONDITIONAL_TERMINAL_SLOTS, role="conditional_terminal_cost"
            )
            return bound(x=x, theta=theta_T)
        # Else the components' terminal condition as the problem was built.
        #
        # #2197 review: `terminal_cost` and `g` were the WHOLE chain, and `MFGProblem` defines
        # NEITHER -- measured, `hasattr` is False for both -- so this was unconditionally None and
        # every conditional solve fell through `g_conditional` to a literal 0.0. The parent's
        # terminal condition was silently discarded: end-to-end, `u_mean` was bit-identical for
        # `u_terminal = 0.5x^2` and for no terminal cost at all (0.000e+00), against an `m_initial`
        # control on the same surface that moves it by 1.988e-03. That is the failure this whole
        # class of bug is named for -- a broken fallback reaching for an attribute nobody defines,
        # which reads as a deliberate default.
        #
        # `components.u_terminal` is where a terminal condition actually lives on this hierarchy,
        # and it is the same place `create_conditional_problem` already reads `m_initial` from.
        if self._terminal_cost_normalized is None:
            # No terminal cost defined - use zero
            return 0.0
        bound = bound_attribute(self, "_terminal_cost_normalized", CONDITION_SLOTS, role="u_terminal")
        return bound(x=x, t=self.T)

    def create_conditional_problem(self, noise_path: np.ndarray) -> MFGProblem:
        """
        Create conditional MFG problem for given noise realization.

        Given a sample path θ_0, ..., θ_T of the noise process,
        create a deterministic MFG problem with noise-dependent coefficients.

        Args:
            noise_path: Array of shape (Nt+1,) with noise realization; another length is refused

        Returns:
            Deterministic MFGProblem with frozen noise path

        Example:
            >>> problem = StochasticMFGProblem(...)
            >>> noise_path = problem.sample_noise_path(seed=42)
            >>> conditional_problem = problem.create_conditional_problem(noise_path)
            >>> # Now solve conditional_problem as standard MFG
        """
        # Refused here rather than at the rebuild below, whose guard would name a private class: a state penalty is
        # composed into a SeparableHamiltonian's potential, and each conditional problem's Hamiltonian is the user's
        # conditional_hamiltonian, which has none (#2700). Before #2666 the penalty was dropped instead.
        if self.state_penalty is not None:
            raise NotImplementedError(
                "This common-noise problem declares state_penalty, which its conditional problems cannot carry: each "
                "one solves with conditional_hamiltonian, frozen along the noise path, and that has no potential to "
                "compose the penalty into (#2700). Fold the penalty into conditional_hamiltonian as the potential it "
                "is -- H subtracts a potential, H = H_control - V - f (docs/user/CONVENTIONS.md section 2) -- by "
                "returning H(x, p, m, theta) - state_penalty_scale * state_penalty(x), and construct the problem "
                "without state_penalty."
            )

        # A frozen-noise Hamiltonian, as a real `HamiltonianBase` (#2191).
        #
        # This used to construct an EMPTY `MFGComponents` and then attach `hamiltonian_func` /
        # `hamiltonian_dm_func` to it. Neither is a field of `MFGComponents`, so those two lines set
        # attributes nothing reads; and the constructor validates that a Hamiltonian or Lagrangian
        # is present, so it raised before ever reaching them. The result was that
        # `CommonNoiseMFGSolver.solve()` could not complete a single conditional solve. No test
        # noticed: the three test files that mention common noise only CONSTRUCT the solver.
        #
        # The two APIs disagree on shape, which is why this is an adapter and not a cast.
        # `HamiltonianBase.__call__` takes (t, x, p, m) of VALUES; the old component callables took
        # (x_idx, m_at_x, p_values, t_idx) of grid indices, with `p` arriving as a
        # forward/backward dict to be averaged. `theta` is bound from the frozen path here, so the
        # conditional problem is an ordinary deterministic MFG to everything downstream -- which is
        # the whole point of conditioning on a realisation.
        path = np.asarray(noise_path, dtype=float)
        levels = validate_field_shape(path, (), "noise_path", n_time_levels=self.Nt + 1)
        if not levels.is_valid:
            raise ValidationError(levels)

        class _FrozenNoiseHamiltonian(HamiltonianBase):
            """H(t, x, p, m) with theta read from one frozen realisation of the noise."""

            def __init__(self, problem: StochasticMFGProblem, realisation: np.ndarray) -> None:
                super().__init__()
                self._problem = problem
                self._path = realisation

            def _theta(self, t: float) -> float:
                dt = self._problem.dt
                idx = round(t / dt) if dt > 0 else 0
                return float(self._path[min(max(idx, 0), len(self._path) - 1)])

            def __call__(self, t, x, p, m):
                value = self._problem.H_conditional(x=x, p=p, m=m, theta=self._theta(t), t=t)
                # `HamiltonianBase.__call__` is a POINT evaluation: x and p are shape (d,) and the
                # result is a scalar. A user's `conditional_hamiltonian` is written pointwise but
                # numpy-broadcasts, so on a 1-D problem it hands back shape (1,) -- and the base
                # class's finite-difference `dm`/`dp`, which `MFGProblem.__init__`'s
                # derivative-consistency check calls, then fail with "only 0-dimensional arrays can
                # be converted to Python scalars". Collapsing a size-1 result honours the contract.
                #
                # ~~anything larger is a vectorised call and is passed through untouched~~
                # [CORRECTED 2026-09-01, #2197 review] That reasoning is false for exactly the
                # pointwise user functions this class documents. In BATCH, HamiltonianBase supplies
                # x and p as (N, d) and m as (N,), so a pointwise `0.5*p**2 + theta*m` broadcasts
                # (N,1) against (N,) to (N, N). Measured on a real conditional solve: `__call__`
                # returned (21, 21) where (21,) was expected, and `dm` -- the documented FP-coupling
                # primitive -- returned 441 values with NO exception at all. Only `dp` came back
                # right, via a defensive try/except in the base class that silently falls back to a
                # per-point loop; that fallback is the sole reason today's answers are correct.
                #
                # So the size is CHECKED rather than assumed. A batch call must return one value per
                # point; anything else is the user's H not vectorising the way the caller assumed.
                #
                # WHAT THIS ACTUALLY BUYS, measured on a real conditional Hamiltonian at N = 21,
                # because two earlier versions of this comment got it wrong in both directions:
                #
                #   __call__ (batch)   raises the ValueError below
                #   dm                 (21,)  -- was 441 values, silently
                #   dp                 (21,1) -- correct before and after
                #
                # Since #2875 the batch read has no per-point fallback behind it: the problem's check compares it with
                # its point reads when the conditional problem takes this Hamiltonian, so a pointwise H that cannot read
                # a batch is refused there, by name, before a solve, and this check is what a batch of the wrong size
                # meets after it.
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
                # Unknowable: `conditional_hamiltonian` is a user callable. Reporting True would
                # route solvers down smooth-only paths on a function that may not be one.
                return False

        def conditional_g(x):
            """Terminal cost evaluated at the noise's final value."""
            return self.g_conditional(x, path[-1])

        component_kwargs: dict[str, Any] = {
            "hamiltonian": _FrozenNoiseHamiltonian(self, path),
            "u_terminal": conditional_g,
            "description": "Conditional MFG with noise path (seed dependent)",
            "problem_type": "conditional_mfg",
        }
        # Issue #2666: the conditional problem is THIS problem with its Hamiltonian and terminal cost frozen at the
        # path, so it is rebuilt from everything this problem was given, through the one owner of a rebuild. It
        # was built by hand from five fields, which dropped every other input -- `source_term_hjb`,
        # `source_term_fp`, `nonlocal_operator`, ... -- and every conditional solve ran without them, in silence.
        # `replace` carries every MFGComponents field the same way; the Lagrangian is cleared because the frozen
        # Hamiltonian replaces the one it described. `self.components` is never None here: the constructor
        # refuses a problem without u_terminal and m_initial, which only components carry in this form.
        conditional_components = dataclasses.replace(
            self.components,
            lagrangian=None,
            parameters=dict(self.components.parameters),
            **component_kwargs,
        )
        # The three inputs `problem.solve()` reads where the problem holds them at the solve, read here where the
        # problem holds them now: `_rebuilt` replays them as given at construction, which dropped one set after it
        # (#3018, 7266038817, part V).
        return self._rebuilt(
            components=conditional_components,
            source_term_hjb=self.source_term_hjb,
            source_term_fp=self.source_term_fp,
            nonlocal_operator=self.nonlocal_operator,
        )

    def __repr__(self) -> str:
        """String representation of stochastic MFG problem."""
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
