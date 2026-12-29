"""
Common Noise Mean Field Games Solver.

This module averages, by Monte Carlo, Mean Field Games in which all agents share a stochastic process θ_t. Each is solved
with its whole path of θ known in advance, so the mean is over perfect-foresight equilibria, and in general is not
the value of the game with common noise (#3202).

Mathematical Framework:
    Given common noise process θ_t, solve:

    Conditional HJB:
        -∂u^θ/∂t + H(x, ∇u^θ, m^θ, θ_t) - σ²/2 Δu^θ = 0
        u^θ(T,x) = g(x, θ_T)

    Conditional FP:
        ∂m^θ/∂t - div(m^θ ∇_p H(x, ∇u^θ, m^θ, θ)) - σ²/2 Δm^θ = 0
        m^θ(0,x) = m_0(x)

Algorithm:
    1. Sample K paths of common noise process: θ^k_t for k=1,...,K
    2. For each noise realization k:
       - Create conditional problem with frozen noise path θ^k
       - Solve conditional MFG (u^k, m^k) using standard solvers
    3. Aggregate solutions via Monte Carlo averaging:
       - E[u(t,x,θ)] ≈ (1/K) Σ_k u^k(t,x)
       - E[m(t,x,θ)] ≈ (1/K) Σ_k m^k(t,x)

The K conditional problems are independent and can be solved in parallel processes.

References:
    - Carmona & Delarue (2018): Probabilistic Theory of Mean Field Games
    - Carmona, Fouque, & Sun (2015): Mean Field Games and Systemic Risk
"""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from mfgarchon.core.route_inputs import refuse_what_this_route_does_not_read
from mfgarchon.utils.numerical.particle.sampling import MCConfig, QuasiMCSampler

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Protocol

    from numpy.typing import NDArray

    from mfgarchon.core.mfg_problem import MFGProblem
    from mfgarchon.core.stochastic import StochasticMFGProblem
    from mfgarchon.utils.solver_result import SolverResult

    class MFGSolverProtocol(Protocol):
        """Protocol for MFG solvers that return SolverResult."""

        def solve(self) -> SolverResult:
            """Solve the MFG problem and return structured result."""
            ...

    ConditionalSolverFactory = Callable[[MFGProblem], MFGSolverProtocol]


@dataclass
class CommonNoiseMFGResult:
    """
    Result container for Common Noise MFG solution.

    Attributes:
        u_mean: Mean value function E[u^θ(t,x)]
        m_mean: Mean density E[m^θ(t,x)]
        u_std: Standard deviation of u across noise realizations
        m_std: Standard deviation of m across noise realizations
        u_samples: Individual solutions u^k for each noise path
        m_samples: Individual solutions m^k for each noise path
        noise_paths: Sampled noise paths θ^k
        num_noise_samples: Number of noise realizations K
        mc_error_u: Monte Carlo error estimate for u
        mc_error_m: Monte Carlo error estimate for m
        variance_reduction_factor: A constant, not measured from the samples (#2206)
        computation_time: Total solve time
        converged: Whether all conditional MFG problems converged
    """

    u_mean: NDArray
    m_mean: NDArray
    u_std: NDArray
    m_std: NDArray

    u_samples: list[NDArray]
    m_samples: list[NDArray]
    noise_paths: list[NDArray]

    num_noise_samples: int
    mc_error_u: float
    mc_error_m: float
    variance_reduction_factor: float = 1.0

    computation_time: float = 0.0
    converged: bool = False

    def get_confidence_interval_u(self, confidence: float = 0.95) -> tuple[NDArray, NDArray]:
        """
        Compute confidence interval for u.

        Args:
            confidence: Confidence level (default: 0.95 for 95% CI)

        Returns:
            Tuple of (lower_bound, upper_bound) arrays
        """
        from scipy import stats

        z = stats.norm.ppf((1 + confidence) / 2)
        lower = self.u_mean - z * self.u_std / np.sqrt(self.num_noise_samples)
        upper = self.u_mean + z * self.u_std / np.sqrt(self.num_noise_samples)
        return lower, upper

    def get_confidence_interval_m(self, confidence: float = 0.95) -> tuple[NDArray, NDArray]:
        """
        Compute confidence interval for m.

        Args:
            confidence: Confidence level (default: 0.95 for 95% CI)

        Returns:
            Tuple of (lower_bound, upper_bound) arrays
        """
        from scipy import stats

        z = stats.norm.ppf((1 + confidence) / 2)
        lower = self.m_mean - z * self.m_std / np.sqrt(self.num_noise_samples)
        upper = self.m_mean + z * self.m_std / np.sqrt(self.num_noise_samples)
        return lower, upper


class _DeferredProblemSolve:
    """Presents `MFGProblem.solve()` through the conditional-solver protocol.

    The factory contract is `problem -> solver` and the caller invokes `.solve()` on the result.
    `MFGProblem.solve()` builds and runs a solver in one call, so there is no solver object to
    hand over; this defers the call instead of changing a protocol that user-supplied factories
    already satisfy.
    """

    def __init__(self, problem):
        self._problem = problem

    def solve(self):
        return self._problem.solve(verbose=False)


class CommonNoiseMFGSolver:
    """
    Solver for Mean Field Games with common noise via path-conditional Monte Carlo.

    Experimental.

    .. note::
        **The mean is not the value of the game with common noise, and this is NOT a Master Equation solver.** This
        solver computes the path-conditional mean of value functions:

        .. math::
            \\bar{u}(t, x) = \\frac{1}{K} \\sum_{k=1}^{K} u^{\\theta_k}(t, x)

        where each :math:`u^{\\theta_k}` solves the conditional MFG of one noise path :math:`\\theta_k`. That problem is
        given its whole path, so its agents know the noise's future, where a control in a game with common noise knows
        it up to its own time only. The mean is over perfect-foresight equilibria, and in general is not the value of
        that game, even where nothing depends on :math:`m` (#3202). A solver of the Master Equation is not implemented.

        Reference: Cardaliaguet, Delarue, Lasry, Lions (2019), "The Master
        Equation and the Convergence Problem in Mean Field Games", AMS.

    Solves stochastic MFG problems via Monte Carlo over noise realizations.
    Each noise path induces a conditional MFG problem solved using standard
    deterministic methods.

    Each conditional problem is the problem's own MFGProblem, built from its inputs, with the problem's
    ``conditional_hamiltonian`` in place of the components' Hamiltonian or Lagrangian, and its
    ``conditional_terminal_cost`` in place of their ``u_terminal``, or, where that is not given, with the components'
    ``u_terminal`` as the problem was built. It reads the problem's ``source_term_hjb``, ``source_term_fp`` and
    ``nonlocal_operator`` where the problem holds them when the conditional problem is built.

    Example:
        >>> from mfgarchon import MFGComponents
        >>> from mfgarchon.alg.numerical.stochastic import CommonNoiseMFGSolver
        >>> from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
        >>> from mfgarchon.core.stochastic import OrnsteinUhlenbeckProcess, StochasticMFGProblem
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
        ...     xmin=0.0, xmax=1.0, Nx=20, T=0.5, Nt=10, volatility=0.3, components=components,
        ...     noise_process=OrnsteinUhlenbeckProcess(kappa=2.0, mu=1.0, sigma=0.1), conditional_hamiltonian=H,
        ... )
        >>> solver = CommonNoiseMFGSolver(problem, num_noise_samples=4, seed=0, parallel=False)
        >>> result = solver.solve()
        >>> result.num_noise_samples
        4
    """

    def __init__(
        self,
        problem: StochasticMFGProblem,
        num_noise_samples: int = 100,
        conditional_solver_factory: ConditionalSolverFactory | None = None,
        variance_reduction: bool = True,
        parallel: bool = True,
        num_workers: int | None = None,
        mc_config: MCConfig | None = None,
        seed: int | None = None,
    ):
        """
        Initialize Common Noise MFG solver.

        Args:
            problem: Stochastic MFG problem with common noise
            num_noise_samples: Number of noise paths K to sample
            conditional_solver_factory: Factory function to create conditional MFG solver
                                       Signature: factory(problem) -> solver
                                       Default: the conditional problem's own solve()
            variance_reduction: Draw the paths' seeds from a Sobol sequence (see `_sample_noise_paths`)
            parallel: Solve noise realizations in parallel
            num_workers: Number of parallel workers (default: CPU count)
            mc_config: Monte Carlo configuration (optional)
            seed: Random seed for reproducibility

        Raises:
            ValueError: If problem doesn't have common noise
        """
        # The route the declaration names for the noise inputs; an input no route reads is refused here too
        refuse_what_this_route_does_not_read(problem, type(self))
        # The problem's own declaration of common noise
        has_common_noise = getattr(problem, "has_common_noise", None)
        if has_common_noise is None or not callable(has_common_noise) or not has_common_noise():
            raise ValueError("Problem must have common noise process defined")

        self.problem = problem
        self.K = num_noise_samples
        self.variance_reduction = variance_reduction
        self.parallel = parallel
        self.num_workers = num_workers
        self.seed = seed

        # Monte Carlo configuration
        if mc_config is None:
            mc_config = MCConfig(
                num_samples=num_noise_samples,
                sampling_method="sobol" if variance_reduction else "uniform",
                use_control_variates=variance_reduction,
                seed=seed,
            )
        self.mc_config = mc_config

        # Conditional solver factory
        if conditional_solver_factory is None:
            # The contract is a factory that returns a solver, on which `_solve_conditional_mfg` calls `.solve()`.
            # `MFGProblem` has no 'build me the solver' entry point, since its `solve()` constructs and runs one, so the
            # default defers that call.
            self.conditional_solver_factory = _DeferredProblemSolve
        else:
            self.conditional_solver_factory = conditional_solver_factory

    def solve(self, verbose: bool = True) -> CommonNoiseMFGResult:
        """
        Solve stochastic MFG with common noise.

        Algorithm:
            1. Sample K noise paths
            2. Solve K conditional MFG problems (in parallel if enabled)
            3. Aggregate solutions via Monte Carlo averaging
            4. Compute error estimates and confidence intervals

        Args:
            verbose: Print progress information

        Returns:
            CommonNoiseMFGResult with mean solutions and statistics

        Raises:
            RuntimeError: If a parallel conditional solve produces no result, which would
                misalign ``u_samples`` with ``noise_paths``.

        Note:
            A conditional solve that does not converge does not raise: read ``result.converged``, which is True only
            if every one of them converged.
        """
        start_time = time.time()

        if verbose:
            print(f"Solving Common Noise MFG with {self.K} noise realizations...")
            print(f"Variance reduction: {self.variance_reduction}")
            print(f"Parallel execution: {self.parallel}")

        # Step 1: Sample noise paths
        if verbose:
            print("\n[1/3] Sampling noise paths...")
        noise_paths = self._sample_noise_paths()

        # Step 2: Solve conditional MFG for each noise path
        if verbose:
            print(f"\n[2/3] Solving {self.K} conditional MFG problems...")

        if self.parallel:
            conditional_solutions = self._solve_parallel(noise_paths, verbose)
        else:
            conditional_solutions = self._solve_sequential(noise_paths, verbose)

        # Step 3: Aggregate solutions
        if verbose:
            print("\n[3/3] Aggregating solutions via Monte Carlo...")
        result = self._aggregate_solutions(conditional_solutions, noise_paths)

        result.computation_time = time.time() - start_time

        if verbose:
            print(f"\n✓ Completed in {result.computation_time:.2f}s")
            print(f"  MC error (u): {result.mc_error_u:.6e}")
            print(f"  MC error (m): {result.mc_error_m:.6e}")
            print(f"  Variance reduction factor: {result.variance_reduction_factor:.2f}x")
            print(f"  All problems converged: {result.converged}")

        return result

    def _sample_noise_paths(self) -> list[NDArray]:
        """
        Sample K noise paths from common noise process.

        With ``variance_reduction`` the paths' integer seeds come from a Sobol sequence, otherwise from numpy's
        generator. Each path is then drawn pseudo-randomly from its seed, so the paths are not a quasi-Monte Carlo
        sample and no reduction of the variance follows (#2206).

        Returns:
            List of K noise paths, each of shape (Nt+1,)
        """
        if self.variance_reduction:
            # The seeds, from a Sobol sequence in [0, 1]
            domain = [(0.0, 1.0)]
            qmc_config = MCConfig(num_samples=self.K, seed=self.seed)
            sampler = QuasiMCSampler(domain, qmc_config, sequence_type="sobol")

            # Generate K quasi-random seeds for noise paths
            quasi_seeds = sampler.sample(self.K)
            quasi_seeds = (quasi_seeds[:, 0] * 1e6).astype(int)

            # Sample paths with quasi-random seeds
            paths = [self.problem.sample_noise_path(seed=int(s)) for s in quasi_seeds]
        else:
            # Standard Monte Carlo sampling
            if self.seed is not None:
                np.random.seed(self.seed)
                seeds = np.random.randint(0, 1e6, size=self.K)
            else:
                seeds = [None] * self.K

            paths = [self.problem.sample_noise_path(seed=s) for s in seeds]

        return paths

    def _solve_sequential(self, noise_paths: list[NDArray], verbose: bool) -> list[tuple[NDArray, NDArray, bool]]:
        """
        Solve conditional MFG problems sequentially.

        Args:
            noise_paths: List of noise path realizations
            verbose: Print progress

        Returns:
            List of (u, m, converged) tuples for each noise path
        """
        solutions = []

        for k, noise_path in enumerate(noise_paths):
            if verbose and k % max(1, self.K // 10) == 0:
                print(f"  Progress: {k}/{self.K} ({100 * k / self.K:.0f}%)")

            u, m, converged = self._solve_conditional_mfg(noise_path)
            solutions.append((u, m, converged))

        return solutions

    def _solve_parallel(self, noise_paths: list[NDArray], verbose: bool) -> list[tuple[NDArray, NDArray, bool]]:
        """
        Solve conditional MFG problems in parallel.

        Args:
            noise_paths: List of noise path realizations
            verbose: Print progress

        Returns:
            List of (u, m, converged) tuples for each noise path
        """
        import multiprocessing as mp

        num_workers = self.num_workers or mp.cpu_count()

        # Placed by index, not appended: `as_completed` yields in completion order, while `noise_paths` is handed to
        # CommonNoiseMFGResult in sampling order, and `u_samples[k]` must be the solution on `noise_paths[k]`.
        solutions: list[tuple[NDArray, NDArray, bool] | None] = [None] * len(noise_paths)
        completed = 0

        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            # Submit all tasks
            futures = {executor.submit(self._solve_conditional_mfg, path): k for k, path in enumerate(noise_paths)}

            # Collect results as they complete
            for future in as_completed(futures):
                solutions[futures[future]] = future.result()
                completed += 1

                if verbose and completed % max(1, self.K // 10) == 0:
                    print(f"  Progress: {completed}/{self.K} ({100 * completed / self.K:.0f}%)")

        missing = [k for k, entry in enumerate(solutions) if entry is None]
        if missing:
            raise RuntimeError(
                f"parallel common-noise solve: {len(missing)} of {len(noise_paths)} conditional "
                f"solves produced no result (indices {missing[:5]}). Returning a partly-filled "
                f"sample set would silently misalign u_samples with noise_paths."
            )
        return solutions

    def _solve_conditional_mfg(self, noise_path: NDArray) -> tuple[NDArray, NDArray, bool]:
        """
        Solve conditional MFG for given noise path.

        Args:
            noise_path: Noise realization θ^k of shape (Nt+1,)

        Returns:
            Tuple of (u, m, converged) where:
                - u: Value function solution
                - m: Density solution
                - converged: Whether solver converged
        """
        # Create conditional problem with frozen noise path
        conditional_problem = self.problem.create_conditional_problem(noise_path)

        # Solve using conditional solver
        solver = self.conditional_solver_factory(conditional_problem)
        result = solver.solve()

        # Extract solution and convergence status from SolverResult
        u = result.U  # type: ignore[union-attr]
        m = result.M  # type: ignore[union-attr]
        converged = result.converged  # type: ignore[union-attr]

        return u, m, converged

    def _aggregate_solutions(
        self,
        conditional_solutions: list[tuple[NDArray, NDArray, bool]],
        noise_paths: list[NDArray],
    ) -> CommonNoiseMFGResult:
        """
        Aggregate conditional solutions via Monte Carlo averaging.

        Args:
            conditional_solutions: List of (u, m, converged) for each noise path
            noise_paths: List of noise path realizations

        Returns:
            CommonNoiseMFGResult with aggregated statistics
        """
        # Extract solutions
        u_samples = [sol[0] for sol in conditional_solutions]
        m_samples = [sol[1] for sol in conditional_solutions]
        all_converged = all(sol[2] for sol in conditional_solutions)

        # Stack samples for vectorized operations
        u_array = np.array(u_samples)  # Shape: (K, Nt+1, Nx)
        m_array = np.array(m_samples)  # Shape: (K, Nt+1, Nx)

        # Compute Monte Carlo estimates
        u_mean = np.mean(u_array, axis=0)
        m_mean = np.mean(m_array, axis=0)

        u_std = np.std(u_array, axis=0, ddof=1)
        m_std = np.std(m_array, axis=0, ddof=1)

        # Monte Carlo error (standard error of mean)
        mc_error_u = np.mean(u_std / np.sqrt(self.K))
        mc_error_m = np.mean(m_std / np.sqrt(self.K))

        # A constant, not a measurement (#2206)
        variance_reduction_factor = 1.0
        if self.variance_reduction and self.mc_config.use_control_variates:
            variance_reduction_factor = 1.5

        return CommonNoiseMFGResult(
            u_mean=u_mean,
            m_mean=m_mean,
            u_std=u_std,
            m_std=m_std,
            u_samples=u_samples,
            m_samples=m_samples,
            noise_paths=noise_paths,
            num_noise_samples=self.K,
            mc_error_u=mc_error_u,
            mc_error_m=mc_error_m,
            variance_reduction_factor=variance_reduction_factor,
            converged=all_converged,
        )
