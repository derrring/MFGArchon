"""
Processes for the common noise θ_t of a `StochasticMFGProblem`: scalar SDEs, each with a `sample_path`.

A `seed` given to `sample_path` seeds NumPy's global generator.

References:
    - Carmona & Delarue (2018): Probabilistic Theory of Mean Field Games
    - Karatzas & Shreve (1991): Brownian Motion and Stochastic Calculus
"""

from typing import Protocol, runtime_checkable

import numpy as np

from mfgarchon.types.held import _RefusesWritesOnceBuilt


@runtime_checkable
class NoiseProcess(Protocol):
    """
    A common noise: the scalar SDE

        dθ_t = μ(θ_t, t) dt + σ(θ_t, t) dB_t

    and a way to draw its paths. The solver reads `sample_path` only.
    """

    def drift(self, theta: np.ndarray, t: float) -> np.ndarray:
        """
        The drift coefficient μ(θ, t).
        """
        ...

    def diffusion(self, theta: np.ndarray, t: float) -> np.ndarray:
        """
        The diffusion coefficient σ(θ, t).
        """
        ...

    def sample_path(
        self,
        T: float,
        Nt: int,
        theta0: float | np.ndarray | None = None,
        seed: int | None = None,
    ) -> np.ndarray:
        """
        Draw a path on the uniform time grid of Nt steps.

        Args:
            T: Terminal time
            Nt: Number of time steps
            theta0: Initial value; None is the process's own default
            seed: Seed of the draw

        Returns:
            Array of shape (Nt+1,) with θ_0, ..., θ_T
        """
        ...


class OrnsteinUhlenbeckProcess(_RefusesWritesOnceBuilt):
    """
    Ornstein-Uhlenbeck process, dθ_t = κ(μ - θ_t) dt + σ dB_t.

    It reverts to μ at rate κ > 0, takes any real value, and its stationary law is N(μ, σ²/(2κ)).

    Example:
        >>> vix_process = OrnsteinUhlenbeckProcess(kappa=2.0, mu=20.0, sigma=8.0)
        >>> path = vix_process.sample_path(T=1.0, Nt=252)
    """

    def __init__(self, kappa: float, mu: float, sigma: float):
        """
        Args:
            kappa: Mean reversion speed (κ > 0)
            mu: Long-term mean level
            sigma: Volatility (σ > 0)

        Raises:
            ValueError: If kappa ≤ 0 or sigma ≤ 0
        """
        if kappa <= 0:
            raise ValueError(f"Mean reversion speed must be positive, got kappa={kappa}")
        if sigma <= 0:
            raise ValueError(f"Volatility must be positive, got sigma={sigma}")

        self.kappa = kappa
        self.mu = mu
        self.sigma = sigma

    def drift(self, theta: np.ndarray, t: float) -> np.ndarray:
        """κ(μ - θ)."""
        return self.kappa * (self.mu - theta)

    def diffusion(self, theta: np.ndarray, t: float) -> np.ndarray:
        """σ, a constant."""
        return self.sigma * np.ones_like(theta)

    def sample_path(
        self,
        T: float,
        Nt: int,
        theta0: float | None = None,
        seed: int | None = None,
    ) -> np.ndarray:
        """
        Draw a path from the exact transition law, so that the step dt adds no error:

            θ_{t+dt} = θ_t e^{-κ dt} + μ(1 - e^{-κ dt}) + σ√((1-e^{-2κ dt})/(2κ)) Z,  Z ~ N(0,1).

        The default theta0 is μ.
        """
        if seed is not None:
            np.random.seed(seed)

        if theta0 is None:
            theta0 = self.mu

        dt = T / Nt
        path = np.zeros(Nt + 1)
        path[0] = theta0

        exp_kdt = np.exp(-self.kappa * dt)
        mean_coef = 1 - exp_kdt
        std_coef = self.sigma * np.sqrt((1 - np.exp(-2 * self.kappa * dt)) / (2 * self.kappa))

        for i in range(Nt):
            path[i + 1] = path[i] * exp_kdt + self.mu * mean_coef + std_coef * np.random.randn()

        return path

    def __repr__(self) -> str:
        return f"OrnsteinUhlenbeckProcess(kappa={self.kappa}, mu={self.mu}, sigma={self.sigma})"


class CoxIngersollRossProcess:
    """
    Cox-Ingersoll-Ross process, dθ_t = κ(μ - θ_t) dt + σ√θ_t dB_t.

    It reverts to μ > 0 at rate κ > 0. From θ_0 > 0 it stays positive under the Feller condition 2κμ ≥ σ², and it can
    reach 0 otherwise. That is a property of the SDE and not of the paths `sample_path` draws.

    Example:
        >>> interest_rate = CoxIngersollRossProcess(kappa=0.5, mu=0.03, sigma=0.05)
        >>> path = interest_rate.sample_path(T=10.0, Nt=120)
    """

    def __init__(self, kappa: float, mu: float, sigma: float):
        """
        Warns where the Feller condition 2κμ ≥ σ² does not hold.

        Args:
            kappa: Mean reversion speed (κ > 0)
            mu: Long-term mean level (μ > 0)
            sigma: Volatility (σ > 0)

        Raises:
            ValueError: If a parameter is not positive
        """
        if kappa <= 0:
            raise ValueError(f"Mean reversion speed must be positive, got kappa={kappa}")
        if mu <= 0:
            raise ValueError(f"Long-term mean must be positive, got mu={mu}")
        if sigma <= 0:
            raise ValueError(f"Volatility must be positive, got sigma={sigma}")

        if 2 * kappa * mu < sigma**2:
            import warnings

            warnings.warn(
                f"Feller condition not satisfied: 2κμ={2 * kappa * mu:.6f} < σ²={sigma**2:.6f}. Process may hit zero.",
                UserWarning,
            )

        self.kappa = kappa
        self.mu = mu
        self.sigma = sigma

    def drift(self, theta: np.ndarray, t: float) -> np.ndarray:
        """κ(μ - θ)."""
        return self.kappa * (self.mu - theta)

    def diffusion(self, theta: np.ndarray, t: float) -> np.ndarray:
        """σ√θ, and 0 where θ is negative."""
        return self.sigma * np.sqrt(np.maximum(theta, 0))

    def sample_path(
        self,
        T: float,
        Nt: int,
        theta0: float | None = None,
        seed: int | None = None,
    ) -> np.ndarray:
        """
        Draw a path by Euler-Maruyama, with a negative value set to 0:

            θ_{t+dt} = max(0, θ_t + κ(μ - θ_t)dt + σ√θ_t √dt Z),  Z ~ N(0,1).

        Under the Feller condition too, a path can take the value 0 at a coarse dt. The default theta0 is μ.
        """
        if seed is not None:
            np.random.seed(seed)

        if theta0 is None:
            theta0 = self.mu

        dt = T / Nt
        sqrt_dt = np.sqrt(dt)
        path = np.zeros(Nt + 1)
        path[0] = theta0

        for i in range(Nt):
            theta_current = path[i]

            drift_term = self.kappa * (self.mu - theta_current) * dt
            diffusion_term = self.sigma * np.sqrt(max(theta_current, 0)) * sqrt_dt * np.random.randn()

            path[i + 1] = max(0, theta_current + drift_term + diffusion_term)

        return path

    def __repr__(self) -> str:
        return f"CoxIngersollRossProcess(kappa={self.kappa}, mu={self.mu}, sigma={self.sigma})"


class GeometricBrownianMotion:
    """
    Geometric Brownian motion, dθ_t = μ θ_t dt + σ θ_t dB_t, that is θ_t = θ_0 exp((μ - σ²/2)t + σB_t).

    It stays positive from θ_0 > 0, and log θ_t is N(log θ_0 + (μ - σ²/2)t, σ²t).

    Example:
        >>> index = GeometricBrownianMotion(mu=0.10, sigma=0.20)
        >>> path = index.sample_path(T=1.0, Nt=252, theta0=4000)
    """

    def __init__(self, mu: float, sigma: float):
        """
        Args:
            mu: Drift coefficient
            sigma: Volatility (σ > 0)

        Raises:
            ValueError: If sigma ≤ 0
        """
        if sigma <= 0:
            raise ValueError(f"Volatility must be positive, got sigma={sigma}")

        self.mu = mu
        self.sigma = sigma

    def drift(self, theta: np.ndarray, t: float) -> np.ndarray:
        """μθ."""
        return self.mu * theta

    def diffusion(self, theta: np.ndarray, t: float) -> np.ndarray:
        """σθ."""
        return self.sigma * theta

    def sample_path(
        self,
        T: float,
        Nt: int,
        theta0: float | None = None,
        seed: int | None = None,
    ) -> np.ndarray:
        """
        Draw a path from the exact solution, so that the step dt adds no error. The default theta0 is 1; one that is
        not positive is refused.
        """
        if seed is not None:
            np.random.seed(seed)

        if theta0 is None:
            theta0 = 1.0

        if theta0 <= 0:
            raise ValueError(f"Initial value must be positive, got theta0={theta0}")

        dt = T / Nt
        path = np.zeros(Nt + 1)
        path[0] = theta0

        drift_correction = (self.mu - 0.5 * self.sigma**2) * dt
        diffusion_factor = self.sigma * np.sqrt(dt)

        for i in range(Nt):
            path[i + 1] = path[i] * np.exp(drift_correction + diffusion_factor * np.random.randn())

        return path

    def __repr__(self) -> str:
        return f"GeometricBrownianMotion(mu={self.mu}, sigma={self.sigma})"


class JumpDiffusionProcess:
    """
    Brownian motion with drift and normal jumps, dθ_t = μ dt + σ dB_t + J_t dN_t.

    N_t is a Poisson process of intensity λ and the jump sizes J are N(jump_mean, jump_std²). Drift, noise and jumps
    are added to θ and not multiplied by it, so for a price this is its logarithm in Merton's model, and θ can take
    any real value.

    Example:
        >>> log_index = JumpDiffusionProcess(mu=0.10, sigma=0.15, jump_intensity=2, jump_mean=-0.05, jump_std=0.03)
        >>> path = log_index.sample_path(T=1.0, Nt=252)
    """

    def __init__(
        self,
        mu: float,
        sigma: float,
        jump_intensity: float,
        jump_mean: float,
        jump_std: float,
    ):
        """
        Args:
            mu: Drift coefficient
            sigma: Volatility of the Brownian part (σ > 0)
            jump_intensity: Poisson intensity λ > 0 (jumps per unit time)
            jump_mean: Mean jump size
            jump_std: Standard deviation of the jump size (> 0)

        Raises:
            ValueError: If sigma, jump_intensity, or jump_std are non-positive
        """
        if sigma <= 0:
            raise ValueError(f"Volatility must be positive, got sigma={sigma}")
        if jump_intensity <= 0:
            raise ValueError(f"Jump intensity must be positive, got jump_intensity={jump_intensity}")
        if jump_std <= 0:
            raise ValueError(f"Jump std must be positive, got jump_std={jump_std}")

        self.mu = mu
        self.sigma = sigma
        self.jump_intensity = jump_intensity
        self.jump_mean = jump_mean
        self.jump_std = jump_std

    def drift(self, theta: np.ndarray, t: float) -> np.ndarray:
        """μ, the drift without the jumps."""
        return self.mu * np.ones_like(theta)

    def diffusion(self, theta: np.ndarray, t: float) -> np.ndarray:
        """σ, the Brownian part's."""
        return self.sigma * np.ones_like(theta)

    def sample_path(
        self,
        T: float,
        Nt: int,
        theta0: float | None = None,
        seed: int | None = None,
    ) -> np.ndarray:
        """
        Draw a path from the exact transition law:

            θ_{t+dt} = θ_t + μ dt + σ√dt Z + ∑ J_i,  Z ~ N(0,1),

        where the number of jumps in a step is Poisson(λ dt) and each J_i is N(jump_mean, jump_std²). The default
        theta0 is 0.
        """
        if seed is not None:
            np.random.seed(seed)

        if theta0 is None:
            theta0 = 0.0

        dt = T / Nt
        sqrt_dt = np.sqrt(dt)
        path = np.zeros(Nt + 1)
        path[0] = theta0

        for i in range(Nt):
            continuous_drift = self.mu * dt
            continuous_diffusion = self.sigma * sqrt_dt * np.random.randn()

            num_jumps = np.random.poisson(self.jump_intensity * dt)
            jump_component = 0.0
            if num_jumps > 0:
                jump_sizes = np.random.normal(self.jump_mean, self.jump_std, size=num_jumps)
                jump_component = np.sum(jump_sizes)

            path[i + 1] = path[i] + continuous_drift + continuous_diffusion + jump_component

        return path

    def __repr__(self) -> str:
        return (
            f"JumpDiffusionProcess(mu={self.mu}, sigma={self.sigma}, "
            f"jump_intensity={self.jump_intensity}, jump_mean={self.jump_mean}, "
            f"jump_std={self.jump_std})"
        )
