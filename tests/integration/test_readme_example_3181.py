"""The README's example, run as printed: the first solve a reader makes, on the default route."""

from __future__ import annotations

from pathlib import Path

README = Path(__file__).resolve().parents[2] / "README.md"


def test_the_readme_example_converges_and_the_crowd_spreads():
    """Admission class 1. With a constant damping of 0.5 as the default the example ended with ``converged=False`` (#3181).

    The physical claim: the coupling is a congestion cost and the terminal value is flat, so the crowd moves away from
    its peak. Diffusion alone adds at most ``sigma^2 T`` to the variance of a density symmetric about the middle of the
    interval, since the walls only hold mass back, so more than that is the drift's, outward."""
    section = README.read_text(encoding="utf-8").split("### Your First MFG Solution", 1)[1]
    names: dict = {}
    exec(compile(section.split("```python\n", 1)[1].split("```", 1)[0], str(README), "exec"), names)
    result, problem = names["result"], names["problem"]
    assert result.converged

    x = problem.geometry.coordinates[0]

    def variance(m):
        mass = problem.geometry.integrate(m)
        mean = problem.geometry.integrate(m * x) / mass
        return problem.geometry.integrate(m * (x - mean) ** 2) / mass

    by_diffusion = names["model"].volatility ** 2 * problem.T
    assert variance(result.M[-1]) > variance(result.M[0]) + by_diffusion
