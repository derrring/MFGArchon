"""
What a ``SolverResult`` can tell about a solve.

The same problem is solved twice, with a loose tolerance and with the default one, and the two results are read with

- ``analyze_convergence()``  how the change per sweep fell
- ``plot_convergence()``     the same, as a figure
- ``compare_to()``           the distance between two solutions on one grid
- ``export_summary()``       a summary in Markdown or LaTeX

    python examples/basic/utilities/solver_result_analysis_demo.py
"""

from pathlib import Path

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs" / "basic"


def create_problem() -> MFGProblem:
    """A crowd that dislikes density and wants to be at x = 0.5 at the end."""
    domain = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[41], boundary_conditions=no_flux_bc(dimension=1))
    hamiltonian = SeparableHamiltonian(
        control_cost=QuadraticControlCost(control_cost=1.0),
        coupling=lambda m: 0.5 * m,
        coupling_dm=lambda m: 0.5,
    )

    def gaussian(x):
        return np.exp(-50 * (x[0] - 0.5) ** 2)

    mass = domain.integrate(gaussian(domain.meshgrid()))
    conditions = Conditions(
        u_terminal=lambda x: (x[0] - 0.5) ** 2,
        m_initial=lambda x: gaussian(x) / mass,
        T=1.0,
    )
    return MFGProblem(model=Model(hamiltonian=hamiltonian, volatility=0.2), domain=domain, conditions=conditions, Nt=20)


def main() -> None:
    problem = create_problem()
    loose = problem.solve(tolerance=1e-3, verbose=False)
    default = problem.solve(verbose=False)
    assert loose.converged
    assert default.converged

    print("\nanalyze_convergence(), of the default solve:")
    analysis = default.analyze_convergence()
    print(f"  sweeps: {analysis.iterations}")
    print(f"  change of u in the last sweep: {analysis.final_error_U:.2e}")
    print(f"  change of m in the last sweep: {analysis.final_error_M:.2e}")

    print("\ncompare_to(), the loose solution against the default one:")
    comparison = loose.compare_to(default)
    print(f"  largest difference: {comparison.solution_diff_linf:.2e}")
    print(f"  sweeps saved: {default.iterations - loose.iterations}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figure = OUTPUT_DIR / "convergence_plot.png"
    default.plot_convergence(save_path=figure, show=False)
    summary = OUTPUT_DIR / "solver_summary.md"
    default.export_summary(output_format="markdown", filename=summary)
    table = OUTPUT_DIR / "solver_summary.tex"
    default.export_summary(output_format="latex", filename=table)
    print("\nWritten:")
    for path in (figure, summary, table):
        assert path.stat().st_size > 0
        print(f"  {path}")

    print("\nThe Markdown summary:\n")
    print(default.export_summary(output_format="markdown"))


if __name__ == "__main__":
    main()
