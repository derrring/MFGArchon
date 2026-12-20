#!/usr/bin/env python3
"""
Command Line Interface Utilities for MFGarchon

Provides argument parsing and CLI tools for running MFG solvers from the
command line with professional argument handling.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from mfgarchon.utils.exceptions import InvalidConfigurationError


def create_base_parser() -> argparse.ArgumentParser:
    """
    Create base argument parser with common MFG solver options.

    Returns:
        Configured ArgumentParser instance
    """
    parser = argparse.ArgumentParser(
        description="MFGarchon: Mean Field Games Solver",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog="For more information, visit: https://github.com/your-repo/MFGarchon",
    )

    # Problem configuration
    problem_group = parser.add_argument_group("Problem Configuration")
    problem_group.add_argument("--T", type=float, default=1.0, help="Terminal time for the MFG problem")
    problem_group.add_argument("--Nt", type=int, default=50, help="Number of time steps")
    problem_group.add_argument("--xmin", type=float, default=0.0, help="Minimum spatial domain value")
    problem_group.add_argument("--xmax", type=float, default=1.0, help="Maximum spatial domain value")
    problem_group.add_argument("--Nx", type=int, default=100, help="Number of spatial grid intervals")

    # Solver configuration
    solver_group = parser.add_argument_group("Solver Configuration")
    solver_group.add_argument(
        "--max-iterations",
        type=int,
        default=None,
        help="Maximum number of iterations; unset, the solve's own default applies",
    )
    solver_group.add_argument(
        "--tolerance",
        type=float,
        default=None,
        help="Convergence tolerance; unset, the solve's own default applies",
    )

    # I/O options
    io_group = parser.add_argument_group("Input/Output Options")
    io_group.add_argument("--output", type=str, default=None, help="Output file path for results")

    # Execution options
    exec_group = parser.add_argument_group("Execution Options")
    exec_group.add_argument("--verbose", "-v", action="store_true", help="Enable verbose output")
    exec_group.add_argument("--quiet", "-q", action="store_true", help="Suppress all output except errors")

    return parser


def args_to_config(args: argparse.Namespace) -> dict[str, Any]:
    """
    Convert argparse Namespace to configuration dictionary.

    Args:
        args: Parsed command line arguments

    Returns:
        Configuration dictionary suitable for MFG solver
    """
    config = {}

    # Problem parameters (Nx is intervals, not points)
    config["problem"] = {
        "T": args.T,
        "Nt": args.Nt,
        "xmin": args.xmin,
        "xmax": args.xmax,
        "Nx": args.Nx,  # intervals
    }

    # max_iterations and tolerance are not in the configuration: run_solver_from_cli hands them to the solve as its
    # explicit arguments (#2922)

    # Execution parameters
    config["execution"] = {"verbose": args.verbose and not args.quiet}

    # I/O parameters
    config["io"] = {"output": args.output}

    return config


def create_solver_cli() -> argparse.ArgumentParser:
    """
    Create a comprehensive CLI for MFG solver execution.

    Returns:
        Configured ArgumentParser for solver CLI
    """
    parser = create_base_parser()

    # Add solver-specific subcommands
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Solve command
    subparsers.add_parser("solve", help="Solve the CLI's sample MFG problem")

    return parser


def run_solver_from_cli(args: argparse.Namespace) -> None:
    """
    Run MFG solver based on command line arguments.

    Args:
        args: Parsed command line arguments

    Raises:
        DataError: If results cannot be saved
        Exception: If solver execution fails
    """
    # Convert args to configuration
    config = args_to_config(args)

    # Set up logging level
    if config["execution"]["verbose"]:
        print("Starting MFG solver with configuration:")
        print(json.dumps(config, indent=2, default=str))

    try:
        # Late import: CLI lazy-loads heavy modules only when actually invoked
        import numpy as np

        from mfgarchon import MFGProblem
        from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
        from mfgarchon.core.mfg_components import MFGComponents

        # Create problem instance
        from mfgarchon.geometry import TensorProductGrid
        from mfgarchon.geometry.boundary import no_flux_bc

        def sample_problem(T, Nt, xmin, xmax, Nx):
            """H = p^2/2, m0 = exp(-10 (x - 0.3)^2), u_T = (x - 0.5)^2 / 2 and volatility 0.1, on [xmin, xmax] with Nx
            intervals."""
            geometry = TensorProductGrid(
                bounds=[(xmin, xmax)], Nx_points=[Nx + 1], boundary_conditions=no_flux_bc(dimension=1)
            )
            components = MFGComponents(
                hamiltonian=SeparableHamiltonian(QuadraticControlCost(control_cost=1.0)),
                m_initial=lambda x: np.exp(-10 * (x[0] - 0.3) ** 2),
                u_terminal=lambda x: 0.5 * (x[0] - 0.5) ** 2,
            )
            return MFGProblem(geometry=geometry, components=components, T=T, Nt=Nt, volatility=0.1)

        # Create problem
        problem_config = config["problem"]
        problem = sample_problem(**problem_config)

        exec_config = config["execution"]

        if exec_config["verbose"]:
            print("Solving MFG problem...")

        result = problem.solve(
            max_iterations=args.max_iterations,
            tolerance=args.tolerance,
            verbose=exec_config["verbose"],
        )

        if exec_config["verbose"]:
            print("MFG problem solved successfully!")
            converged = getattr(result, "converged", None)
            if converged is not None:
                print(f"   Converged: {converged}")
            iterations = getattr(result, "iterations", None)
            if iterations is not None:
                print(f"   Iterations: {iterations}")

        # Save results if requested
        if config["io"]["output"]:
            output_path = config["io"]["output"]
            try:
                U = getattr(result, "U", None)
                M = getattr(result, "M", None)
                result_dict = {
                    "U": U.tolist() if U is not None else None,
                    "M": M.tolist() if M is not None else None,
                    "iterations": getattr(result, "iterations", None),
                    "converged": getattr(result, "converged", None),
                    "metadata": getattr(result, "metadata", None),
                }

                with open(output_path, "w") as f:
                    json.dump(result_dict, f, indent=2, default=str)

                print(f"💾 Results saved to: {output_path}")

            except Exception as e:
                print(f"WARNING: Error saving results: {e}")

    except Exception:
        # Let exceptions propagate to caller
        # Entry-point scripts should catch and convert to sys.exit()
        raise


def main():
    """Main CLI entry point."""
    parser = create_solver_cli()
    args = parser.parse_args()

    if args.command == "solve":
        run_solver_from_cli(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    # Entry point: catch library exceptions and convert to exit codes
    # This is the ONLY place sys.exit() should be called (Issue #546)
    try:
        main()
    except InvalidConfigurationError as e:
        print(f"Configuration error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)
