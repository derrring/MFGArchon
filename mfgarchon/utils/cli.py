#!/usr/bin/env python3
"""
Command Line Interface Utilities for MFGarchon

Provides argument parsing, configuration loading, and CLI tools for running
MFG solvers from the command line with professional argument handling.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]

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
        help="Maximum number of iterations; refused beside a config file that states it (#2922)",
    )
    solver_group.add_argument(
        "--tolerance",
        type=float,
        default=None,
        help="Convergence tolerance; refused beside a config file that states it (#2922)",
    )

    # I/O options
    io_group = parser.add_argument_group("Input/Output Options")
    io_group.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to configuration file (JSON or YAML)",
    )
    io_group.add_argument("--output", type=str, default=None, help="Output file path for results")
    io_group.add_argument(
        "--save-config",
        type=str,
        default=None,
        help="Save current configuration to file",
    )

    # Execution options
    exec_group = parser.add_argument_group("Execution Options")
    exec_group.add_argument("--verbose", "-v", action="store_true", help="Enable verbose output")
    exec_group.add_argument("--quiet", "-q", action="store_true", help="Suppress all output except errors")

    return parser


def load_config_file(config_path: str | Path) -> dict[str, Any]:
    """
    Load configuration from JSON or YAML file.

    Args:
        config_path: Path to configuration file

    Returns:
        Dictionary with configuration parameters

    Raises:
        FileNotFoundError: If config file doesn't exist
        ValueError: If config file format is unsupported
    """
    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    # Determine file format
    suffix = config_path.suffix.lower()

    try:
        with open(config_path) as f:
            if suffix == ".json":
                return json.load(f)
            elif suffix in [".yaml", ".yml"]:
                return yaml.safe_load(f)
            else:
                raise ValueError(f"Unsupported config file format: {suffix}")
    except Exception as e:
        raise ValueError(f"Error loading config file {config_path}: {e}") from e


def save_config_file(config: dict[str, Any], output_path: str | Path) -> None:
    """
    Save configuration to JSON or YAML file.

    Args:
        config: Configuration dictionary to save
        output_path: Path where to save the configuration
    """
    output_path = Path(output_path)
    suffix = output_path.suffix.lower()

    try:
        with open(output_path, "w") as f:
            if suffix == ".json":
                json.dump(config, f, indent=2, default=str)
            elif suffix in [".yaml", ".yml"]:
                yaml.safe_dump(config, f, indent=2, default_flow_style=False)
            else:
                # Default to JSON
                json.dump(config, f, indent=2, default=str)

        print(f"Configuration saved to: {output_path}")

    except Exception as e:
        print(f"ERROR: Error saving config file: {e}")


def merge_configs(base_config: dict[str, Any], override_config: dict[str, Any]) -> dict[str, Any]:
    """
    Merge two configuration dictionaries, with override taking precedence.

    Args:
        base_config: Base configuration
        override_config: Override configuration

    Returns:
        Merged configuration dictionary
    """
    merged = base_config.copy()

    for key, value in override_config.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = merge_configs(merged[key], value)
        else:
            merged[key] = value

    return merged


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

    # The command line's max_iterations and tolerance are the solve's explicit arguments, not merged into the
    # configuration: run_solver_from_cli hands them to the solve beside the config file's (#2922)

    # Execution parameters
    config["execution"] = {"verbose": args.verbose and not args.quiet}

    # I/O parameters
    config["io"] = {"output": args.output, "save_config": args.save_config}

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
    solve_parser = subparsers.add_parser("solve", help="Solve an MFG problem")
    solve_parser.add_argument(
        "problem_file",
        type=str,
        default=None,
        nargs="?",
        help="Python file defining the MFG problem class",
    )
    solve_parser.add_argument(
        "--problem-class",
        type=str,
        default="MFGProblem",
        help="Name of the problem class to instantiate",
    )

    # Config command
    config_parser = subparsers.add_parser("config", help="Configuration management")
    config_subparsers = config_parser.add_subparsers(dest="config_command")

    # Generate config
    gen_config = config_subparsers.add_parser("generate", help="Generate sample configuration")
    gen_config.add_argument("output_file", help="Output configuration file")
    gen_config.add_argument("--format", choices=["json", "yaml"], default="json")

    # Validate config
    val_config = config_subparsers.add_parser("validate", help="Validate configuration file")
    val_config.add_argument("config_file", help="Configuration file to validate")

    return parser


def _refuse_unread_keys(config: dict[str, Any], section: str, read: set[str]) -> None:
    """Refuse a key of `config[section]` that the CLI does not read, naming it, rather than ignore it (#3025)."""
    unread = sorted(set(config.get(section, {})) - read)
    if unread:
        raise InvalidConfigurationError(
            f"the configuration's {section} section holds {', '.join(unread)}, which the CLI does not read; "
            f"it reads {', '.join(sorted(read))}"
        )


def run_solver_from_cli(args: argparse.Namespace) -> None:
    """
    Run MFG solver based on command line arguments.

    Args:
        args: Parsed command line arguments

    Raises:
        ConfigurationError: If configuration loading or validation fails
        InvalidConfigurationError: If the configuration's ``solver`` section holds a key other than ``max_iterations``
            and ``tolerance``, or its ``execution`` section one other than ``verbose``, naming the key: nothing reads
            it (#3025)
        DataError: If results cannot be saved
        Exception: If solver execution fails
    """
    # Convert args to configuration
    config = args_to_config(args)

    # Load and merge config file if provided
    if args.config:
        try:
            file_config = load_config_file(args.config)
            config = merge_configs(file_config, config)
        except (FileNotFoundError, ValueError) as e:
            raise InvalidConfigurationError(f"Failed to load config file: {e}") from e

    _refuse_unread_keys(config, "solver", {"max_iterations", "tolerance"})
    _refuse_unread_keys(config, "execution", {"verbose"})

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
        # This is a simplified example - in practice, you'd load from problem_file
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

        # The config file's max_iterations and tolerance are the solve's config, set fields of its PicardConfig, and the
        # command line's are its explicit arguments: the solve reads each from its one statement, and refuses one given
        # both ways (#2922)
        from mfgarchon.config import MFGSolverConfig, PicardConfig

        stated = config.get("solver", {})
        exec_config = config["execution"]

        if exec_config["verbose"]:
            print("Solving MFG problem...")

        result = problem.solve(
            max_iterations=args.max_iterations,
            tolerance=args.tolerance,
            verbose=exec_config["verbose"],
            config=MFGSolverConfig(picard=PicardConfig(**stated)) if stated else None,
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

        # Save configuration if requested
        if config["io"]["save_config"]:
            save_config_file(config, config["io"]["save_config"])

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
    elif args.command == "config":
        if args.config_command == "generate":
            # Generate sample configuration
            sample_config = args_to_config(
                argparse.Namespace(
                    T=1.0,
                    Nt=50,
                    xmin=0.0,
                    xmax=1.0,
                    Nx=100,
                    max_iterations=None,
                    tolerance=None,
                    verbose=True,
                    quiet=False,
                    output=None,
                    save_config=None,
                    config=None,
                )
            )
            save_config_file(sample_config, args.output_file)
        elif args.config_command == "validate":
            try:
                config = load_config_file(args.config_file)
                print(f"Configuration file is valid: {args.config_file}")
                print(json.dumps(config, indent=2, default=str))
            except (FileNotFoundError, ValueError) as e:
                raise InvalidConfigurationError(f"Invalid configuration file: {e}") from e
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
