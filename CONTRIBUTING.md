# Contributing to MFGArchon

Thank you for your interest in contributing to the Mean Field Games Partial Differential Equations (MFGArchon) library! This guide will help you understand our development workflow and coding standards.

## Repository Structure

Our codebase follows a strict organizational pattern:

- **`mfgarchon/`** - Core package code only
- **`tests/`** - Unit and integration tests (no demos)
- **`examples/`** - The tutorials and example scripts, listed in `examples/README.md`
- **`benchmarks/`** - Scripts that time one part of the library each
- **`docs/`** - Documentation organized by category

## Code Style and Standards

### Import Conventions
```python
# Preferred imports for MFGArchon
from mfgarchon import MFGProblem, BoundaryConditions
from mfgarchon.types import NumericalScheme
from mfgarchon.config import MFGSolverConfig
from mfgarchon.utils.mfg_logging import get_logger, configure_research_logging
```

### Text and Symbol Standards
- **NO emojis in Python files** - Keep code comments in plain ASCII
- **UTF-8 math symbols allowed in docstrings**: Use `u/t`, `u` for mathematical notation
- **ASCII for output**: Use `||u - u_prev||` instead of `u - u_prev` in print statements

### Documentation Standards
- Use comprehensive docstrings with LaTeX mathematical notation
- Include examples: `$u(t,x)$` and `$m(t,x)$`
- Reference code locations: `file_path:line_number`

### Logging Standards
```python
from mfgarchon.utils.mfg_logging import get_logger, configure_research_logging

configure_research_logging("session_name", level="INFO")
logger = get_logger(__name__)
```

## Development Workflow

### Official Setup (Required)

**Pre-commit hooks** are mandatory for all contributors. This ensures consistent code quality across all contributions.

With [uv](https://docs.astral.sh/uv/), from the project root, this makes `.venv` with the package, the development tools, the
pinned Ruff and both git hooks. The hook that runs before a push also needs cvxpy, gmsh, torch and jax:

```bash
./scripts/setup_development.sh
source .venv/bin/activate
uv pip install cvxpy gmsh torch jax
```

In an environment of your own, with pip 25.1 or later:

```bash
pip install -e . --group dev
pip install "ruff==$(python scripts/update_ruff_version.py --print-current)" cvxpy gmsh torch jax
pre-commit install
```

Our `.pre-commit-config.yaml` uses **modern Ruff tooling** (10-100x faster than legacy tools):
- **Ruff Format**: Replaces Black for code formatting
- **Ruff Lint**: Replaces Pylint + flake8 + isort for linting
- **Safety checks**: Prevents common errors and large files

The pre-push hook runs the test suite and Mypy (`scripts/local_ci.sh`); a push that changes only text skips the suite.

This configuration is **the only supported approach** - it matches our CI/CD pipeline and provides optimal performance.

### Adding New Features
1. **Core functionality**: Add to appropriate `mfgarchon/` subdirectory
2. **Examples**: Add the script to the list in `examples/README.md`; it asserts that its solves converged
3. **Tests**: Add to `tests/unit/` or `tests/integration/`
4. **Documentation**: Update relevant `docs/` category
5. **Benchmarks**: Add performance analysis if applicable

### Code Quality Requirements
- Use type hints and comprehensive docstrings
- Include error handling and validation
- Support both interactive and non-interactive usage
- Follow mathematical notation conventions: `u(t,x)`, `m(t,x)`

### Testing
- Run something that would fail if your change were wrong, and say in the pull request what it was
- [tests/ADMISSION.md](tests/ADMISSION.md) says which tests are committed; before 1.0 they are few

## Mathematical Standards

### Notation Consistency
- **State variables**: `u(t,x)` for value function, `m(t,x)` for mass distribution
- **Equations**: Use LaTeX in docstrings, ASCII in code comments
- **Variables**: Consistent naming across modules

### Numerical Methods
- Document convergence properties and stability
- Include complexity analysis for new algorithms
- Provide benchmarks for performance-critical code

## Visualization Guidelines

### Plotting Standards
- **Primary**: Use Plotly for interactive plots when possible
- **Fallback**: Matplotlib with professional styling
- **Export**: Support both HTML (interactive) and PNG (static)
- **Mathematical notation**: Consistent u(t,x) and m(t,x) conventions

## Pull Request Process

1. **Fork** the repository and create a feature branch
2. **Implement** your changes following the coding standards
3. **Test** your changes thoroughly
4. **Document** new features and update relevant docs
5. **Submit** a pull request with clear description

### PR Requirements
- All tests must pass
- Code follows style guidelines
- The description follows [.github/PULL_REQUESTS.md](.github/PULL_REQUESTS.md)
- New features include documentation
- Mathematical notation is consistent
- No emojis in Python code files

## Quality Assurance

**Automated Quality Checks**: Our pre-commit hooks handle most quality assurance automatically. Every commit is automatically checked for:
- Code formatting (Ruff Format)
- Linting issues (Ruff Lint with auto-fix)
- Common errors and large files

**Manual Verification Checklist**:
- ✅ Pre-commit hooks installed and passing
- ✅ All imports work correctly
- ✅ File placement follows repository conventions
- ✅ Documentation updated for new features
- ✅ Examples execute successfully
- ✅ Mathematical notation follows `u(t,x)`, `m(t,x)` standards

## Getting Help

- Check existing documentation in `docs/`
- Review examples in `examples/`
- Look at existing code patterns in `mfgarchon/`
- Open an issue for questions or bug reports

## Mathematical Background

This library implements sophisticated Mean Field Games methods. Contributors should be familiar with:
- Partial differential equations
- Optimal control theory
- Numerical analysis
- Hamilton-Jacobi-Bellman equations

---

By contributing to MFGArchon, you agree to maintain these standards and help build a high-quality, research-grade mathematical software library.
