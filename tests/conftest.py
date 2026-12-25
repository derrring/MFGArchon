"""
Pytest configuration and shared fixtures for MFGarchon test suite.

This module provides common fixtures, test configuration, and utilities
used across the entire test suite.
"""

import contextlib
import functools
import importlib.metadata
import importlib.util
import logging
import os
import platform
import shutil
import sys
import tempfile
import textwrap
from collections.abc import Callable, Mapping
from pathlib import Path

import pytest

import numpy as np

# Issue #2090: select a headless matplotlib backend before pyplot is imported.
#
# `ConvergenceInfo.plot_convergence()` ends in a bare `plt.show()` and a unit test calls it. On a
# GUI backend with a foreground session that blocks until the window is dismissed, so the suite
# does not fail -- it waits. Measured here: that test exits 124 under a 60s cap, and passes in
# 0.03s under Agg. (On a machine with no foreground GUI session it completes slowly instead of
# blocking, so the symptom is environment-dependent; the cause is not.)
#
# Both interpreters used with this repository default to `macosx` -- the conda env the gate runs
# under and `uv run --group dev` alike -- so a headless backend is not something either
# environment supplies.
#
# `MPLBACKEND` is the mechanism: it is read when matplotlib is first imported, and this file is
# loaded at `pytest_load_initial_conftests`, before any test module and separately in every xdist
# worker. `use(..., force=True)` is belt-and-braces for a future plugin that imports matplotlib
# ahead of this file. No such plugin exists here today -- traced over a full-tree collection, the
# first matplotlib import in the process is this file -- so treat it as insurance, not as a
# measured necessity.
#
# `setdefault` so a backend can be forced deliberately; the `use()` call then follows whatever
# that resolved to rather than overriding it.
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib  # must follow the MPLBACKEND assignment above

try:
    matplotlib.use(os.environ["MPLBACKEND"], force=True)
except ValueError as _exc:  # an unusable MPLBACKEND must name itself, not kill the session
    raise RuntimeError(
        f"MPLBACKEND={os.environ['MPLBACKEND']!r} is not a backend matplotlib accepts. "
        f"The test suite needs a non-interactive one (Agg, pdf, svg, ps, pgf, template)."
    ) from _exc

# #3047: the suite runs the default comparisons, whatever the shell exports: with MFGARCHON_COMPARE_EVERY_READ=1, the tests
# that pin how the default compares go red. The tests of the diagnostic set the variable themselves.
os.environ.pop("MFGARCHON_COMPARE_EVERY_READ", None)

# Import main package components
from mfgarchon import MFGProblem
from mfgarchon.config import MFGSolverConfig
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.core.mfg_components import MFGComponents
from mfgarchon.factory import lq_mfg_initial_density, lq_mfg_terminal_cost
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc

# Issue #2152: `git -C <tmp>` does not override `GIT_DIR`, and a `pre-push` hook run from a LINKED
# WORKTREE has it set, pointing at the checkout being pushed. (Not "every hook": measured on git
# 2.50.1, a push from the main checkout or a subdirectory of it exports no `GIT_DIR` at all. The
# lanes in `.claude/worktrees/` are linked worktrees, which is why this fires for them and for
# nothing else.) Every fixture that builds a throwaway repository then operated on that checkout
# while looking isolated at each call site.
#
# Scrubbed once, here, rather than threaded through the ~20 `subprocess.run(["git", ...])` sites: a
# per-call scrub protects only the sites someone remembered to edit, and the next fixture is
# written by someone with no reason to know any of this.
#
# At MODULE level, not in a fixture. A session-scoped autouse fixture is instantiated at the first
# test *body*, and measured with a probe plugin, `GIT_DIR` is still set through `pytest_configure`,
# `pytest_sessionstart`, collection, and into `pytest_runtestloop`. No test module runs git at
# import today -- an AST sweep over every module-level statement in `tests/` finds zero -- but the
# argument for scrubbing the process rather than the call sites applies to collection too. conftest
# is loaded before collection and separately in every xdist worker, which is the same property the
# `MPLBACKEND` block above relies on.
#
# The variable list has one owner, `scripts/git_env.py`, loaded by path because `scripts/` is not a
# package and a path cannot be shadowed by an earlier `sys.path` entry.
_GIT_ENV_SPEC = importlib.util.spec_from_file_location(
    "_mfgarchon_git_env", Path(__file__).resolve().parents[1] / "scripts" / "git_env.py"
)
_GIT_ENV = importlib.util.module_from_spec(_GIT_ENV_SPEC)
_GIT_ENV_SPEC.loader.exec_module(_GIT_ENV)
_GIT_ENV.scrub_process_env()


# =============================================================================
# Default Components for Testing (Issue #670, #673: explicit specification required)
# =============================================================================


def _default_hamiltonian():
    """Default class-based Hamiltonian for tests (Issue #673)."""
    return SeparableHamiltonian(
        control_cost=QuadraticControlCost(control_cost=1.0),
        coupling=lambda m: m,
        coupling_dm=lambda m: 1.0,
    )


def _default_test_components(Lx: float = 1.0) -> MFGComponents:
    """
    Default MFGComponents for shared test fixtures.

    Uses LQ MFG problem components for well-tested behavior.

    Args:
        Lx: Domain length for terminal cost scaling

    Returns:
        MFGComponents with Gaussian initial density and quadratic terminal cost
    """
    return MFGComponents(
        hamiltonian=_default_hamiltonian(),
        m_initial=lq_mfg_initial_density(),
        u_terminal=lq_mfg_terminal_cost(Lx=Lx),
    )


#: The volatility whose D = sigma^2/2 is 0.1, the network FP's diffusion before #1472 removed its own default: the
#: network tests that relied on that default solve at it
NETWORK_VOLATILITY = float(np.sqrt(0.2))


def network_model_form(
    network, *, T, Nt, volatility, hamiltonian=None, m_initial=None, u_terminal=None, cls=None, **problem_kw
):
    """A problem on ``network`` in the model form, the one way to declare a network MFG (#1472): ``hamiltonian``, else
    a default ``NetworkHamiltonian``; the conditions, read at each node with the node as ``x``, else the uniform density
    and a zero terminal value; and ``volatility``, which every network solver reads as ``D = sigma^2/2``. It has no
    default, so each test states the diffusion it solves at."""
    from mfgarchon import Conditions, MFGProblem, Model
    from mfgarchon.extensions.topology import NetworkHamiltonian

    n = network.num_nodes
    return (cls or MFGProblem)(
        model=Model(hamiltonian=NetworkHamiltonian() if hamiltonian is None else hamiltonian, volatility=volatility),
        domain=network,
        conditions=Conditions(
            m_initial=m_initial or (lambda x: 1.0 / n), u_terminal=u_terminal or (lambda x: 0.0), T=T
        ),
        Nt=Nt,
        **problem_kw,
    )


# =============================================================================
# Test Configuration
# =============================================================================


def pytest_configure(config):
    """Configure pytest with custom markers and settings."""
    # Core test type markers
    config.addinivalue_line("markers", "unit: Unit tests (fast, isolated)")
    config.addinivalue_line("markers", "integration: Integration tests (slower, cross-component)")
    config.addinivalue_line("markers", "performance: Performance tests (may be slow)")
    config.addinivalue_line("markers", "mathematical: Mathematical property validation tests")
    config.addinivalue_line("markers", "slow: Slow tests (may take >30 seconds)")

    # Test tier markers (for CI pipeline control)
    config.addinivalue_line("markers", "tier1: Fast unit tests (<1s) - run on every commit")
    config.addinivalue_line("markers", "tier2: Medium tests (1-30s) - run on PRs")
    config.addinivalue_line("markers", "tier3: Slow integration tests (>30s) - run on merge to main")
    config.addinivalue_line("markers", "tier4: Performance/stress tests - run weekly or manually")

    # Domain-specific markers
    config.addinivalue_line("markers", "network: Tests requiring network/graph geometry")
    config.addinivalue_line("markers", "stochastic: Tests for stochastic MFG solvers")
    config.addinivalue_line("markers", "numerical: Tests for numerical algorithms")


#: Set at collection on a test whose function name says slow but which carries no `slow` marker.
UNDECLARED_SLOW = pytest.StashKey[bool]()


def says_slow(name: str) -> bool:
    """Whether ``slow`` is one of the underscore-separated words of a test function's name."""
    return "slow" in name.split("_")


def undeclared_slow_names(items) -> list[str]:
    """Node IDs of tests whose function name says slow but which carry no `slow` marker.

    The marker is the declaration (#1875). A rule here once marked every test whose NAME contained
    "large", "slow" or "benchmark" as slow, and the gate deselects `slow`: a descriptive name removed a
    fast test from the gate with nothing at the test to show it. At `bfdab257` it held 31 fast cases
    out of the gate, among them #1684's pin of `MultiPopulationResult.errors`. A name may still say
    slow; it then has to be declared.
    """
    return [
        item.nodeid
        for item in items
        if says_slow(getattr(item, "originalname", item.name)) and item.get_closest_marker("slow") is None
    ]


def pytest_collection_modifyitems(config, items):
    """Add markers based on test paths, and flag a test whose name says slow without the marker."""
    undeclared = set(undeclared_slow_names(items))
    for item in items:
        if item.nodeid in undeclared:
            item.stash[UNDECLARED_SLOW] = True
        # Add markers based on test file paths
        test_path = str(item.fspath)

        if "/unit/" in test_path:
            item.add_marker(pytest.mark.unit)
        elif "/integration/" in test_path:
            item.add_marker(pytest.mark.integration)
        elif "/performance/" in test_path:
            item.add_marker(pytest.mark.performance)
        elif "/mathematical/" in test_path:
            item.add_marker(pytest.mark.mathematical)


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    """Fail a test flagged at collection, so it fails where it runs, under xdist or not.

    First, before pytest's skipping plugin: once that plugin has read an ``xfail`` marker, it reports
    a setup failure as an expected failure, and a flagged test marked xfail would read XFAIL.
    """
    if item.stash.get(UNDECLARED_SLOW, False):
        pytest.fail(
            "rename this test, or declare it with @pytest.mark.slow: its name says slow, it carries no "
            "slow marker, and the gate selects by marker, not by name (#1875)",
            pytrace=False,
        )


# =============================================================================
# Problem Fixtures
# =============================================================================


@pytest.fixture
def tiny_problem():
    """Very small problem for quick tests."""
    geometry = TensorProductGrid(
        bounds=[(0.0, 1.0)], Nx_points=[6], boundary_conditions=no_flux_bc(dimension=1)
    )  # Nx=5 -> 6 points
    return MFGProblem(
        geometry=geometry,
        Nt=3,
        T=0.1,
        components=_default_test_components(Lx=1.0),
    )


@pytest.fixture
def small_problem():
    """Small problem for unit tests."""
    geometry = TensorProductGrid(
        bounds=[(0.0, 1.0)], Nx_points=[11], boundary_conditions=no_flux_bc(dimension=1)
    )  # Nx=10 -> 11 points
    return MFGProblem(
        geometry=geometry,
        Nt=5,
        T=0.5,
        components=_default_test_components(Lx=1.0),
    )


@pytest.fixture
def medium_problem():
    """Medium problem for integration tests."""
    geometry = TensorProductGrid(
        bounds=[(0.0, 1.0)], Nx_points=[26], boundary_conditions=no_flux_bc(dimension=1)
    )  # Nx=25 -> 26 points
    return MFGProblem(
        geometry=geometry,
        Nt=12,
        T=1.0,
        components=_default_test_components(Lx=1.0),
    )


@pytest.fixture
def large_problem():
    """Large problem for performance tests."""
    geometry = TensorProductGrid(
        bounds=[(0.0, 1.0)], Nx_points=[51], boundary_conditions=no_flux_bc(dimension=1)
    )  # Nx=50 -> 51 points
    return MFGProblem(
        geometry=geometry,
        Nt=25,
        T=2.0,
        components=_default_test_components(Lx=1.0),
    )


@pytest.fixture(
    params=[
        {"Nx_points": 11, "Nt": 5, "T": 0.5},  # Nx=10 -> 11 points
        {"Nx_points": 16, "Nt": 8, "T": 1.0},  # Nx=15 -> 16 points
        {"Nx_points": 21, "Nt": 10, "T": 1.5},  # Nx=20 -> 21 points
    ]
)
def parametrized_problem(request):
    """Parametrized problem fixture for testing multiple configurations."""
    params = request.param
    geometry = TensorProductGrid(
        bounds=[(0.0, 1.0)], Nx_points=[params["Nx_points"]], boundary_conditions=no_flux_bc(dimension=1)
    )
    return MFGProblem(
        geometry=geometry,
        Nt=params["Nt"],
        T=params["T"],
        components=_default_test_components(Lx=1.0),
    )


@pytest.fixture(params=[0.1, 0.5, 1.0, 2.0])
def diffusion_coefficient(request):
    """Parametrized diffusion coefficient for testing."""
    return request.param


# =============================================================================
# Configuration Fixtures
# =============================================================================


@pytest.fixture
def default_config():
    """Default MFGSolverConfig for testing."""
    return MFGSolverConfig()


# =============================================================================
# Data Fixtures
# =============================================================================


@pytest.fixture
def deterministic_arrays():
    """Deterministic arrays for reproducible tests."""
    np.random.seed(42)  # Fixed seed for reproducibility
    # Note: shapes match small_problem (Nx=10→11 points) and medium_problem (Nx=25→26 points)
    return {
        "U_small": np.random.rand(6, 11),  # (Nt+1, Nx+1) for small problem
        "M_small": np.random.rand(6, 11),
        "U_medium": np.random.rand(13, 26),  # (Nt+1, Nx+1) for medium problem
        "M_medium": np.random.rand(13, 26),
    }


@pytest.fixture
def valid_test_matrices():
    """Valid test matrices with proper physical properties."""
    np.random.seed(123)

    # Create density matrix with mass conservation
    M = np.random.rand(11, 21)
    M = np.maximum(M, 0)  # Ensure non-negativity
    # Normalize each time slice to conserve mass
    for t in range(M.shape[0]):
        if np.sum(M[t, :]) > 0:
            M[t, :] /= np.sum(M[t, :])

    # Create value function matrix
    U = np.random.rand(11, 21) * 10 - 5  # Range [-5, 5]

    return {"U": U, "M": M}


@pytest.fixture
def boundary_conditions():
    """Standard boundary condition configurations."""
    return {
        "dirichlet": {"type": "dirichlet", "value": 0.0},
        "neumann": {"type": "neumann", "derivative": 0.0},
        "periodic": {"type": "periodic"},
        "mixed": {"type": "mixed", "left": "dirichlet", "right": "neumann"},
    }


# =============================================================================
# File System Fixtures
# =============================================================================


@pytest.fixture
def temp_directory():
    """Temporary directory for file operations."""
    temp_dir = tempfile.mkdtemp()
    yield Path(temp_dir)
    shutil.rmtree(temp_dir)


@pytest.fixture
def test_output_dir(temp_directory):
    """Test output directory with subdirectories."""
    output_dir = temp_directory / "test_output"
    output_dir.mkdir()

    # Create subdirectories
    (output_dir / "results").mkdir()
    (output_dir / "plots").mkdir()
    (output_dir / "reports").mkdir()

    return output_dir


# =============================================================================
# Solver Fixtures
# =============================================================================


@pytest.fixture(params=["fixed_point"])
def solver_type(request):
    """Parametrized solver type for testing."""
    return request.param


# =============================================================================
# Mathematical Properties Fixtures
# =============================================================================


@pytest.fixture
def tolerance_levels():
    """Different tolerance levels for testing convergence."""
    return {"strict": 1e-8, "normal": 1e-6, "relaxed": 1e-4, "loose": 1e-2}


@pytest.fixture
def convergence_criteria():
    """Different convergence criteria configurations."""
    return {
        "standard": {"relative_tolerance": True, "absolute_tolerance": False},
        "absolute": {"relative_tolerance": False, "absolute_tolerance": True},
        "combined": {"relative_tolerance": True, "absolute_tolerance": True},
    }


# =============================================================================
# Utility Fixtures
# =============================================================================


@pytest.fixture
def performance_timer():
    """Timer utility for performance testing."""
    import time

    class Timer:
        def __init__(self):
            self.start_time = None
            self.end_time = None

        def start(self):
            self.start_time = time.time()

        def stop(self):
            self.end_time = time.time()
            return self.elapsed

        @property
        def elapsed(self):
            if self.start_time is None:
                return 0
            end = self.end_time or time.time()
            return end - self.start_time

    return Timer()


@pytest.fixture
def memory_tracker():
    """Memory usage tracker for performance testing."""
    import psutil

    class MemoryTracker:
        def __init__(self):
            self.process = psutil.Process()
            self.start_memory = None
            self.peak_memory = 0

        def start(self):
            self.start_memory = self.process.memory_info().rss / 1024 / 1024  # MB
            self.peak_memory = self.start_memory

        def update(self):
            current_memory = self.process.memory_info().rss / 1024 / 1024
            self.peak_memory = max(self.peak_memory, current_memory)
            return current_memory

        @property
        def current_mb(self):
            return self.process.memory_info().rss / 1024 / 1024

        @property
        def increase_mb(self):
            if self.start_memory is None:
                return 0
            return self.current_mb - self.start_memory

    return MemoryTracker()


# =============================================================================
# Mock and Stub Fixtures
# =============================================================================


@pytest.fixture
def mock_convergence_result():
    """Mock convergence result for testing."""
    return {
        "converged": True,
        "iterations": 15,
        "final_error": 1e-7,
        "error_history": [1e-1, 3e-2, 8e-3, 2e-3, 5e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6, 3e-7, 1e-7],
        "convergence_rate": 0.3,
        "execution_time": 2.5,
    }


@pytest.fixture
def mock_failed_convergence():
    """Mock failed convergence result for testing error handling."""
    return {
        "converged": False,
        "iterations": 50,
        "final_error": 1e-3,
        "error_history": [1e-1, 5e-2, 2e-2, 1e-2, 5e-3, 2e-3, 1e-3],
        "convergence_rate": None,
        "execution_time": 10.0,
        "failure_reason": "Maximum iterations reached",
    }


# =============================================================================
# Parameterized Test Data
# =============================================================================


@pytest.fixture(
    params=[
        (10, 5, 0.5),  # Small problem
        (20, 10, 1.0),  # Medium problem
        (30, 15, 1.5),  # Large problem
    ]
)
def problem_dimensions(request):
    """Parametrized problem dimensions (Nx, Nt, T)."""
    return request.param


@pytest.fixture(
    params=[
        {"max_iterations": 10, "tolerance": 1e-4},
        {"max_iterations": 20, "tolerance": 1e-6},
        {"max_iterations": 50, "tolerance": 1e-8},
    ]
)
def newton_parameters(request):
    """Parametrized Newton solver parameters."""
    return request.param


# =============================================================================
# Session-Scoped Fixtures
# =============================================================================


@pytest.fixture(scope="session")
def reference_solutions():
    """Reference solutions for validation (computed once per session)."""
    # This would load or compute reference solutions
    # For now, return empty dict - implement as needed
    return {}


@pytest.fixture(scope="session")
def performance_baselines():
    """Performance baselines for regression testing."""
    return {
        "small_problem_time": 1.0,  # seconds
        "medium_problem_time": 5.0,  # seconds
        "memory_per_dof": 1e-6,  # MB per degree of freedom
    }


# =============================================================================
# Log capture for mfgarchon loggers (Issue #2083)
# =============================================================================


class _RecordCollector(logging.Handler):
    """Appends every record it is handed to a list owned by the capture object.

    It carries no level of its own: ``at_level`` sets the level on the logger, which is the
    one owner for the threshold (#2083).

    The measurement first offered for this was a null result with no positive control --
    loosening the handler to level 0 killed no test, which it could not have done, since the
    logger's own level already filtered everything below. The control that discriminates runs
    the other way: *tightening* the collector to CRITICAL kills 10 of the 16 tests here. So the
    handler level was reachable, and the honest reason to drop it is single-ownership, not
    inertness. It is also not universally true that the logger's level decides: a *propagating*
    descendant delivers its records to this handler without the target logger's level being
    consulted. No logger under an mfgarchon name propagates today -- they are all created
    through ``get_logger`` -- so this is a limit to know, not a live hole.
    """

    def __init__(self, records: list[logging.LogRecord]):
        super().__init__()
        self._records = records

    def emit(self, record: logging.LogRecord) -> None:
        self._records.append(record)


class MFGLogCapture:
    """Capture records from an mfgarchon logger, where plain ``caplog`` is unreliable (#2083).

    ``MFGLogger._setup_logger`` sets ``propagate = False`` on every logger it configures
    (``mfgarchon/utils/mfg_logging/logger.py:211``), so no mfgarchon record reaches the root
    logger. What ``caplog`` does about that differs by pytest version, and the two versions in
    use here disagree -- which is why six test modules each grew their own collector:

    - pytest 8.4.1 (``uv run --group dev``): ``catching_logs.__enter__`` attaches the capture
      handler to the root logger only. **No mfgarchon record is visible, ever**, whatever the
      logger's creation site. On this version ``propagate = False`` is the whole story.
    - pytest 9.1.1 (the gate interpreter): it also attaches to every non-propagating logger
      **that already exists** when ``catching_logs.__enter__`` runs. That sweep runs once per
      test PHASE (setup / call / teardown), so the discriminator is not "module level vs
      inside a function" -- a logger created in a *fixture* is visible in the test body,
      measured -- it is whether the logger existed before this phase's sweep. A logger born
      mid-solve is not, which was FP-GFDM's case (``fp_gfdm.py`` at f1b74f3d created its only logger
      inside the solve; withdrawn in #2583). pytest's own comment names this
      gap: the sweep "will miss loggers that *become* non-propagating after the ``__enter__``",
      and ``MFGLogger`` sets ``propagate`` at creation.

    So on 9.1.1 the same test passes or fails on whether an earlier test in the same worker
    created the logger first. 34 of the package's 104 ``get_logger`` calls are inside a
    function; 15 of those are consumer-side and 12 have ``fp_gfdm``'s shape, the rest being
    ``mfg_logging``'s own plumbing.

    This attaches to the emitting logger on demand, so it depends on neither the version nor
    the order.

    The API mirrors ``caplog`` so uses read the same, with one difference: ``logger=`` is
    required. There is no root to fall back to, and the no-argument form would capture nothing
    silently. Note what that does **not** cover: a name that is merely *wrong* captures nothing
    just as silently, and this fixture does **not** catch it -- see ``at_level``'s docstring for
    the two guards that were tried, why both were removed, and the discipline that replaces them.

    ```python
    def test_the_drift_is_reported(mfg_caplog):
        with mfg_caplog.at_level(logging.WARNING, logger="mfgarchon.alg....fp_gfdm"):
            solver.solve_fp_system(m0, drift)
        assert mfg_caplog.records
    ```

    ``records`` holds what arrived at or above the level ``at_level`` was given, in order,
    across every ``at_level`` block since the last ``clear()``.
    """

    def __init__(self) -> None:
        self.records: list[logging.LogRecord] = []
        self._active: set[str] = set()

    @property
    def messages(self) -> list[str]:
        """The formatted message of each captured record."""
        return [record.getMessage() for record in self.records]

    def clear(self) -> None:
        self.records.clear()

    @contextlib.contextmanager
    def at_level(self, level: int, logger: str):
        """Collect records of `level` and above emitted through the logger named `logger`.

        The logger is the object production code emits on -- ``MFGLogger.get_logger`` is
        ``logging.getLogger`` plus a cache, so both return the same instance. This takes it the
        plain way, which leaves the logger's configuration untouched.

        **A wrong name captures nothing, silently, and this fixture does not stop it.** That is
        the shape a typo takes: `assert not mfg_caplog.records` is satisfied by a misspelt
        logger exactly as it is by a solve that did not warn, and nothing here can tell them
        apart. The discipline that does: **pair every absence assertion with a presence
        assertion on the same logger name**, so a typo fails the presence half loudly. Five of
        the six absence assertions in this repository already do.

        Two guards against it were built and both were removed, because each re-created the
        order-dependence this fixture exists to remove (#2083, and the issue tracking a sound
        design):

        - *Refuse a name the package has never handed out, if the block captured nothing.*
          Fires on a correct absence assertion over a logger created inside a function --
          `fp_gfdm` and `mfg_problem` have no module-level `get_logger` -- so the verdict moved
          with whether an earlier test in the same worker had run a solve. Its cleanup also
          popped the name out of `logging.Logger.manager.loggerDict`, orphaning live loggers.
        - *Refuse a name that is neither a module path nor already registered.* Measured, **10 of
          11** logger names this package actually uses are not module paths (`MFGSolver`,
          `mfgarchon.performance`, `mfgarchon.solvers`, `mfgarchon.solvers.<class>`,
          `__name__ + ".PluginManager"`, ...) -- the one that is comes from a demo function -- so
          they fell through to the registry arm and the verdict moved with test order again. And `importlib.util.find_spec`
          imports every parent package to answer: one refused name under
          `mfgarchon.operators.level_set.*` left **+10** loggers and **+8** registry entries
          behind, first-call-only.
        """
        if not isinstance(logger, str) or not logger:
            raise ValueError(
                "mfg_caplog.at_level needs the name of the logger to capture: "
                "at_level(logging.WARNING, logger='mfgarchon.alg.numerical....'). "
                "There is no root fallback -- mfgarchon loggers do not propagate (#2083)."
            )
        if logger in self._active:
            raise RuntimeError(
                f"mfg_caplog is already capturing {logger!r} in an enclosing block. Two "
                f"collectors on one logger append the same record twice, which silently "
                f"doubles any count assertion. Use one block, or capture a different logger."
            )

        # `logging.getLogger`, NOT the package's `get_logger`. They return the SAME object
        # (`MFGLogger.get_logger` is `logging.getLogger` plus a cache -- verified), but
        # `get_logger` also CONFIGURES a logger it has not seen: `_setup_logger` clears handlers,
        # sets the level, attaches a StreamHandler and sets `propagate = False`
        # (`utils/mfg_logging/logger.py:189-211`). A capture helper has no business doing that,
        # and undoing it took three revisions and three review rounds to get wrong three ways.
        # Not calling it removes the problem instead of restoring from it: nothing is configured,
        # nothing is cached in `MFGLogger._loggers`, and after the `finally` below the logger is
        # byte-for-byte as it was found. Measured on a name the package had never used:
        # `handlers=0 level=0 propagate=True` after the block, and a later production
        # `get_logger` still configures it normally.
        target = logging.getLogger(logger)
        handler = _RecordCollector(self.records)
        previous_level = target.level
        # Level first: an unusable level must raise before anything has been mutated.
        target.setLevel(level)
        target.addHandler(handler)
        self._active.add(logger)
        try:
            yield self
        finally:
            self._active.discard(logger)
            target.removeHandler(handler)
            target.setLevel(previous_level)


@pytest.fixture
def mfg_caplog() -> MFGLogCapture:
    """``caplog`` for mfgarchon loggers, independent of pytest version and logger creation
    order (Issue #2083). See :class:`MFGLogCapture`."""
    return MFGLogCapture()


@pytest.fixture
def still_refused():
    """One owner for the class-3 defect-pin idiom: assert a refusal, and make its DISAPPEARANCE an
    instruction rather than a bare red (#2257).

    ``pytest.raises`` reports "DID NOT RAISE", which says something broke but not that the something
    is this pin's own success condition. This replaces it, so the failure message carries the
    retirement condition.

    **"Nothing was raised" has more causes than "the capability landed."** Measured three times in
    one session (#2283, #2288), each caught by an independent reviewer and never by the author, the
    second written inside the commit fixing the first: a message named a cause the pin did not
    observe, and its instruction was then wrong. Once, replacing a helper's body with ``return None``
    produced a byte-identical message declaring that a different, unrelated fix had landed.

    So the message is not a string the caller writes. It is rendered from what the pin **observed**
    and the **causes** that could produce it:

    - ``observed`` -- what the pin saw, as an observation.
    - ``causes`` -- ``{cause: instruction}``, at least two, because a single-cause message is the
      defect above. One is allowed only with ``premise`` or ``excluded``.
    - ``premise`` -- a callable that establishes the guarded path was reached. It runs in a
      ``finally`` **inside** the block, so it executes on the raising and the non-raising path
      alike and precedes the interpretation. A check placed after the ``with`` does not run on the
      path that prints the message, because ``pytest.fail`` propagates out of the context manager --
      which is what incident #1 was.
    - ``excluded`` -- a sentence naming what already rules the other causes out, when that is a
      preceding assertion rather than a callable.

    **The contract is enforced when the block is ENTERED, on every green run**, not when the pin
    finally retires. (`@contextlib.contextmanager` defers the body, so constructing the manager
    validates nothing -- entering it does.) A check that only fires at retirement is one nobody
    meets for years.

    **What this cannot do, measured rather than assumed.** An earlier draft also refused an
    ``observed`` that concluded rather than observed, by matching words. Every evasion tried walked
    past it -- rewording dodges a word list, one cause restated twice satisfies the count, and
    ``excluded`` can simply be false -- and it caught nothing the structural rule did not. It was
    dropped: a gate that reads as protection while providing none is this fixture's own subject.
    Nothing here finds a **missing** cause, and a no-op ``premise`` satisfies the single-cause gate
    while establishing nothing -- the ``excluded``-can-be-false hole on the channel that reads as a
    mechanism rather than as an assertion. What this buys is narrow and worth stating exactly: the
    single-cause message, which is the shape all three incidents took, becomes an act of commission
    rather than of omission, and every claim in the rendered text is attributable to a caller.

    ``exc_type`` selects the refusal to catch. Two things about it, both measured rather than
    assumed. **A tuple works and the annotation says it does not**: ``except`` accepts one and
    nothing else here reads ``exc_type``, so ``exc_type=(ValueError, TypeError)`` runs correctly;
    mypy rejects it against ``type[Exception]`` -- and nothing checks that, for a reason
    no configuration change reaches. The gate runs mypy over ``mfgarchon/config`` only, but widening
    that would not help: the fixture arrives as an **unannotated parameter**, so it is ``Any``, and a
    call through ``Any`` is unchecked whatever else is set. Measured on the real shape against a
    control that fires under both settings -- flipping ``check_untyped_defs`` moves an untyped def
    calling the helper *directly* and does not move the call through the fixture parameter at all.
    An earlier version named ``check_untyped_defs = false`` as the cause; that was the mechanism for
    a different line. The annotation is documentation, and a tuple violating it passes silently. **A broad ``exc_type`` can no longer swallow a premise's failure**, though an
    earlier version of this paragraph said it could: since ``premise()`` moved to the ``finally`` of
    the same ``try`` the handler is attached to (#2290), the handler is already past when it runs.
    Measured over ``NotImplementedError``, ``AssertionError``, ``Exception`` and ``BaseException``:
    the premise's ``AssertionError`` escapes in every case. ``test_gpu_particle_refuses_absorbing_bc_1910.py``
    relies on that, and it is now structural rather than a convention its callers must respect.
    """

    @contextlib.contextmanager
    def _still_refused(
        match: str,
        *,
        observed: str,
        causes: dict[str, str],
        premise: Callable[[], None] | None = None,
        premise_establishes: str | None = None,
        excluded: str | None = None,
        exc_type: type[Exception] = NotImplementedError,
    ):
        def _blank(value: object) -> bool:
            """One predicate for every channel (#2290).

            `not X` and `not str(X).strip()` were used for the same job on different arguments, so a
            single space walked past three gates installed in consecutive rounds: `excluded=" "`
            restored the bare single-cause message, `premise_establishes=" "` put the fixture's voice
            back, and `match=" "` made the pin green on an unrelated refusal. Cause KEYS were not
            checked at all. Measured, all four.
            """
            # `value is None` first: `str(None)` is the truthy `"None"`, so a bare
            # `not str(value).strip()` reports the absent argument as PROVIDED and every gate that
            # tests it stops firing. Caught by this file's own pins within a minute of writing it.
            return value is None or not str(value).strip()

        if _blank(match):
            raise ValueError(
                "`match` is required: an empty string matches any refusal of the right type, so the "
                "pin goes green on a refusal for an entirely different reason (#2290)."
            )
        if _blank(observed):
            raise ValueError("`observed` is required: state what the pin SAW, not what it concludes.")
        if not isinstance(causes, Mapping):
            # A list passes `not causes` and `len(causes) < 2` and then dies with
            # `AttributeError: 'list' object has no attribute 'items'` in the renderer -- which runs
            # ONLY on the retirement path, so the pin would be green for years and then destroy its
            # own instruction at the one moment it exists for. That is the failure this fixture's
            # own docstring claims to prevent, so it is checked here rather than there (#2290).
            raise TypeError(f"`causes` must be a mapping of cause -> instruction, not {type(causes).__name__}.")
        if not causes:
            raise ValueError("`causes` must name at least one cause, each with its instruction.")
        blank = [c for c, i in causes.items() if _blank(c) or _blank(i)]
        if blank:
            raise ValueError(
                f"every cause needs a name and an instruction; these are blank: {blank}. Two causes with "
                "empty instructions satisfy the count and render `  * a --`, which defeats the class-3 "
                "rule that the failure message IS the instruction (#2290)."
            )
        if premise is None and premise_establishes is not None:
            raise ValueError("`premise_establishes` without `premise` is never rendered; drop one or add the other.")
        if premise is not None and _blank(premise_establishes):
            raise ValueError(
                "`premise` requires `premise_establishes`: this fixture knows only that a callable "
                "returned, not what that proves. Name what it establishes so the rendered claim is "
                "yours and a reader can check it (#2290)."
            )
        if len(causes) < 2 and premise is None and _blank(excluded):
            raise ValueError(
                "A single-cause retirement message is refused (#2288). 'The refusal stopped' has "
                "more causes than 'the capability landed'. Either name the others in `causes`, or "
                "pass `premise=` (a check that excludes them, run on both paths) or `excluded=` "
                "(a sentence naming what already rules them out)."
            )

        raised: Exception | None = None
        try:
            yield
        except exc_type as exc:
            raised = exc
        finally:
            # In the `finally` of the SAME try, so `except exc_type` above cannot see it. With the
            # premise nested inside instead, a premise raising `exc_type` was captured as the
            # guard's refusal: the pin passed GREEN having measured nothing, and `match` was checked
            # against the premise's exception rather than the guard's (#2290 review, case 7).
            # Both paths still reach it, which is the property `premise` exists for.
            if premise is not None:
                premise()

        # Captured and re-read outside the handler rather than asserted inside it: PT017 wants
        # `pytest.raises` there, and `pytest.raises` is the thing this helper exists to replace.
        if raised is None:
            lines = [observed, ""]
            lines.append(
                "That is the retirement condition ONLY if one of these holds. Check which:"
                if len(causes) > 1
                else "That is the retirement condition only if:"
            )
            for cause, instruction in causes.items():
                # Wrapped: the hand-written messages this replaced wrapped at ~100 columns, and
                # pytest prefixes every line with `E `. An artifact whose only job is to be read
                # should not emit a 250-character line (#2290 review).
                lines += textwrap.wrap(
                    f"{cause} -- {instruction}",
                    width=96,
                    initial_indent="  * ",
                    subsequent_indent="    ",
                )
            if excluded:
                lines += ["", *textwrap.wrap(f"Already ruled out: {excluded}", width=96)]
            # The caller's sentence, not the fixture's. An earlier version rendered "so the guarded
            # path was reached" from the fixture's own voice -- a conclusion it cannot observe, since
            # it knows only that a callable returned. `premise=lambda: None` printed it (#2290).
            if premise is not None:
                lines += ["", *textwrap.wrap(f"The premise check ran and passed: {premise_establishes}.", width=96)]
            pytest.fail("\n".join(lines))
        assert match in str(raised), f"refused, but not for the pinned reason: {raised}"

    return _still_refused


# =============================================================================
# Cleanup Utilities
# =============================================================================


@pytest.fixture(autouse=True)
def cleanup_numpy_state():
    """Automatically cleanup numpy random state after each test."""
    yield
    # Reset numpy random state to avoid test interference
    np.random.seed(None)


@pytest.fixture(autouse=True)
def suppress_warnings():
    """Reset every warning filter at each test's teardown. The filters themselves are `pytest.ini`'s `filterwarnings`;
    two copies of its first two lines lived here, applied to the test call alone, and are gone (#2184).

    A side effect of the reset: a fixture torn down after it -- class-, module- or session-scoped, or a function-scoped
    one set up before it, such as `cleanup_numpy_state` above -- runs with none of `pytest.ini`'s filters."""
    import warnings

    yield

    # Reset warning filters
    warnings.resetwarnings()


# =============================================================================
# Test Data Validation
# =============================================================================


def validate_mfg_solution(U, M, problem):
    """Validate that U and M arrays represent a valid MFG solution."""
    # Check dimensions
    Nx_points = problem.geometry.get_grid_shape()[0]
    expected_shape = (problem.Nt + 1, Nx_points)
    assert U.shape == expected_shape, f"U shape {U.shape} != expected {expected_shape}"
    assert M.shape == expected_shape, f"M shape {M.shape} != expected {expected_shape}"

    # Check for NaN/Inf
    assert not np.any(np.isnan(U)), "U contains NaN values"
    assert not np.any(np.isnan(M)), "M contains NaN values"
    assert not np.any(np.isinf(U)), "U contains Inf values"
    assert not np.any(np.isinf(M)), "M contains Inf values"

    # Check physical properties
    assert np.all(M >= -1e-10), f"M contains negative values: min={np.min(M)}"

    # Check mass conservation (approximately)
    dx = problem.geometry.get_grid_spacing()[0]
    initial_mass = np.sum(problem.m_initial) * dx  # Issue #670: unified naming
    for t in range(problem.Nt + 1):
        current_mass = np.sum(M[t, :]) * dx
        mass_error = abs(current_mass - initial_mass)
        assert mass_error < 0.1, f"Mass conservation violated at t={t}: error={mass_error}"


# Export validation function for use in tests
__all__ = ["validate_mfg_solution"]


# --- warnings census (#2119) -------------------------------------------------------------------
#
# The gate runs pytest with `--disable-warnings`: the listing is 6,030 lines and 95.7% of
# everything the gate prints, and printing it every run for a year retired none of the 456 calls it
# was reporting. Suppressing it makes ignoring them CHEAPER, so it only stops being a regression in
# attention if something counts them instead. This writes the census; `scripts/check_warnings.py`
# ratchets it.
#
# `terminalreporter.stats["warnings"]` on the controller is COMPLETE under `-n auto` and under
# `--disable-warnings` alike -- verified against pytest's own printed listing at full scale, 225 of
# 225 both ways, and against the raw records, 5022 matched of 5022. So this costs no second suite
# run and needs no per-worker merge.
#
# But the hook does NOT run only on the controller, which an earlier version of this comment said.
# It runs in every xdist worker too -- instrumented, all ten of them, seeing 182 to 1958 warnings
# each -- and each writes the whole file. It came out right only because the controller's
# `pytest_sessionfinish` is a wrapper hook that yields before writing, so xdist has already joined
# the workers. Correct by ordering, asserted by nothing. The guard below makes it correct by
# construction.
#
# Off unless asked: writing a file on every ad-hoc `pytest` run would be a side effect nobody
# asked for, and a gate that silently rewrites its own input is how a ratchet stops ratcheting.
#: The distributions recorded in every warning census, one owner for the list. Distribution
#: names, not import names -- `scikit-fem` imports as `skfem`.
#:
TOOLCHAIN_NAMES = ("pytest", "numpy", "scipy", "scikit-fem", "torch", "cvxpy")


def _blas_of(module) -> str | None:
    """Which BLAS `module` was BUILT against, lowercased, or None if it will not say.

    Build-time metadata. Sufficient for a PyPI wheel, which bundles its BLAS, and blind in a conda
    environment, where numpy links a generic `libblas` and this reports the string `blas` -- the
    implementation lives in the conda build string, outside Python -- so this reports `blas` there
    and `accelerate` after the move, which is the transition being recorded even though the first
    value does not name an implementation.

    A runtime reading via `threadpoolctl.threadpool_info()` WOULD name it (measured: `openblas
    0.3.33` in this project's conda environment, where `show_config` says only `blas`). It is not
    recorded, because nothing in this project installs threadpoolctl: the field would be null in the
    environment being left AND in the one being moved to, and its thread count moves with
    `OMP_NUM_THREADS`, which `.uvrc` sets to 4 and `ci.yml` sets to 1 -- drift on an axis nobody
    changed, the exact reason the fuller platform string was rejected below. #2167 records what it
    would take to add it.

    Lowercased because numpy and scipy disagree on the case of the SAME implementation: measured on
    one PyPI environment, numpy reports `accelerate` and scipy reports `Accelerate`. Compared raw
    across a re-baseline, that reads as a package moving when nothing did.

    Both modules are read because they are built independently and can genuinely differ.
    """
    try:
        name = module.show_config(mode="dicts")["Build Dependencies"]["blas"]["name"]
        # `isinstance`, not truthiness. `b"openblas".lower()` SUCCEEDS and returns bytes, so the
        # try below never fires and `json.dumps(payload)` raises instead -- past the payload's
        # `except OSError`, out of `pytest_terminal_summary`, taking the whole summary with it.
        return name.lower() if isinstance(name, str) and name else None
    # INSIDE the try, deliberately. `.lower()` outside it turns a non-string name into an
    # AttributeError raised out of `pytest_terminal_summary`, which loses the whole census -- the
    # failure the guard exists to prevent, reintroduced one line below the guard. A bytes name was
    # worse still: it returned successfully and `json.dumps` then raised past the `except OSError`.
    except Exception:  # older show_config, a build without the metadata, a non-string, or no module
        return None


def _installed_version(name: str) -> str | None:
    """The installed version of one distribution, or None if it is not installed.

    `importlib.metadata.version` returns the FIRST match in sys.path order and is silent about
    the rest, so a stale .dist-info beside a current one records a version no code in the run
    used. `osqp` and `ruff` each carry two records in this environment; an editable reinstall adds
    and removes a second `mfgarchon` record under you, so the population is not stable enough to
    state a count in a comment. A wrong version here is worse than no version: it invents a package
    move, or hides a real one behind a stale pair. So take the distinct versions, and refuse to pick
    when there is more than one.

    **A record that will not say its version is not an absent package.** `importlib.metadata`
    swallows `PermissionError` and `FileNotFoundError` inside `read_text` and hands back an empty
    message, so `metadata["Version"]` is None and an earlier version of this function returned None
    -- the value that means "not installed". Four of five corruption modes did that, including
    `chmod 000`, the one `unreadable` is named for. The report then prints `numpy 2.4.6 -> <absent>`
    for an installed, working numpy, under the note saying its tests did not run.
    """
    try:
        records = list(importlib.metadata.distributions(name=name))
    except Exception:  # the search itself failed; not an answer about the package
        return "unreadable"
    if not records:
        return None
    try:
        # `.get`, not `[...]`. `Message.__getitem__` returns None for a missing header and emits
        # `DeprecationWarning: Implicit None on return values is deprecated` on 3.12+ -- so reading
        # a corrupt record the way this function exists to handle EMITS A WARNING FROM THE CENSUS
        # WRITER ITSELF, and the ratchet duly reported a new identity originating in this file.
        seen = sorted({v for v in (d.metadata.get("Version") for d in records) if v})
    except Exception:
        return "unreadable"
    if not seen:
        return "unreadable"
    return seen[0] if len(seen) == 1 else "ambiguous:" + "|".join(seen)


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    out = os.environ.get("MFGARCHON_WARNING_CENSUS")
    if not out or os.environ.get("PYTEST_XDIST_WORKER"):
        return

    import json
    import re

    root = Path(__file__).resolve().parent.parent
    # `{abs_path}:{line}: {Type}: {text}\n  {source}\n` -- pytest's own rendering.
    pattern = re.compile(r"^(?P<path>.+?):(?P<line>\d+): (?P<kind>\w*(?:Warning|Error)): (?P<text>.*)")

    census = {}
    for record in terminalreporter.stats.get("warnings", []):
        first = str(record.message).split("\n", 1)[0]
        m = pattern.match(first)
        if not m:
            continue
        raw = Path(m.group("path")).resolve()
        try:
            rel = str(raw.relative_to(root))
        except ValueError:
            # Outside the repo. Keeping the absolute path would put this machine's conda prefix
            # into a committed baseline -- 7 of 225 identities, enough to make it red everywhere
            # else. Normalised to a portable suffix rather than dropped: `_pytest/python.py`
            # raising PytestReturnNotNoneWarning is a warning about OUR tests.
            parts = raw.parts
            if "site-packages" in parts:
                rel = "site-packages/" + "/".join(parts[parts.index("site-packages") + 1 :])
            elif any(part.startswith("python3.") for part in parts):
                idx = next(i for i, part in enumerate(parts) if part.startswith("python3."))
                rel = "stdlib/" + "/".join(parts[idx + 1 :])
            else:
                rel = raw.name
        # NO LINE NUMBER in the identity. It is stable across runs and worthless across edits:
        # inserting one line at the top of a file moves every identity in it, so a line-keyed
        # ratchet would go red on any unrelated change. Measured on the real suite: keyed with the
        # line, two runs give 608 and 608; keyed without it, 315 and 315. Both stable, and only one
        # survives an edit. Same reason `check_citations.py` keys on symbols rather than counts.
        # DIGITS NORMALISED, then truncated to 40. Both were forced by measurement, and the first
        # two designs were falsified by the next sample:
        #
        #   raw text[:60]              315 / 318 / --     messages embed measurements
        #   digits->N, text[:60]       240 / 240 / 230    called stable on two samples; the third broke it
        #   digits->N, text[:40]       225 / 225 / 225
        #
        # 40 IS STABLE BY BEING COARSER, not by removing the variation, and that is a real cost:
        # against the 60-char key it merges 5 groups, of which about three are distinctions worth
        # having -- `signature 'legacy'` with `'neural'`, and Newton's "iteration budget" with
        # "residual stopped decreasing". A new warning differing from an existing one only past
        # character 40 of the same file and category will not raise a new identity.
        #
        # WHAT IS AND IS NOT ESTABLISHED. The embedded-measurement channel above is real and
        # closing it is what the normalisation does. An earlier version of this comment named a
        # second channel -- "the same warning renders with and without a `Reason: ...` suffix
        # between runs" -- and review measured that FALSE: both forms appear in the SAME run from
        # the same file, because they were two distinct decorated `__init__`s and the deprecation
        # decorator, deleted since, built the suffix from decoration-time constants.
        # So the 60-character key's instability channel is still UNEXPLAINED, and 40 characters is
        # justified by eleven agreeing full-suite runs plus the one channel that is understood --
        # not by a complete mechanism. Said plainly because the alternative is what put a
        # falsified "stable" into this file twice.
        #
        # The per-process warning registry does move OCCURRENCES with the distribution: 5021-5023
        # under `-n auto`, 5002 serial. It does not move the identity set -- serial and parallel
        # give the same 225.
        text = re.sub(r"\d+", "N", m.group("text"))[:40]
        key = f"{rel}\t{m.group('kind')}\t{text}"
        census[key] = census.get(key, 0) + 1

    # `tests_run` is provenance, not decoration. A `--collect-only` run reaches this hook and
    # writes a plausible 2-identity census; fed to the ratchet it reports 223 GONE and tells the
    # reader to re-baseline, which would destroy the baseline. Two such files were found on this
    # machine. `check_warnings.py` refuses a census whose `tests_run` is implausibly small.
    # The toolchain, for attribution rather than for gating (#2158). When the identity set moves,
    # the report could say THAT it moved and never WHY -- and the one time that mattered, a GATE RED
    # was attributed to pytest when five of its six moved identities came from elsewhere: cvxpy and
    # torch absent (tests skipped or not collected), numpy 2.2.6 against 2.4.6, and a solver
    # convergence difference. The only line naming a cause was about ruff.
    #
    # Each name carries its own warrant, and they are not the same strength. MEASURED moving an
    # identity in that comparison: cvxpy and torch (absent, so their tests skipped or were not
    # collected -- three of the six), numpy (2.2.6 against 2.4.6), pytest (9 added the check).
    # OWNS identities outright in the baseline, so a bump moves their text with no inference:
    # scikit-fem (3 of 224). osqp owned one too, until #1689 deleted the boundary buffer that emitted it,
    # and is no longer recorded. CO-VARYING only: scipy, named in
    # that comparison inside a disjunction with numpy and owning no identity, and python, the axis
    # that moved furthest (3.13 -> 3.12) with no single identity attributed to it.
    # Absent is recorded as null, which is itself a cause.
    try:
        import scipy
    except ImportError:  # scipy is a hard dependency, but the census must not die if it is broken
        scipy = None

    toolchain = {
        "python": ".".join(str(n) for n in sys.version_info[:3]),
        **{name: _installed_version(name) for name in TOOLCHAIN_NAMES},
        # Not distributions, so not in TOOLCHAIN_NAMES and not read by `_installed_version`.
        #
        # `platform` because `python 3.12.13` does not distinguish macOS from Linux, and the BLAS a
        # wheel carries is chosen by platform -- the same numpy version links Accelerate here and
        # OpenBLAS on linux. `pandas.show_versions()`, `polars.show_versions()` and scikit-learn's
        # all record it, and all three record the FULLER string (`platform.platform()`, e.g.
        # `macOS-26.5.2-arm64-arm-64bit`). The prior art is unanimous against this granularity and
        # saying otherwise would be a misreading of it.
        #
        # Coarse anyway, for one reason: the OS version selects a wheel, and the wheel's BLAS is
        # recorded directly below. A macOS upgrade that moves numpy from OpenBLAS to Accelerate
        # shows up as `numpy-blas` changing, which is the attribution wanted -- while the full
        # string churns on every point update, on an axis nobody changed.
        "platform": f"{sys.platform}-{platform.machine()}",
        # Both modules, because they are built independently and can differ. `np` is the module-level
        # import at the top of this file; a second `import numpy` here was redundant. No `is not None`
        # guard on scipy: `_blas_of(None)` already answers None, so the guard was defence against a
        # state the function handles.
        "numpy-blas": _blas_of(np),
        "scipy-blas": _blas_of(scipy),
    }

    payload = {
        "identities": sorted(census),
        "occurrences": sum(census.values()),
        "tests_run": sum(len(terminalreporter.stats.get(k, [])) for k in ("passed", "failed", "xfailed", "skipped")),
        "toolchain": toolchain,
    }
    if payload["tests_run"] == 0:
        # A session that ran nothing has nothing to census, and writing anyway DESTROYS a real one
        # (#2287). `scripts/local_ci.sh` exports MFGARCHON_WARNING_CENSUS and leaves it exported, so
        # every later pytest invocation in that run inherits it -- and `report_discrimination.py`
        # issues `pytest --collect-only` AFTER the ratchet has read the census. Measured: the gate's
        # own census went from 225 identities to 0 identities / 294 bytes, so `--write-baseline` --
        # which the ratchet's failure message instructs you to run -- could not be fed from the
        # artifact the gate had just produced.
        #
        # Guarded here rather than in that one caller because the next collect-only invocation would
        # rediscover it. `check_warnings.py`'s MIN_TESTS floor already refuses a census this thin;
        # what it cannot do is prevent the overwrite, which happens before it ever runs.
        #
        # A SMALL run still overwrites a large one. That is a different hazard, it was not measured
        # here, and the reader's floor catches it; widening this guard to cover it would be
        # speculative.
        return

    try:
        target = Path(out)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload, indent=2) + "\n")
    except OSError as exc:
        # Loud, and NOT fatal. An unwritable census path used to raise out of the hook, which ate
        # pytest's entire summary line -- the run ended at [100%] and a traceback, with both tests
        # passing and no way to tell from the output.
        print(f"\nwarning census NOT written to {out}: {exc}")


def periodic_user_grid(d, n, nodes):
    """A Cartesian grid that is not a `TensorProductGrid`: on [0, 1) per axis, the n nodes x = k / n, plus x = 1 when
    ``nodes`` is "inclusive". Every axis is periodic, through the grid it falls through to, and its BC conditions no
    face.

    It answers its own index maps and point count. Members it does not define fall through to an inclusive
    `TensorProductGrid` of (n + 1)^d nodes; on an exclusive grid an index map read from there would give that grid's
    answer, so the grid checks its own before it is used (#2916 review 2, B1)."""
    from mfgarchon.geometry.base import CartesianGrid
    from mfgarchon.geometry.boundary import BoundaryConditions

    m = n if nodes == "exclusive" else n + 1
    h = 1.0 / n
    axis = np.arange(m) * h
    inner = TensorProductGrid(bounds=[(0.0, 1.0)] * d, Nx_points=[n + 1] * d, periodic_dims=tuple(range(d)))
    mesh = np.meshgrid(*[axis] * d, indexing="ij")

    class UserGrid(CartesianGrid):
        dimension = property(lambda self: d)
        geometry_type = property(lambda self: inner.geometry_type)
        num_spatial_points = property(lambda self: m**d)
        coordinates = property(lambda self: tuple([axis] * d))
        bounds = property(lambda self: [(0.0, 1.0)] * d)
        Nx_points = property(lambda self: [m] * d)
        spacing = property(lambda self: [h] * d)

        def get_spatial_grid(self):
            return np.stack([g.ravel() for g in mesh], axis=1)

        def get_bounds(self):
            return np.zeros(d), np.ones(d)

        def get_problem_config(self):
            shape = (m,) * d
            bounds = [(0.0, 1.0)] * d
            return {"num_spatial_points": m**d, "spatial_shape": shape, "spatial_bounds": bounds,
                    "spatial_discretization": [m] * d, "legacy_1d_attrs": None}  # fmt: skip

        def get_grid_shape(self):
            return (m,) * d

        def get_grid_spacing(self):
            return [h] * d

        def get_boundary_conditions(self):
            return BoundaryConditions(dimension=d)

        def measure_weights(self, *args, **kwargs):
            """h per node; a repeated end node shares its h with the first."""
            w = np.full(m, h)
            if nodes == "inclusive":
                w[[0, -1]] = h / 2
            return functools.reduce(np.multiply.outer, [w] * d)

        def total_points(self):
            return m**d

        def get_index(self, multi_index):
            return int(np.ravel_multi_index(tuple(int(i) for i in multi_index), (m,) * d))

        def get_multi_index(self, flat_index):
            return tuple(int(i) for i in np.unravel_index(int(flat_index), (m,) * d))

        def get_collocation_points(self):
            return self.get_spatial_grid()

        def get_boundary_handler(self, *args, **kwargs):
            raise NotImplementedError

        def __getattr__(self, name):
            if name.startswith("__"):
                raise AttributeError(name)
            return getattr(inner, name)

    traits = set().union(*(getattr(base, "__protocol_attrs__", set()) for base in TensorProductGrid.__mro__))
    for name in sorted(traits - set(UserGrid.__dict__)):
        member = getattr(TensorProductGrid, name, None)
        if isinstance(member, property):
            setattr(UserGrid, name, property(lambda self, name=name: getattr(inner, name)))
        else:
            setattr(UserGrid, name, lambda self, *a, name=name, **k: getattr(inner, name)(*a, **k))
    grid = UserGrid()
    assert grid.total_points() == m**d == grid.get_spatial_grid().shape[0]
    points = grid.get_spatial_grid()
    for flat in range(m**d):
        index = grid.get_multi_index(flat)
        assert grid.get_index(index) == flat
        np.testing.assert_array_equal(points[flat], [axis[i] for i in index])
    assert grid.get_multi_index(m**d - 1) == (m - 1,) * d
    return grid, mesh
