"""Shared fixtures and hooks of the test suite."""

import contextlib
import functools
import importlib.metadata
import importlib.util
import logging
import os
import platform
import sys
from pathlib import Path

import pytest

import numpy as np

# A backend without windows, before matplotlib is imported: `plt.show()` in a test would otherwise wait for its window to
# be closed (#2090). One named by the caller stays.
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib

try:
    matplotlib.use(os.environ["MPLBACKEND"], force=True)
except ValueError as _exc:
    raise RuntimeError(
        f"MPLBACKEND={os.environ['MPLBACKEND']!r} is not a backend matplotlib accepts. "
        f"The test suite needs a non-interactive one (Agg, pdf, svg, ps, pgf, template)."
    ) from _exc

# Whatever the shell exports, the suite runs with the default comparisons (#3047). The tests of the other mode set it.
os.environ.pop("MFGARCHON_COMPARE_EVERY_READ", None)

from mfgarchon import MFGProblem
from mfgarchon.geometry import TensorProductGrid

# A push from a linked worktree sets GIT_DIR, which wins over `git -C <dir>`: a test that builds a repository of its own would
# write into this one (#2152). At import, so that it holds for collection too. scripts/ is no package, hence the path.
_GIT_ENV_SPEC = importlib.util.spec_from_file_location(
    "_mfgarchon_git_env", Path(__file__).resolve().parents[1] / "scripts" / "git_env.py"
)
_GIT_ENV = importlib.util.module_from_spec(_GIT_ENV_SPEC)
_GIT_ENV_SPEC.loader.exec_module(_GIT_ENV)
_GIT_ENV.scrub_process_env()


#: D = sigma^2/2 is 0.1 here.
NETWORK_VOLATILITY = float(np.sqrt(0.2))


def network_model_form(
    network, *, T, Nt, volatility, hamiltonian=None, m_initial=None, u_terminal=None, cls=None, **problem_kw
):
    """A problem on ``network`` in the model form, the one way to declare a network MFG (#1472): ``hamiltonian``, else
    a default ``NetworkHamiltonian``; the conditions, read at each node with the node as ``x``, else the uniform density
    and a zero terminal value; and ``volatility``, which every network solver reads as ``D = sigma^2/2``. It has no
    default, so each test states the diffusion it solves at."""
    from mfgarchon import Conditions, Model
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


#: Set at collection on a test whose function name says slow but which carries no `slow` marker.
UNDECLARED_SLOW = pytest.StashKey[bool]()


def says_slow(name: str) -> bool:
    """Whether ``slow`` is one of the underscore-separated words of a test function's name."""
    return "slow" in name.split("_")


def undeclared_slow_names(items) -> list[str]:
    """Node IDs of the tests whose function name says slow and which carry no `slow` marker. The gate selects by marker
    (#1875)."""
    return [
        item.nodeid
        for item in items
        if says_slow(getattr(item, "originalname", item.name)) and item.get_closest_marker("slow") is None
    ]


def pytest_collection_modifyitems(config, items):
    """Flag a test whose name says slow without the marker."""
    undeclared = set(undeclared_slow_names(items))
    for item in items:
        if item.nodeid in undeclared:
            item.stash[UNDECLARED_SLOW] = True


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    """Fail a test flagged at collection, so it fails where it runs, under xdist or not.

    First, before pytest's skipping plugin, which would report the failure of a test marked xfail as expected.
    """
    if item.stash.get(UNDECLARED_SLOW, False):
        pytest.fail(
            "rename this test, or declare it with @pytest.mark.slow: its name says slow, it carries no "
            "slow marker, and the gate selects by marker, not by name (#1875)",
            pytrace=False,
        )


class _RecordCollector(logging.Handler):
    """Appends every record that it is handed to a list. The threshold is the logger's level, set by ``at_level``."""

    def __init__(self, records: list[logging.LogRecord]):
        super().__init__()
        self._records = records

    def emit(self, record: logging.LogRecord) -> None:
        self._records.append(record)


class MFGLogCapture:
    """``caplog`` for the package's loggers, which do not propagate (#2083). ``caplog`` sees a record of theirs or not,
    depending on pytest's version and on whether the logger existed when the test began. This one attaches to the logger
    that is named.

    ``records`` holds what arrived at or above the level of each ``at_level`` block since the last ``clear()``.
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
        """Collect records of ``level`` and above that the logger named ``logger`` emits.

        A wrong name captures nothing, without an error. So pair an assertion that nothing was logged with one, on the same
        name, that something was.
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

        # Not `get_logger`, which returns the same object but configures one that it has not seen.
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
    """See :class:`MFGLogCapture`."""
    return MFGLogCapture()


@pytest.fixture(autouse=True)
def cleanup_numpy_state():
    """Seed numpy's global generator anew after each test, so that no test depends on the one before."""
    yield
    np.random.seed(None)


@pytest.fixture(autouse=True)
def suppress_warnings():
    """Reset every warning filter at each test's teardown. The filters themselves are `pytest.ini`'s `filterwarnings`.

    A side effect of the reset: a fixture torn down after it -- class-, module- or session-scoped, or a function-scoped
    one set up before it, such as `cleanup_numpy_state` above -- runs with none of `pytest.ini`'s filters."""
    import warnings

    yield

    warnings.resetwarnings()


# The warning census. The gate hides pytest's listing of warnings; it sets MFGARCHON_WARNING_CENSUS to a path, the hook
# below writes there which warnings the run raised, and `scripts/check_warnings.py` compares them with the baseline.

#: The distributions whose versions are written into every census: by their names on PyPI, `scikit-fem` for `skfem`.
TOOLCHAIN_NAMES = ("pytest", "numpy", "scipy", "scikit-fem", "torch", "cvxpy")


def _blas_of(module) -> str | None:
    """The BLAS that numpy or scipy was built against, in lower case, or None if the module does not say. In a conda
    environment it is the generic name `blas`."""
    try:
        name = module.show_config(mode="dicts")["Build Dependencies"]["blas"]["name"]
        return name.lower() if isinstance(name, str) and name else None
    except Exception:  # an older show_config, a build without the metadata, or no module
        return None


def _installed_version(name: str) -> str | None:
    """The installed version of one distribution. None if it is not installed; "unreadable" if its record gives no
    version; "ambiguous:..." if several records differ, since `importlib.metadata.version` would name the first of them
    without a word."""
    try:
        records = list(importlib.metadata.distributions(name=name))
    except Exception:  # the search itself failed; not an answer about the package
        return "unreadable"
    if not records:
        return None
    try:
        # `.get`: reading a missing header by `[...]` raises a warning, which would enter the census.
        seen = sorted({v for v in (d.metadata.get("Version") for d in records) if v})
    except Exception:
        return "unreadable"
    if not seen:
        return "unreadable"
    return seen[0] if len(seen) == 1 else "ambiguous:" + "|".join(seen)


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    # Every xdist worker runs this hook too; the controller has the warnings of all of them.
    out = os.environ.get("MFGARCHON_WARNING_CENSUS")
    if not out or os.environ.get("PYTEST_XDIST_WORKER"):
        return

    import json
    import re

    root = Path(__file__).resolve().parent.parent
    # pytest writes `{path}:{line}: {Type}: {text}`.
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
            # Outside the repository: a path without this machine's part.
            parts = raw.parts
            if "site-packages" in parts:
                rel = "site-packages/" + "/".join(parts[parts.index("site-packages") + 1 :])
            elif any(part.startswith("python3.") for part in parts):
                idx = next(i for i, part in enumerate(parts) if part.startswith("python3."))
                rel = "stdlib/" + "/".join(parts[idx + 1 :])
            else:
                rel = raw.name
        # A warning is known by its file, its type and the start of its text with every number as N: a line number changes with
        # any edit above it, and a message may hold a measured value. Two that differ only after 40 characters count as one.
        text = re.sub(r"\d+", "N", m.group("text"))[:40]
        key = f"{rel}\t{m.group('kind')}\t{text}"
        census[key] = census.get(key, 0) + 1

    # The versions tell why the set of warnings moved when no code did (#2158).
    try:
        import scipy
    except ImportError:  # a broken scipy must not cost the census
        scipy = None

    toolchain = {
        "python": ".".join(str(n) for n in sys.version_info[:3]),
        **{name: _installed_version(name) for name in TOOLCHAIN_NAMES},
        "platform": f"{sys.platform}-{platform.machine()}",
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
        # `pytest --collect-only` reaches this too, with the variable still set: it must not replace a real census (#2287).
        return

    try:
        target = Path(out)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload, indent=2) + "\n")
    except OSError as exc:
        # Raising here would cost pytest's whole summary.
        print(f"\nwarning census NOT written to {out}: {exc}")


def periodic_user_grid(d, n, nodes):
    """A Cartesian grid that is not a `TensorProductGrid`: on [0, 1) per axis, the n nodes x = k / n, plus x = 1 when
    ``nodes`` is "inclusive". Every axis is periodic, through the grid it falls through to, and its BC conditions no
    face.

    Members it does not define fall through to an inclusive `TensorProductGrid` of (n + 1)^d nodes. On an exclusive grid an
    index map read from there would be wrong, so the grid has its own and checks them before it is used."""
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
