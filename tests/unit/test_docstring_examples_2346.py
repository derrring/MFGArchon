"""The docstring examples that can run, run — and the list says how little of the package that is (#2346).

#674 removed a positional constructor and left 36 of 37 docstring examples dead, 7 raising `TypeError` on the removed
form, invisible because nothing executed them. #2341 repeated it at one line: `MFGProblem`'s Hamiltonian example taught
`QuadraticControlCost(1.0)`, which #2345 made raise, and nothing had ever run it.

Not the first executable coverage in the repo: `tests/unit/test_geometry/test_tensor_grid_docstring_examples.py`
(#1638) already runs `TensorProductGrid`'s examples, and the review of #2351 measured 48 of its collected tests going
red under a simulated `Nx` removal. That file is one class; this one is a list.

**Why this is an allowlist and not `--doctest-modules`.** Measured at 408415d4: 2439 examples across 182 modules,
**1348 of them fail**, and **1153 of those failures are `NameError`** — examples written as narrative fragments that
use names defined in a neighbouring docstring. `doctest`'s unit of isolation is the docstring, so those can never pass
under any runner, and turning execution on package-wide is a documentation rewrite rather than a check. The 21 modules
below are the ones whose examples already pass, all 161 of them.

**So this covers 21 of 161 modules with examples, and nothing else.** The number is in `test_the_allowlist_states_its_own_coverage`
so that it cannot quietly be read as "the package's examples are checked". The complement is covered differently and
statically, by `scripts/check_docstring_kwargs.py`, which needs no executability and analyses every docstring
block that parses as Python; running it prints how many.

What reddens this file: any change that breaks an example in a listed module — a renamed parameter, a moved import,
a changed repr.

What it does NOT redden on, measured rather than assumed: the removal batches. Across the at-risk families of #2343
and #2331, the listed modules' examples touch two (`Nx` in `types.pde_coefficients`, `num_points` in
`geometry.graph.maze_hybrid`), and under a simulated `Nx` removal this file stayed GREEN while
`scripts/check_docstring_kwargs.py` produced 30 findings (review of #2351). The static checker is what protects the
removal programme; this file's value is that 172 examples in 22 modules now break loudly on a repr, import or
signature change, where before nothing ran them at all.

Growing the list is deliberate: make a module's examples self-contained, confirm they pass, add it here.
"""

from __future__ import annotations

import doctest
import importlib
import warnings

import pytest

# Measured clean at 408415d4 — every example in each of these runs and passes. The trailing count is that module's
# example count at the time of listing; it is a description, not an assertion, since examples get added.
#: THE POPULATION WAS CHOSEN ON A MACHINE WITH THE OPTIONAL EXTRAS, AND CI HAS FEWER. A module
#: enters this list because its examples "already all pass" -- measured here, where jax, torch and
#: numba are installed. An example needing one passes locally and fails in CI, silently to the
#: author. That happened: `mfgarchon.backends`'s `create_backend("jax")` was green on every local
#: gate and red on the first nightly to run this list, 1 failure in 3935 (#2367).
#:
#: WHICH extras CI lacks is per-workflow and is NOT "none" -- `nightly.yml` runs
#: `pip install -e ".[numerical]" --group dev numba`, so numba IS present and jax and torch are not.
#: `test_optional_backends_are_not_imported_eagerly.py` holds the authoritative per-workflow table
#: and already struck the phrase "CI installs no extras" as false; this comment said it anyway in
#: its first draft. Testing with numba absent instead would make 20 modules unimportable and produce
#: breakage unrelated to the candidate.
#:
#: SO BEFORE ADDING A MODULE, run its examples with jax and torch absent -- faithfully. Four
#: simulations do not work, and they do not fail the same way. Measured on THIS file against the
#: pre-#2367 tree, where the jax example still exists, each trap installed through a
#: `sitecustomize.py` so that it is live before collection (control, no trap and jax genuinely
#: present: 25 passed):
#:
#:     finder that returns None    25 passed          <- FALSE GREEN, the dangerous one
#:     sys.modules["jax"]=None     1 failed, 24 passed   right verdict, wrong mechanism
#:     finder that RAISES          run aborts at collection
#:     site-packages off sys.path  numpy and pytest both unimportable
#:
#: Only the returning-None finder is silent about being wrong, and it is the one that would wave
#: a bad module through. Do not read "four traps" as "four ways of getting a false green". Named
#: rather than called "the first": the three lists in this block are in three different orders,
#: and an ordinal here has already gone wrong twice. Why each fails:
#:   - `sys.modules["jax"] = None` breaks scipy's array-API layer. It also passes all three of the
#:     obvious acceptance checks below, which is why the fourth one is here.
#:   - a meta-path finder that RETURNS None does not block at all: returning None means "I cannot
#:     handle this, try the next finder", and the next one resolves jax.
#:   - a finder that RAISES propagates through `variational_mfg_solver.py`'s
#:     `find_spec("jax") is not None`, which expects None and gets an exception.
#:   - removing site-packages from `sys.path` takes numpy and pytest with it, so nothing imports
#:     at all. This is the one check 3 exists for.
#: Accept a simulation only when all FOUR hold. No single check rejects every trap, so do not go
#: looking for the one that does. Measured, one fresh process per cell -- REJECT means the check
#: catches that trap:
#:
#:     trap                          check 1   check 2   check 3   check 4
#:     sys.modules["jax"]=None       pass      pass      pass*     REJECT
#:     finder that RAISES            REJECT    pass      pass      pass
#:     finder that returns None      REJECT    REJECT    pass      pass
#:     site-packages off sys.path    pass      pass      REJECT    pass
#:
#: Run all four. No claim is made here that four is the minimum -- read the table: checks 1, 3 and
#: 4 already cover these four traps and check 2 rejects only what check 1 does. Two drafts of this
#: comment tried to explain the number and both were refuted by the table directly above them, so
#: the table is the statement and there is no story about it. Four is what is cheap and known to
#: work; a fifth trap would not be the first.
#: (*) check 3's verdict on the None-injection depends on which function you reach for:
#: `scipy.linalg.norm`, `scipy.stats.entropy` and `scipy.integrate.quad` all work, while
#: `scipy.special.logsumexp` raises `AttributeError: 'NoneType' object has no attribute 'Array'`
#: through the array-API layer. Treat check 3 as a smoke test, not as the discriminator.
#:   1. `importlib.util.find_spec("jax") is None`
#:   2. `import jax` raises ModuleNotFoundError
#:   3. numpy and scipy still work
#:   4. `"jax" not in sys.modules` -- true absence leaves it out entirely; the None-injection trap
#:      leaves it present-and-None, and passes checks 1-3.
#:
#: A venv running the nightly's own install line satisfies all four. Copy the pip upgrade with it:
#:   python -m venv /tmp/nojax
#:   /tmp/nojax/bin/python -m pip install --upgrade pip
#:   /tmp/nojax/bin/pip install -e ".[numerical]" --group dev numba
#: The upgrade is not decoration -- it is `nightly.yml`'s `pip install --upgrade pip`, immediately above the install,
#: and `--group` is newer than the pip a fresh venv ships. Measured here: a 3.12 venv brings pip
#: 25.0.1, which answers `no such option: --group` (control: the same pip accepts `--dry-run`).
#:
#: HOW THE LIST WAS CLEARED, since the number is not in this file and a reader should not have to
#: guess which instrument produced it: every module named here was run with jax absent, and all of them
#: passed (24 then; #2648 has since deleted `geometry.graph.maze_config`). That came from a symlink farm of site-packages minus jax, so torch was PRESENT and it is
#: evidence about jax only. For jax AND torch absent together the evidence is the nightly job
#: itself, which installs neither: run 35430554819 reports every allowlisted module passing except
#: `backends`.
EXECUTABLE = [
    "mfgarchon.alg.numerical.coupling.graph_coupling",  # 2
    "mfgarchon.alg.numerical.gfdm_components.grid_collocation_mapper",  # 7
    "mfgarchon.backends",  # 2
    "mfgarchon.core.regime_switching",  # 4
    "mfgarchon.core.stochastic.noise_processes",  # 8
    "mfgarchon.geometry.boundary.bc_utils",  # 6
    "mfgarchon.geometry.boundary.corner.position",  # 3
    "mfgarchon.geometry.boundary.corner.velocity",  # 10
    "mfgarchon.geometry.boundary.periodic",  # 13
    "mfgarchon.geometry.graph.maze_cellular_automata",  # 3
    "mfgarchon.geometry.graph.maze_hybrid",  # 4
    "mfgarchon.operators.level_set.eikonal.godunov_update",  # 4
    "mfgarchon.operators.integro_diff.graphon_coupling",  # 5
    "mfgarchon.operators.integro_diff.levy_integro_diff",  # 5
    "mfgarchon.operators.interaction.convolution",  # 6
    "mfgarchon.types.callable_protocols",  # 16
    "mfgarchon.types.pde_coefficients",  # 10
    "mfgarchon.utils.adjoint_validation",  # 14
    "mfgarchon.utils.numerical.autodiff",  # 3
    "mfgarchon.utils.numerical.monotonicity_stats",  # 14
    "mfgarchon.utils.numerical.particle.sampling",  # 19
]

_OPTIONS = doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE


@pytest.mark.parametrize("module_name", EXECUTABLE)
def test_every_example_in_this_module_still_runs(module_name):
    """The pin: a listed module's examples execute and produce what they claim.

    Deprecation warnings are silenced rather than asserted -- several listed modules document a deprecated alias on
    purpose, and the warning census (`scripts/check_warnings.py`) owns whether that set changes.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        module = importlib.import_module(module_name)
        tests = [t for t in doctest.DocTestFinder().find(module) if t.examples]
        assert tests, (
            f"{module_name} carries no docstring examples; drop it from the list rather than passing vacuously"
        )
        failures = []
        for test in tests:
            runner = doctest.DocTestRunner(optionflags=_OPTIONS)
            report: list[str] = []
            runner.run(test, out=report.append, clear_globs=True)
            result = runner.summarize(verbose=False)
            if result.failed:
                failures.append(f"{test.name}: {result.failed} of {result.attempted}\n{''.join(report)}")
    assert not failures, "\n".join(failures)[:4000]


def test_the_allowlist_states_its_own_coverage():
    """A list of 21 modules must not read as a claim about the package's 161.

    This is the positive control on the file's honesty rather than on the code: it fails if the package grows modules
    with examples and the list stays put without the docstring above being updated to say so. The ratio is the thing a
    reader needs; `scripts/check_docstring_kwargs.py` is what covers the rest, statically.
    """
    import io
    import pkgutil
    from contextlib import redirect_stderr, redirect_stdout

    import mfgarchon

    with_examples = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for info in pkgutil.walk_packages(mfgarchon.__path__, prefix="mfgarchon."):
            try:
                with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    module = importlib.import_module(info.name)
            except BaseException:  # an unimportable module is not this test's subject
                continue
            if any(t.examples for t in doctest.DocTestFinder().find(module)):
                with_examples += 1

    # `len(EXECUTABLE) <= with_examples` was the first version of this and is vacuous -- 21 <= 163 holds
    # however few of the listed modules carry examples, and the property it names is actually tested above by
    # `assert tests` per module (review of #2351). The ratio is what this test is for, and it is asserted
    # EXACTLY: a docstring that says "21 of 163" stops being true at any other count, so any other count fires.
    # #2422 took it from 182 to 181 by deleting a module that carried examples, #2583 to 180 by withdrawing
    # FP-GFDM's, #2648 to 179 by deleting `core.mfg_components_nested`, and #2648's ruling 6 to 178 by deleting
    # `geometry.graph.maze_config`. The retirement docstrings of #2002 took it to 177 by withdrawing the
    # example of `PenaltyHJBSolver`, whose constructor raises, and #1689's PR 1 to 175 by deleting
    # `utils.numerical.qp_utils` and `MonotonicityEnforcer`, whose module keeps two functions without examples, and
    # its PR 2 to 174 by deleting `gfdm_components.precomputed_stencils`, joint_socp's boundary buffer.
    # #2550's second stage took it to 173 by withdrawing the examples of `utils.numerical.particle.boundary`, deprecated.
    # The removal before 1.0 took it from 171 to 167 by deleting `geometry.boundary._compat`, `utils.deprecation` and
    # `utils.numerical._compat.gfdm_operators`, and `factory.solver_factory`'s only examples, `create_solver`'s.
    # #2938's stage 2c took it to 166 by deleting `estimate_density_from_particles`, whose docstring held
    # `density_estimation`'s only examples. #2997's stage 1a took it to 165 by deleting `utils.iteration.schedules`, the
    # old schedule registry, which the damping policy's schedules replace. #2424 took it to 163 by deleting
    # `geometry.boundary.providers`, and `using_resolved_bc`, whose example was `core.mfg_components`' only one.
    # #1472's stage 2 took it to 162 by deleting `alg.numerical.coupling.network_mfg_solver`. #2922 took it to 161 by
    # deleting `enhanced_solver_method`, whose docstring held `utils.solver_decorators`' only examples. #1919 took it
    # to 160 by deleting `extensions.multi_population`. #3128 took it to 161 by splitting
    # `operators.differential.function_gradient`, both of whose halves carry examples.
    assert with_examples == 161, (
        f"modules carrying examples moved {161} -> {with_examples}. This file's docstring states the ratio "
        f"21 of 161; update it and this number together, or the coverage claim overstates itself silently."
    )
