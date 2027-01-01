"""The docstring examples of the modules listed here run and print what they show.

Most of the package's examples are fragments that use a name from the text around them, and cannot run alone.
`scripts/check_docstring_kwargs.py` reads those without running them: a call that names a parameter its function does not
have is an error there.

To list a module, make each of its examples run by itself, without jax or torch: the nightly run installs neither.
"""

from __future__ import annotations

import doctest
import importlib
import warnings

import pytest

EXECUTABLE = [
    "mfgarchon.alg.numerical.coupling.graph_coupling",
    "mfgarchon.alg.numerical.gfdm_components.grid_collocation_mapper",
    "mfgarchon.backends",
    "mfgarchon.core.regime_switching",
    "mfgarchon.geometry.boundary.bc_utils",
    "mfgarchon.geometry.boundary.corner.position",
    "mfgarchon.geometry.boundary.corner.velocity",
    "mfgarchon.geometry.boundary.periodic",
    "mfgarchon.geometry.graph.maze_cellular_automata",
    "mfgarchon.geometry.graph.maze_hybrid",
    "mfgarchon.operators.level_set.eikonal.godunov_update",
    "mfgarchon.operators.integro_diff.graphon_coupling",
    "mfgarchon.operators.integro_diff.levy_integro_diff",
    "mfgarchon.operators.interaction.convolution",
    "mfgarchon.types.callable_protocols",
    "mfgarchon.types.pde_coefficients",
    "mfgarchon.utils.adjoint_validation",
    "mfgarchon.utils.numerical.autodiff",
    "mfgarchon.utils.numerical.monotonicity_stats",
    "mfgarchon.utils.numerical.particle.sampling",
]


@pytest.mark.parametrize("module_name", EXECUTABLE)
def test_every_example_of_the_module_runs(module_name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        examples = [t for t in doctest.DocTestFinder().find(importlib.import_module(module_name)) if t.examples]
        assert examples, f"{module_name} has no examples: take it off the list"
        said: list[str] = []
        for example in examples:
            doctest.DocTestRunner(verbose=False, optionflags=doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE).run(
                example, out=said.append
            )
    assert not said, "".join(said)[:4000]
