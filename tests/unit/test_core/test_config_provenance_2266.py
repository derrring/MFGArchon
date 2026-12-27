"""`model_fields_set` means "supplied by the caller" (#2266).

A coupled route reads `model_fields_set` to tell a setting the caller gave from one left unset (``config.picard``'s
fields, ``backend.type``). Pydantic records an assignment made by a ``model_validator(mode="after")`` there exactly as
it records a constructor argument, so a validator that assigns makes a fresh config report a field nobody set. The
census below builds every config model in the package fresh and requires that none does.
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil

import pydantic
import pytest

import numpy as np

import mfgarchon.config as config_pkg
from mfgarchon.config.array_validation import ExperimentConfig, MFGGridConfig


def _config_classes():
    """Every config model in the package, read from every module it holds and not from a list of names."""
    for mod_info in pkgutil.iter_modules(config_pkg.__path__):
        mod = importlib.import_module(f"mfgarchon.config.{mod_info.name}")
        for name, cls in list(vars(mod).items()):
            if inspect.isclass(cls) and issubclass(cls, pydantic.BaseModel) and cls.__module__ == mod.__name__:
                yield name, cls


# Classes with required fields cannot be constructed fresh with no arguments; each gets
# the smallest valid construction instead, so the census still reaches them. The bar this
# clears is minimal: valid enough to build, not a realistic fixture.
_MINIMAL_ARGS = {
    "MFGGridConfig": lambda: {"Nx": 10, "Nt": 10},
    "MFGArrays": lambda: {
        "U_solution": np.zeros((11, 11)),  # (Nx+1, Nt+1): MFGGridConfig(Nx=10, Nt=10) below
        # A uniform density on [0, 1] with Nx=10 integrates (trapezoid) to exactly 1 at
        # every row, so the class's own mass-conservation validator has nothing to warn
        # about -- this test is a provenance census, not a physics fixture.
        "M_solution": np.ones((11, 11)),
        "grid_config": MFGGridConfig(Nx=10, Nt=10),
    },
    # Distinct, evenly-spaced points: array_validation.py warns on duplicates and on an
    # uneven spacing ratio > 10, neither of which this census is about.
    "CollocationConfig": lambda: {
        "points": np.linspace(0.0, 1.0, 5).reshape(-1, 1),
        "grid_config": MFGGridConfig(Nx=10, Nt=10),
    },
    "ExperimentConfig": lambda: {"grid_config": MFGGridConfig(Nx=10, Nt=10), "experiment_name": "e"},
}


def _fresh_fields(cls):
    kwargs = _MINIMAL_ARGS.get(cls.__name__, dict)()
    return cls(**kwargs).model_fields_set - kwargs.keys()


class TestAFreshConfigHasSuppliedNothing:
    def test_no_config_class_reports_a_field_nobody_set(self):
        """A census over the package's config models, not a sample of them."""
        lying = {name: fields for name, cls in _config_classes() if (fields := _fresh_fields(cls))}
        assert not lying, f"these report fields nobody supplied: {lying}"

    def test_a_required_field_config_still_needs_covering(self):
        """The control for the required-arg branch: ExperimentConfig cannot be built with
        no arguments at all, which is what makes `_MINIMAL_ARGS` necessary rather than
        an unused convenience."""
        with pytest.raises(pydantic.ValidationError):
            ExperimentConfig()
