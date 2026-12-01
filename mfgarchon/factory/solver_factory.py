#!/usr/bin/env python3
"""
MFG Solver Factory

Provides factory for creating MFG solvers with default configuration.

Config Type Support
-------------------
The factory accepts both legacy MFGSolverConfig and the modern SolverConfig:

- SolverConfig (recommended): Clean hierarchy from mfgarchon.config.core
- MFGSolverConfig (deprecated): Legacy config with backward compatibility

Both configs share compatible structure for the fields used by solvers
(picard.max_iterations, picard.tolerance, etc.), enabling gradual migration.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from mfgarchon.alg.numerical.coupling import FixedPointIterator
from mfgarchon.config import MFGSolverConfig, PicardConfig
from mfgarchon.config.core import setting_given_once
from mfgarchon.utils.mfg_logging.logger import get_logger

logger = get_logger(__name__)

if TYPE_CHECKING:
    from mfgarchon.alg.numerical.fp_solvers.base_fp import BaseFPSolver
    from mfgarchon.alg.numerical.hjb_solvers.base_hjb import BaseHJBSolver
    from mfgarchon.core.mfg_problem import MFGProblem

SolverType = Literal["fixed_point"]


#: The factory's keywords that state a picard field, and the field each states (#2922)
_PICARD_KEYWORDS = {"max_picard_iterations": "max_iterations", "picard_tolerance": "tolerance"}


class SolverFactory:
    """Factory for creating MFG solvers with default configuration."""

    @staticmethod
    def create_solver(
        problem: MFGProblem,
        solver_type: SolverType = "fixed_point",
        hjb_solver: BaseHJBSolver | None = None,
        fp_solver: BaseFPSolver | None = None,
        config: MFGSolverConfig | None = None,
        **kwargs: Any,
    ) -> FixedPointIterator:
        """
        Create an MFG solver.

        Args:
            problem: MFG problem to solve
            solver_type: Type of solver to create
            hjb_solver: HJB solver instance
            fp_solver: FP solver instance
            config: Solver configuration the iterator holds, not written into; None holds none, and the iterator's
                solve reads its own defaults for what nothing states (#2922)
            **kwargs: ``max_picard_iterations=`` and ``picard_tolerance=``, explicit statements of ``config.picard``'s
                ``max_iterations`` and ``tolerance``, each refused by name beside a field the config sets (#2922); any
                other keyword is handed to ``FixedPointIterator``'s constructor

        Returns:
            Configured solver instance
        """
        # The config the iterator holds: the caller's, or the factory's own when a keyword states a picard field
        config = SolverFactory._update_config_with_kwargs(config, **kwargs)

        # Validate problem first
        if problem is None:
            raise ValueError(
                "Problem cannot be None. Please provide a valid MFGProblem instance.\n"
                "Example: problem = MFGProblem("
                "geometry=TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[51]), Nt=100, T=1.0)"
            )

        # Validate solver type with helpful suggestions
        valid_types = ["fixed_point"]
        if solver_type not in valid_types:
            suggestions = "\n".join([f"  • {t}" for t in valid_types])
            raise ValueError(f"Unknown solver type: '{solver_type}'\n\nValid solver types are:\n{suggestions}")

        # Create base solver based on type
        if solver_type == "fixed_point":
            base_solver = SolverFactory._create_fixed_point_solver(problem, config, hjb_solver, fp_solver, **kwargs)
        else:
            raise ValueError(f"Unsupported solver type: {solver_type}. Available types: ['fixed_point']")

        return base_solver

    @staticmethod
    def _update_config_with_kwargs(config: MFGSolverConfig | None, **kwargs: Any) -> MFGSolverConfig | None:
        """The config the iterator holds (#2922). With no keyword stating a picard field, the caller's, as passed, or none.
        Otherwise a config of the factory's own: the caller's, with a ``picard`` built by `PicardConfig`'s constructor
        from the caller's set fields and the keywords, so each is set; a keyword beside a field the caller's config sets
        is refused by name. Each field kept from the caller's config first meets its validation owner, as where a solve
        reads it, since the constructor would convert a value assigned after the config was built, such as True as a
        budget of 1 (#2922 plan v4, review 2's M-a). It writes into no config the caller passed."""
        stated = {keyword: kwargs[keyword] for keyword in _PICARD_KEYWORDS if kwargs.get(keyword) is not None}
        if not stated:
            return config
        picard = None if config is None else config.picard
        for keyword, value in stated.items():
            setting_given_once(
                "SolverFactory.create_solver",
                _PICARD_KEYWORDS[keyword],
                None,
                given=value,
                given_as=f"create_solver({keyword}=)",
                sections=(("config.picard", picard),),
            )
        fields = {} if picard is None else {name: getattr(picard, name) for name in picard.model_fields_set}
        for name in fields:
            setting_given_once("SolverFactory.create_solver", name, None, sections=(("config.picard", picard),))
        fields.update({_PICARD_KEYWORDS[keyword]: value for keyword, value in stated.items()})
        return (MFGSolverConfig() if config is None else config).model_copy(update={"picard": PicardConfig(**fields)})

    @staticmethod
    def _create_fixed_point_solver(
        problem: MFGProblem,
        config: MFGSolverConfig | None,
        hjb_solver: BaseHJBSolver | None,
        fp_solver: BaseFPSolver | None,
        **kwargs: Any,
    ) -> FixedPointIterator:
        """Create a fixed point iterator solver."""
        if hjb_solver is None or fp_solver is None:
            raise ValueError("Fixed point solver requires both hjb_solver and fp_solver")

        # The picard keywords are in the config; every other keyword goes to the constructor, which names one it does
        # not take
        constructor_kwargs = {k: v for k, v in kwargs.items() if k not in _PICARD_KEYWORDS}

        return FixedPointIterator(
            problem=problem,
            hjb_solver=hjb_solver,
            fp_solver=fp_solver,
            config=config,
            **constructor_kwargs,
        )
