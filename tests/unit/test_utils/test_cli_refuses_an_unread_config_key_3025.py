"""#3025: a key of the CLI's configuration file other than ``solver.max_iterations`` and ``solver.tolerance`` is refused,
naming it, rather than ignored. ``execution.timing`` was read only on `SolverFactory`'s path, and it is deleted.
"""

from __future__ import annotations

import json

import pytest

from mfgarchon.utils.cli import create_solver_cli, run_solver_from_cli
from mfgarchon.utils.exceptions import InvalidConfigurationError


def test_a_config_key_the_cli_does_not_read_is_refused_naming_it(tmp_path):
    """The refusal `run_solver_from_cli`'s docstring states, on ``execution.timing`` from a config file. A key of the
    ``solver`` section that `PicardConfig` does not declare is refused by `PicardConfig` too; this one only by the CLI."""
    path = tmp_path / "run.json"
    path.write_text(json.dumps({"execution": {"timing": True}}))
    args = create_solver_cli().parse_args(["--config", str(path), "solve"])
    with pytest.raises(InvalidConfigurationError, match=r"\btiming\b"):
        run_solver_from_cli(args)
