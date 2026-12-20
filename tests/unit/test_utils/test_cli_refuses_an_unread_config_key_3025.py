"""#3025: a key in the CLI configuration's ``solver`` or ``execution`` section that the CLI does not read is refused,
naming it, rather than ignored. `SolverFactory` read ``solver.preset`` and the rest of that section, and it is deleted.
"""

from __future__ import annotations

import json

import pytest

from mfgarchon.utils.cli import create_solver_cli, run_solver_from_cli
from mfgarchon.utils.exceptions import InvalidConfigurationError


def test_a_config_key_the_cli_does_not_read_is_refused_naming_it(tmp_path):
    """The refusal `run_solver_from_cli`'s docstring states, on ``solver.preset`` from a config file."""
    path = tmp_path / "run.json"
    path.write_text(json.dumps({"solver": {"preset": "accurate"}}))
    args = create_solver_cli().parse_args(["--config", str(path), "solve"])
    with pytest.raises(InvalidConfigurationError, match=r"\bpreset\b"):
        run_solver_from_cli(args)
