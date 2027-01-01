"""An extra or a group that an install command names is declared in `pyproject.toml` (#2167).

pip installs an extra that does not exist with a warning and exit code 0, so who follows such a command believes that it
worked.
"""

from __future__ import annotations

import re
import subprocess
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

INSTALL = re.compile(r"\b(?:pip\s+install|uv\s+(?:pip\s+install|sync|run|add|export|tool\s+install))\b")
EXTRAS = re.compile(r"""(?:mfgarchon|(?:-e\s+)?["']?\.)["']?\[([A-Za-z0-9_,.\- ]+)\]""")
EXTRA_FLAG = re.compile(r"--extra[= ]+([A-Za-z0-9_.\-]+)")
GROUP_FLAG = re.compile(r"--(?:only-|no-)?group[= ]+(?:[^\s:]*:)?([A-Za-z0-9_.\-]+)")

#: Hints of the library that name an extra which does not exist (#2267). Who repairs one deletes its line.
KNOWN = {
    ("mfgarchon/alg/optimization/optimal_transport/__init__.py", "optimization"),
    ("mfgarchon/alg/optimization/optimal_transport/sinkhorn_solver.py", "optimization"),
    ("mfgarchon/alg/optimization/optimal_transport/wasserstein_solver.py", "optimization"),
    ("mfgarchon/backends/jax_backend.py", "jax"),
    ("mfgarchon/utils/dependencies.py", "gpu"),
    ("mfgarchon/utils/dependencies.py", "neural"),
    ("mfgarchon/utils/dependencies.py", "performance"),
    ("mfgarchon/utils/dependencies.py", "reinforcement"),
    ("mfgarchon/utils/dependencies.py", "visualization"),
}


def test_every_install_command_names_a_real_extra():
    pyproject = tomllib.loads((REPO / "pyproject.toml").read_text())
    extras, groups = set(pyproject["project"]["optional-dependencies"]), set(pyproject["dependency-groups"])
    listed = subprocess.run(
        ["git", "ls-files", "--", ".github", "scripts", "docs", "mfgarchon", "Makefile", "*.md", "pyproject.toml"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split("\n")
    named, missing = set(), set()
    for name in filter(None, listed):
        if name == "CHANGELOG.md" or not (REPO / name).is_file():
            continue
        text = (REPO / name).read_text(errors="ignore").replace("\\\n", " ")
        for line in filter(INSTALL.search, text.splitlines()):
            in_brackets = {e.strip() for found in EXTRAS.findall(line) for e in found.split(",")} - {""}
            found_extras, found_groups = in_brackets | set(EXTRA_FLAG.findall(line)), set(GROUP_FLAG.findall(line))
            named |= {(name, found) for found in found_extras | found_groups}
            missing |= {(name, found) for found in (found_extras - extras) | (found_groups - groups)}
    assert {("README.md", "nn"), (".github/workflows/ci.yml", "dev")} <= named, "the search lost what it searches"
    assert missing == KNOWN
