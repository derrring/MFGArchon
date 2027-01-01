"""Each tool of the gate that has no `--self-test` still finds what it is for (`tests/ADMISSION.md`, class 5)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def run(*command: str | Path, cwd: Path, **environment: str) -> subprocess.CompletedProcess:
    env = {**os.environ, **environment}
    return subprocess.run([str(c) for c in command], cwd=cwd, env=env, capture_output=True, text=True, timeout=180)


def write(root: Path, **files: str) -> None:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


# ------------------------------------------------------------------------------------------ scripts/gate_hook.sh


def hook(root: Path, gate: str, **environment: str) -> tuple[int, str]:
    """The hook beside a gate of two lines: its exit code, and everything that gate said."""
    shutil.copy(SCRIPTS / "gate_hook.sh", root)
    write(root, **{"local_ci.sh": f"#!/usr/bin/env bash\n{gate}\n"})
    (root / "local_ci.sh").chmod(0o755)
    log = root / "gate.log"
    done = run(root / "gate_hook.sh", cwd=root, MFGARCHON_GATE_LOG=str(log), **environment)
    return done.returncode, log.read_text()


@pytest.mark.parametrize("code", [0, 1, 2])
def test_the_hook_ends_as_the_gate_did(tmp_path, code):
    """A hook that ends with 0 after a red gate lets the push through."""
    assert hook(tmp_path, f"exit {code}")[0] == code


@pytest.mark.parametrize(
    ("pushed_from", "diff", "mode"),
    [
        ("a", "printf 'README.md\\ndocs/a.md\\n'", "--text"),
        ("a", "printf 'README.md\\nmfgarchon/__init__.py\\n'", ""),
        ("a", "printf 'docs/a.md.py\\n'", ""),
        ("a", "true", ""),
        ("a", "printf 'README.md\\n'; exit 1", ""),
        ("", "printf 'README.md\\n'", ""),
    ],
    ids=["text", "a module", "md inside a name", "an empty diff", "git fails", "no ref"],
)
def test_only_a_push_of_text_alone_runs_without_the_suite(tmp_path, pushed_from, diff, mode):
    write(tmp_path, **{"bin/git": f"#!/usr/bin/env bash\n{diff}\n"})
    (tmp_path / "bin" / "git").chmod(0o755)
    path = f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}"
    refs = {"PRE_COMMIT_FROM_REF": pushed_from, "PRE_COMMIT_TO_REF": "b"}
    assert f"mode=[{mode}]" in hook(tmp_path, 'echo "mode=[$*]"', PATH=path, **refs)[1]


# ------------------------------------------------------------------------------------------- scripts/local_ci.sh


def gate(root: Path, **environment: str) -> tuple[int, str]:
    """The gate in a tree of its own. A package in it that has a line marked `# MUTATED` ends the run at its head."""
    (root / "scripts").mkdir(parents=True, exist_ok=True)
    shutil.copy(SCRIPTS / "local_ci.sh", root / "scripts")
    environment = {"PYTHONPATH": "", "MFG_PYTHON": sys.executable, **environment}
    done = run("bash", root / "scripts" / "local_ci.sh", "--fast", cwd=root, **environment)
    said = done.stdout + done.stderr
    if f"MFG_PYTHON={sys.executable} is unusable" in said:
        pytest.skip(f"the gate does not run under {sys.executable}:\n{said[:400]}")
    return done.returncode, said


def test_the_gate_refuses_a_package_from_outside_its_tree(tmp_path):
    """In a worktree, a check that imports the editable install measures another tree."""
    write(tmp_path, **{"other/mfgarchon/__init__.py": ""})
    code, said = gate(tmp_path / "tree", PYTHONPATH=str(tmp_path / "other"))
    assert code == 2
    assert f"the gate imported mfgarchon from {(tmp_path / 'other').resolve()}" in said


def test_the_gate_refuses_a_line_that_is_wrong_on_purpose(tmp_path):
    """Its tools are those of the environment, and not a package of the same name that lies in the tree."""
    write(tmp_path, **{"mfgarchon/__init__.py": "D = 1  # MUTATED\n"})
    write(tmp_path, **{"ruff/__init__.py": "", "ruff/__main__.py": "print('ruff 99')\n"})
    code, said = gate(tmp_path)
    assert code == 2
    assert "mfgarchon/__init__.py:1:D = 1  # MUTATED" in said
    assert "ruff 99" not in said


# ------------------------------------------------------------------------------------------------- the small tools


def test_the_version_of_ruff_is_read_from_its_own_block(tmp_path):
    """Its `rev:` stands below a comment, and another block names it in a comment of its own."""
    config = (
        "repos:\n"
        "  - repo: https://github.com/pre-commit/pre-commit-hooks\n"
        "    # kept in step with astral-sh/ruff-pre-commit\n"
        "    rev: v6.0.0\n"
        "  - repo: https://github.com/astral-sh/ruff-pre-commit\n"
        "    # a comment\n"
        "    rev: v0.16.0\n"
    )
    command = (sys.executable, SCRIPTS / "update_ruff_version.py", "--print-current")
    missing = run(*command, cwd=tmp_path)
    assert missing.returncode != 0
    assert not missing.stdout.strip(), "the callers install what stands on stdout"
    write(tmp_path, **{".pre-commit-config.yaml": config})
    assert run(*command, cwd=tmp_path).stdout.strip() == "0.16.0"


def test_a_branch_has_landed_only_if_main_holds_its_content(tmp_path):
    """After a squash merge no commit of the branch is on main."""
    who = {f"GIT_{role}_{what}": "t@example.invalid" for role in ("AUTHOR", "COMMITTER") for what in ("NAME", "EMAIL")}
    # Not the developer's own configuration, which may sign every commit
    who |= {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}

    def git(*arguments: str) -> None:
        done = run("git", *arguments, cwd=tmp_path, **who)
        assert done.returncode == 0, done.stderr

    def landed(branch: str) -> bool:
        script = f'. "{SCRIPTS / "prune_local_branches.sh"}"; absorbed {branch} && echo landed || echo open'
        said = run("bash", "-c", script, cwd=tmp_path, **who).stdout.split()
        assert said in (["landed"], ["open"])
        return said == ["landed"]

    git("init", "-q", "-b", "main")
    git("commit", "-q", "--allow-empty", "-m", "first")
    for branch in ("squashed", "unmerged"):
        git("checkout", "-q", "-b", branch, "main")
        write(tmp_path, **{f"{branch}.txt": "text\n"})
        git("add", f"{branch}.txt")
        git("commit", "-q", "-m", branch)
    git("checkout", "-q", "main")
    git("merge", "-q", "--squash", "squashed")
    git("commit", "-q", "-m", "squashed (#1)")
    git("update-ref", "refs/remotes/origin/main", "main")
    assert landed("squashed")
    assert not landed("unmerged")


@pytest.mark.parametrize(("recorded", "code"), [(1, 0), (0, 1), (2, 1)], ids=["as recorded", "one more", "one less"])
def test_a_count_of_handlers_is_the_recorded_one(tmp_path, recorded, code):
    write(tmp_path, **{"pkg/a.py": "try:\n    pass\nexcept Exception:\n    raise\n"})
    counts = {"bare_except": 0, "broad_except": recorded, "hasattr": 0, "silent_pass": 0}
    write(tmp_path, **{"baseline.json": json.dumps(counts)})
    command = (sys.executable, SCRIPTS / "check_fail_fast.py", "--path", "pkg", "--check-baseline", "baseline.json")
    done = run(*command, cwd=tmp_path)
    assert done.returncode == code, done.stdout + done.stderr


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ({}, 0),
        ({"pkg/third.py": "def g(sigma):\n    return 0.5 * sigma * sigma\n"}, 1),
        ({"pkg/solver.py": "def step(sigma):\n    return diffusion(sigma)\n"}, 1),
        ({"pkg/owner.py": "def diffusion(sigma):\n    return sigma * sigma / 2\n"}, 2),
    ],
    ids=["as recorded", "one place more", "one place less", "a pattern that fits no longer"],
)
def test_a_quantity_computed_outside_its_owner_is_counted(tmp_path, change, code):
    """Words in comments and strings are no places. A pattern that finds nothing in the owner measures nothing."""
    write(tmp_path, **{"pkg/owner.py": "def diffusion(sigma):\n    return 0.5 * sigma * sigma\n"})
    solver = 'def step(sigma):\n    # 0.5 * sigma * sigma\n    print(f"0.5 * sigma * sigma {sigma}")\n'
    write(tmp_path, **{"pkg/solver.py": solver + "    return 0.5 * sigma * sigma\n"})
    entry = {
        "name": "diffusion",
        "quantity": "D",
        "owner": "pkg/owner.py::diffusion",
        "pattern": r"0\.5 \* sigma \* sigma",
        "include": ["pkg/**/*.py"],
        "exclude": [],
        "sentinel_file": "pkg/owner.py",
        "sentinel_symbol": "diffusion",
        "count": 2,
        "note": "",
    }
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps({"entries": [entry]}))
    write(tmp_path, **change)
    command = (sys.executable, SCRIPTS / "check_single_source.py", "--root", tmp_path, "--baseline", baseline)
    done = run(*command, cwd=tmp_path)
    assert done.returncode == code, done.stdout + done.stderr
