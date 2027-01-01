"""A test that builds a git repository of its own leaves the one that the environment names alone (#2152).

`git -C <dir>` and `cwd=` set the working directory. `GIT_DIR` names the repository and wins over both, and git sets it for
a hook that runs in a linked worktree. `scripts/git_env.py` takes such variables away, and `tests/conftest.py` calls it.
Each assertion is on the repository that the environment names. With `GIT_DIR` set, a read through the new one would come
back from the same wrong place that the write went to.
"""

import importlib.util
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location("_mfgarchon_git_env_2152", REPO / "scripts" / "git_env.py")
GIT_ENV = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(GIT_ENV)

#: A process that scrubs its own environment as conftest does.
SCRUBBED = (
    "import importlib.util, os, pathlib, subprocess, sys\n"
    f"spec = importlib.util.spec_from_file_location('git_env', {str(REPO / 'scripts' / 'git_env.py')!r})\n"
    "module = importlib.util.module_from_spec(spec)\n"
    "spec.loader.exec_module(module)\n"
    "module.scrub_process_env()\n"
)


def _run(argv, cwd, **variables):
    env = {**GIT_ENV.without_git_leaks(), **variables}
    done = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, env=env)
    assert done.returncode == 0, done.stdout[-2500:] + done.stderr[-2500:]
    return done.stdout


def test_the_suite_leaves_the_repository_that_git_dir_names_alone(tmp_path):
    """In a new pytest, since conftest has scrubbed this one. The test that it runs calls `git init` and `git add`. It is
    named by its node, so that pytest fails where it is gone."""
    git = ["git", "-C", str(tmp_path), "-c", "user.email=owner@example.invalid", "-c", "user.name=owner"]
    env = GIT_ENV.isolated_env()
    (tmp_path / "kept.txt").write_text("do not touch\n")
    for command in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "the developer's work"]):
        subprocess.run([*git, *command], check=True, env=env)

    def state():
        commands = (["log", "--format=%H %an %s"], ["for-each-ref"], ["status", "--porcelain"])
        said = [
            subprocess.run([*git, *c], capture_output=True, text=True, check=True, env=env).stdout for c in commands
        ]
        return [*said, (tmp_path / ".git" / "config").read_text()]

    before = state()
    node = "tests/unit/test_custom_secrets_scan.py::test_a_clean_tree_comes_back_clean"
    said = _run(
        [sys.executable, "-m", "pytest", node, "-q", "-p", "no:cacheprovider"], REPO, GIT_DIR=f"{tmp_path}/.git"
    )
    assert "1 passed" in said
    assert state() == before


def test_a_hook_planted_through_the_config_variables_does_not_run(tmp_path):
    """`GIT_CONFIG_COUNT`, `_KEY_n` and `_VALUE_n` carry a setting into the process, and git sets `GIT_CONFIG_PARAMETERS`
    for any `git -c ... push`. Through `init.templateDir` they would copy a hook into the new repository, which its own
    commit runs."""
    hook = tmp_path / "template" / "hooks" / "post-commit"
    hook.parent.mkdir(parents=True)
    hook.write_text(f"#!/bin/sh\ntouch {tmp_path / 'ran'}\n")
    hook.chmod(0o755)
    work = tmp_path / "work"
    work.mkdir()
    commits = (
        f"git = ['git', '-C', {str(work)!r}, '-c', 'user.email=f@f', '-c', 'user.name=f']\n"
        f"pathlib.Path({str(work)!r}, 'a.txt').write_text('a')\n"
        "for command in (['init', '-q'], ['add', '-A'], ['commit', '-qm', 'x']):\n"
        "    subprocess.run(git + command, check=True)\n"
    )
    setting = {"GIT_CONFIG_KEY_0": "init.templateDir", "GIT_CONFIG_VALUE_0": str(tmp_path / "template")}
    _run([sys.executable, "-c", SCRUBBED + commits], tmp_path, GIT_CONFIG_COUNT="1", **setting)
    assert (work / ".git").is_dir()
    assert not (tmp_path / "ran").exists()


def test_every_variable_that_git_calls_local_is_dropped(tmp_path):
    """`git rev-parse --local-env-vars` lists them, and the list grows with git."""
    names = _run(["git", "rev-parse", "--local-env-vars"], REPO).split()
    assert "GIT_DIR" in names
    left = _run([sys.executable, "-c", SCRUBBED + "print(*os.environ)"], tmp_path, **dict.fromkeys(names, "/decoy"))
    assert not set(names) & set(left.split()) - GIT_ENV.KEEP
