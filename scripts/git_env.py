"""The environment for git in a repository other than this one.

`git -C <dir>` and `cwd=<dir>` set the working directory. `GIT_DIR` names the repository and wins over both, and git
sets it for a hook that runs in a linked worktree. A test that builds a repository of its own would then write into
this one (#2085, #2152).

Every `GIT_*` variable is dropped except those in KEEP. A list of the ones to drop would miss the next one git adds.
"""

from __future__ import annotations

import os

#: `GIT_EXEC_PATH` is where git finds its own commands; the others are for transport. Not the `GIT_CONFIG_*` family:
#: through it a setting of the caller, hooks included, would reach the new repository.
KEEP = frozenset(
    {
        "GIT_EXEC_PATH",
        "GIT_SSH",
        "GIT_SSH_COMMAND",
        "GIT_SSH_VARIANT",
        "GIT_SSL_CAINFO",
        "GIT_SSL_NO_VERIFY",
        "GIT_ASKPASS",
        "GIT_ALLOW_PROTOCOL",
        "GIT_HTTP_PROXY_AUTHMETHOD",
    }
)


def _is_leak(name: str) -> bool:
    return name.startswith("GIT_") and name not in KEEP


def without_git_leaks(base: dict[str, str] | None = None) -> dict[str, str]:
    """`base` without the inherited `GIT_*` variables: for reading a repository that exists.

    The user's own configuration files stay in use, so that git answers there as it does for its owner.
    """
    source = os.environ if base is None else base
    return {k: v for k, v in source.items() if not _is_leak(k)}


def isolated_env(base: dict[str, str] | None = None) -> dict[str, str]:
    """`without_git_leaks` and no configuration file either: for a repository made for a test.

    A developer's settings would decide its result: `commit.gpgsign` with a key that cannot be used here, or
    `init.templateDir` and `core.hooksPath` with hooks that run at the test's own commit.
    """
    env = without_git_leaks(base)
    env["GIT_CONFIG_GLOBAL"] = os.devnull
    env["GIT_CONFIG_SYSTEM"] = os.devnull
    return env


def scrub_process_env() -> None:
    """Drop the inherited `GIT_*` variables from this process, for every git command it starts.

    A variable set again later stays set. The configuration files stay in use; for a test's repository take
    `isolated_env`.
    """
    for name in [k for k in os.environ if _is_leak(k)]:
        del os.environ[name]
