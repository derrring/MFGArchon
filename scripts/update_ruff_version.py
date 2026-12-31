#!/usr/bin/env python3
"""
Read, check and change the version of ruff that .pre-commit-config.yaml pins. Every other place reads it from here.

Usage:
    python scripts/update_ruff_version.py --print-current   # the pinned version, alone on stdout
    python scripts/update_ruff_version.py --check           # is there a newer one
    python scripts/update_ruff_version.py --update          # change the pin to the newest, after a question
    python scripts/update_ruff_version.py --force VERSION   # change the pin to VERSION
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

# From the ruff block's `- repo:` line to the value of its `rev:`, for the reader and the writer both. It starts at that
# line and not at the address, which a comment in another block may contain (#2139). Blank lines and comments may stand
# between, and nothing else, so it cannot run into the next block. Use it with `re.M`.
RUFF_PIN = (
    r"^[^\S\n]*-[^\S\n]*repo:[^\S\n]*"
    r"[\"']?https?://github\.com/astral-sh/ruff-pre-commit(?:\.git)?[\"']?"
    r"[^\S\n]*(?:#[^\n]*)?\n"
    r"(?:[^\S\n]*(?:#[^\n]*)?\n)*"
    r"[^\S\n]*rev:[^\S\n]*"
)

# What counts as a version. `--force` is checked against it before anything is written.
VERSION = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+$")


def _require_version(value: str, source: str) -> str:
    """Return `value` without a leading `v`, or exit 1 naming what was wrong and where it came from."""
    stripped = value.strip().lstrip("v")
    if not VERSION.match(stripped):
        print(
            f"\u274c Error: {source} is {value!r}, which is not an N.N.N version",
            file=sys.stderr,
        )
        sys.exit(1)
    return stripped


def get_current_version() -> str:
    """Get current ruff version from .pre-commit-config.yaml."""
    config_path = Path(".pre-commit-config.yaml")

    if not config_path.exists():
        # stderr: a caller reads the version from stdout.
        print("❌ Error: .pre-commit-config.yaml not found", file=sys.stderr)
        sys.exit(1)

    content = config_path.read_text()
    match = re.search(RUFF_PIN + r"[\"']?v?([^\s\"'#]+)", content, flags=re.M)

    if not match:
        print(
            "❌ Error: no ruff `rev:` reachable from the ruff `repo:` line in .pre-commit-config.yaml",
            file=sys.stderr,
        )
        sys.exit(1)

    return _require_version(match.group(1), "the ruff pin in .pre-commit-config.yaml")


def get_latest_version() -> str:
    """Get latest ruff version from GitHub API."""
    try:
        # Not at the top: no environment of the project declares `requests`, and `--print-current` must run without it.
        import requests

        response = requests.get("https://api.github.com/repos/astral-sh/ruff/releases/latest", timeout=10)
        response.raise_for_status()
        version = response.json()["tag_name"].lstrip("v")
        return version
    except Exception as e:
        print(f"❌ Error fetching latest version: {e}")
        sys.exit(1)


def compare_versions(current: str, latest: str) -> str:
    """Compare version strings and return status."""
    current_parts = [int(x) for x in current.split(".")]
    latest_parts = [int(x) for x in latest.split(".")]

    if current_parts < latest_parts:
        return "outdated"
    elif current_parts == latest_parts:
        return "current"
    else:
        return "ahead"


def update_files(new_version: str) -> list[str]:
    """Update ruff version in configuration files. Returns the paths it wrote."""
    files_updated = []

    config_path = Path(".pre-commit-config.yaml")
    content = config_path.read_text()
    # The quote is kept, since `RUFF_PIN` stops at the colon.
    updated = re.sub(f"({RUFF_PIN})([\"']?)v?[0-9.]+", rf"\1\2v{new_version}", content, flags=re.M)

    if updated != content:
        config_path.write_text(updated)
        files_updated.append(".pre-commit-config.yaml")

    # Read the file again and compare the value, whether or not something was written. The file is split into blocks
    # first, so that the `rev:` of another block is not read, and both patterns start at a line's beginning, so that a
    # comment is not.
    blocks = re.split(r"\n(?=\s*-\s*repo:)", config_path.read_text())
    block_is_ruff = re.compile(
        r"^[^\S\n]*-[^\S\n]*repo:[^\S\n]*[\"']?https?://github\.com/astral-sh/"
        r"ruff-pre-commit(?:\.git)?[\"']?[^\S\n]*(?:#[^\n]*)?$",
        re.M,
    )
    ruff_block = next((b for b in blocks if block_is_ruff.search(b)), None)
    if ruff_block is None:
        raise RuntimeError(
            f"after asking for v{new_version} no block in {config_path} has a ruff `repo:` line "
            f"this recognises. The bump may have landed; the check cannot see it."
        )
    check = re.search(r"^[^\S\n]*rev:[^\S\n]*[\"']?v?([0-9.]+)", ruff_block, flags=re.M)
    if check is None:
        raise RuntimeError(f"after asking for v{new_version} the ruff block in {config_path} has no `rev:` line.")
    if check.group(1) != new_version:
        raise RuntimeError(
            f"after asking for v{new_version} the ruff block has v{check.group(1)}; the bump matched nothing."
        )

    return files_updated


def run_formatting() -> bool:
    """Run ruff format on the codebase."""
    try:
        print("\n📝 Running ruff format...")
        result = subprocess.run(["ruff", "format", "mfgarchon/"], capture_output=True, text=True, check=False)

        if result.returncode == 0:
            print("✅ Formatting complete")
            return True
        else:
            print(f"⚠️  Formatting had issues:\n{result.stderr}")
            return False
    except FileNotFoundError:
        print("⚠️  ruff not found in PATH, skipping formatting")
        return False


def main():
    parser = argparse.ArgumentParser(description="Update ruff version across repository")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--print-current",
        action="store_true",
        help="Print the pinned version to stdout and exit -- the one reader. Every other place "
        "that wants this version calls this instead of writing its own expression (#2135).",
    )
    group.add_argument("--check", action="store_true", help="Check for updates only")
    group.add_argument("--update", action="store_true", help="Check and apply updates")
    group.add_argument("--force", metavar="VERSION", help="Force update to specific version")

    args = parser.parse_args()

    # Before any other output, which would not be a version.
    if args.print_current:
        print(get_current_version())
        return

    print("🔍 Ruff Version Manager\n")

    current = get_current_version()
    print(f"📌 Current version: v{current}")

    # Not its truth value: `--force ""` is refused, and not taken for no option.
    if args.force is not None:
        target_version = _require_version(args.force, "--force")
        print(f"🎯 Forcing update to: v{target_version}")

        files_updated = update_files(target_version)

        if files_updated:
            print(f"\n✅ Updated {len(files_updated)} file(s):")
            for f in files_updated:
                print(f"   - {f}")

            run_formatting()

            print("\n✨ Done! Next steps:")
            print("   1. Review changes: git diff")
            print("   2. Test locally: pytest tests/")
            print("   3. Run pre-commit: pre-commit run --all-files")
            print("   4. Commit changes: git commit -am 'chore: Update ruff to vX.Y.Z'")
        else:
            print("\n⚠️  No files needed updating")

    else:
        latest = get_latest_version()
        print(f"🆕 Latest version:  v{latest}")

        status = compare_versions(current, latest)

        if status == "current":
            print("\n✅ Ruff is up to date!")
            sys.exit(0)
        elif status == "ahead":
            print("\n⚠️  You're ahead of the latest release")
            print("   (Possibly using a pre-release or beta version)")
            sys.exit(0)
        else:
            print(f"\n🆕 Update available: v{current} → v{latest}")

            if args.check:
                print("\n📋 To update, run:")
                print("   python scripts/update_ruff_version.py --update")
                sys.exit(0)

            if args.update:
                try:
                    import requests  # lazy, see get_latest_version

                    response = requests.get(
                        f"https://api.github.com/repos/astral-sh/ruff/releases/tags/v{latest}",
                        timeout=10,
                    )
                    if response.ok:
                        print(f"\n📰 Release notes: {response.json()['html_url']}")
                except Exception:
                    pass

                confirm = input("\n❓ Proceed with update? [y/N] ").lower()

                if confirm != "y":
                    print("❌ Update cancelled")
                    sys.exit(0)

                files_updated = update_files(latest)

                if files_updated:
                    print(f"\n✅ Updated {len(files_updated)} file(s):")
                    for f in files_updated:
                        print(f"   - {f}")

                    run_formatting()

                    print("\n✨ Done! Next steps:")
                    print("   1. Review changes: git diff")
                    print("   2. Test locally: pytest tests/")
                    print("   3. Run pre-commit: pre-commit run --all-files")
                    print(f"   4. Commit: git commit -am 'chore: Update ruff to v{latest}'")
                else:
                    print("\n⚠️  No files needed updating")


if __name__ == "__main__":
    main()
