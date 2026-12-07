"""Small, explicit wrapper around the installed Cmajor command-line tool.

No compiler download, installation, or background work is performed.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Sequence

PATCHES = {
    "codec": "cmajor/sogitech_codec.cmajorpatch",
    "parameter-decoder": "cmajor/sogitech_param_decoder.cmajorpatch",
}
TEST_FILE = "cmajor/tests/sogitech_patches.cmajtest"


def resolve_cmaj(executable: str = "cmaj") -> str | None:
    """Return the executable path, or None when Cmajor is not installed."""
    candidate = shutil.which(executable)
    if candidate:
        return candidate
    path = Path(executable).expanduser()
    return str(path.resolve()) if path.is_file() and path.stat().st_mode & 0o111 else None


def run_cmajor(
    arguments: Sequence[str],
    *,
    repo_root: str | Path | None = None,
    executable: str = "cmaj",
) -> subprocess.CompletedProcess[str]:
    """Run Cmajor and capture text output; raise FileNotFoundError if unavailable."""
    command = resolve_cmaj(executable)
    if command is None:
        raise FileNotFoundError(
            f"Cmajor CLI '{executable}' was not found. Install Cmajor and ensure "
            "its executable is on PATH, or pass --cmaj. No installation was attempted."
        )
    return subprocess.run(
        [command, *arguments],
        cwd=Path(repo_root).resolve() if repo_root else None,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )


def _repo_root(value: str | None) -> Path:
    return Path(value).resolve() if value else Path(__file__).resolve().parents[1]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sogitech-cmajor",
        description="Run the installed Cmajor toolchain against Sogitech patches.",
    )
    parser.add_argument("--cmaj", default="cmaj", help="Cmajor executable (default: cmaj)")
    parser.add_argument("--repo-root", help="repository root (defaults to this checkout)")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("check", help="check that Cmajor is installed and report its version")
    subparsers.add_parser("test", help="compile/test both patch manifests using the Cmajor test file")
    play = subparsers.add_parser("play", help="launch one patch with Cmajor")
    play.add_argument("patch", choices=tuple(PATCHES), help="patch to launch")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    root = _repo_root(args.repo_root)

    if args.command == "test":
        target = root / TEST_FILE
        if not target.is_file():
            print(f"error: Cmajor test file not found: {target}", file=sys.stderr)
            return 1
        command = ["test", TEST_FILE]
    elif args.command == "play":
        target = root / PATCHES[args.patch]
        if not target.is_file():
            print(f"error: patch manifest not found: {target}", file=sys.stderr)
            return 1
        command = ["play", PATCHES[args.patch]]
    else:
        command = ["--version"]

    try:
        result = run_cmajor(command, repo_root=root, executable=args.cmaj)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if result.stdout:
        print(result.stdout, end="" if result.stdout.endswith("\n") else "\n")
    if result.stderr:
        print(result.stderr, end="" if result.stderr.endswith("\n") else "\n", file=sys.stderr)
    return result.returncode if result.returncode >= 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
