"""Resolve Homebrew tools even with launchd's minimal PATH."""

import platform
import shutil
import sys
from pathlib import Path

POSTGRES_FORMULAS = tuple(f"postgresql@{major}" for major in (19, 18, 17, 16))


def brew_prefixes() -> tuple[Path, Path]:
    arm, intel = Path("/opt/homebrew"), Path("/usr/local")
    return (arm, intel) if platform.machine() == "arm64" else (intel, arm)


def resolve_tool(name: str) -> str | None:
    found = shutil.which(name)
    if found or sys.platform != "darwin":
        return found
    for prefix in brew_prefixes():
        if name == "psql":
            candidates = [prefix / "opt" / formula / "bin/psql" for formula in POSTGRES_FORMULAS]
        else:
            candidates = [prefix / "bin" / name]
        for path in candidates:
            if executable := shutil.which(path):
                return executable
    return None


def installed_prefix() -> Path:
    for prefix in brew_prefixes():
        if (prefix / "bin/brew").is_file():
            return prefix
    raise RuntimeError(
        "Homebrew is required. Install Keystone with: brew tap seearms/keystone && brew install keystone."
    )
