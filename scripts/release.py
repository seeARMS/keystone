#!/usr/bin/env python3
"""Prepare a Keystone release, or print the current version or its release notes.

    scripts/release.py 0.1.9 [--notes FILE]   # set the version and add changelog sections
    scripts/release.py --current              # print the version
    scripts/release.py --release-body         # print the GitHub release body for the version
    scripts/release.py --preview-body 0.1.9   # local Markdown preview of any recorded release

APP_VERSION in src/keystone/brand.py is the only copy of the version that people edit, and
pyproject.toml reads it from there. The installer examples on the docs site's Proxmox and Linux
page, the Home Assistant app config, and the dashboard test fixture need their own literal
copies, so this script writes them, and tests/test_release.py fails when they drift. After the
release pull request merges, the Release workflow tags the commit and publishes the CHANGELOG.md
reader summary as the GitHub release. The docs also include the full commit ledger.
"""

from __future__ import annotations

import argparse
import re
import sys
from datetime import UTC, date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BRAND = Path("src/keystone/brand.py")
CHANGELOG = Path("CHANGELOG.md")
HA_CONFIG = Path("home-assistant/keystone/config.yaml")
HA_CHANGELOG = Path("home-assistant/keystone/CHANGELOG.md")
DEMO_FIXTURE = Path("web/src/test/fixtures/demo.json")
INSTALL_DOCS = Path("docs/content/docs/install/proxmox-linux.mdx")
VERSIONED_FILES = (BRAND, CHANGELOG, HA_CONFIG, HA_CHANGELOG, DEMO_FIXTURE, INSTALL_DOCS)

REPO = "seeARMS/keystone"
GITHUB = f"https://github.com/{REPO}"
RELEASES = f"{GITHUB}/releases"
COMMITS = f"{GITHUB}/commit/"
DOCS = "https://keystone.armstr.ng/docs/changelog/"
VERSION = re.compile(r"(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}")
NOTES_PLACEHOLDER = "<!-- Write the release notes for this version here. -->"
_APP_VERSION = re.compile(r'^APP_VERSION = "([^"]*)"$', re.M)


def read_version(root: Path = ROOT) -> str:
    return parse_version((root / BRAND).read_text(encoding="utf-8"))


def parse_version(source: str) -> str:
    versions = _APP_VERSION.findall(source)
    if len(versions) != 1 or not VERSION.fullmatch(versions[0]):
        raise ValueError(f"Expected one valid APP_VERSION in {BRAND}")
    return versions[0]


def metadata(version: str, published: date) -> str:
    return f"{published} · [GitHub release]({RELEASES}/tag/v{version})"


def changelog(root: Path = ROOT) -> dict[str, str]:
    """Read newest first. The release preflight verifies this order against published tags."""
    text = (root / CHANGELOG).read_text(encoding="utf-8")
    entries = {}
    for section in re.split(r"^## ", text, flags=re.M)[1:]:
        version, _, body = section.partition("\n")
        if not VERSION.fullmatch(version) or version in entries:
            raise ValueError(f"Unexpected or duplicate version {version!r} in {CHANGELOG}")
        if entries and version_key(version) >= version_key(next(reversed(entries))):
            raise ValueError(f"Order {CHANGELOG} newest first")
        header, _, notes = body.strip().partition("\n\n")
        if header != metadata(version, date.fromisoformat(header[:10])):
            raise ValueError(f"Check the date and GitHub link for {version} in {CHANGELOG}.")
        entries[version] = notes
    return entries


def _entry(version: str, root: Path) -> tuple[str, str | None]:
    """Validate the entry and pair it with its predecessor, even across version jumps."""
    entries = changelog(root)
    notes = entries.get(version)
    if not notes or NOTES_PLACEHOLDER in notes:
        raise ValueError(f"Write the release notes for {version} in {CHANGELOG} exactly once.")
    note_commits(notes)
    versions = list(entries)
    index = versions.index(version)
    return notes, versions[index + 1] if index + 1 < len(versions) else None


def release_notes(version: str, root: Path = ROOT) -> str:
    """Read the complete entry except for the date and release link."""
    return _entry(version, root)[0]


REFERENCE = re.compile(r" <!-- refs: ([0-9a-f]{7,12}(?: [0-9a-f]{7,12})*) -->$", re.M)
PROFILE = re.compile(r"\[@([a-zA-Z0-9-]+)\]\(https://github\.com/\1\)")
BYLINE = re.compile(r" \*With contributions from [^*\n]+\*(?= <!-- refs: )")
CREDITS = re.compile(r"\n\n\*\*Credits\*\*\n\nThank you to [^\n]+ for contributing to this release\.(?=\n?\Z)")


def reader_groups(notes: str) -> list[list[str]]:
    """Return the supporting short SHAs for each headline and highlight."""
    intro = notes.partition("\n### ")[0]
    if any(marker in intro for marker in (DOCS, "/commit/", f"{GITHUB}/compare/", "![", "<img")):
        raise ValueError("Keep generated links and artwork out of the reader summary.")
    intro = BYLINE.sub("", CREDITS.sub("", intro))
    lines = [line for line in intro.splitlines() if line]
    if not lines or lines[0].startswith(("#", "-", ">")):
        raise ValueError("Start with a headline.")
    groups = []
    for i, line in enumerate(lines):
        if i and line.startswith("> ") and len(groups) == 1:
            continue
        match = REFERENCE.search(line)
        if not match:
            raise ValueError(f"Missing supporting commits for {line}")
        text = line[:match.start()]
        if not text.strip() or "<!--" in text:
            raise ValueError("Expected one reference list after the text.")
        if i and (not text.startswith("- **") or not text.endswith(".")):
            raise ValueError("Put notices first, then short highlights with a bold lead.")
        groups.append(match[1].split())
    if len(groups) > 6:
        raise ValueError("Keep at most five highlights.")
    return groups


def release_body(version: str, root: Path = ROOT) -> str:
    """Use the same reader summary for local previews and the Release workflow."""
    notes, previous = _entry(version, root)
    intro = notes.partition("\n### ")[0].strip()

    def mentions(match: re.Match[str]) -> str:
        return PROFILE.sub(r"@\1", match[0])

    intro = BYLINE.sub(mentions, CREDITS.sub(mentions, intro))
    title, _, body = REFERENCE.sub("", intro).partition("\n")
    title, separator, attribution = title.partition(" *With contributions from ")
    headline = f"**{title}**{separator}{attribution}"
    body = body.replace("**Credits**\n\nThank you to ", "### Credits\n\nThank you to ")
    footer = f"[Full changelog]({DOCS}#v{version})"
    if previous:
        footer += f" · [Compare changes]({GITHUB}/compare/v{previous}...v{version})"
    return "\n\n".join(block for block in (headline, body.strip(), footer) if block)


def note_commits(notes: str) -> set[str]:
    """Validate the shared notes before planning, writing or rendering them."""
    if RELEASES in notes or "/releases/tag/" in notes:
        raise ValueError("The release link belongs in the generated metadata.")
    groups = reader_groups(notes)
    _, boundary, details = notes.partition("\n### ")
    lines = (boundary + details).splitlines()
    sections = ["### Features", "### Fixes", "### Maintenance"]
    commits = set()
    section = -1
    empty = False
    for line in lines:
        if not line:
            continue
        if line in sections:
            if empty or sections.index(line) <= section:
                raise ValueError("Check section order and remove empty sections.")
            section = sections.index(line)
            empty = True
            continue
        match = re.fullmatch(
            rf"- (.+\.) \[`([a-f0-9]{{7,12}})`\]\({re.escape(COMMITS)}([a-f0-9]{{40}})\)", line
        )
        if section == -1 or not match or not match[3].startswith(match[2]) or "/commit/" in match[1]:
            raise ValueError(f"Expected one sentence and a matching commit link: {line}")
        if match[3] in commits:
            raise ValueError(f"Duplicate commit: {match[3]}")
        commits.add(match[3])
        empty = False
    if empty or not commits:
        raise ValueError("Each section needs at least one commit.")
    used = set()
    for refs in groups:
        for ref in refs:
            hits = [sha for sha in commits if sha.startswith(ref)]
            if len(hits) != 1 or hits[0] in used:
                raise ValueError(f"Missing, ambiguous or repeated highlight reference: {ref}")
            used.add(hits[0])
    return commits


def check_version(version: str, current: str) -> None:
    if not VERSION.fullmatch(version):
        raise ValueError(f"{version!r} is not a version such as 0.1.9")
    if version_key(version) <= version_key(current):
        raise ValueError(f"{version} is not newer than {current}")


def prepare(version: str, notes: str = "", root: Path = ROOT) -> None:
    """Write ``version`` to every file that carries it and add its changelog sections."""
    current = read_version(root)
    check_version(version, current)
    for path in (CHANGELOG, HA_CHANGELOG):
        if re.search(
            rf"^## {re.escape(version)}$", (root / path).read_text(encoding="utf-8"), re.M
        ):
            raise ValueError(f"{version} already appears in {path}")
    if next(iter(changelog(root)), None) != current:
        raise ValueError(f"Expected {current} at the top of {CHANGELOG}")
    notes = notes.strip()
    if notes:
        note_commits(notes)
    header = metadata(version, datetime.now(UTC).date())
    files = {path: (root / path).read_text(encoding="utf-8") for path in VERSIONED_FILES}
    updates = version_updates(files, current, version, f"{header}\n\n{notes or NOTES_PLACEHOLDER}")
    for path, text in updates.items():
        (root / path).write_text(text, encoding="utf-8")


def version_updates(files: dict[Path, str], current: str, version: str, entry: str) -> dict[Path, str]:
    """Derive the exact preparation diff, also checked against the tested commit before tagging."""

    def replace(path: Path, pattern: str, line: str, count: int = 1) -> str:
        text, matches = re.subn(pattern, line, files[path], flags=re.M)
        if matches != count:
            raise ValueError(f"{path}: expected {count} lines matching {pattern}, found {matches}")
        return text

    def prepend(path: Path, body: str) -> str:
        text = files[path]
        first = re.search(r"^## ", text, re.M)
        at = first.start() if first else len(text)
        return f"{text[:at]}## {version}\n\n{body}\n\n{text[at:]}"

    old = re.escape(current)
    return {
        BRAND: replace(BRAND, rf'^APP_VERSION = "{old}"$', f'APP_VERSION = "{version}"'),
        HA_CONFIG: replace(HA_CONFIG, rf'^version: "{old}"$', f'version: "{version}"'),
        DEMO_FIXTURE: replace(DEMO_FIXTURE, rf'^  "version": "{old}",$', f'  "version": "{version}",'),
        INSTALL_DOCS: replace(INSTALL_DOCS, rf"^  release=v{old}$", f"  release=v{version}", 2),
        CHANGELOG: prepend(CHANGELOG, entry),
        HA_CHANGELOG: prepend(
            HA_CHANGELOG,
            f"- Runs Keystone {version}. See its [release notes]({RELEASES}/tag/v{version}).",
        ),
    }


def version_key(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("version", nargs="?", help="The new version, such as 0.1.9")
    parser.add_argument("--notes", type=Path, help="A Markdown file with the release notes")
    parser.add_argument("--current", action="store_true", help="Print the current version")
    parser.add_argument("--release-body", action="store_true", help="Print the current version's GitHub release body")
    parser.add_argument("--preview-body", metavar="X.Y.Z", help="Preview an existing entry locally")
    args = parser.parse_args()
    try:
        if args.preview_body is not None:
            if args.current or args.version or args.notes or args.release_body:
                parser.error("Use --preview-body on its own")
            print(release_body(args.preview_body))
        elif args.current:
            print(read_version())
        elif args.release_body:
            print(release_body(read_version()))
        elif args.version:
            prepare(args.version, args.notes.read_text(encoding="utf-8") if args.notes else "")
            print(f"Set the version to {args.version} in: {', '.join(map(str, VERSIONED_FILES))}")
            if not args.notes:
                print(f"Write the release notes in {CHANGELOG} before opening the pull request.")
            print(f"Open a pull request titled 'Release {args.version}'. Merging it publishes the release.")
        else:
            parser.error("pass a version, --current or --release-body")
    except ValueError as exc:
        sys.exit(f"error: {exc}")


if __name__ == "__main__":
    main()
