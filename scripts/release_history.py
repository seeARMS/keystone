#!/usr/bin/env python3
"""Read-only release inventory, replay and preflight for the Keystone release skill.

Run from the repository root with a full clone and authenticated gh. All output goes to
stdout (Markdown or commit inventory) and stderr (counts). No checkout, fetch or writes.
"""

import argparse
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

from release import (
    REPO,
    ROOT,
    VERSION,
    changelog,
    check_version,
    metadata,
    note_commits,
    read_version,
    version_key,
)

OMISSIONS = ROOT / ".agents/skills/release/omissions.txt"


def run(*args: str) -> str:
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def published(planning: bool) -> tuple[dict[str, date], str]:
    origin = run("git", "remote", "get-url", "origin").removesuffix(".git")
    if origin not in (f"https://github.com/{REPO}", f"git@github.com:{REPO}"):
        raise ValueError(f"Expected origin to be {REPO}")
    if run("git", "rev-parse", "--is-shallow-repository") != "false":
        raise ValueError("Use a full clone with tags")

    pages = json.loads(
        run("gh", "api", "--paginate", "--slurp", f"repos/{REPO}/releases?per_page=100")
    )
    releases = {}
    for page in pages:
        for item in page:
            tag = item["tag_name"]
            if item["draft"] or item["prerelease"] or not item["published_at"]:
                if planning:
                    raise ValueError(f"Resolve the draft or prerelease {tag} first")
                continue
            if not tag.startswith("v") or not VERSION.fullmatch(tag[1:]) or tag in releases:
                raise ValueError(f"Unexpected or duplicate release {tag}")
            releases[tag] = date.fromisoformat(item["published_at"][:10])
    if not releases:
        raise ValueError("No published base")

    refs = {}
    for line in run("git", "ls-remote", "origin", "refs/heads/main", "refs/tags/*").splitlines():
        sha, ref = line.split()
        refs[ref] = sha
    for tag in releases:
        ref = f"refs/tags/{tag}"
        target = refs.get(ref + "^{}", refs.get(ref))
        if not target or run("git", "rev-parse", "--verify", ref + "^{commit}") != target:
            raise ValueError(f"Missing or mismatched tag {tag}")
    if planning:
        tags = {
            r.removeprefix("refs/tags/")
            for r in refs
            if r.startswith("refs/tags/v") and "^" not in r
        }
        if tags != releases.keys():
            raise ValueError(f"Unpublished tag(s): {sorted(tags - releases.keys())}")
    ordered = sorted(releases, key=lambda tag: version_key(tag[1:]))
    return {tag: releases[tag] for tag in ordered}, refs["refs/heads/main"]


def history(previous: str, target: str) -> dict[str, str]:
    if previous:
        run("git", "merge-base", "--is-ancestor", previous, target)
    span = f"{previous}..{target}" if previous else target
    log = run("git", "log", "--topo-order", "--reverse", "--format=%H %s", span)
    if not log:
        raise ValueError(f"No commits in {span}")
    return {line[:40]: line[41:] for line in log.splitlines()}


def check_coverage(notes: str, expected: set[str]) -> None:
    found = note_commits(notes)
    if found != expected:
        raise ValueError(
            f"Missing: {sorted(expected - found)}. Unexpected: {sorted(found - expected)}"
        )


def replay(releases: dict[str, date], drafts: Path | None, omissions: Path) -> str:
    recorded = {} if drafts else changelog(ROOT)
    if not drafts and list(recorded)[-len(releases):] != [tag[1:] for tag in reversed(releases)]:
        raise ValueError("Changelog versions differ from published releases")
    skipped = set()
    for line in omissions.read_text().splitlines():
        sha, _, reason = line.partition(" ")
        if not reason.strip() or sha in skipped:
            raise ValueError(f"Bad omission: {line}")
        skipped.add(sha)
    entries = []
    previous = ""
    for tag, published_at in releases.items():
        commits = history(previous, f"refs/tags/{tag}")
        version = tag[1:]
        notes = (drafts / f"{tag}.md").read_text().strip() if drafts else recorded[version]
        included = commits.keys() - skipped
        check_coverage(notes, included)
        skipped.difference_update(commits)
        print(f"{tag} {published_at}: {len(included)}/{len(commits)} commits", file=sys.stderr)
        entries.append(f"## {version}\n\n{metadata(version, published_at)}\n\n{notes}")
        previous = f"refs/tags/{tag}"
    if skipped:
        raise ValueError(f"Unknown omissions: {sorted(skipped)}")
    return "# Changelog\n\n" + "\n\n".join(reversed(entries))


def plan(
    releases: dict[str, date], main: str, version: str, target: str, notes: Path | None
) -> None:
    if run("git", "status", "--porcelain") or not (
        target == main == run("git", "rev-parse", "origin/main") == run("git", "rev-parse", "HEAD")
    ):
        raise ValueError("Use a clean branch at the exact, current origin/main SHA")
    base = next(reversed(releases))
    current = read_version()
    if base != f"v{current}":
        raise ValueError("APP_VERSION does not match the latest published release")
    check_version(version, current)
    if run("git", "tag", "--list", f"v{version}"):
        raise ValueError(f"Local tag v{version} already exists")
    recorded = changelog(ROOT)
    if list(recorded) != [tag[1:] for tag in reversed(releases)]:
        raise ValueError("Changelog versions differ from published releases")
    note_commits(recorded[current])
    commits = history(f"refs/tags/{base}", main)
    if notes:
        check_coverage(notes.read_text(), set(commits))
    for sha, subject in commits.items():
        print(sha, subject)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--inventory", action="store_true", help="List each published release and all its commits"
    )
    mode.add_argument(
        "--replay", action="store_true", help="Check all release ranges and print CHANGELOG.md"
    )
    mode.add_argument("--plan", metavar="X.Y.Z", help="List commits since the published base")
    parser.add_argument("--target", help="Full origin/main SHA for --plan")
    parser.add_argument("--notes", type=Path, help="Validate proposed Markdown for --plan")
    parser.add_argument(
        "--drafts", type=Path, help="Read vX.Y.Z.md files instead of CHANGELOG.md for --replay"
    )
    parser.add_argument(
        "--omissions", type=Path, default=OMISSIONS, help="Reviewed replay exclusions, with reasons"
    )
    args = parser.parse_args()
    if (
        bool(args.target) != bool(args.plan)
        or (args.notes and not args.plan)
        or (args.drafts and not args.replay)
    ):
        parser.error("Use --target and optional --notes with --plan, and --drafts with --replay")
    releases, main_sha = published(bool(args.plan))
    if args.plan:
        plan(releases, main_sha, args.plan, args.target, args.notes)
    elif args.replay:
        print(replay(releases, args.drafts, args.omissions))
    else:
        previous = ""
        for tag, published_at in releases.items():
            target = f"refs/tags/{tag}"
            for sha, subject in history(previous, target).items():
                print(tag, published_at, sha, subject)
            previous = target


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(f"error: {exc}")
