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
    BRAND,
    CHANGELOG,
    REPO,
    ROOT,
    VERSION,
    VERSIONED_FILES,
    changelog,
    check_version,
    metadata,
    note_commits,
    parse_version,
    read_version,
    version_key,
    version_updates,
)
from release_docs import wait_for_docs

OMISSIONS = ROOT / ".agents/skills/release/omissions.txt"


def run(*args: str) -> str:
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def published(
    planning: bool, candidate: str | None = None
) -> tuple[dict[str, date], str, dict[str, str]]:
    """Read releases, main and peeled remote tag targets. Only the tested tag may be pending."""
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
    tags = {
        ref.removeprefix("refs/tags/"): refs.get(ref + "^{}", sha)
        for ref, sha in refs.items()
        if ref.startswith("refs/tags/v") and "^" not in ref
    }
    required = set(releases)
    if candidate and candidate in tags:
        required.add(candidate)
    for tag in required:
        ref = f"refs/tags/{tag}"
        if tag not in tags or run("git", "rev-parse", "--verify", ref + "^{commit}") != tags[tag]:
            raise ValueError(f"Missing or mismatched tag {tag}")
    if planning:
        pending = tags.keys() - releases.keys() - {candidate}
        if pending:
            raise ValueError(f"Unpublished tag(s): {sorted(pending)}")
    ordered = sorted(releases, key=lambda tag: version_key(tag[1:]))
    return {tag: releases[tag] for tag in ordered}, refs["refs/heads/main"], tags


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
) -> str | None:
    if run("git", "status", "--porcelain") or not (
        target == main == run("git", "rev-parse", "origin/main") == run("git", "rev-parse", "HEAD")
    ):
        raise ValueError("Use a clean branch at the exact, current origin/main SHA")
    base = next(reversed(releases))
    current = read_version(ROOT)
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
        draft = notes.read_text().strip()
        check_coverage(draft, set(commits))
        return draft
    for sha, subject in commits.items():
        print(sha, subject)
    return None


def verify_publication(target: str, fetched_main: str | None = None) -> str:
    """Validate the exact CI checkout before any tag or release write."""
    if target != run("git", "rev-parse", "HEAD") or run("git", "status", "--porcelain"):
        raise ValueError("Check out the clean, tested main SHA")
    version = read_version(ROOT)
    tag = f"v{version}"
    releases, main, tags = published(planning=True, candidate=tag)
    if fetched_main is not None and main != fetched_main:
        raise ValueError("Main moved during the fetch. Recheck the original tested SHA.")
    if target not in run("git", "rev-list", "--first-parent", main).splitlines():
        raise ValueError("Expected the tested SHA on main’s first-parent history")

    # Later main pushes can finish missing artifact builds for an already published tag.
    # A matching tag name alone does not prove it points to the version change.
    base = next(reversed(releases))
    if tag in releases:
        if version_commit(target, version) != tags[tag]:
            raise ValueError(f"Wrong published tag target for {tag}")
        return "published"

    check_version(version, base[1:])
    if tag in tags and tags[tag] != target:
        raise ValueError(f"{tag} does not point to the tested SHA. Check the original Release run.")
    recorded = changelog(ROOT)
    if list(recorded) != [version] + [t[1:] for t in reversed(releases)]:
        raise ValueError("Changelog versions differ from the candidate and published releases")

    # Keystone squash-merges a dedicated preparation PR. Only that one commit is
    # absent from its own notes. Reconstruct it from its parent to prove the boundary.
    parents = run("git", "show", "-s", "--format=%P", target).split()
    if len(parents) != 1:
        raise ValueError("Expected one release preparation commit with one parent")
    parent = parents[0]
    if version_at(parent) != base[1:] or version_commit(parent, base[1:]) != tags[base]:
        raise ValueError(f"Wrong predecessor tag target for {base}")
    # A revert can withdraw this preparation and another squash can reuse its version.
    if version_at(main) != version or version_commit(main, version) != target:
        raise ValueError(f"{target} is no longer the current preparation for {tag} on main")
    commits = history(tags[base], parent)
    check_coverage(recorded[version], set(commits))

    changes = run("git", "diff", "--name-only", "--no-renames", parent, target).splitlines()
    artwork = {"docs/src/lib/release-art.json", "docs/scripts/release-art.mjs"}
    unexpected = set(changes) - set(map(str, VERSIONED_FILES)) - artwork
    if unexpected:
        raise ValueError(f"Unexpected files in release preparation: {sorted(unexpected)}")
    original = {
        path: subprocess.check_output(["git", "show", f"{parent}:{path}"], cwd=ROOT).decode()
        for path in VERSIONED_FILES
    }
    text = (ROOT / CHANGELOG).read_text(encoding="utf-8")
    header = text.partition(f"## {version}\n")[2].lstrip().splitlines()[0]
    entry = f"{header}\n\n{recorded[version]}"
    for path, expected in version_updates(original, base[1:], version, entry).items():
        if (ROOT / path).read_bytes() != expected.encode():
            raise ValueError(f"Unexpected edits in release preparation: {path}")
    return "tagged" if tag in tags else "new"


def version_at(commit: str) -> str:
    return parse_version(run("git", "show", f"{commit}:{BRAND}"))


def version_commit(target: str, version: str) -> str:
    """Find the latest forward transition, skipping restorations after an untagged failure."""
    changes = run("git", "log", "--first-parent", "--format=%H %P", target, "--", str(BRAND))
    for change in changes.splitlines():
        commit, *parents = change.split()
        if version_at(commit) != version:
            continue
        if not parents or version_key(version_at(parents[0])) < version_key(version):
            return commit
    raise ValueError(f"No forward release transition to {version} on main")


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
    mode.add_argument("--verify-publish", metavar="SHA", help="Check the tested main commit without writing")
    parser.add_argument("--fetched-main", metavar="SHA", help="Require remote main to match this snapshot")
    parser.add_argument(
        "--wait-for-docs", action="store_true", help="Require the deployed entry before publication"
    )
    parser.add_argument("--target", help="Full origin/main SHA for --plan")
    parser.add_argument("--notes", type=Path, help="Validate and print attributed Markdown for --plan")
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
    if (args.wait_for_docs or args.fetched_main is not None) and not args.verify_publish:
        parser.error("Use --wait-for-docs and --fetched-main only with --verify-publish")
    if args.verify_publish is not None:
        state = verify_publication(args.verify_publish, args.fetched_main)
        if args.wait_for_docs and state != "published":
            wait_for_docs(f"v{read_version(ROOT)}")
            # The deployment can take minutes. Recheck the same SHA and remote state before writing.
            state = verify_publication(args.verify_publish, args.fetched_main)
        print(state)
        return
    releases, main_sha, _ = published(bool(args.plan))
    if args.plan:
        draft = plan(releases, main_sha, args.plan, args.target, args.notes)
        if draft:
            from release_credits import annotate, lookup

            print(annotate(draft, lookup(note_commits(draft))))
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
