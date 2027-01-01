import json
import re
import runpy
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import yaml

from keystone.brand import APP_VERSION

ROOT = Path(__file__).resolve().parents[1]
release = runpy.run_path(str(ROOT / "scripts" / "release.py"))
SHA = "abcdef0" + "1" * 33
NOTES = (
    f"Cameras recover faster. <!-- refs: {SHA[:7]} -->\n\n### Fixes\n\n"
    f"- A stalled camera reconnects without a restart. [`{SHA[:7]}`]({release['COMMITS']}{SHA})"
)


def test_version_has_one_source():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert "version" not in project["project"] and "version" in project["project"]["dynamic"]
    assert project["tool"]["setuptools"]["dynamic"]["version"] == {"attr": "keystone.brand.APP_VERSION"}
    assert release["read_version"]() == APP_VERSION
    assert re.findall(r"^  release=(.*)$", (ROOT / release["INSTALL_DOCS"]).read_text(), re.M) == [f"v{APP_VERSION}"] * 2


def test_home_assistant_app_runs_this_release():
    # Supervisor offers an update only when config.yaml's version changes, and passes it
    # to the Dockerfile as BUILD_VERSION to choose the Keystone image.
    manifest = yaml.safe_load((ROOT / release["HA_CONFIG"]).read_text(encoding="utf-8"))
    assert manifest["version"] == APP_VERSION, "run scripts/release.py instead of editing versions"
    changelog = (ROOT / release["HA_CHANGELOG"]).read_text(encoding="utf-8")
    assert re.search(rf"^## {re.escape(APP_VERSION)}$", changelog, re.M)


def test_this_release_has_notes():
    assert next(iter(release["changelog"]())) == APP_VERSION
    assert release["release_body"](APP_VERSION)


def test_github_summaries_match_each_changelog_entry():
    previous = None
    for version, notes in reversed(release["changelog"]().items()):
        body = release["release_body"](version)
        footer = f"[Full changelog](https://keystone.armstr.ng/docs/changelog/#v{version})"
        if previous:
            footer += f" · [Compare changes](https://github.com/seeARMS/keystone/compare/v{previous}...v{version})"
        assert body.splitlines()[-1] == footer
        assert body.count("[Full changelog]") == 1
        assert body.count("[Compare changes]") == int(previous is not None)
        assert re.findall(r"^> .+$", body, re.M) == re.findall(r"^> .+$", notes, re.M)
        assert all(marker not in body for marker in ("<!--", "/commit/", "/releases/tag/", "![", "<img"))
        previous = version


def test_github_mentions_only_replace_credit_links(tree):
    contributor = "[@helper](https://github.com/helper)"
    notice = "> **Upgrade.** Contact [@maintainer](https://github.com/maintainer) before updating."
    notes = NOTES.replace(" <!-- refs:", f" *With contributions from {contributor}* <!-- refs:").replace(
        "\n\n### Fixes",
        f"\n\n{notice}\n\n**Credits**\n\nThank you to {contributor} for contributing to this release.\n\n### Fixes",
    )
    release["prepare"]("9.9.9", notes, root=tree)

    body = release["release_body"]("9.9.9", root=tree)
    assert notice in body.splitlines()
    assert "**Cameras recover faster.** *With contributions from @helper*" in body
    assert "### Credits\n\nThank you to @helper for contributing to this release." in body


@pytest.fixture
def tree(tmp_path):
    """A copy of the files that prepare() edits."""
    for path in release["VERSIONED_FILES"]:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / path, tmp_path / path)
    return tmp_path


def test_prepare_writes_every_copy_of_the_version(tree):
    release["prepare"]("9.9.9", NOTES + "\n", root=tree)

    assert release["read_version"](tree) == "9.9.9"
    assert re.findall(r"^  release=(.*)$", (tree / release["INSTALL_DOCS"]).read_text(), re.M) == ["v9.9.9"] * 2
    assert yaml.safe_load((tree / release["HA_CONFIG"]).read_text())["version"] == "9.9.9"
    assert json.loads((tree / release["DEMO_FIXTURE"]).read_text())["status"]["version"] == "9.9.9"
    assert release["release_notes"]("9.9.9", tree) == NOTES
    script = tree / "scripts" / "release.py"
    script.parent.mkdir()
    shutil.copy(ROOT / "scripts" / "release.py", script)
    body = subprocess.check_output([sys.executable, script, "--release-body"], text=True)
    assert body == subprocess.check_output([sys.executable, script, "--preview-body", "9.9.9"], text=True)
    assert body == (
        "**Cameras recover faster.**\n\n"
        "[Full changelog](https://keystone.armstr.ng/docs/changelog/#v9.9.9) · "
        f"[Compare changes](https://github.com/seeARMS/keystone/compare/v{APP_VERSION}...v9.9.9)\n"
    )
    for changelog in (release["CHANGELOG"], release["HA_CHANGELOG"]):
        text = (tree / changelog).read_text()
        assert text.index("## 9.9.9") < text.index(f"## {APP_VERSION}"), changelog
    assert "/releases/tag/v9.9.9" in (tree / release["HA_CHANGELOG"]).read_text()


def test_prepare_requires_notes_before_release_and_a_newer_version(tree):
    release["prepare"]("9.9.9", root=tree)
    with pytest.raises(ValueError, match="Write the release notes"):
        release["release_notes"]("9.9.9", tree)
    for version in ("9.9.9", "1.0", APP_VERSION):
        with pytest.raises(ValueError):
            release["prepare"](version, root=tree)


@pytest.mark.parametrize(
    "bad",
    [
        NOTES + "\n" + NOTES.splitlines()[-1],
        NOTES.replace("Cameras", "![Camera](camera.svg) Cameras"),
        NOTES.replace("Cameras", "[Full changelog](https://keystone.armstr.ng/docs/changelog/#v9.9.9) Cameras"),
        NOTES.replace(SHA[:7] + "`", "1234567`"),
        NOTES.replace("### Fixes", "### Maintenance\n\n### Features"),
        NOTES + "\n\n### Maintenance",
        NOTES.replace(SHA, "1234567"),
    ],
)
def test_preflight_rejects_bad_links_or_sections_before_editing(tree, bad):
    before = {path: (tree / path).read_bytes() for path in release["VERSIONED_FILES"]}
    with pytest.raises(ValueError):
        release["prepare"]("9.9.9", bad, root=tree)
    assert before == {path: (tree / path).read_bytes() for path in before}


@pytest.mark.parametrize(
    "bad",
    [
        NOTES.replace("a restart.", f"[a restart]({release['RELEASES']}/tag/v0.1.0)."),
        NOTES.replace("Cameras", f"[Cameras]({release['COMMITS']}{SHA})"),
        NOTES.replace("### Fixes", f"- **[Watch]({release['COMMITS']}{SHA}) clips. <!-- refs: 1234567 -->\n\n### Fixes")
        + f"\n- Watch clips. [`1234567`]({release['COMMITS']}1234567{'a' * 33})",
        NOTES.replace(" <!-- refs: abcdef0 -->", ""),
        NOTES.replace(". <!-- refs: abcdef0 -->", ""),
    ],
)
def test_planning_preparation_and_rendering_reject_the_same_notes(history, tree, bad):
    before = {path: (tree / path).read_bytes() for path in release["VERSIONED_FILES"]}
    expected = set(re.findall(r"/commit/([0-9a-f]{40})", bad))
    with pytest.raises(ValueError):
        history.check_coverage(bad, expected)
    with pytest.raises(ValueError):
        release["prepare"]("9.9.9", bad, root=tree)
    assert all((tree / path).read_bytes() == content for path, content in before.items())

    release["prepare"]("9.9.9", NOTES, root=tree)
    file = tree / release["CHANGELOG"]
    file.write_text(file.read_text().replace(NOTES, bad))
    with pytest.raises(ValueError):
        release["release_body"]("9.9.9", tree)


def test_hosted_transcription_notice_survives_alongside_shutdown_notice():
    body = release["release_body"]("0.1.12")
    assert "AI Port" in body and "FLV sink … disconnected" in body and "two minutes" in body
    assert "whisper-1" in body and "February 26, 2027" in body
    assert "stt.window_seconds: 5" in body and "approximate" in body
    assert "https://keystone.armstr.ng/docs/features/speech-and-audio/#stt-openai" in body


def test_duplicate_version_cannot_reuse_an_old_body(tree):
    changelog = tree / release["CHANGELOG"]
    changelog.write_text(changelog.read_text() + "\n## 9.9.9\n\nOld notes.\n")
    with pytest.raises(ValueError, match="already appears"):
        release["prepare"]("9.9.9", NOTES, root=tree)
    assert release["read_version"](tree) == APP_VERSION


@pytest.fixture
def history(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import release_history

    return release_history


def test_history_uses_all_pages_peeled_tags_and_complete_ranges(history, tmp_path, monkeypatch):
    second = "1234567" + "0" * 33
    pages = [
        [
            dict(
                tag_name=f"v0.1.{n}",
                published_at=f"2026-01-0{n + 1}T20:00:00Z",
                prerelease=False,
                draft=False,
            )
        ]
        for n in (1, 0)
    ]
    refs = (
        f"{second} refs/heads/main\n{SHA} refs/tags/v0.1.0\n"
        f"{'1' * 40} refs/tags/v0.1.1\n{second} refs/tags/v0.1.1^{{}}"
    )
    responses = {
        ("git", "remote", "get-url", "origin"): "https://github.com/seeARMS/keystone.git",
        ("git", "rev-parse", "--is-shallow-repository"): "false",
        (
            "gh",
            "api",
            "--paginate",
            "--slurp",
            "repos/seeARMS/keystone/releases?per_page=100",
        ): json.dumps(pages),
        ("git", "ls-remote", "origin", "refs/heads/main", "refs/tags/*"): refs,
        ("git", "rev-parse", "--verify", "refs/tags/v0.1.0^{commit}"): SHA,
        ("git", "rev-parse", "--verify", "refs/tags/v0.1.1^{commit}"): second,
        ("git", "merge-base", "--is-ancestor", "refs/tags/v0.1.0", "refs/tags/v0.1.1"): "",
        (
            "git",
            "log",
            "--topo-order",
            "--reverse",
            "--format=%H %s",
            "refs/tags/v0.1.0",
        ): f"{SHA} root",
        (
            "git",
            "log",
            "--topo-order",
            "--reverse",
            "--format=%H %s",
            "refs/tags/v0.1.0..refs/tags/v0.1.1",
        ): f"{second} merge",
    }
    monkeypatch.setattr(history, "run", lambda *args: responses[args])
    releases, _, _ = history.published(planning=True)
    (tmp_path / "v0.1.0.md").write_text(NOTES)
    (tmp_path / "v0.1.1.md").write_text(NOTES.replace(SHA, second).replace(SHA[:7], second[:7]))
    omissions = tmp_path / "omissions"
    omissions.write_text("")
    result = history.replay(releases, tmp_path, omissions)
    assert result == history.replay(releases, tmp_path, omissions)
    assert result.index("2026-01-02") < result.index("2026-01-01")
    assert result.count(NOTES) == 1
    (tmp_path / "v0.1.1.md").write_text(NOTES)
    with pytest.raises(ValueError, match="Missing"):
        history.replay(releases, tmp_path, omissions)

    remote = ("git", "ls-remote", "origin", "refs/heads/main", "refs/tags/*")
    responses[remote] = refs + f"\n{second} refs/tags/v0.1.2"
    with pytest.raises(ValueError, match="Unpublished"):
        history.published(planning=True)
    responses[remote] = refs.replace(f"{second} refs/tags", f"{SHA} refs/tags")
    with pytest.raises(ValueError, match="mismatched"):
        history.published(planning=True)
    pages[0][0]["draft"] = True
    responses[next(k for k in responses if k[0] == "gh")] = json.dumps(pages)
    with pytest.raises(ValueError, match="draft"):
        history.published(planning=True)


def test_plan_requires_a_clean_current_published_base(history, monkeypatch, tmp_path):
    from datetime import date

    releases = {"v0.1.0": date(2026, 1, 1)}
    responses = {
        ("git", "status", "--porcelain"): "",
        ("git", "rev-parse", "HEAD"): SHA,
        ("git", "rev-parse", "origin/main"): SHA,
        ("git", "tag", "--list", "v0.1.1"): "",
    }
    monkeypatch.setattr(history, "run", lambda *args: responses[args])
    monkeypatch.setattr(history, "read_version", lambda root: "0.1.0")
    monkeypatch.setattr(history, "ROOT", tmp_path)
    monkeypatch.setattr(history, "history", lambda previous, target: {SHA: "change"})
    notes = tmp_path / "notes.md"
    notes.write_text(NOTES)
    (tmp_path / "CHANGELOG.md").write_text(
        f"## 0.1.0\n\n{release['metadata']('0.1.0', releases['v0.1.0'])}\n\n{NOTES}\n"
    )
    history.plan(releases, SHA, "0.1.1", SHA, notes)
    with pytest.raises(ValueError, match="not newer"):
        history.plan(releases, SHA, "0.1.0", SHA, notes)
    with pytest.raises(ValueError, match="current origin/main"):
        history.plan(releases, SHA, "0.1.1", SHA[:7], notes)
    responses[("git", "tag", "--list", "v0.1.1")] = "v0.1.1"
    with pytest.raises(ValueError, match="already exists"):
        history.plan(releases, SHA, "0.1.1", SHA, notes)
    responses[("git", "status", "--porcelain")] = " M CHANGELOG.md"
    with pytest.raises(ValueError, match="clean branch"):
        history.plan(releases, SHA, "0.1.1", SHA, notes)


def test_reader_preview_reuses_the_highlights_and_keeps_notices(tree, history):
    second = "bcdef00" + "2" * 33
    full = (
        f"Live video recovers after a stall <!-- refs: {SHA[:7]} -->\n\n"
        "> **Upgrade.** Check your camera settings.\n\n"
        f"- **Pick a stream** for each camera. <!-- refs: {second[:7]} -->\n\n"
        "### Features\n\n"
        f"- You can select the stream. [`{second[:7]}`]({release['COMMITS']}{second})\n\n"
        + NOTES.partition("\n\n")[2]
    )
    release["prepare"]("9.9.9", full, root=tree)
    assert release["release_notes"]("9.9.9", tree) == full
    assert release["release_body"]("9.9.9", tree) == (
        "**Live video recovers after a stall**\n\n"
        "> **Upgrade.** Check your camera settings.\n\n"
        "- **Pick a stream** for each camera.\n\n"
        "[Full changelog](https://keystone.armstr.ng/docs/changelog/#v9.9.9) · "
        f"[Compare changes](https://github.com/seeARMS/keystone/compare/v{APP_VERSION}...v9.9.9)"
    )
    history.check_coverage(full, {SHA, second})
    with pytest.raises(ValueError, match="Missing"):
        history.check_coverage(full, {SHA, second, "e" * 40})
    for invalid in [
        full.replace("refs: abcdef0", "refs: deadbee"),
        full.replace("refs: abcdef0", "refs: bcdef00"),
        full.replace(" <!-- refs: bcdef00 -->", ""),
        full.replace("refs: abcdef0", "refs: abcdef0 abcdef0"),
        full.replace("### Fixes", "> **Upgrade.** Misplaced notice.\n\n### Fixes"),
        full + "\n" + NOTES.splitlines()[-1],
    ]:
        with pytest.raises(ValueError):
            release["note_commits"](invalid)


def test_preview_never_prepares_a_version(tree):
    script = tree / "scripts/release.py"
    script.parent.mkdir()
    shutil.copy(ROOT / "scripts/release.py", script)
    before = [(tree / path).read_bytes() for path in release["VERSIONED_FILES"]]
    command = [sys.executable, script, "--preview-body", APP_VERSION]
    assert subprocess.check_output(command, text=True) == release["release_body"](APP_VERSION, tree) + "\n"
    assert subprocess.run([*command, "9.9.9"], capture_output=True).returncode != 0
    assert [(tree / path).read_bytes() for path in release["VERSIONED_FILES"]] == before


def test_single_outcome_has_no_filler_or_empty_list(tree):
    one = NOTES.replace("Cameras recover faster.", "Camera recovery")
    release["prepare"]("9.9.9", one, root=tree)
    assert release["release_body"]("9.9.9", tree).startswith("**Camera recovery**\n\n[Full changelog]")


def test_release_footers_follow_the_published_sequence(tree, history, monkeypatch):
    from datetime import date

    versions = ["1.0.0", "0.9.8", "0.8.2"]
    published = {f"v{v}": date(2026, 1, 1) for v in reversed(versions)}
    file = tree / "CHANGELOG.md"
    sections = [
        f"## {v}\n\n{release['metadata'](v, published['v' + v])}\n\n{NOTES}\n\n"
        for v in versions
    ]
    file.write_text("".join(sections))
    assert release["release_body"]("0.9.8", tree).endswith(
        "[Full changelog](https://keystone.armstr.ng/docs/changelog/#v0.9.8) · "
        "[Compare changes](https://github.com/seeARMS/keystone/compare/v0.8.2...v0.9.8)"
    )
    assert release["release_body"]("0.8.2", tree) == (
        "**Cameras recover faster.**\n\n[Full changelog](https://keystone.armstr.ng/docs/changelog/#v0.8.2)"
    )
    monkeypatch.setattr(history, "ROOT", tree)
    file.write_text(sections[0] + sections[2])
    with pytest.raises(ValueError, match="differ from published"):
        history.replay(published, None, history.OMISSIONS)
    for malformed in [
        sections[0] + sections[0],
        "".join(reversed(sections)),
        sections[0].replace("/tag/v1.0.0", "/tag/v0.9.8"),
        sections[0] + "[GitHub release](https://github.com/seeARMS/keystone/releases/tag/v1.0.0)",
    ]:
        file.write_text(malformed)
        with pytest.raises(ValueError):
            release["release_body"]("1.0.0", tree)


@pytest.fixture
def candidate(tree, history, monkeypatch):
    """One published base, two changes, then a squash release, all in a private repo."""
    monkeypatch.setattr(history, "ROOT", tree)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    for key in ("GIT_DIR", "GIT_INDEX_FILE", "GIT_WORK_TREE"):
        monkeypatch.delenv(key, raising=False)
    real_run = history.run
    published = [f"v{APP_VERSION}"]

    def service(*args):
        if args[:2] == ("gh", "api"):
            return json.dumps([[
                dict(tag_name=tag, published_at="2026-01-01T00:00:00Z", draft=False, prerelease=False)
                for tag in published
            ]])
        if args[:3] == ("git", "remote", "get-url"):
            return f"https://github.com/{history.REPO}.git"
        if args[:2] == ("git", "ls-remote"):
            return real_run("git", "ls-remote", ".", *args[3:])
        return real_run(*args)

    monkeypatch.setattr(history, "run", service)

    def git(*args):
        return real_run("git", *args)

    git("init", "-q", "-b", "main")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.com")
    file = tree / release["CHANGELOG"]
    preamble, latest, _ = file.read_text().split("\n## ", 2)
    file.write_text(preamble + "\n## " + latest)
    git("add", ".")
    git("commit", "-qm", "Published version")
    git("tag", "-a", published[0], "-m", "Base")
    changes = []
    for change in ("camera", "audio"):
        (tree / change).write_text("change")
        git("add", change)
        git("commit", "-qm", change)
        changes.append(git("rev-parse", "HEAD"))
    first, second = changes
    notes = NOTES.replace(SHA, first).replace(SHA[:7], first[:7])
    notes += f"\n- Audio resumes. [`{second[:7]}`]({release['COMMITS']}{second})"
    release["prepare"]("9.9.9", notes, root=tree)
    git("commit", "-qam", "Release 9.9.9")
    return git, published, changes


def test_publish_once_and_resume_the_exact_tested_tag(candidate, history, tree):
    git, published, _ = candidate
    target = git("rev-parse", "HEAD")
    assert history.verify_publication(target) == "new"
    assert release["release_body"]("9.9.9", tree).endswith(f"/compare/v{APP_VERSION}...v9.9.9)")
    git("tag", "-a", "v9.9.9", "-m", "Release", target)
    assert history.verify_publication(target) == "tagged"
    published.append("v9.9.9")
    assert history.verify_publication(target) == "published"
    git("commit", "--allow-empty", "-qm", "An ordinary main push")
    assert history.verify_publication(git("rev-parse", "HEAD")) == "published"
    with pytest.raises(ValueError, match="tested main SHA"):
        history.verify_publication(target)


def test_publication_rechecks_final_history_and_all_full_ids(candidate, history, tree):
    git, _, (first, second) = candidate
    file = tree / release["CHANGELOG"]
    text = file.read_text()
    missing_base = text.split(f"## {APP_VERSION}\n")[0]
    changed_id = first[:7] + "0" * 33
    gap = "\n".join(line for line in text.split("\n") if second not in line)
    for bad, reason in [
        (missing_base, "Changelog versions"),
        (text.replace(first, changed_id), "Missing"),
        (missing_base.replace(first, changed_id), "Changelog versions"),
        (gap, "Missing"),
        (text.replace(f" <!-- refs: {first[:7]} -->", ""), "supporting commits"),
        (text.replace("Cameras recover faster.", "![Image](image.svg)"), "artwork"),
    ]:
        file.write_text(bad)
        git("commit", "--amend", "-qam", "Release 9.9.9")
        with pytest.raises(ValueError, match=reason):
            history.verify_publication(git("rev-parse", "HEAD"))
    file.write_text(text)
    (tree / release["BRAND"]).write_text((tree / release["BRAND"]).read_text() + "\nother = 1\n")
    git("commit", "--amend", "-qam", "Unexpected source edit")
    with pytest.raises(ValueError, match="Unexpected edits"):
        history.verify_publication(git("rev-parse", "HEAD"))
    (tree / "camera").write_text("late edit")
    git("commit", "--amend", "-qam", "Combined edits")
    with pytest.raises(ValueError, match="Unexpected files"):
        history.verify_publication(git("rev-parse", "HEAD"))


def test_publication_rejects_wrong_or_missing_tags(candidate, history):
    git, published, (first, second) = candidate
    target = git("rev-parse", "HEAD")
    git("tag", "v9.9.9", second)
    with pytest.raises(ValueError, match="tested SHA"):
        history.verify_publication(target)
    published.append("v9.9.9")
    with pytest.raises(ValueError, match="Wrong published"):
        history.verify_publication(target)
    published.pop()
    git("tag", "-d", "v9.9.9", published[0])
    with pytest.raises(ValueError, match="Missing or mismatched"):
        history.verify_publication(target)
    git("tag", published[0], first)
    with pytest.raises(ValueError, match="Wrong predecessor"):
        history.verify_publication(target)
    published.clear()
    with pytest.raises(ValueError, match="No published base"):
        history.verify_publication(target)


def test_untagged_failure_revert_replan_and_retry(candidate, history, tree):
    git, published, (_, late) = candidate
    base = git("rev-parse", published[0] + "^{commit}")
    source = tree / release["CHANGELOG"]
    complete = release["release_notes"]("9.9.9", tree)
    # A change reached main after planning but before the release squash.
    source.write_text("\n".join(line for line in source.read_text().split("\n") if late not in line))
    git("commit", "--amend", "-qam", "Release with stale notes")
    failed = git("rev-parse", "HEAD")
    with pytest.raises(ValueError, match="Missing"):
        history.verify_publication(failed)
    git("revert", "--no-edit", failed)
    restored = git("rev-parse", "HEAD")
    assert git("rev-parse", "HEAD^{tree}") == git("rev-parse", failed + "^^{tree}")
    assert history.verify_publication(restored) == "published"
    git("tag", "-f", published[0], restored)
    with pytest.raises(ValueError, match="Wrong published"):
        history.verify_publication(restored)
    git("tag", "-f", published[0], base)

    git("update-ref", "refs/remotes/origin/main", restored)
    releases, main, _ = history.published(planning=True)
    notes = tree / ".git" / "notes.md"
    notes.write_text(complete)
    with pytest.raises(ValueError, match="Missing"):
        history.plan(releases, main, "9.9.9", restored, notes)
    for sha, summary in [(failed, "Prepared the update."), (restored, "Rolled back the update.")]:
        complete += f"\n- {summary} [`{sha[:7]}`]({release['COMMITS']}{sha})"
    notes.write_text(complete)
    history.plan(releases, main, "9.9.9", restored, notes)
    release["prepare"]("9.9.9", complete, root=tree)
    git("commit", "-qam", "Retry release")
    retry = git("rev-parse", "HEAD")
    assert history.verify_publication(retry) == "new"
    git("tag", "-a", "v9.9.9", "-m", "Retry", retry)
    assert history.verify_publication(retry) == "tagged"
    published.append("v9.9.9")
    assert history.verify_publication(retry) == "published"
    git("tag", "-f", "v9.9.9", failed)
    with pytest.raises(ValueError, match="Wrong published"):
        history.verify_publication(retry)


def test_only_current_preparation_can_claim_the_version(candidate, history, tree):
    git, _, _ = candidate
    original = git("rev-parse", "HEAD")
    notes = release["release_notes"]("9.9.9", tree)
    assert history.verify_publication(original) == "new"

    git("revert", "--no-edit", original)
    rollback = git("rev-parse", "HEAD")
    git("switch", "-q", "--detach", original)
    with pytest.raises(ValueError, match="no longer the current preparation"):
        history.verify_publication(original)

    git("switch", "-q", "main")
    (tree / "camera").write_text("another change")
    git("commit", "-qam", "Another change")
    for sha in [original, rollback, git("rev-parse", "HEAD")]:
        notes += f"\n- Updated the camera release. [`{sha[:7]}`]({release['COMMITS']}{sha})"
    release["prepare"]("9.9.9", notes, root=tree)
    git("commit", "-qam", "Replacement release")
    replacement = git("rev-parse", "HEAD")
    assert history.verify_publication(replacement) == "new"

    git("switch", "-q", "--detach", original)
    with pytest.raises(ValueError, match="no longer the current preparation"):
        history.verify_publication(original)
    git("switch", "-q", "main")
    git("commit", "--allow-empty", "-qm", "Unrelated later push")
    git("switch", "-q", "--detach", replacement)
    with pytest.raises(ValueError, match="Main moved"):
        history.verify_publication(replacement, fetched_main=replacement)
    assert history.verify_publication(replacement, fetched_main=git("rev-parse", "main")) == "new"


@pytest.mark.parametrize("withdraw", [False, True])
def test_release_workflow_refreshes_main_while_keeping_the_tested_checkout(
    candidate, history, tree, tmp_path_factory, monkeypatch, withdraw
):
    """Run the publish step with a file-only origin that advances during the docs request."""
    git, _, _ = candidate
    target = git("rev-parse", "HEAD")
    work = tmp_path_factory.mktemp("workflow")
    runner = work / "runner"
    git("clone", "-q", "--no-local", str(tree), str(runner))
    git("-C", str(runner), "switch", "-q", "--detach", target)
    (runner / ".git/info/exclude").write_text("/scripts/\n")
    (runner / "scripts").mkdir()
    for script in ("release.py", "release_history.py", "release_docs.py"):
        shutil.copy(ROOT / "scripts" / script, runner / "scripts")

    def command(name, body):
        path = work / name
        path.write_text("#!/bin/bash\nset -eu\n" + body)
        path.chmod(0o700)

    monkeypatch.setenv("REAL_GIT", shutil.which("git"))
    monkeypatch.setenv("ORIGIN", str(tree))
    monkeypatch.setenv("RUNNER_TEMP", str(work))
    monkeypatch.setenv("GITHUB_ENV", str(work / "env"))
    monkeypatch.setenv("SHA", target)
    (work / "python3").symlink_to(sys.executable)
    # Only the repository identity and HTTP services are simulated. Fetch and push use local Git.
    command("git", """
if [[ "$1" = remote && "$2" = get-url ]]; then
    echo https://github.com/seeARMS/keystone.git
else
    exec "$REAL_GIT" "$@"
fi
""")
    published = history.run("gh", "api")
    command("gh", f"""
if [[ "$1" = api ]]; then
    echo '{published}'
else
    echo "$*" >> "$RUNNER_TEMP/writes"
fi
""")
    change = 'revert --no-edit "$SHA"' if withdraw else 'commit --allow-empty -qm "Later push"'
    command("curl", f"""
git -C "$ORIGIN" {change} >/dev/null
echo '<header><h2 id="v9.9.9"></h2><a href="{release["RELEASES"]}/tag/v9.9.9">Release</a></header>'
""")
    monkeypatch.setenv("PATH", str(work), prepend=":")
    workflow = yaml.safe_load((ROOT / ".github/workflows/release.yml").read_text())
    steps = workflow["jobs"]["release"]["steps"]
    publish = next(step["run"] for step in steps if "--verify-publish" in step.get("run", ""))
    result = subprocess.run(
        ["bash", "-eo", "pipefail", "-c", publish], cwd=runner, text=True, capture_output=True, timeout=30
    )
    assert git("rev-parse", "main") != target
    assert git("-C", str(runner), "rev-parse", "HEAD") == target
    if withdraw:
        assert result.returncode and "no longer the current preparation" in result.stderr
        assert not (work / "writes").exists()
        assert not git("tag", "--list", "v9.9.9")
        assert not git("-C", str(runner), "tag", "--list", "v9.9.9")
    else:
        assert result.returncode == 0, result.stderr
        assert git("rev-parse", "v9.9.9^{commit}") == target
        assert (work / "writes").read_text().startswith("release create v9.9.9 --verify-tag")


def test_cannot_repair_an_unpublished_bump_in_a_later_commit(candidate, history):
    git, _, _ = candidate
    git("commit", "-qm", "Unrelated follow-up", "--allow-empty")
    with pytest.raises(ValueError, match="Wrong predecessor"):
        history.verify_publication(git("rev-parse", "HEAD"))


def test_publication_requires_main_lineage(candidate, history):
    git, published, _ = candidate
    target = git("rev-parse", "HEAD")
    git("switch", "-qc", "side", "HEAD^")
    git("commit", "--allow-empty", "-qm", "Side branch")
    side = git("rev-parse", "HEAD")
    git("switch", "-q", "main")
    git("merge", "-q", "--no-ff", "side", "-m", "Integration")
    git("switch", "-q", "--detach", side)
    with pytest.raises(ValueError, match="first-parent"):
        history.verify_publication(side)
    git("switch", "-q", "--detach", target)
    git("tag", "-f", published[0], side)
    with pytest.raises(ValueError, match="Wrong predecessor"):
        history.verify_publication(target)


def test_wait_for_deployed_release_only_before_writes(candidate, history, monkeypatch, capsys):
    git, published, _ = candidate
    target = git("rev-parse", "HEAD")
    monkeypatch.setattr(sys, "argv", ["release_history.py", "--verify-publish", target, "--wait-for-docs"])
    calls = []

    def delayed(tag):
        calls.append(tag)
        if len(calls) == 1:
            raise ValueError("Docs deployment failed")

    monkeypatch.setattr(history, "wait_for_docs", delayed)
    capsys.readouterr()
    with pytest.raises(ValueError, match="Docs deployment failed"):
        history.main()
    assert not git("tag", "--list", "v9.9.9")
    history.main()
    assert capsys.readouterr().out.strip() == "new"
    git("tag", "v9.9.9", target)
    history.main()
    assert capsys.readouterr().out.strip() == "tagged"
    published.append("v9.9.9")
    history.main()
    assert capsys.readouterr().out.strip() == "published"
    git("commit", "--allow-empty", "-qm", "Ordinary push")
    monkeypatch.setattr(sys, "argv", [*sys.argv[:2], git("rev-parse", "HEAD"), "--wait-for-docs"])
    history.main()
    assert capsys.readouterr().out.strip() == "published"
    assert calls == ["v9.9.9"] * 3


def test_publish_rechecks_the_original_sha_after_deployment(candidate, history, monkeypatch):
    git, _, changes = candidate
    target = git("rev-parse", "HEAD")
    monkeypatch.setattr(sys, "argv", ["release_history.py", "--verify-publish", target, "--wait-for-docs"])
    monkeypatch.setattr(history, "wait_for_docs", lambda tag: git("tag", tag, changes[0]))
    with pytest.raises(ValueError, match="tested SHA"):
        history.main()


@pytest.fixture
def deployment(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import release_docs

    pauses = []
    monkeypatch.setattr(release_docs, "sleep", pauses.append)
    return release_docs, pauses


def test_docs_require_heading_and_exact_backlink_in_the_same_header(deployment, monkeypatch):
    docs, pauses = deployment
    tag = "v9.9.9"
    href = f"{release['RELEASES']}/tag/{tag}"
    link = f'<a href="{href}">GitHub release</a>'
    heading = f'<h2 id="{tag}"><a href="#{tag}">{tag}</a></h2>'
    ready = f'<header>{heading}<time>Jan 1</time>{link}</header>'
    responses = iter([
        "<html>previous export</html>",
        ready.replace(tag, tag + "0"),
        f"<header>{heading}</header><header>{link}</header>",
        ready.replace(href, href + "0"),
        f"<script>{ready}</script>",
        ready,
    ])

    def fetch(command, **kwargs):
        assert command[-1] == release["DOCS"]
        assert "--max-time" in command
        return next(responses)

    monkeypatch.setattr(docs.subprocess, "check_output", fetch)
    docs.wait_for_docs(tag)
    assert len(pauses) == 5


@pytest.mark.parametrize("unavailable", [True, False])
def test_missing_or_unavailable_deployment_times_out(deployment, monkeypatch, unavailable):
    docs, pauses = deployment

    def fetch(command, **kwargs):
        if unavailable:
            raise subprocess.CalledProcessError(22, command)
        return '<header><h2 id="v9.9.9">v9.9.9</h2></header>'

    monkeypatch.setattr(docs.subprocess, "check_output", fetch)
    with pytest.raises(ValueError, match="Docs deployment.*original tested SHA"):
        docs.wait_for_docs("v9.9.9")
    assert 0 < sum(pauses) < 600


def test_planned_credits_follow_included_commits_and_refs(history, monkeypatch, tree, capsys):
    import release_credits as credits

    def user(login):
        return {"login": login, "__typename": "User"}

    def node(sha, authors, prs):
        return {
            "oid": sha,
            "authors": {"totalCount": len(authors), "nodes": [{"user": a} for a in authors]},
            "associatedPullRequests": {"totalCount": len(prs), "nodes": prs},
        }

    docs = "b" * 40
    draft = NOTES + f"\n\n### Maintenance\n\n- Updated docs. [`bbbbbbb`]({release['COMMITS']}{docs})"
    pr = {"number": 7, "merged": True, "mergeCommit": {"oid": SHA}, "author": user("Zed")}
    records = [
        node(SHA, [user("zed"), user("Amy"), user("seeARMS"), None], [
            pr, {**pr, "merged": False, "author": user("Wrong")},
            {**pr, "mergeCommit": {"oid": docs}, "author": user("Other")},
        ]),
        node(docs, [user("Bob"), user("codex"), user("claude"), user("app[bot]")], []),
        node("c" * 40, [user("Omitted")], []),
    ]
    monkeypatch.setattr(history, "published", lambda planning: ({}, SHA, {}))
    monkeypatch.setattr(history, "plan", lambda *args: draft)
    monkeypatch.setattr(credits, "lookup", lambda ids: [n for n in records if n["oid"] in ids])
    monkeypatch.setattr(sys, "argv", ["release_history.py", "--plan", "9.9.9", "--target", SHA, "--notes", "draft"])
    history.main()
    output = capsys.readouterr()
    assert "unresolved co-author" in output.err
    reviewed = output.out.strip()
    assert credits.annotate(reviewed, reversed(records)) == reviewed
    release["prepare"]("9.9.9", reviewed, root=tree)
    body = release["release_body"]("9.9.9", root=tree)
    assert body.startswith("**Cameras recover faster.** *With contributions from @Amy and @Zed*")
    assert "### Credits\n\nThank you to @Amy, @Bob, and @Zed for contributing to this release." in body
    assert body.count("@") == 5
    assert credits.annotate(reviewed, [node(SHA, [], []), node(docs, [], [])]) == draft
    with pytest.raises(ValueError, match="Missing attribution"):
        credits.annotate(draft, records[:1])
    with pytest.raises(ValueError, match="Invalid GitHub"):
        credits.contributors(node(SHA, [user("unsafe](link)")], []))
    with pytest.raises(ValueError, match="Incomplete authors"):
        credits.contributors({**records[0], "authors": {"totalCount": 1, "nodes": []}})
