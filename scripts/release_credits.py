"""Resolve reviewed note commits to GitHub accounts during planning only."""

import json
import re
import subprocess
import sys

from release import BYLINE, CREDITS, REFERENCE, REPO, note_commits

# Some automated Git trailers resolve to ordinary GitHub User objects.
EXCLUDED = {"seearms", "claude", "codex", "copilot", "dependabot", "renovate"}
FIELDS = """
... on Commit {
  oid
  authors(first:100) { totalCount nodes { user { login __typename } } }
  associatedPullRequests(first:50) {
    totalCount nodes { number merged mergeCommit { oid } author { login __typename } }
  }
}
"""


def lookup(commits):
    """Only interpolate validated object IDs. Refuse incomplete connections."""
    ids = sorted(commits)
    if not all(re.fullmatch("[a-f0-9]{40}", sha) for sha in ids):
        raise ValueError("Expected full Git commit IDs")
    for i in range(0, len(ids), 25):
        batch = ids[i:i + 25]
        objects = " ".join(f'c{sha}:object(oid:"{sha}"){{{FIELDS}}}' for sha in batch)
        owner, repo = REPO.split("/")
        query = f'query {{repository(owner:"{owner}",name:"{repo}"){{{objects}}}}}'
        response = json.loads(subprocess.check_output(["gh", "api", "graphql", "-f", f"query={query}"]))
        if response.get("errors"):
            raise ValueError("Incomplete GitHub contributor query")
        for sha in batch:
            node = response["data"]["repository"]["c" + sha]
            if not node or node["oid"] != sha:
                raise ValueError(f"Missing GitHub commit {sha}")
            yield node


def contributors(node):
    sha = node["oid"]
    for field in ("authors", "associatedPullRequests"):
        if len(node[field]["nodes"]) != node[field]["totalCount"]:
            raise ValueError(f"Incomplete {field} for {sha}")
    accounts = []
    for pr in node["associatedPullRequests"]["nodes"]:
        if pr["merged"] and (pr["mergeCommit"] or {}).get("oid") == sha:
            accounts.append((f"PR #{pr['number']}", pr["author"]))
    for i, author in enumerate(node["authors"]["nodes"]):
        accounts.append(("co-author" if i else "author", author["user"]))
    names = {}
    for role, account in accounts:
        if not account:
            print(f"{sha} unresolved {role}, review manually", file=sys.stderr)
            continue
        login = account["login"]
        key = login.lower()
        if account["__typename"] != "User" or key.endswith("[bot]") or key in EXCLUDED:
            continue
        if not re.fullmatch(r"[a-zA-Z0-9](?:-?[a-zA-Z0-9]){0,38}", login) or len(login) > 39:
            raise ValueError(f"Invalid GitHub account on {sha}")
        print(f"{sha} {role} @{login}", file=sys.stderr)
        names.setdefault(key, login)
    return names


def links(names):
    items = [f"[@{name}](https://github.com/{name})" for name in names]
    if len(items) <= 2:
        return " and ".join(items)
    return ", ".join(items[:-1]) + ", and " + items[-1]


def annotate(notes, nodes):
    """Regenerate both layers from the same set, ignoring any omitted commits."""
    commits = note_commits(notes)
    people = {n["oid"]: contributors(n) for n in nodes if n["oid"] in commits}
    if people.keys() != commits:
        raise ValueError("Missing attribution evidence")

    ordered = sorted(people)

    def names(refs):
        accounts = {}
        for sha in ordered:
            if sha.startswith(refs):
                accounts.update(people[sha])
        return links(accounts[key] for key in sorted(accounts))

    def byline(match):
        authors = names(tuple(match[1].split()))
        return (f" *With contributions from {authors}*" if authors else "") + match[0]

    intro, _, details = notes.partition("\n### ")
    intro = REFERENCE.sub(byline, BYLINE.sub("", CREDITS.sub("", intro)))
    everyone = names(("",))
    if everyone:
        intro = intro.rstrip() + f"\n\n**Credits**\n\nThank you to {everyone} for contributing to this release.\n"
    return intro + "\n### " + details
