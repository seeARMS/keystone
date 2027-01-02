"""Wait for a public changelog entry without depending on the release it links to."""

import subprocess
import sys
from html.parser import HTMLParser
from time import sleep

from release import DOCS, RELEASES


class ReleaseHeader(HTMLParser):
    """Match the version heading and backlink within one rendered release header."""

    def __init__(self, tag: str):
        super().__init__()
        self.tag = tag
        self.in_header = False
        self.version = None
        self.links = []
        self.found = False

    def handle_starttag(self, name, attrs):
        if name == "header":
            self.in_header = True
            self.version = None
            self.links = []
        elif self.in_header and name == "h2":
            self.version = dict(attrs).get("id")
        elif self.in_header and name == "a":
            url = dict(attrs).get("href") or ""
            if url.startswith(f"{RELEASES}/tag/"):
                self.links.append(url)

    def handle_endtag(self, name):
        if name == "header" and self.in_header:
            self.in_header = False
            if self.version == self.tag and self.links == [f"{RELEASES}/tag/{self.tag}"]:
                self.found = True


def wait_for_docs(tag: str) -> None:
    """Allow the independent Docs deploy up to ten minutes, including request time."""
    for attempt in range(20):
        if attempt:
            sleep(20)
        try:
            html = subprocess.check_output(
                ["curl", "-qfsS", "--max-time", "10", "--header", "Cache-Control: no-cache", DOCS],
                text=True,
            )
        except subprocess.CalledProcessError:
            continue
        header = ReleaseHeader(tag)
        header.feed(html)
        header.close()
        if header.found:
            return
        print(f"Waiting for {DOCS}#{tag} and its GitHub release link", file=sys.stderr)
    raise ValueError(
        f"Could not verify {DOCS}#{tag} and its GitHub release link. "
        "Check the Docs deployment, then rerun Release on the original tested SHA."
    )


if __name__ == "__main__":
    try:
        wait_for_docs(sys.argv[1])
    except ValueError as exc:
        sys.exit(f"error: {exc}")
