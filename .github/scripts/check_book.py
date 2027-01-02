"""Validate local links, fragments and assets in a built mdBook."""

from html.parser import HTMLParser
from pathlib import Path
import sys
from urllib.parse import unquote, urlsplit


class Page(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.ids = set()
        self.links = []
        self.feed(path.read_text(encoding="utf-8"))
        self.close()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.add(attrs["id"])
        if tag != "base":
            for key in ("href", "src"):
                if attrs.get(key):
                    self.links.append(attrs[key])


def check(root):
    pages = {path: Page(path) for path in root.rglob("*.html")}
    if root / "index.html" not in pages:
        raise SystemExit(f"No index.html in {root}")
    errors = []
    for path, page in pages.items():
        for link in page.links:
            url = urlsplit(link)
            if url.scheme or url.netloc:
                continue
            target = (path.parent / unquote(url.path)).resolve() if url.path else path
            if target.is_dir():
                target /= "index.html"
            if not target.is_file() or (
                url.fragment and target in pages
                and unquote(url.fragment) not in pages[target].ids
            ):
                errors.append(f"{path.relative_to(root)} -> {link}")
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Checked local links and assets in {len(pages)} HTML files")


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve())
