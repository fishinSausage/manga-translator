"""Shared title values and explicit development fixtures for offline checks."""
from dataclasses import asdict, dataclass
import json
from pathlib import Path

from .settings import APP


def clean_manga(value):
    if not isinstance(value, dict):
        return {}
    if not all(isinstance(value.get(key), str) and value[key].strip() for key in ("id", "title")):
        return {}
    result = {key: value.get(key, "") for key in ("id", "title", "author", "source")
              if isinstance(value.get(key, ""), str)}
    if result.get("source") == "server":
        url, version = value.get("cover_url", ""), value.get("cover_version", 0)
        if isinstance(url, str) and type(version) is int and version >= 0:
            result.update(cover_url=url, cover_version=version)
    return result


@dataclass(frozen=True)
class MangaTitle:
    id: str
    title: str
    author: str = ""
    aliases: tuple = ()
    cover: str = ""
    source: str = "development"
    cover_url: str = ""
    cover_version: int = 0

    def metadata(self):
        return clean_manga(asdict(self))


class DevelopmentCatalog:
    label = "Development catalog · Server not connected"

    def __init__(self, path=None):
        path = Path(path) if path is not None else APP / "catalog/development.json"
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise ValueError("The development catalog must contain a list of titles.")
        self.titles = []
        ids = set()
        for item in raw:
            if not clean_manga(item) or item["id"] in ids:
                raise ValueError("Catalog titles need unique IDs and nonempty titles.")
            ids.add(item["id"])
            aliases = item.get("aliases", [])
            if not isinstance(aliases, list) or not all(isinstance(alias, str) for alias in aliases):
                raise ValueError("Catalog aliases must be a list of names.")
            cover = item.get("cover", "")
            self.titles.append(MangaTitle(item["id"], item["title"], item.get("author", ""),
                tuple(aliases), str(APP / cover) if cover else ""))

    def search(self, query):
        query = " ".join(query.casefold().split())
        if not query:
            return []
        compact = "".join(query.split())
        return [title for title in self.titles
                if any(query in name.casefold() or compact in "".join(name.casefold().split())
                       for name in (title.title, *title.aliases))][:20]

