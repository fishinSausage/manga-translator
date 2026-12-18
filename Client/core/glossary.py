"""Per-manga glossary: proper nouns (고유명사) and each character's speech level (말투).

One JSON file per manga, shared by every upload of that manga. Translation
requests include it, and each reply may suggest new entries, which are merged
straight away so the next page already uses them.

A corrected name translation, or a speech level that differs from the stored
one, replaces it only when the next report for the same name or the same
speaker and listener repeats it, so one page's guess cannot rename a character
or flip a relationship. Renaming a character also renames its speech rows.
"""
import json
import os
import re
import threading
import unicodedata
from pathlib import Path


PROMPT_NAME_LIMIT = 150
NAME_KINDS = ("character", "place", "organization", "skill", "item", "title", "other")
SPEECH_FIELDS = ("level", "address")
_TAG = re.compile(r"<\s*/?\s*[A-Za-z0-9_-]+\s*>")
_LIMITS = dict(source=40, target=60, alias=40, kind=20,
               speaker=40, listener=40, level=20, address=40)


def _text(value, field):
    if not isinstance(value, str):
        return ""
    value = re.sub(r"\s+", " ", _TAG.sub("", value)).strip()
    return value if len(value) <= _LIMITS[field] else ""


def key(value):
    """Spelling-insensitive key: width, case and hiragana/katakana are ignored."""
    value = unicodedata.normalize("NFKC", value or "").casefold()
    value = "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in value)
    return re.sub(r"\s+", "", value)


def _count(value):
    return value if type(value) is int and value >= 0 else 0


def empty():
    return dict(names=[], speech=[])


def _speech_values(item, listener):
    values = {field: _text(item.get(field), field) for field in SPEECH_FIELDS}
    if not listener:
        # How a speaker addresses someone depends on who it is; with no listener,
        # an address (선배 for one senior) would be applied to everyone.
        values["address"] = ""
    return values


def normalize(raw):
    """Keep only well-formed entries; unknown fields are dropped."""
    data = empty()
    if not isinstance(raw, dict):
        return data
    seen = set()
    for item in raw.get("names") or []:
        if not isinstance(item, dict):
            continue
        source, target = _text(item.get("source"), "source"), _text(item.get("target"), "target")
        if not source or not target or key(source) in seen:
            continue
        seen.add(key(source))
        aliases = []
        for alias in item.get("aliases") or []:
            alias = _text(alias, "alias")
            if alias and key(alias) != key(source) and key(alias) not in map(key, aliases):
                aliases.append(alias)
        kind = _text(item.get("kind"), "kind").lower()
        pending = item.get("pending") if isinstance(item.get("pending"), dict) else {}
        pending = _text(pending.get("target"), "target")
        data["names"].append(dict(source=source, target=target, aliases=aliases[:6],
            kind=kind if kind in NAME_KINDS else "other",
            pending=dict(target=pending) if pending and key(pending) != key(target) else {},
            seen=_count(item.get("seen"))))
    pairs = set()
    for item in raw.get("speech") or []:
        if not isinstance(item, dict):
            continue
        speaker, listener = _text(item.get("speaker"), "speaker"), _text(item.get("listener"), "listener")
        values = _speech_values(item, listener)
        pair = (key(speaker), key(listener))
        if not speaker or not any(values.values()) or pair in pairs:
            continue
        pairs.add(pair)
        pending = item.get("pending") if isinstance(item.get("pending"), dict) else {}
        pending = {field: value for field, value in _speech_values(pending, listener).items() if value}
        data["speech"].append(dict(speaker=speaker, listener=listener, **values,
                                   pending=pending, seen=_count(item.get("seen"))))
    return data


def find_name(names, spelling):
    wanted = key(spelling)
    for entry in names:
        if key(entry["source"]) == wanted or wanted in map(key, entry["aliases"]):
            return entry
    return None


def _rename_speakers(data, old, new):
    """Speech rows name characters by their translation, so follow a corrected name."""
    def pair(entry):
        return key(entry["speaker"]), key(entry["listener"])

    renamed = []
    for entry in data["speech"]:
        if old in entry["address"]:
            entry["address"] = entry["address"].replace(old, new)
        fields = [field for field in ("speaker", "listener") if entry[field] and key(entry[field]) == key(old)]
        for field in fields:
            entry[field] = new
        if fields:
            renamed.append(entry)
    # A row already recorded under the new name wins over a renamed one.
    existing = {pair(entry) for entry in data["speech"] if not any(entry is r for r in renamed)}
    data["speech"] = [entry for entry in data["speech"]
                      if not (any(entry is r for r in renamed) and pair(entry) in existing)]


def merge(data, suggestions):
    """Merge one reply's suggestions into data in place; return how many entries changed."""
    if not isinstance(suggestions, dict):
        return 0
    changed = 0
    for item in (suggestions.get("names") or [])[:30]:
        if not isinstance(item, dict):
            continue
        source, target = _text(item.get("source"), "source"), _text(item.get("target"), "target")
        if not source or not target or key(source) == key(target):
            continue
        aliases = [alias for alias in (_text(a, "alias") for a in item.get("aliases") or []) if alias]
        entry = find_name(data["names"], source)
        if entry is None:
            entry = next((e for alias in aliases if (e := find_name(data["names"], alias))), None)
        if entry is None:
            kind = _text(item.get("kind"), "kind").lower()
            data["names"].append(dict(source=source, target=target,
                aliases=[a for a in aliases if key(a) != key(source)][:6],
                kind=kind if kind in NAME_KINDS else "other", pending={}, seen=1))
            changed += 1
            continue
        entry["seen"] += 1
        if key(target) == key(entry["target"]):
            entry["pending"] = {}  # The stored translation was confirmed.
        elif key(entry["pending"].get("target", "")) == key(target):
            # Corrected twice in a row: the stored translation really was wrong.
            _rename_speakers(data, entry["target"], target)
            entry["target"], entry["pending"] = target, {}
            changed += 1
        else:
            entry["pending"] = dict(target=target)
        known = {key(entry["source"]), *map(key, entry["aliases"])}
        for alias in [source, *aliases]:
            if key(alias) not in known and len(entry["aliases"]) < 6:
                entry["aliases"].append(alias)
                known.add(key(alias))
                changed += 1
    for item in (suggestions.get("speech") or [])[:20]:
        if not isinstance(item, dict):
            continue
        speaker, listener = _text(item.get("speaker"), "speaker"), _text(item.get("listener"), "listener")
        values = _speech_values(item, listener)
        if not speaker or not any(values.values()):
            continue
        pair = (key(speaker), key(listener))
        entry = next((e for e in data["speech"] if (key(e["speaker"]), key(e["listener"])) == pair), None)
        if entry is None:
            data["speech"].append(dict(speaker=speaker, listener=listener, **values, pending={}, seen=1))
            changed += 1
            continue
        entry["seen"] += 1
        for field, value in values.items():
            if not value:
                continue
            if value == entry[field]:
                entry["pending"].pop(field, None)  # The stored value was confirmed.
            elif entry["pending"].get(field) == value:
                # Reported twice in a row: the relationship really changed.
                entry[field] = value
                del entry["pending"][field]
                changed += 1
            else:
                entry["pending"][field] = value
    return changed


def prompt_names(names, previous_texts=None, limit=PROMPT_NAME_LIMIT):
    """All names up to the limit; above it, recently seen and frequent names win.

    The chosen entries keep their stored order so the prompt stays stable between pages.
    """
    if len(names) <= limit:
        return list(names)
    recent = key(" ".join(text for page in previous_texts or [] for text in page or []))

    def rank(item):
        index, entry = item
        spellings = [entry["source"], *entry["aliases"]]
        return (any(key(s) in recent for s in spellings), entry["seen"], -index)

    chosen = sorted(enumerate(names), key=rank, reverse=True)[:limit]
    return [entry for _index, entry in sorted(chosen, key=lambda item: item[0])]


def format_for_prompt(data, previous_texts=None):
    lines = []
    names = prompt_names(data["names"], previous_texts)
    if names:
        lines += ["### Names and terms",
                  "When a source term or one of its aliases appears, translate it exactly as listed."]
        for entry in names:
            spellings = " / ".join([entry["source"], *entry["aliases"]])
            lines.append(f"- {spellings} => {entry['target']} ({entry['kind']})")
    if data["speech"]:
        lines += ["### Speech levels",
                  "Keep each speaker's speech level and form of address toward the listener, "
                  "unless this page clearly shows the relationship has changed. A row with no particular "
                  "listener is only for lines addressed to no one in particular; toward a specific listener, "
                  "follow that pair's row or the relationship shown."]
        for entry in data["speech"][:100]:
            listener = entry["listener"] or "no particular listener"
            parts = [entry["level"]] if entry["level"] else []
            if entry["address"]:
                parts.append(f'calls them "{entry["address"]}"')
            lines.append(f"- {entry['speaker']} -> {listener}: {'; '.join(parts)}")
    return "\n".join(lines)


LEARNING_INSTRUCTION = """## GLOSSARY UPDATES
Besides the required keys, add a top-level "glossary" key to the same JSON object you return:
"glossary": {"names": [{"source": "...", "target": "...", "aliases": ["..."], "kind": "character"}],
             "speech": [{"speaker": "...", "listener": "...", "level": "...", "address": "..."}]}
- names: proper nouns that appear on this page and are not yet in the series glossary: character names,
  places, organizations, techniques or skills, items and titles. source is the exact source-language spelling,
  target is your translation, aliases are other spellings of the same name on this page (such as a kana
  reading), and kind is one of character, place, organization, skill, item, title or other. Never list ordinary words.
  Also list a glossary name whose translation this page clearly shows is wrong, for example when furigana
  or the text gives a different reading: use its glossary source and the corrected target. Otherwise keep
  using the glossary translation, and never list a glossary name just to repeat it.
- speech: for each named character who speaks on this page, the speech level your translation used, whenever
  it is not yet in the series glossary or differs from it. Identify speakers from the art, the dialogue and the
  previous pages; skip only lines whose speaker you cannot tell. speaker and listener are names as translated;
  use "" as the listener when the speaker addresses no one in particular or the listener is unclear. level is
  the speech level used (for Korean: 반말, 해요체 or 하십시오체), and address is how the speaker calls the
  listener (such as 선배 or a name with 군), or "" (always "" when the listener is "").
- Use empty lists when there is nothing new."""


class MangaGlossary:
    """File-backed glossary for one manga, safe to use from translation threads."""

    def __init__(self, path):
        self.path = Path(path)
        self._lock = threading.Lock()

    def load(self):
        try:
            return normalize(json.loads(self.path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            return empty()

    def save(self, data):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(self.path.name + ".tmp")
        temporary.write_text(json.dumps(normalize(data), ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temporary, self.path)

    def prompt_section(self, previous_texts=None):
        return format_for_prompt(self.load(), previous_texts)

    def merge(self, suggestions):
        with self._lock:
            data = self.load()
            before = json.dumps(data, sort_keys=True)
            changed = merge(data, suggestions)
            # Sightings and pending speech levels change no prompt line but still need saving.
            if json.dumps(data, sort_keys=True) != before:
                self.save(data)
            return changed


def attach(translation_config, path):
    """Send and update the manga's glossary on every translation request of a batch."""
    glossary = MangaGlossary(path)
    translation_config.glossary_enabled = True
    # Plain functions survive dataclass copies of the config and share one glossary.
    translation_config.glossary_prompt_provider = lambda previous_texts=None: glossary.prompt_section(previous_texts)
    translation_config.glossary_update_callback = lambda suggestions: glossary.merge(suggestions)
    return glossary
