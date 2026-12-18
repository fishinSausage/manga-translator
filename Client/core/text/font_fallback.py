"""Font fallback helpers for the Skia/HarfBuzz renderer.

The renderer normally uses one selected font family.  Some handwriting fonts are
missing CJK punctuation such as 【】, so this module finds a fallback font and
splits only the unsupported characters into fallback-font runs.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

from core.text.font_manager import get_font_cmap
from utils.logging import log_message

FALLBACK_FONT_KEY = "fallback"
FALLBACK_FONT_KEY_PREFIX = "fallback_"
STYLE_MARKER_CHARS = {"*"}
WHITESPACE_CHARS = {" ", "\t", "\n", "\r"}
FONT_EXTENSIONS = {".ttf", ".otf", ".ttc"}

# Prefer broad CJK/Korean fonts before decorative fonts.  The sort is only a
# priority hint; every candidate is still verified by cmap before use.
PRIORITY_NAME_HINTS = [
    "notosanscjkkr",
    "notosanscjk",
    "notosanskr",
    "sourcehansansk",
    "sourcehansanskr",
    "sourcehansans",
    "notoserifcjkkr",
    "notoserifcjk",
    "notoserifkr",
    "sourcehanserifk",
    "sourcehanserifkr",
    "sourcehanserif",
    "nanumgothic",
    "nanummyeongjo",
    "malgun",
    "droidsansfallback",
    "arialuni",
    "arialunicode",
    "unifont",
]

_fallback_font_cache: Dict[Tuple[Tuple[int, ...], Tuple[str, ...], Tuple[str, ...]], Optional[Path]] = {}
_fallback_fonts_cache: Dict[Tuple[Tuple[int, ...], Tuple[str, ...], Tuple[str, ...]], Tuple[Path, ...]] = {}


def fallback_font_key(index: int) -> str:
    if index <= 0:
        return FALLBACK_FONT_KEY
    return f"{FALLBACK_FONT_KEY_PREFIX}{index + 1}"


def _is_fallback_font_key(key: str) -> bool:
    return key == FALLBACK_FONT_KEY or key.startswith(FALLBACK_FONT_KEY_PREFIX)


def _normalize_name(path: Path) -> str:
    return "".join(ch for ch in path.stem.lower() if ch.isalnum())


def _candidate_score(path: Path) -> Tuple[int, int, str]:
    name = _normalize_name(path)
    for index, hint in enumerate(PRIORITY_NAME_HINTS):
        if hint in name:
            return (index, len(path.name), path.name.lower())
    return (len(PRIORITY_NAME_HINTS), len(path.name), path.name.lower())


def _configured_candidate_score(path: Path) -> Tuple[int, Tuple[int, int, str]]:
    name = _normalize_name(path)
    if "regular" in name or name.endswith("r"):
        style_score = 0
    elif any(hint in name for hint in ("light", "medium", "book")):
        style_score = 1
    elif any(hint in name for hint in ("italic", "oblique")):
        style_score = 4
    elif any(hint in name for hint in ("bold", "black", "heavy")):
        style_score = 5
    else:
        style_score = 2
    return (style_score, _candidate_score(path))


def _iter_font_files_in_dir(directory: Path, recursive: bool) -> Iterable[Path]:
    if not directory or not directory.exists() or not directory.is_dir():
        return
    try:
        iterator = directory.rglob("*") if recursive else directory.iterdir()
        for path in iterator:
            if path.is_file() and path.suffix.lower() in FONT_EXTENSIONS:
                yield path
    except Exception:
        return


def _system_font_dirs() -> List[Path]:
    dirs: List[Path] = []
    if sys.platform.startswith("win"):
        windir = os.environ.get("WINDIR", r"C:\Windows")
        dirs.append(Path(windir) / "Fonts")
        local = os.environ.get("LOCALAPPDATA")
        if local:
            dirs.append(Path(local) / "Microsoft" / "Windows" / "Fonts")
    elif sys.platform == "darwin":
        dirs.extend(
            [
                Path("/System/Library/Fonts"),
                Path("/Library/Fonts"),
                Path.home() / "Library" / "Fonts",
            ]
        )
    else:
        dirs.extend(
            [
                Path("/usr/share/fonts"),
                Path("/usr/local/share/fonts"),
                Path.home() / ".local" / "share" / "fonts",
                Path.home() / ".fonts",
            ]
        )
    return dirs


def _fallback_search_dirs(primary_font_dir: Optional[str]) -> List[Tuple[Path, bool]]:
    """Return (directory, recursive) pairs to search for fallback fonts."""
    dirs: List[Tuple[Path, bool]] = []

    env_dir = os.environ.get("MANGA_TRANSLATOR_FALLBACK_FONT_DIR")
    if env_dir:
        dirs.append((Path(env_dir), True))

    if primary_font_dir:
        font_dir = Path(primary_font_dir).resolve()
        dirs.append((font_dir, False))
        parent = font_dir.parent
        # Font packs usually live below ./fonts/<pack-name>.  Searching the
        # parent recursively lets the user simply drop Noto/SourceHan in any
        # font pack folder without adding a UI setting.
        dirs.append((parent, True))
        for name in ("_fallback", "fallback", "Fallback", "NotoSansCJK", "SourceHan"):
            dirs.append((parent / name, True))

    for directory in _system_font_dirs():
        dirs.append((directory, True))

    # De-duplicate while preserving order.  Recursive=True wins if the same dir
    # appears twice.
    merged: Dict[Path, bool] = {}
    for directory, recursive in dirs:
        try:
            resolved = directory.resolve()
        except Exception:
            resolved = directory
        merged[resolved] = merged.get(resolved, False) or recursive
    return list(merged.items())


def _all_supported_by(path: Path, needed_codepoints: Set[int]) -> bool:
    cmap = get_font_cmap(str(path))
    return bool(cmap) and needed_codepoints.issubset(cmap)


def _supported_codepoints_by(path: Path, needed_codepoints: Set[int]) -> Set[int]:
    cmap = get_font_cmap(str(path))
    if not cmap:
        return set()
    return set(needed_codepoints).intersection(cmap)


def _split_configured_font_paths(
    configured_font_paths: Optional[Union[str, Sequence[str]]],
) -> List[str]:
    if not configured_font_paths:
        return []

    raw_items: List[str] = []
    if isinstance(configured_font_paths, str):
        for line in configured_font_paths.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
            raw_items.extend(line.split(os.pathsep))
    else:
        for value in configured_font_paths:
            raw_items.extend(
                str(value or "")
                .replace("\r\n", "\n")
                .replace("\r", "\n")
                .split("\n")
            )

    entries: List[str] = []
    for item in raw_items:
        normalized = os.path.expandvars(str(item or "").strip().strip('"').strip("'"))
        if normalized:
            entries.append(normalized)
    return entries


def _configured_fallback_candidates(
    configured_font_paths: Optional[Union[str, Sequence[str]]],
    primary_font_dir: Optional[str],
) -> List[Path]:
    entries = _split_configured_font_paths(configured_font_paths)
    if not entries:
        return []

    primary_dir = None
    font_pack_parent = None
    if primary_font_dir:
        try:
            primary_dir = Path(primary_font_dir).expanduser().resolve()
            font_pack_parent = primary_dir.parent
        except Exception:
            primary_dir = Path(primary_font_dir).expanduser()
            font_pack_parent = primary_dir.parent

    candidates: List[Path] = []
    seen: Set[Path] = set()

    def add_candidate(path: Path) -> None:
        try:
            resolved = path.expanduser().resolve()
        except Exception:
            resolved = path.expanduser()
        if resolved in seen:
            return
        seen.add(resolved)
        candidates.append(resolved)

    def expand_entry(entry: str) -> List[Path]:
        raw_path = Path(entry).expanduser()
        possible_paths: List[Path] = [raw_path]
        if not raw_path.is_absolute():
            if primary_dir is not None:
                possible_paths.append(primary_dir / raw_path)
            if font_pack_parent is not None:
                possible_paths.append(font_pack_parent / raw_path)

        expanded: List[Path] = []
        expanded_seen: Set[Path] = set()
        for possible_path in possible_paths:
            try:
                resolved = possible_path.resolve()
            except Exception:
                resolved = possible_path
            if resolved in expanded_seen:
                continue
            expanded_seen.add(resolved)

            if resolved.is_file() and resolved.suffix.lower() in FONT_EXTENSIONS:
                expanded.append(resolved)
            elif resolved.is_dir():
                directory_fonts = sorted(
                    _iter_font_files_in_dir(resolved, True) or [],
                    key=_configured_candidate_score,
                )
                expanded.extend(directory_fonts)
        return expanded

    for entry in entries:
        for path in expand_entry(entry):
            add_candidate(path)

    return candidates


def _fallback_cache_key(
    needed_codepoints: Set[int],
    configured_font_paths: Optional[Union[str, Sequence[str]]],
    search_dirs: List[Tuple[Path, bool]],
) -> Tuple[Tuple[int, ...], Tuple[str, ...], Tuple[str, ...]]:
    return (
        tuple(sorted(needed_codepoints)),
        tuple(_split_configured_font_paths(configured_font_paths)),
        tuple(
            str(directory) + ("/**" if recursive else "")
            for directory, recursive in search_dirs
        ),
    )


def _automatic_fallback_candidates(
    primary_font_path: Optional[str],
    primary_font_dir: Optional[str],
) -> Tuple[List[Tuple[Path, str]], List[Tuple[Path, bool]]]:
    search_dirs = _fallback_search_dirs(primary_font_dir)

    primary_resolved: Optional[Path] = None
    if primary_font_path:
        try:
            primary_resolved = Path(primary_font_path).resolve()
        except Exception:
            primary_resolved = Path(primary_font_path)

    candidates: List[Path] = []
    seen: Set[Path] = set()
    for directory, recursive in search_dirs:
        for path in _iter_font_files_in_dir(directory, recursive):
            try:
                resolved = path.resolve()
            except Exception:
                resolved = path
            if primary_resolved is not None and resolved == primary_resolved:
                continue
            if resolved in seen:
                continue
            seen.add(resolved)
            candidates.append(resolved)

    candidates.sort(key=_candidate_score)
    return [(path, "font") for path in candidates], search_dirs


def find_fallback_fonts_for_codepoints(
    needed_codepoints: Set[int],
    primary_font_path: Optional[str] = None,
    primary_font_dir: Optional[str] = None,
    configured_font_paths: Optional[Union[str, Sequence[str]]] = None,
    verbose: bool = False,
) -> List[Path]:
    """Find fallback fonts that together support as many requested codepoints as possible."""
    if not needed_codepoints:
        return []

    auto_candidates, search_dirs = _automatic_fallback_candidates(
        primary_font_path,
        primary_font_dir,
    )
    cache_key = _fallback_cache_key(
        needed_codepoints,
        configured_font_paths,
        search_dirs,
    )
    if cache_key in _fallback_fonts_cache:
        return list(_fallback_fonts_cache[cache_key])

    candidate_entries: List[Tuple[Path, str]] = [
        (path, "configured")
        for path in _configured_fallback_candidates(
            configured_font_paths,
            primary_font_dir,
        )
    ]

    env_file = os.environ.get("MANGA_TRANSLATOR_FALLBACK_FONT")
    if env_file:
        env_path = Path(env_file)
        if env_path.exists() and env_path.suffix.lower() in FONT_EXTENSIONS:
            candidate_entries.append((env_path, "env"))

    seen: Set[Path] = set()
    unique_entries: List[Tuple[Path, str]] = []
    for path, source in candidate_entries + auto_candidates:
        try:
            resolved = path.resolve()
        except Exception:
            resolved = path
        if resolved in seen:
            continue
        seen.add(resolved)
        unique_entries.append((resolved, source))

    source_priority = {"configured": 2, "env": 1, "font": 0}
    candidate_support: List[Tuple[Path, str, int, Set[int]]] = []
    for order, (path, source) in enumerate(unique_entries):
        try:
            supported = _supported_codepoints_by(path, needed_codepoints)
        except Exception:
            continue
        if not supported:
            if source == "configured":
                log_message(
                    f"Configured fallback font does not support required glyphs: {path.name}",
                    verbose=verbose,
                )
            continue
        candidate_support.append((path, source, order, supported))

    remaining = set(needed_codepoints)
    selected: List[Path] = []
    while remaining:
        best_entry: Optional[Tuple[Path, str, int, Set[int]]] = None
        best_score: Optional[Tuple[int, int, int, int]] = None
        best_supported: Set[int] = set()

        for path, source, order, supported_all in candidate_support:
            if path in selected:
                continue
            supported = supported_all.intersection(remaining)
            if not supported:
                continue

            # Keep emoji variation sequences together when possible.  Without
            # this, U+2764 and U+FE0F can be split across fonts and render as
            # a plain text heart or disappear.
            emoji_sequence_score = 1 if 0xFE0F in supported else 0
            score = (
                emoji_sequence_score,
                len(supported),
                source_priority.get(source, 0),
                -order,
            )
            if best_score is None or score > best_score:
                best_score = score
                best_entry = (path, source, order, supported_all)
                best_supported = supported

        if best_entry is None:
            break

        path, source, _order, _supported_all = best_entry
        selected.append(path)
        remaining.difference_update(best_supported)
        chars = "".join(chr(cp) for cp in sorted(best_supported))
        if source == "configured":
            log_message(
                "Using configured font fallback for unsupported glyphs: "
                f"{path.name} ({path.parent}) chars={chars}",
                always_print=True,
            )
        elif source == "env":
            log_message(
                "Using fallback font from MANGA_TRANSLATOR_FALLBACK_FONT: "
                f"{path.name} chars={chars}",
                verbose=verbose,
            )
        else:
            log_message(
                "Using font fallback for unsupported glyphs: "
                f"{path.name} ({path.parent}) chars={chars}",
                always_print=True,
            )

        if not remaining:
            break

    if remaining:
        chars = "".join(chr(cp) for cp in sorted(remaining))
        log_message(
            f"No fallback font found for unsupported glyphs: {chars}",
            always_print=True,
        )

    _fallback_fonts_cache[cache_key] = tuple(selected)
    return selected


def find_fallback_font_for_codepoints(
    needed_codepoints: Set[int],
    primary_font_path: Optional[str] = None,
    primary_font_dir: Optional[str] = None,
    configured_font_paths: Optional[Union[str, Sequence[str]]] = None,
    verbose: bool = False,
) -> Optional[Path]:
    """Find one fallback font that supports every requested codepoint."""
    if not needed_codepoints:
        return None

    for path in _configured_fallback_candidates(configured_font_paths, primary_font_dir):
        try:
            if _all_supported_by(path, needed_codepoints):
                log_message(
                    "Using configured font fallback for unsupported glyphs: "
                    f"{path.name} ({path.parent})",
                    always_print=True,
                )
                return path
            log_message(
                f"Configured fallback font does not support required glyphs: {path.name}",
                verbose=verbose,
            )
        except Exception:
            continue

    env_file = os.environ.get("MANGA_TRANSLATOR_FALLBACK_FONT")
    if env_file:
        env_path = Path(env_file)
        if env_path.exists() and env_path.suffix.lower() in FONT_EXTENSIONS:
            if _all_supported_by(env_path, needed_codepoints):
                log_message(
                    f"Using fallback font from MANGA_TRANSLATOR_FALLBACK_FONT: {env_path.name}",
                    verbose=verbose,
                )
                return env_path
            log_message(
                f"Fallback font env file does not support required glyphs: {env_path.name}",
                verbose=verbose,
            )

    search_dirs = _fallback_search_dirs(primary_font_dir)
    cache_key = (
        tuple(sorted(needed_codepoints)),
        tuple(_split_configured_font_paths(configured_font_paths)),
        tuple(str(directory) + ("/**" if recursive else "") for directory, recursive in search_dirs),
    )
    if cache_key in _fallback_font_cache:
        return _fallback_font_cache[cache_key]

    primary_resolved: Optional[Path] = None
    if primary_font_path:
        try:
            primary_resolved = Path(primary_font_path).resolve()
        except Exception:
            primary_resolved = Path(primary_font_path)

    candidates: List[Path] = []
    seen: Set[Path] = set()
    for directory, recursive in search_dirs:
        for path in _iter_font_files_in_dir(directory, recursive):
            try:
                resolved = path.resolve()
            except Exception:
                resolved = path
            if primary_resolved is not None and resolved == primary_resolved:
                continue
            if resolved in seen:
                continue
            seen.add(resolved)
            candidates.append(resolved)

    candidates.sort(key=_candidate_score)

    for path in candidates:
        try:
            if _all_supported_by(path, needed_codepoints):
                _fallback_font_cache[cache_key] = path
                log_message(
                    "Using font fallback for unsupported glyphs: "
                    f"{path.name} ({path.parent})",
                    always_print=True,
                )
                return path
        except Exception:
            continue

    _fallback_font_cache[cache_key] = None
    chars = "".join(chr(cp) for cp in sorted(needed_codepoints))
    log_message(
        f"No fallback font found for unsupported glyphs: {chars}",
        always_print=True,
    )
    return None


def missing_codepoints_for_text(text: str, primary_cmap: Set[int]) -> Set[int]:
    """Codepoints unsupported by the primary font, ignoring markers/space."""
    if not text or not primary_cmap:
        return set()
    missing: Set[int] = set()
    for char in text:
        if char in STYLE_MARKER_CHARS or char in WHITESPACE_CHARS:
            continue
        cp = ord(char)
        if cp not in primary_cmap:
            missing.add(cp)
    return missing


def sanitize_text_with_font_fallback(
    text: str,
    font_cmaps: Dict[str, Set[int]],
    verbose: bool = False,
) -> str:
    """Remove only characters unsupported by every loaded render font."""
    if not text:
        return text

    cmaps = [cmap for cmap in font_cmaps.values() if cmap]
    if not cmaps:
        return text

    removed_chars: List[str] = []
    sanitized_chars: List[str] = []
    for char in text:
        if char in STYLE_MARKER_CHARS or char in WHITESPACE_CHARS:
            sanitized_chars.append(char)
            continue
        cp = ord(char)
        if any(cp in cmap for cmap in cmaps):
            sanitized_chars.append(char)
        else:
            removed_chars.append(char)

    if removed_chars:
        unique_removed = sorted(set(removed_chars), key=lambda c: ord(c))
        char_descriptions = [f"'{c}' (U+{ord(c):04X})" for c in unique_removed[:10]]
        if len(unique_removed) > 10:
            char_descriptions.append(f"... and {len(unique_removed) - 10} more")
        log_message(
            f"Removed {len(removed_chars)} unsupported character(s) after fallback search: "
            f"{', '.join(char_descriptions)}",
            always_print=True,
        )

    return "".join(sanitized_chars)


def _candidate_font_keys(preferred_key: str, font_cmaps: Dict[str, Set[int]]) -> List[str]:
    keys: List[str] = []

    def add(key: str) -> None:
        if key and key in font_cmaps and key not in keys:
            keys.append(key)

    add(preferred_key)
    if preferred_key != "regular":
        add("regular")
    for key in font_cmaps:
        if _is_fallback_font_key(key):
            add(key)
    return keys


def pick_font_key_for_char(
    char: str,
    preferred_key: str,
    font_cmaps: Optional[Dict[str, Set[int]]],
) -> str:
    """Pick style/regular/fallback for one character."""
    if not font_cmaps or char.isspace():
        return preferred_key

    cp = ord(char)
    for key in _candidate_font_keys(preferred_key, font_cmaps):
        cmap = font_cmaps.get(key)
        if not cmap or cp in cmap:
            return key
    return preferred_key


def split_text_by_font_support(
    text: str,
    preferred_key: str,
    font_cmaps: Optional[Dict[str, Set[int]]],
) -> List[Tuple[str, str]]:
    """Split text into runs that should be shaped with the same font key."""
    if not text:
        return []
    if not font_cmaps:
        return [(text, preferred_key)]

    runs: List[Tuple[str, str]] = []
    current_text: List[str] = []
    current_key: Optional[str] = None

    for char in text:
        key = pick_font_key_for_char(char, preferred_key, font_cmaps)
        if current_key is None:
            current_key = key
            current_text = [char]
        elif key == current_key:
            current_text.append(char)
        else:
            runs.append(("".join(current_text), current_key))
            current_key = key
            current_text = [char]

    if current_text and current_key is not None:
        runs.append(("".join(current_text), current_key))
    return runs
