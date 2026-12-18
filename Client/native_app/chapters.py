"""Chapter numbers for Japanese manga pages, from file/folder names or OCR'd title text."""
import json
from pathlib import Path
import re
import unicodedata

KANJI_DIGITS = {'〇': 0, '零': 0, '一': 1, '二': 2, '三': 3, '四': 4, '五': 5,
                '六': 6, '七': 7, '八': 8, '九': 9}
KANJI_UNITS = {'十': 10, '百': 100, '千': 1000}
NUMBER = r'([0-9]+|[〇零一二三四五六七八九十百千]+)'
# 第12話, 第十二話, 第12回, 第3章, 12話
JAPANESE = [re.compile(r'第' + NUMBER + r'[話话回章幕]'), re.compile(r'(?<![0-9])([0-9]+)[話话]')]
# Chapter 12, ch.12, ch_012, ep12, c012 (common in scan file and folder names)
LATIN = re.compile(r'(?<![a-z])(?:chapter|chap|ch|episode|ep|act|lesson|c)[ ._#-]*([0-9]+)(?:\.([0-9]{1,3}))?(?![0-9])')
TITLE_TEXT_LIMIT = 20  # Chapter titles are short; longer text is dialogue that may mention another chapter.


def kanji_number(text):
    if text.isdigit():
        return int(text)
    if all(character in KANJI_DIGITS for character in text):
        return int(''.join(str(KANJI_DIGITS[character]) for character in text))
    total = digit = 0
    for character in text:
        if character in KANJI_DIGITS:
            digit = KANJI_DIGITS[character]
        else:
            total += (digit or 1) * KANJI_UNITS[character]
            digit = 0
    return total + digit


def find_chapter(text, latin=True):
    text = unicodedata.normalize('NFKC', text).casefold().replace(' ', '')
    for pattern in JAPANESE + ([LATIN] if latin else []):
        match = pattern.search(text)
        if match and (number := kanji_number(match.group(1))) > 0:
            return number
    return None


def chapter_from_path(path):
    """The page file name, then its folder and the folder above it."""
    path = Path(path)
    for name in (path.stem, path.parent.name, path.parent.parent.name):
        if name and (chapter := find_chapter(name)) is not None:
            return chapter
    return None


def navigation_chapters(sources, saved=None):
    """Chapter labels for jumping, retaining decimal parts without changing activity counts."""
    sources, saved = list(sources), saved or {}
    starts = saved.get('starts')
    if isinstance(starts, dict):
        return [str(value) if value is not None else None for value in
                chapters_from_starts({int(index): chapter for index, chapter in starts.items()}, len(sources))]
    labels, current = [], None
    for source in sources:
        path = Path(source)
        for name in (path.stem, path.parent.name, path.parent.parent.name):
            name = unicodedata.normalize('NFKC', name).casefold()
            match = LATIN.search(name)
            if match:
                fraction = (match.group(2) or '').rstrip('0')
                current = str(int(match.group(1))) + ('.' + fraction if fraction else '')
                break
            chapter = find_chapter(name, latin=False)
            if chapter is not None:
                current = str(chapter)
                break
        labels.append(current)
    detected = saved.get('detected')
    if not any(labels) and isinstance(detected, list) and len(detected) == len(sources):
        return [str(value) if value is not None else None for value in detected]
    return labels


def chapter_from_texts(texts):
    """A chapter title on the page, such as 第12話 or Chapter 12."""
    for text in texts:
        if isinstance(text, str) and len(text.strip()) <= TITLE_TEXT_LIMIT and (chapter := find_chapter(text)) is not None:
            return chapter
    return None


def page_texts(output):
    """Source text the translation pipeline read on one page, from its saved editor session."""
    if not output:
        return []
    try:
        from core.editor_session import default_edit_session_path, legacy_edit_session_path
        paths = (default_edit_session_path(Path(output)), legacy_edit_session_path(Path(output)))
    except Exception:
        return []
    for path in paths:
        try:
            regions = json.loads(path.read_text(encoding='utf-8')).get('regions') or []
            return [region.get('source_text', '') for region in regions if isinstance(region, dict)]
        except (OSError, ValueError, AttributeError):
            continue
    return []


def detect_chapters(pages):
    """pages: (source path, OCR texts) in reading order. Returns one chapter number or None per page.

    File and folder names win when any page has one. Otherwise a page with a chapter title
    starts that chapter; titles that do not move forward are ignored as stray mentions.
    Pages before the first detected chapter stay None.
    """
    pages = list(pages)
    named = [chapter_from_path(source) for source, _ in pages]
    chapters, current = [], None
    if any(chapter is not None for chapter in named):
        for chapter in named:
            current = chapter if chapter is not None else current
            chapters.append(current)
        return chapters
    for _, texts in pages:
        chapter = chapter_from_texts(texts)
        if chapter is not None and (current is None or chapter > current):
            current = chapter
        chapters.append(current)
    return chapters


def chapters_from_starts(starts, total):
    """Expand {page_index: chapter} corrections into one chapter per page."""
    chapters, current = [], None
    for index in range(total):
        current = starts.get(index, current)
        chapters.append(current)
    return chapters


def chapter_starts(chapters):
    return {index: chapter for index, chapter in enumerate(chapters)
            if chapter is not None and (index == 0 or chapters[index - 1] != chapter)}


def chapter_label(chapters):
    found = sorted({chapter for chapter in chapters if chapter is not None})
    if not found:
        return None
    return f'Chapter {found[0]}' if len(found) == 1 else f'Chapters {found[0]}–{found[-1]}'


def chapters_translated(chapters, translated_pages):
    """Chapters whose last page in this batch has a saved translation."""
    translated = set(translated_pages)
    return {chapter for index, chapter in enumerate(chapters)
            if chapter is not None and index in translated
            and (index + 1 == len(chapters) or chapters[index + 1] != chapter)}
