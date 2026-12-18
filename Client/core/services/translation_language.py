"""Conservative script checks for translated text, never source OCR."""
import html
import re

from core.inspection import emit_inspection
from utils.exceptions import TranslationError


class TranslationOutputError(TranslationError):
    """A completed response is unsuitable for rendering; never save a page."""


class TranslationLanguageError(TranslationOutputError):
    """Legacy exception; language checks now report warnings and keep output."""


_SCRIPTS = {
    "Korean": ((0x1100, 0x11FF), (0x3130, 0x318F), (0xA960, 0xA97F),
               (0xAC00, 0xD7FF)),
    "Japanese": ((0x3040, 0x30FF), (0x3400, 0x9FFF), (0xFF66, 0xFF9D)),
    "Chinese (Simplified)": ((0x3400, 0x9FFF), (0x20000, 0x323AF)),
    "Chinese (Traditional)": ((0x3400, 0x9FFF), (0x20000, 0x323AF)),
    "Russian": ((0x0400, 0x052F),),
    "Thai": ((0x0E00, 0x0E7F),),
    "Arabic": ((0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF),
               (0xFB50, 0xFDFF), (0xFE70, 0xFEFF)),
}
_ACRONYMS = frozenset(("TV", "DVD", "CD", "USB", "GPS", "PC", "AI", "VR", "SNS", "OK"))


def plain_text(value):
    return html.unescape(re.sub(r"</?[A-Za-z][^>]*>", "", value or "")).strip()


def unchanged_english_source(source, translation):
    """Allow an exact source copy, never an English translation of other text."""
    source = plain_text(source)
    letters = [c for c in source if c.isalpha()]
    return (bool(letters) and all(c.isascii() for c in letters)
            and source == plain_text(translation))


def wrong_language_items(translations, target_language, source_texts=None):
    """Return 1-based suspect items for targets with a distinctive script.

    Punctuation, numbers, known acronyms and OCR-failure sentinels are valid.
    English-only source text may be preserved when source OCR is known.
    Latin-script targets cannot be distinguished reliably by this check.
    """
    ranges = _SCRIPTS.get(target_language)
    if not ranges:
        return []
    wrong = []
    for index, value in enumerate(translations or [], start=1):
        text = plain_text(value)
        if text == "[OCR FAILED]":
            continue
        letters = [c for c in text if c.isalpha()]
        if not letters:
            continue
        if "".join(letters) in _ACRONYMS:
            continue
        if source_texts is not None and index <= len(source_texts):
            source = source_texts[index - 1]
            if unchanged_english_source(source, value):
                continue
        native = sum(any(lo <= ord(c) <= hi for lo, hi in ranges) for c in letters)
        latin_words = re.findall(r"[A-Za-z]+", text)
        latin = sum(map(len, latin_words))
        if not native or (len(latin_words) >= 3 and latin >= max(16, native * 3)):
            wrong.append(index)
    return wrong


def language_rule(target_language):
    script = " Use Hangul for Korean words, names and sound effects." if target_language == "Korean" else ""
    fallback = " English is not a fallback for non-English source text." if target_language != "English" else ""
    example = (' Example: {"1":"<BN>こんにちは</BN> || <BN>안녕하세요</BN>"}.'
               if target_language == "Korean" else "")
    return (f"The target language selected in Settings is {target_language}."
            " This language requirement takes precedence over conflicting style instructions,"
            " glossary entries and examples, with the source-copy exception below."
            f" Translate dialogue, captions, narration and sound effects into {target_language}."
            " Source-copy exception: if an item's actual source consists only of English letters,"
            " numbers and punctuation, preserve its content exactly, including spelling, case and"
            " punctuation. Use the same English content in both the source OCR and translated half."
            " Decide this from text visible in the original crop (or the supplied source transcript),"
            " never from your proposed translation. Never translate Japanese or other non-English"
            " source into English and then call it preserved source text."
            f"{script} Transcribe source OCR exactly, without translating it."
            " The source OCR before || stays in the source language; only the translation"
            f" after || must be {target_language}, except an unchanged English-source copy.{fallback}"
            " Restrictions on source-language characters apply only to the translated half, never OCR."
            " Preserve punctuation, numbers, style tags and standard acronyms where appropriate."
            f"{example} Before returning, check every translated value against this target language"
            " or the source-copy exception and correct it within this same response.")


def target_style_instructions(instructions, target_language):
    """Scope known legacy language rules to translation, preserving style tags."""
    instructions = instructions.replace(
        "The final translation must not contain Japanese or Chinese characters.",
        f"The translated half must be in {target_language}; source OCR must keep its original characters.")
    instructions = instructions.replace(
        "If the original consists only of special characters, English letters, and numbers, do not translate it and return it exactly as it is.",
        "If the actual source visible in this item's image consists only of English letters, numbers"
        " and punctuation, copy that source content exactly into both OCR and translation, without"
        f" rewriting it. All other source text must be translated into {target_language}.")
    if target_language != "Korean":
        instructions = instructions.replace("natural Korean comic mimetics", f"natural {target_language} comic mimetics")
        instructions = instructions.replace("Example: シャク / シャク → 아삭 아삭", "Use the selected target language for each sound effect.")
        instructions = instructions.replace("Example: ビクッ → 움찔, ゾクッ → 오싹", "Use the selected target language for body-reaction sounds.")
    return instructions


def flag_translation_language(translations, target_language, source_texts=None, *, retry_status=None):
    """Report suspect items to the page observer without changing translations."""
    wrong = wrong_language_items(translations, target_language, source_texts)
    if not wrong:
        return
    items = ", ".join(map(str, wrong))
    details = "; ".join(f"{index}: {plain_text(translations[index - 1])[:160]!r}" for index in wrong[:3])
    retry_note = {
        "attempted": "One automatic correction retry was made.",
        "failed": "The automatic correction retry failed.",
    }.get(retry_status, "No automatic correction retry was made.")
    message = (f"Language warning: expected {target_language}; check items {items}."
               f" Flagged text: {details}. {retry_note}"
               " The best available translation is kept and rendered.")
    emit_inspection("translation_warning", message=message, items=wrong,
                    target_language=target_language)


def check_translation_result(result, target_language, *, retry=None):
    """Retry suspect items once, preserving source OCR and every other item."""
    translations, source_texts = result
    wrong = wrong_language_items(translations, target_language, source_texts)
    retry_status = None
    if wrong and retry is not None:
        retry_status = "attempted"
        emit_inspection("translation_retry", items=wrong, target_language=target_language)
        try:
            corrections = retry(wrong, result)
            if (not isinstance(corrections, list) or len(corrections) != len(wrong)
                    or any(not isinstance(value, str) or not plain_text(value)
                           or plain_text(value) == "[OCR FAILED]" for value in corrections)):
                raise TranslationOutputError("Invalid language-correction response")
            merged = list(translations)
            for index, correction in zip(wrong, corrections):
                source = ([source_texts[index - 1]] if source_texts is not None
                          and index <= len(source_texts) else None)
                if not wrong_language_items([correction], target_language, source):
                    merged[index - 1] = correction
            translations = merged
        except (TranslationError, ValueError, TypeError):
            # A correction failure must not discard a renderable first response.
            # Avoid including exception text, which can contain provider credentials.
            retry_status = "failed"
    flag_translation_language(translations, target_language, source_texts,
                              retry_status=retry_status)
    return translations, source_texts


def checked_translation(request, parse, target_language, *, enabled=False, retry=None):
    """Make the first request, then optionally correct flagged items once."""
    result = parse(request(""))
    return check_translation_result(result, target_language, retry=retry) if enabled else result
