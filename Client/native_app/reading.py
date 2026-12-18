"""Lay out a processed batch's pages in one folder."""
import os
from pathlib import Path
import re
import shutil

from .state import EXTENSIONS

CHAPTER_STEM = re.compile(r"Ch\.[0-9]{5}\.[0-9]{3}_P[0-9]{5}", re.IGNORECASE)
READING_CHAPTER_STEM = re.compile(CHAPTER_STEM.pattern + r"(?:_[0-9]+)?", re.IGNORECASE)


def reading_pages(batch, folder):
    """Link the batch's processed pages and originals for failed pages into folder.

    Each page's output sits in its own job folder. The shared folder is rebuilt on
    every call and recycled with its batch. Returns one path per page in reading
    order, with None for missing images.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.iterdir():
        if (old.suffix.lower() in EXTENSIONS and (old.stem.isdecimal() or READING_CHAPTER_STEM.fullmatch(old.stem))
                and old.is_file()):
            old.unlink()
    width = max(3, len(str(len(batch.jobs))))
    pages = []
    chapter_stems = set()
    for number, job in enumerate(batch.jobs, 1):
        stem = f"{number:0{width}d}"
        if CHAPTER_STEM.fullmatch(job.source.stem):
            stem = job.source.stem
            key = stem.casefold()
            # Reserve names even for pending pages so reopening the folder keeps the same names.
            if key in chapter_stems:
                stem += f"_{number:0{width}d}"
            chapter_stems.add(key)
        if job.status == "failed":
            source = job.input_source
        elif job.status == "complete" and job.output:
            source = Path(job.output)
        else:
            source = None
        if source is None or not source.is_file():
            pages.append(None)
            continue
        page = folder / f"{stem}{source.suffix.lower()}"
        try:
            os.link(source, page)
        except OSError:
            shutil.copy2(source, page)
        pages.append(page)
    return pages
