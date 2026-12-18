"""One resumable snapshot per manga batch, confined to the dev workspace."""
from dataclasses import dataclass
import json
from pathlib import Path
import re

from .catalog import clean_manga
from . import chapters as chapter_rules
from .session import SessionStore, relocated_path
from .settings import APP


@dataclass(frozen=True)
class LibraryEntry:
    id: str
    title: str
    cover: str
    subtitle: str
    manga_id: str = ""
    source: str = "development"
    cover_url: str = ""
    cover_version: int = 0
    total_images: int = 0
    translated_images: int = 0
    created_at: float = 0.
    chapters: str = ""
    failed_images: int = 0

    @property
    def finished(self):
        return self.total_images > 0 and self.translated_images == self.total_images

    @property
    def readable(self):
        return self.translated_images > 0 or self.failed_images > 0


class LibraryStore:
    def __init__(self, directory=None):
        self.directory = Path(directory) if directory is not None else APP / "output/native-app"
        self.activity_sync = None

    def session(self, batch_id):
        if not isinstance(batch_id, str) or re.fullmatch(r"[0-9a-f]{32}", batch_id) is None:
            raise ValueError("Invalid batch ID.")
        # Same parent as the active session keeps saved artifact paths relocatable.
        return SessionStore(self.directory / f"batch-{batch_id}.json", self.directory / "runs")

    def glossary_path(self, manga_id):
        # One glossary per manga, shared by all its batches; deleting the manga keeps it.
        if re.fullmatch(r"[1-9][0-9]*", str(manga_id)) is None:
            raise ValueError("Invalid manga ID.")
        return self.directory / "glossaries" / f"{manga_id}.json"

    def save(self, batch, selected, view, secrets=(), progress=True):
        if batch.jobs and clean_manga(batch.manga):
            self.session(batch.batch_id).save(batch, selected, view, secrets)
            self.mark_reading(str(batch.manga['id']))
            # Progress re-reads every batch of the manga and checks each finished page's file;
            # during a run the window saves every few seconds and that starved it.
            if progress:
                self.refresh_progress(str(batch.manga['id']))

    def mark_reading(self, manga_id):
        # A manga added to the library starts as Reading until the user picks another status.
        values = self.activity_values(manga_id)
        if not values.get('status'):
            self.set_activity(manga_id, 'CURRENT', values.get('favorite') == 1, values.get('repeat'))

    def recycle_manga(self, manga_id, current_session=None, recycle=None, batch_id=None, status=None):
        from .workspace_recycle import recycle_manga
        return recycle_manga(self, manga_id, current_session, recycle, batch_id, status)

    def restore_recycled_workspaces(self):
        from .workspace_recycle import restore_recycled_workspaces
        restore_recycled_workspaces(self)

    def rating(self, manga_id):
        if self.activity_sync is not None and 'score_100' in self.activity_sync.values(manga_id):
            score = self.activity_sync.values(manga_id)['score_100']
            return score // 10 if score is not None else None
        ratings = self._ratings()
        value = ratings.get(manga_id)
        return value if type(value) is int and 0 <= value <= 10 else None

    def _ratings(self):
        try:
            ratings = json.loads((self.directory / "ratings.json").read_text(encoding="utf-8"))
            return ratings if isinstance(ratings, dict) else {}
        except (OSError, ValueError):
            return {}

    def set_rating(self, manga_id, value):
        if not isinstance(manga_id, str) or not manga_id.strip():
            raise ValueError("A manga ID is required.")
        if value is not None and (type(value) is not int or not 0 <= value <= 10):
            raise ValueError("Ratings must be between 0 and 10.")
        ratings = self._ratings()
        if value is None:
            ratings.pop(manga_id, None)
        else:
            ratings[manga_id] = value
        self.directory.mkdir(parents=True, exist_ok=True)
        temporary = self.directory / "ratings.tmp"
        temporary.write_text(json.dumps(ratings, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(self.directory / "ratings.json")
        if self.activity_sync is not None:
            self.activity_sync.change(manga_id, score_100=value * 10 if value is not None else None)

    def forget(self, manga_id):
        """Remove a title's rating and activity once it has left the library."""
        ratings = self._ratings()
        if manga_id in ratings:
            self.set_rating(manga_id, None)
        path = self.directory / 'activity-preferences.json'
        try:
            values = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            values = {}
        if isinstance(values, dict) and manga_id in values:
            from .activity_sync import atomic_json
            values.pop(manga_id)
            atomic_json(path, values)
        if self.activity_sync is not None:
            self.activity_sync.forget(manga_id)

    def activity_values(self, manga_id):
        if self.activity_sync is not None:
            return self.activity_sync.values(manga_id)
        try:
            return json.loads((self.directory / 'activity-preferences.json').read_text(encoding='utf-8')).get(manga_id, {})
        except (OSError, ValueError):
            return {}

    def set_activity(self, manga_id, status, favorite, repeat=None):
        from .activity_sync import activity_dates, atomic_json
        previous = self.activity_values(manga_id)
        fields = dict(status=status, favorite=int(favorite), **activity_dates(previous, status))
        if repeat is not None:
            fields['repeat'] = repeat
        if status == 'REPEATING' and fields.get('repeat', previous.get('repeat', 0)) < 1:
            fields['repeat'] = 1  # Choosing Rereading means at least one reread.
        if self.activity_sync is not None:
            self.activity_sync.change(manga_id, **fields)
            return
        path = self.directory / 'activity-preferences.json'
        try:
            values = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            values = {}
        values[manga_id] = {**values.get(manga_id, {}), **fields}
        atomic_json(path, values)

    @staticmethod
    def _created_at(raw, jobs, path):
        created = raw.get("created_at")
        if type(created) in (int, float) and created > 0:
            return float(created)
        # Batches saved before created_at existed: the staging folder of the first page.
        staged = jobs[0].get("source_backup")
        try:
            return Path(staged).parent.stat().st_ctime if isinstance(staged, str) else path.stat().st_ctime
        except OSError:
            return path.stat().st_ctime

    def _chapters_path(self, batch_id):
        self.session(batch_id)
        return self.directory / f"chapters-{batch_id}.json"

    def _page_chapters(self, raw, jobs, finished):
        """Corrected chapters if the user set them, else detection cached once every page is translated."""
        path = self._chapters_path(raw["batch_id"])
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            saved = {}
        saved = saved if isinstance(saved, dict) else {}
        starts = saved.get("starts")
        if isinstance(starts, dict):
            return chapter_rules.chapters_from_starts({int(index): chapter for index, chapter in starts.items()}, len(jobs))
        detected = saved.get("detected")
        if saved.get("complete") and isinstance(detected, list) and len(detected) == len(jobs):
            return detected
        root = raw.get("workspace_root")
        detected = chapter_rules.detect_chapters(
            # Page text is read only once translation has finished; names alone until then.
            # Enlarged pages were never read, and looking for their text would load the
            # whole translation pipeline (seconds, on the window's thread).
            (job.get("source") or "",
             chapter_rules.page_texts(relocated_path(job.get("output"), root, self.directory))
             if finished and not job.get("enlarged") else [])
            for job in jobs)
        if finished:
            from .activity_sync import atomic_json
            atomic_json(path, dict(saved, detected=detected, complete=True))
        return detected

    def page_chapters(self, batch_id):
        """One chapter number (or None) per page, in reading order."""
        try:
            raw = json.loads(self.session(batch_id).path.read_text(encoding="utf-8"))
            jobs = [job for job in raw.get("jobs", []) if isinstance(job, dict)]
            raw["batch_id"] = batch_id
        except (OSError, ValueError, AttributeError):
            return []
        return self._page_chapters(raw, jobs, bool(jobs) and all(job.get("status") == "complete" for job in jobs))

    def navigation_chapters(self, batch_id, sources):
        """Use existing names/corrections for the hover menu, without loading page images or OCR."""
        try:
            saved = json.loads(self._chapters_path(batch_id).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            saved = {}
        return chapter_rules.navigation_chapters(sources, saved if isinstance(saved, dict) else {})

    def translated_pages(self, batch_id):
        """Indexes of the batch's pages with a saved translation."""
        try:
            raw = json.loads(self.session(batch_id).path.read_text(encoding="utf-8"))
            jobs = [job for job in raw.get("jobs", []) if isinstance(job, dict)]
        except (OSError, ValueError, AttributeError):
            return set()
        found = set()
        for index, job in enumerate(jobs):
            output = relocated_path(job.get("output"), raw.get("workspace_root"), self.directory)
            if job.get("status") == "complete" and isinstance(output, str) and Path(output).is_file():
                found.add(index)
        return found

    def chapter_progress(self, manga_id):
        """The highest chapter whose last page in any of the manga's batches is translated, or None."""
        done = set()
        for entry in self.entries(manga_id):
            done |= chapter_rules.chapters_translated(self.page_chapters(entry.id), self.translated_pages(entry.id))
        return max(done, default=None)

    def refresh_progress(self, manga_id):
        if self.activity_sync is not None:
            self.activity_sync.set_progress(manga_id, self.chapter_progress(manga_id))

    def set_chapter_starts(self, batch_id, starts):
        """Save the user's chapter corrections as {page_index: chapter}; None restores detection."""
        from .activity_sync import atomic_json
        path = self._chapters_path(batch_id)
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            saved = {}
        saved = saved if isinstance(saved, dict) else {}
        saved.pop("starts", None)
        if starts is not None:
            if any(type(index) is not int or index < 0 or type(chapter) is not int or chapter < 1
                   for index, chapter in starts.items()):
                raise ValueError("Chapter corrections need page numbers and chapters of 1 or more.")
            saved["starts"] = {str(index): chapter for index, chapter in sorted(starts.items())}
        atomic_json(path, saved)

    def entries(self, manga_id=None):
        entries = []
        for path in self.directory.glob("batch-*.json"):
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                manga = clean_manga(raw.get("manga"))
                jobs = raw.get("jobs")
                batch_id = raw.get("batch_id")
                if not manga or not isinstance(jobs, list) or not jobs or self.session(batch_id).path != path:
                    continue
                if manga_id is not None and manga["id"] != manga_id:
                    continue
                jobs = [job for job in jobs if isinstance(job, dict)]
                if not jobs:
                    continue
                first = jobs[0]
                cover = next((value for key in ("source_backup", "source", "output")
                              if isinstance(value := first.get(key), str) and Path(value).is_file()), "")
                done = 0
                failed = 0
                for job in jobs:
                    if job.get("status") == "failed":
                        failed += 1
                        continue
                    output = relocated_path(job.get("output"), raw.get("workspace_root"), self.directory)
                    if job.get("status") == "complete" and isinstance(output, str) and Path(output).is_file():
                        done += 1
                subtitle = f"{len(jobs)} {'image' if len(jobs) == 1 else 'images'} · {done} translated"
                label = chapter_rules.chapter_label(self._page_chapters(raw, jobs, done == len(jobs))) or ""
                entries.append((path.stat().st_mtime_ns, LibraryEntry(batch_id, manga["title"], cover,
                               subtitle, manga["id"], manga.get("source", "development"),
                               manga.get("cover_url", ""), manga.get("cover_version", 0), len(jobs), done,
                               self._created_at(raw, jobs, path), label, failed_images=failed)))
            except (OSError, ValueError, TypeError, AttributeError):
                continue
        return [entry for _, entry in sorted(entries, key=lambda item: item[0], reverse=True)]

