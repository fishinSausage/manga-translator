"""Sample demo history: well-known titles with invented scores and drawn dummy pages.

The scores and dates are made up and the pages are placeholders drawn here, not
real manga images. The demo library receives them once. With a demo profile, the
exact 0-100 scores are synced.
"""
import json
import os
import uuid

from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QImage, QPainter, QPen

from .activity_sync import atomic_json

MARKER = "sample-history.json"
PAGES = 3
SAMPLE_TIME = 1767225600  # 2026-01-01 UTC; each title is one hour older than the one before
# (AniList media ID, catalog title, invented score_100 or None)
TITLES = (
    (30002, "Berserk", 85),
    (30013, "One Piece", 90),
    (30011, "Naruto", 75),
    (30025, "Fullmetal Alchemist", 95),
    (30026, "Hunter x Hunter", 80),
    (30042, "Dragon Ball", 70),
    (30054, "Yu-Gi-Oh!", 65),
    (33009, "JoJo's Bizarre Adventure Part 6: Stone Ocean", 92),
    (53390, "Attack on Titan", 60),
    (85486, "My Hero Academia", 55),
    (101517, "Jujutsu Kaisen", 78),
    (108556, "SPY x FAMILY", 72),
    (46765, "Kingdom", None),
    (105778, "Chainsaw Man", None),
)


def draw_page(path, title, page, translated):
    """A placeholder manga page: panels, one speech bubble and the title."""
    width, height = 720, 1024
    image = QImage(width, height, QImage.Format.Format_RGB32)
    image.fill(QColor("#fbfaf7"))
    accent = QColor.fromHsv(sum(map(ord, title)) * 37 % 360, 90, 215)
    painter = QPainter(image)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor("#1d1d1d"), 6))
        panels = (QRectF(36, 36, 648, 300), QRectF(36, 356, 314, 330),
                  QRectF(370, 356, 314, 330), QRectF(36, 706, 648, 282))
        for index, panel in enumerate(panels):
            painter.fillRect(panel, accent.lighter(130 + 12 * ((index + page) % 3)))
            painter.drawRect(panel)
        painter.setBrush(QColor("#ffffff"))
        bubble = QRectF(400, 400, 250, 150)
        painter.drawEllipse(bubble)
        painter.setPen(QColor("#1d1d1d"))
        font = QFont()
        font.setPixelSize(28)
        painter.setFont(font)
        painter.drawText(bubble.adjusted(24, 18, -24, -18), Qt.AlignmentFlag.AlignCenter
                         | Qt.TextFlag.TextWordWrap, "샘플 대사" if translated else "サンプル")
        font.setPixelSize(44)
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(QRectF(70, 70, 580, 232), Qt.AlignmentFlag.AlignCenter
                         | Qt.TextFlag.TextWordWrap, title)
        font.setPixelSize(30)
        font.setBold(False)
        painter.setFont(font)
        painter.drawText(QRectF(70, 740, 580, 214), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                         f"Demo page {page + 1} of {PAGES}\nDummy image")
    finally:
        painter.end()
    path.parent.mkdir(parents=True, exist_ok=True)
    if not image.save(str(path), "PNG"):
        raise OSError(f"Could not save {path}")


def sync_sample_activity(store, media_ids):
    """Give the demo profile the sample's status and exact scores for media_ids.

    A rating the user changed since keeps their value; the profile's seed sends it.
    """
    ratings = store._ratings()
    for media_id, _title, score in TITLES:
        if str(media_id) in media_ids:
            store.set_activity(str(media_id), "CURRENT", False)
            if score is not None and ratings.get(str(media_id)) == (score + 5) // 10:
                store.activity_sync.change(str(media_id), score_100=score)


def seed_demo_history(store):
    """Add the sample history to a demo library once; returns whether it was added.

    A library that already holds batches, or that received the sample before,
    is left unchanged, so deleting sample titles keeps them deleted. Each sync
    journal receives the sample's remaining titles once: a library seeded
    before the demo had a profile, or on another computer or server address
    (its own journal), still sends the exact scores and statuses.
    """
    directory = store.directory
    marker = directory / MARKER
    sync = store.activity_sync
    if marker.exists():
        saved = json.loads(marker.read_text(encoding="utf-8"))
        journals = saved.get("synced_journals", [])
        if sync is not None and sync.path.name not in journals:
            sync_sample_activity(store, {entry.manga_id for entry in store.entries()})
            atomic_json(marker, dict(saved, synced_journals=journals + [sync.path.name]))
        return False
    if any(directory.glob("batch-*.json")):
        return False
    for index, (media_id, title, score) in enumerate(TITLES):
        updated_at = SAMPLE_TIME - index * 3600
        batch_id, run = uuid.uuid4().hex, directory / "runs" / uuid.uuid4().hex
        jobs = []
        for page in range(PAGES):
            job_id = f"{page + 1:06d}"
            source = run / "sources" / f"000000-{job_id}" / f"{page + 1:03d}.png"
            output = run / "images" / f"000000-{job_id}" / f"{page + 1:03d}_translated.png"
            draw_page(source, title, page, translated=False)
            draw_page(output, title, page, translated=True)
            jobs.append(dict(id=job_id, source=str(source), source_backup=str(source), output=str(output),
                             status="complete", seconds=None, tokens=0, usage_missing=True, warnings=[]))
        manga = dict(id=str(media_id), title=title, author="", source="server",
                     cover_url=f"/v1/mangas/{media_id}/cover", cover_version=1)
        path = store.session(batch_id).path
        # Dummy pages hold no chapter text; saving that up front keeps the library
        # from loading the translation pipeline just to look for chapter titles.
        atomic_json(store._chapters_path(batch_id), dict(detected=[None] * PAGES, complete=True))
        atomic_json(path, dict(version=1, workspace_root=str(directory), batch_id=batch_id, manga=manga,
                               selected=jobs[0]["id"], view={}, ended=True, running=False, elapsed=0,
                               created_at=float(updated_at), jobs=jobs))
        # History lists the most recently updated title first.
        os.utime(path, (updated_at, updated_at))
        store.set_activity(str(media_id), "CURRENT", False)
        if score is not None:
            store.set_rating(str(media_id), (score + 5) // 10)
    if sync is not None:
        sync_sample_activity(store, {str(media_id) for media_id, *_rest in TITLES})
    atomic_json(marker, dict(titles=len(TITLES),
                             synced_journals=[sync.path.name] if sync is not None else []))
    return True
