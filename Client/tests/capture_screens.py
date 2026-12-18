"""Render the actual native screens into dev output without API or model calls."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from pathlib import Path
import tempfile

from PyQt6.QtWidgets import QApplication
from native_app.catalog import DevelopmentCatalog
from native_app.library_ui import TitleSelectionDialog
from native_app.session import SessionStore
from native_app.settings import APP, DEFAULTS
from native_app.window import MainWindow


def main():
    app = QApplication([])
    destination = APP / "output/dev-checks"
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="native-preview-", dir=destination) as temporary:
        window = MainWindow(dict(DEFAULTS), session_store=SessionStore(Path(temporary) / "session.json"),
                            catalog=DevelopmentCatalog())
        window.resize(1200, 900)
        window.show()
        app.processEvents()
        assert window.grab().save(str(destination / "library.png"))
        dialog = TitleSelectionDialog(window.catalog, window, query="rain")
        dialog.results.setCurrentRow(0)
        dialog.show()
        app.processEvents()
        assert dialog.grab().save(str(destination / "title-search.png"))
        dialog.close()
        title = window.catalog.search("rain")[0]
        window.start_manga_batch(title, [Path(title.cover)])
        app.processEvents()
        assert window.grab().save(str(destination / "workspace.png"))
        window.batch.jobs[0].status = "complete"
        window.batch.jobs[0].output = title.cover
        window.save_session()
        finished_id = window.batch.batch_id
        window.start_manga_batch(title, [Path(title.cover)])
        window.batch.jobs[0].status = "failed"
        window.save_session()
        window.show_manga_details(title.id)
        window.details_page.rating.setCurrentIndex(window.details_page.rating.findData(8))
        app.processEvents()
        assert window.grab().save(str(destination / "manga-details.png"))
        window.show_page(1)
        app.processEvents()
        assert window.grab().save(str(destination / "history-grouped.png"))
        window.close()
        window.timer.stop()
        window.save_timer.stop()
        app.processEvents()
    print("Saved library, search, workspace, statistics, batch progress screenshots.")


if __name__ == "__main__":
    main()
