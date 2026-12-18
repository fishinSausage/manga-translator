"""A separate, persistent demo library with its own app profile, first filled with a sample history."""
import copy

from PyQt6.QtCore import QObject, QTimer
from PyQt6.QtWidgets import QMessageBox

from .demo_history import seed_demo_history
from .library_store import LibraryStore
from .session import SessionStore
from .state import BatchState

# The one demo profile on the catalog server, the same on every computer, so the demo shows the
# same titles and recommendations everywhere. Built into the client and not a secret: demo rows
# only reach the demo profile, and retraining leaves them out (app_profiles.demo).
DEMO_PROFILE = ("1bd0b437-a3ba-469c-82c1-9c9be948609c", "2R2fVjPn5hIexqFYUuljAgRqtPfyNnvDpg2Vxp5B7PU")


class DemoModeController(QObject):
    """Switch data sources without clearing or rewriting the user's saved library."""
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.mode = None
        self.normal = None
        self.root = window.library_store.directory / "demo"
        self.profile_sync = None  # the shared demo profile on the catalog server (DEMO_PROFILE)
        self.seeded = False
        page = window.recommendation_page
        page.demo_open.clicked.connect(self.enter)
        page.demo_exit.clicked.connect(self.exit_demo)
        self.sync()
        QTimer.singleShot(0, self.sync)

    @property
    def active(self):
        return self.mode is not None

    def can_switch(self):
        """A running translation moves to the background; exporting, aborting and closing wait."""
        window = self.window
        orphaned = window.batch.running and window.worker is None   # no worker to finish it elsewhere
        return not (window.exporting or window.closing or window.aborting or window.restoring_session
                    or window.recycling_workspace or window.loading_workspace or orphaned)

    def sync(self):
        window = self.window
        page = window.recommendation_page
        page.demo_open.setVisible(not self.active)
        page.demo_exit.setVisible(self.active)
        available = self.can_switch()
        page.demo_open.setEnabled(available)
        page.demo_exit.setEnabled(available)
        # The button back to a library that is translating in the background shows its progress.
        progress = ""
        if window.background_running():
            batch = window.background["batch"]
            progress = f" · translating {batch.stats()['finished']}/{len(batch.jobs)}"
        page.demo_open.setText("Demo mode" + progress)
        page.demo_exit.setText("Exit demo" + progress)
        waiting = "Wait until the translation has stopped aborting or the ZIP is saved."
        running = window.worker is not None and window.worker.isRunning()
        note = " The running translation continues in the background." if running else ""
        page.demo_open.setToolTip(("Open your separate demo library." + note) if available else waiting)
        page.demo_exit.setToolTip(("Return to your library." + note) if available else waiting)

    def enter(self):
        window = self.window
        if self.active:
            return True
        if not self.can_switch():
            return False
        # The background run, if any, is the demo's own: reopen its library rather than a new one.
        returning = window.background
        try:
            directory = self.root / "workspace"
            directory.mkdir(parents=True, exist_ok=True)
            if returning is not None:
                store = returning["library"]
            else:
                store = LibraryStore(directory)
                sync = self._demo_sync(directory)
                if sync is not None:
                    store.activity_sync = sync
                seed_demo_history(store)
                if sync is not None and not self.seeded:
                    # Ratings saved before the demo had a profile and a progress catch-up: once
                    # per run, as for the normal library at startup; saves keep progress current.
                    sync.seed(store)
                    self.seeded = True
        except (OSError, ValueError, KeyError, TypeError) as exc:
            QMessageBox.warning(window, "Demo unavailable", "Could not open the demo workspace: " + str(exc))
            return False
        window.save_session()
        if not self.active:
            self.normal = dict(session=window.session_store, library=window.library_store,
                catalog=window.catalog, batch=copy.deepcopy(window.batch), selected=window.selected,
                zoom=window.center_scroll.zoom, title=window.windowTitle())
        returning = self._prepare_switch()
        try:
            self.mode = "demo"
            if returning is not None:
                self._take_back(returning)
            else:
                window.session_store = SessionStore(directory / "session.json")
                window.library_store = store
                window.restore_session()
            self._finish_switch()
            window.setWindowTitle("Manga Translator · Demo")
        finally:
            window.switching_demo = False
        window.save_session()
        return True

    def exit_demo(self):
        window = self.window
        if not self.active or not self.can_switch():
            return False
        window.save_session()
        state = self.normal
        returning = self._prepare_switch()
        try:
            self.mode = None
            window.catalog = state["catalog"]
            if returning is not None:
                self._take_back(returning)   # the normal library's batch, translated in the background
            else:
                window.session_store = state["session"]
                window.library_store = state["library"]
                window.batch = state["batch"]
                if window.batch.jobs:
                    window.rebuild_left()
                    window.select_job(state["selected"] or window.batch.jobs[0].id)
            window.center_scroll.set_zoom(state["zoom"])
            self._finish_switch()
            window.setWindowTitle(state["title"])
            self.normal = None
        finally:
            window.switching_demo = False
        window.save_session()
        return True

    def _demo_sync(self, directory):
        """The shared demo profile, journaled in the demo workspace; None without server sync."""
        window = self.window
        if window.activity_sync is None:
            return None
        if self.profile_sync is None:
            from .activity_sync import ActivitySync
            try:
                self.profile_sync = ActivitySync(window.catalog.origin, directory, window, demo=True,
                                                 shared=DEMO_PROFILE)
            except (OSError, ValueError, KeyError, TypeError):
                return None
            window.connect_activity_sync(self.profile_sync)
        return self.profile_sync

    def _prepare_switch(self):
        """Leaves the open library; returns the other library's background run, which it takes back.

        A running translation is not stopped: its batch, worker and stores become the background
        run and keep saving to this library while the other one is open.
        """
        window = self.window
        returning, window.background = window.background, None
        # A batch still running has its worker's completion to come, even if the thread just ended.
        if window.worker is not None and (window.worker.isRunning() or window.batch.running):
            window.background = dict(batch=window.batch, worker=window.worker, session=window.session_store,
                                     library=window.library_store, selected=window.selected,
                                     view=window.session_view(), aborting=False, notice="")
            window.batch = BatchState()   # so clearing the workspace leaves the running batch alone
        elif window.worker is not None and hasattr(window.worker, "stop_billing"):
            window.worker.stop_billing()
        if hasattr(window.catalog, "cancel_search"):
            window.catalog.cancel_search()
        window.worker = None
        window.billing_context = None
        window.switching_demo = True
        window.save_timer.stop()
        window.clear_batch()
        return returning

    def _take_back(self, run):
        """Opens a batch that was translating in the background, with its worker if still running."""
        window = self.window
        window.session_store = run["session"]
        window.library_store = run["library"]
        window.batch = run["batch"]
        window.billing_context = run["worker"]   # its late billing results still apply
        if run["worker"].isRunning():
            window.worker = run["worker"]
            window.aborting = run["aborting"]
        if window.batch.jobs:
            window.rebuild_left()
            window.select_job(run["selected"] or window.batch.jobs[0].id)
        window.notice.setText(run["notice"])

    def _finish_switch(self):
        window = self.window
        window.details_page.manga = None
        window.details_page.set_batches([])
        sync = window.library_store.activity_sync
        if hasattr(window.catalog, "reload_recommendations"):
            # Recommendations follow the open library's profile. Only the demo can switch
            # models; the normal library always uses BIPN.
            window.catalog.token = sync.token if sync is not None else None
            window.catalog.recommender = (window.preferences.get("recommender", "bipn")
                                          if self.active else "bipn")
            window.catalog.personalized = window.recommendations_personalized()
            window.catalog.reload_recommendations()
        window.recommendation_page.recommender_enabled = self.active and sync is not None
        # The demo spreads its recommendations out: 2 rows of 10.
        window.recommendation_page.recommendations.set_columns(10 if self.active else None)
        window.recommendation_page.set_catalog(window.catalog)
        if sync is not None:
            sync.start()
        if self.active and sync is None:
            window.recommendation_page.popular_enabled = False
            window.recommendation_page.recommendations.set_entries([])
            window.recommendation_page.recommendations.heading.setText("Recommendations")
            window.recommendation_page.recommendations.empty.setText("Recommendations are hidden in demo mode.")
            window.recommendation_page.footer.setText("DEMO · " + window.catalog.label)
        window.show_page(1)
        window.refresh()
        self.sync()
