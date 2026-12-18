"""Launch the native window without importing ML models on the UI thread."""
import json
import os
import sys
import traceback

from .settings import APP, credential_values, load_preferences, redact


def main():
    restart_location = os.environ.pop("MANGA_RESTART_LOCATION", "")
    os.chdir(APP)
    from .portable_environment import configure_portable_environment
    configure_portable_environment(APP)
    # Same allocator policy as the original launcher; set before torch imports.
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "max_split_size_mb:512")
    if sys.platform == "win32":
        import ctypes
        # Give this app its own taskbar identity instead of the bundled Python host.
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("MangaTranslator.Desktop")
    from PyQt6.QtGui import QIcon
    from PyQt6.QtWidgets import QApplication, QMessageBox
    from .window import MainWindow
    from .session import SessionStore
    app = QApplication(sys.argv)
    app.setApplicationName("Manga Translator")
    app.setWindowIcon(QIcon(str(APP / "assets/manga-translator-minimal.ico")))
    app.setStyle("Fusion")
    preferences = load_preferences()
    window = MainWindow(preferences, session_store=SessionStore())

    def exception_hook(exc_type, exc, tb):
        directory = APP / "output/native-app"
        directory.mkdir(parents=True, exist_ok=True)
        message = redact("".join(traceback.format_exception(exc_type, exc, tb)), credential_values(window.preferences))
        with (directory / "native-errors.log").open("a", encoding="utf-8") as log:
            log.write(message + "\n")
        QMessageBox.warning(window, "Manga Translator", redact(exc, credential_values(window.preferences)))

    sys.excepthook = exception_hook
    window.show()
    if restart_location:
        from PyQt6.QtCore import QTimer
        location = json.loads(restart_location)
        QTimer.singleShot(0, lambda: window.restore_restart_location(location))
    if preferences.get("credential_notice"):
        window.notice.setText(preferences["credential_notice"])
    result = app.exec()
    if window.restart_requested:
        import subprocess
        args = [sys.executable, "-B", "-m", "native_app"]
        try:
            env = dict(os.environ, MANGA_RESTART_LOCATION=json.dumps(window.restart_location))
            subprocess.Popen(args, cwd=APP, env=env)
        except OSError as exc:
            QMessageBox.critical(None, "Could not restart Manga Translator", str(exc))
            return 1
    return result


if __name__ == "__main__":
    sys.exit(main())
