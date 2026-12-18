"""Enlarges speech-bubble lettering of a batch's pages; local, no API or models."""
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import multiprocessing
import os
from pathlib import Path
import threading
import time
import uuid

from PyQt6.QtCore import QThread, pyqtSignal

from .settings import APP

# (label, largest scale). Each bubble's text grows by at most this factor; as a last
# resort, lines of words that cannot reach it inside their bubble spill past its edge.
# Fill each bubble instead keeps all text inside, as large as it fits there.
FILL_SCALE = 4.
SCALES = (("Up to 1.25×", 1.25), ("Up to 1.5×", 1.5), ("Up to 1.75×", 1.75),
          ("Fill each bubble", FILL_SCALE))
DEFAULT_SCALE = 1.75
NO_BUBBLES = "No speech bubbles with room to enlarge were found; the page is unchanged."

_stopped = None


def _start_process(stopped):
    """Runs once in each worker process, before its first page."""
    global _stopped
    _stopped = stopped
    import cv2
    # Every core already runs a page; OpenCV's own threads would only compete with them.
    cv2.setNumThreads(1)
    from . import bubble_text  # noqa: F401  loaded here, not during the first page


def _enlarge(source, output, max_scale, toned, spill, outside):
    from .bubble_text import enlarge_file
    started = time.perf_counter()
    changed = enlarge_file(source, output, max_scale, _stopped.is_set, toned, spill, outside=outside)
    return changed, time.perf_counter() - started


class TextEnlargeWorker(QThread):
    """Same signals as BatchWorker. Pages run in worker processes, one per core. In threads,
    page work held the interpreter lock most of the time, and the window, which handles every
    Qt event in Python, froze on large batches; starting the processes takes about a second."""
    event = pyqtSignal(object)
    completed = pyqtSignal(object)
    # Dozens of pages finish per second: the window redraws and saves in bursts
    # instead of once per event, which would freeze it.
    coalesce_events = True

    def __init__(self, jobs, max_scale=DEFAULT_SCALE, parent=None, processes=None, toned=True, *, outside=False):
        super().__init__(parent)
        self.jobs = [(job.id, Path(job.input_source)) for job in jobs]
        self.max_scale = max_scale
        # Also white-edged lettering on screentone, gradients or black.
        self.toned = toned
        self.outside = outside
        self.spill = max_scale < FILL_SCALE
        self.processes = processes or os.cpu_count() or 4
        self.stop_event = threading.Event()
        self.directory = APP / "output/native-app/runs" / uuid.uuid4().hex

    def is_cancelled(self):
        return self.stop_event.is_set()

    def cancel(self):
        self.stop_event.set()

    def finish(self, page_id, output, started, future):
        if self.is_cancelled():
            return
        error = future.exception()
        if error is not None:
            self.event.emit(dict(kind="finished", page_id=page_id, status="failed",
                                 seconds=time.perf_counter() - started, output=None, error=str(error)))
            return
        changed, seconds = future.result()
        if not changed:
            self.event.emit(dict(kind="warning", page_id=page_id, message=NO_BUBBLES))
        self.event.emit(dict(kind="finished", page_id=page_id, status="complete", enlarged=True,
                             seconds=seconds, output=str(output), error=None))

    def run(self):
        error = None
        context = multiprocessing.get_context("spawn")
        stopped = context.Event()
        waiting = list(reversed(self.jobs))
        running = {}
        workers = min(self.processes, max(1, len(self.jobs)))
        try:
            with ProcessPoolExecutor(workers, mp_context=context, initializer=_start_process,
                                     initargs=(stopped,)) as pool:
                while waiting or running:
                    # One page per process at a time, so a page is reported as started when
                    # it is handed over.
                    while waiting and len(running) < workers and not self.is_cancelled():
                        page_id, source = waiting.pop()
                        output = self.directory / "enlarged" / f"{page_id}-{source.stem}.png"
                        future = pool.submit(_enlarge, str(source), str(output), self.max_scale,
                                             self.toned, self.spill, self.outside)
                        started = time.perf_counter()
                        running[future] = (page_id, output, started)
                        self.event.emit(dict(kind="started", page_id=page_id, started=started))
                    if self.is_cancelled():
                        stopped.set()
                        for future in running:
                            future.cancel()
                        break
                    done, _ = wait(running, timeout=.05, return_when=FIRST_COMPLETED)
                    for future in done:
                        page_id, output, started = running.pop(future)
                        self.finish(page_id, output, started, future)
        except Exception as exc:
            error = str(exc)
        result = dict(cancelled=self.is_cancelled(), stopped=time.perf_counter(), done_label="enlarged")
        if error:
            result["error"] = error
        self.completed.emit(result)
