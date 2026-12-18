"""Worker-side statistics checkpoint, independent of Qt event delivery."""
import copy
import threading
import time

from .session import SessionStore
from .state import BatchState


class RunMetrics:
    def __init__(self, directory, jobs, *, started=None, elapsed_base=0.,
                 elapsed_incomplete=False, api_key="", batch_id=None, manga=None):
        self.store = SessionStore(directory / "run-stats.json")
        self.batch = BatchState(jobs=copy.deepcopy(list(jobs)), running=True,
            started=time.perf_counter() if started is None else started,
            elapsed_base=elapsed_base, elapsed_incomplete=elapsed_incomplete)
        if batch_id is not None:
            self.batch.batch_id = batch_id
        self.batch.manga = copy.deepcopy(manga) if manga is not None else {}
        self.api_key = api_key
        self.error = None
        self.lock = threading.RLock()
        self.save()

    def save(self):
        try:
            self.store.save(self.batch, self.batch.jobs[0].id if self.batch.jobs else None,
                            {}, self.api_key)
            self.error = None
        except OSError:
            # A checkpoint failure must not discard a successfully saved image.
            self.error = "The run statistics checkpoint could not be saved."

    def event(self, event):
        kind = event.get("kind")
        if kind == "billing":
            with self.lock:
                self.batch.apply_billing(event)
                self.save()
            return
        if kind not in {"started", "staged", "usage", "warning", "finished", "batch_error"}:
            return
        with self.lock:
            job = next((job for job in self.batch.jobs if job.id == event.get("page_id")), None)
            if job is None:
                return
            if kind == "started":
                job.status, job.started = "translating", event["started"]
            elif kind == "staged":
                job.source_backup = event["source_backup"]
            elif kind == "usage":
                job.apply_usage(event["payload"])
            elif kind == "warning":
                job.add_warning(event.get("message"))
            elif kind == "finished":
                job.status, job.seconds, job.output = event["status"], event["seconds"], event["output"]
                job.error = event.get("error")
            elif kind == "batch_error" and job.status != "complete":
                job.status, job.error = "failed", event.get("error")
            self.save()

    def billing_snapshot(self):
        with self.lock:
            return {job.id: dict(cost_usd=job.cost_usd, cost_missing=job.cost_missing, tokens=job.tokens,
                responses=tuple(job.responses),
                allocated_cost_usd=job.allocated_cost_usd, allocated_estimate_usd=job.allocated_estimate_usd)
                for job in self.batch.jobs}

    def finish(self, result):
        with self.lock:
            stopped = result.get("stopped", time.perf_counter())
            for job in self.batch.jobs:
                if job.status in {"queued", "translating"}:
                    if result.get("cancelled"):
                        job.interrupt(stopped, result.get("error"))
                    else:
                        job.status = "failed"
                        job.error = result.get("error") or "Processing stopped before this page finished."
            self.batch.finish(result.get("cancelled", False), stopped=stopped)
            self.save()
