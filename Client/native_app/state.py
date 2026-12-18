"""UI-independent queue, statistics, and image-only export rules."""
from dataclasses import dataclass, field
from pathlib import Path
import math
import re
import statistics
import time
import zipfile
import uuid

from .pricing import dollars, request_cost, token_count, usage_counts

EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


def natural_key(value):
    return tuple((1, int(part)) if part.isdigit() else (0, part.casefold())
                 for part in re.split(r"(\d+)", str(value)))


@dataclass
class ImageJob:
    id: str
    source: Path
    status: str = "queued"
    output: str | None = None
    seconds: float | None = None
    started: float | None = None
    tokens: int = 0
    usage_missing: bool = False
    error: str | None = None
    stages: dict = field(default_factory=dict)
    responses: set = field(default_factory=set)
    source_backup: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    cost_usd: float = 0.
    cost_missing: bool = False
    allocated_cost_usd: float = 0.
    allocated_estimate_usd: float = 0.
    billing_updated_at: float | None = None
    warnings: list[str] = field(default_factory=list)
    # The output only enlarges the original bubble lettering; nothing was translated.
    enlarged: bool = False

    def add_warning(self, message):
        if isinstance(message, str) and message and message not in self.warnings:
            self.warnings.append(message)

    @property
    def status_text(self):
        text = "Finished" if self.status == "complete" else self.status.title()
        return text + " · warning" if self.warnings else text

    @property
    def notice_text(self):
        return "\n".join(([self.error] if self.error else []) + self.warnings)

    @property
    def preview_title(self):
        text = ("Enlarged bubble text" if self.enlarged else "Translated output") if self.output else "Original page"
        return text + " · language warning" if self.warnings else text

    @property
    def input_source(self):
        return self.source if self.source.is_file() or not self.source_backup else Path(self.source_backup)

    def apply_usage(self, payload):
        response_id = payload.get("response_id")
        if response_id and response_id in self.responses:
            return
        if response_id:
            self.responses.add(response_id)
        usage = payload.get("usage")
        if not isinstance(usage, dict):
            self.usage_missing = True
            self.cost_missing = True
            return
        inputs, outputs, cached = usage_counts(usage)
        self.input_tokens += inputs or 0
        self.output_tokens += outputs or 0
        self.cached_tokens += cached or 0
        cost = request_cost(payload)
        if cost is None:
            self.cost_missing = True
        else:
            self.cost_usd += cost
        total = usage.get("total_tokens")
        if total is None and inputs is not None and outputs is not None:
            total = inputs + outputs
        if token_count(total) is None:
            self.usage_missing = True
        else:
            self.tokens += total

    def interrupt(self, stopped, error=None):
        if self.status == "translating":
            if self.started is not None:
                self.seconds = max(0., stopped - self.started)
            # A killed HTTP call may have spent tokens without returning usage.
            self.usage_missing = self.cost_missing = True
        self.status = "cancelled"
        self.error = error or "Aborted — ready to continue."

    @property
    def token_text(self):
        return f"{self.tokens:,}+" if self.usage_missing and self.tokens else "N/A" if self.usage_missing else f"{self.tokens:,}"

    @property
    def cost_text(self):
        if self.cost_missing:
            return dollars(self.cost_usd) + "+" if self.cost_usd else "N/A"
        return dollars(self.cost_usd)

    @property
    def displayed_cost(self):
        return self.allocated_cost_usd + max(0., self.cost_usd - self.allocated_estimate_usd)

    @property
    def cost_source(self):
        if (self.status == "complete" and not self.responses
                and not self.usage_missing and not self.cost_missing
                and self.tokens == self.input_tokens == self.output_tokens == self.cached_tokens == 0
                and self.cost_usd == self.allocated_cost_usd == 0):
            return "zero"
        if self.billing_updated_at is None:
            return "estimated"
        return "mixed" if self.cost_missing or self.cost_usd - self.allocated_estimate_usd > 1e-12 else "allocated"

    @property
    def displayed_cost_text(self):
        value = self.displayed_cost
        return dollars(value) + "+" if self.cost_missing and value else "N/A" if self.cost_missing else dollars(value)


@dataclass
class BatchState:
    jobs: list = field(default_factory=list)
    running: bool = False
    ended: bool = False
    started: float | None = None
    stopped: float | None = None
    elapsed_base: float = 0.
    elapsed_incomplete: bool = False
    legacy_run: str | None = None
    billing_note: str = ""
    billing_checked_at: float | None = None
    batch_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    manga: dict = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    enlarge_scale: float | None = None
    restarted_at: float | None = None

    def add(self, paths):
        seen = {str(job.source.resolve()).casefold() for job in self.jobs}
        added = []
        for path in sorted(map(Path, paths), key=natural_key):
            key = str(path.resolve()).casefold()
            if key in seen or not path.is_file() or path.suffix.lower() not in EXTENSIONS:
                continue
            seen.add(key)
            job = ImageJob(f"{len(self.jobs) + 1:06d}", path.resolve())
            self.jobs.append(job)
            added.append(job)
        self.jobs.sort(key=lambda job: natural_key(job.source))
        if added:
            self.ended = False
        return added

    def start(self, resume=False):
        self.legacy_run = None
        elapsed = self.elapsed if resume else 0.
        self.running, self.ended = True, False
        self.started, self.stopped = time.perf_counter(), None
        self.elapsed_base = elapsed
        if not resume:
            self.elapsed_incomplete = False
            self.billing_note, self.billing_checked_at = "", None
        for job in self.jobs:
            if resume and job.status == "complete" and job.output and Path(job.output).is_file():
                continue
            job.status, job.output, job.seconds, job.started = "queued", None, None, None
            job.enlarged = False
            job.error = None
            job.warnings.clear()
            if not resume:
                job.tokens, job.usage_missing = 0, False
                job.input_tokens = job.output_tokens = job.cached_tokens = 0
                job.cost_usd, job.cost_missing = 0., False
                job.allocated_cost_usd = job.allocated_estimate_usd = 0.
                job.billing_updated_at = None
                job.responses.clear()
            job.stages.clear()

    def finish(self, cancelled=False, stopped=None):
        self.running = False
        self.stopped = time.perf_counter() if stopped is None else stopped
        self.ended = (all(job.status in {"complete", "failed"} for job in self.jobs)
                      and (not cancelled or not self.pending_jobs))

    @property
    def elapsed(self):
        return self.elapsed_base + (max(0, (self.stopped or time.perf_counter()) - self.started)
                                   if self.started is not None else 0.)

    @property
    def export_ready(self):
        return self.ended and not self.running and any(job.status == "complete" and job.output for job in self.jobs)

    @property
    def pending_jobs(self):
        return [job for job in self.jobs if job.status != "complete" or not job.output
                or not Path(job.output).is_file()]

    def stats(self):
        finished = [job for job in self.jobs if job.status == "complete"]
        times = [job.seconds for job in finished if job.seconds is not None]
        tokens = [job.tokens for job in finished if not job.usage_missing]
        costs = [job.displayed_cost for job in finished if not job.cost_missing]
        return dict(median_seconds=statistics.median(times) if times else None,
                    median_tokens=statistics.median(tokens) if tokens else None,
                    total_seconds=(None if self.elapsed_incomplete and not self.started and not self.elapsed_base
                                   else self.elapsed), elapsed_incomplete=self.elapsed_incomplete,
                    total_tokens=sum(job.tokens for job in self.jobs),
                    usage_incomplete=any(job.usage_missing for job in self.jobs),
                    median_cost=statistics.median(costs) if costs else None,
                    total_cost=sum(job.displayed_cost for job in self.jobs),
                    has_allocations=any(job.billing_updated_at is not None for job in self.jobs),
                    cost_incomplete=any(job.cost_missing for job in self.jobs),
                    finished=len(finished), failed=sum(job.status == "failed" for job in self.jobs))

    def apply_billing(self, event):
        self.billing_note = event.get("message", "")
        checked = event.get("checked_at")
        if isinstance(checked, (int, float)) and not isinstance(checked, bool) and math.isfinite(checked) and checked >= 0:
            self.billing_checked_at = checked
        for job in self.jobs:
            entry = event.get("allocations", {}).get(job.id)
            if not isinstance(entry, dict):
                continue
            values = [entry.get(key) for key in ("amount", "covered_estimate", "checked_at")]
            if not all(isinstance(value, (int, float)) and not isinstance(value, bool)
                       and math.isfinite(value) and value >= 0 for value in values):
                continue
            if entry["covered_estimate"] > job.cost_usd + 1e-12:
                continue
            job.allocated_cost_usd, job.allocated_estimate_usd, job.billing_updated_at = values

    def export_zip(self, destination):
        if not self.export_ready:
            raise ValueError("Wait until the whole batch finishes before downloading.")
        destination = Path(destination)
        outputs = [Path(job.output).resolve() for job in self.jobs if job.status == "complete" and job.output]
        if destination.resolve() in outputs or destination.resolve() in {job.source.resolve() for job in self.jobs}:
            raise ValueError("Choose a ZIP destination separate from the source and output images.")
        temporary = destination.with_name(destination.name + f".{uuid.uuid4().hex}.partial")
        used = set()
        try:
            with zipfile.ZipFile(temporary, "w", zipfile.ZIP_STORED) as archive:
                for job in self.jobs:
                    if job.status != "complete" or not job.output:
                        continue
                    stem, count = job.source.stem, 1
                    suffix = "enlarged" if job.enlarged else "translated"
                    name = f"{stem}_{suffix}.png"
                    while name.casefold() in used:
                        count += 1
                        name = f"{stem}_{count}_{suffix}.png"
                    used.add(name.casefold())
                    archive.write(job.output, name)
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
