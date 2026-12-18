"""Credential-free workspace snapshots and migration of older image-only runs."""
import ast
from functools import lru_cache
import json
import math
from pathlib import Path
import re
import uuid

from .settings import APP, enlarge_scale, redact
from .state import BatchState, EXTENSIONS, ImageJob
from .preview_layout import preview_entry
from .catalog import clean_manga

SESSION = APP / "output/native-app/session.json"


def number(value, default=0.):
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0 else default


@lru_cache(maxsize=64)
def resolved_root(root):
    """A workspace folder resolved on disk; resolving is slow on Windows and roots repeat."""
    return Path(root).resolve()


def relocated_path(value, previous_root, current_root):
    """Rebase files inside the saved workspace when its whole folder moves."""
    if not isinstance(value, str) or not isinstance(previous_root, str):
        return value
    try:
        previous, current = resolved_root(previous_root), resolved_root(str(current_root))
        if previous == current:
            return value   # not moved: every saved path is still right
        relative = Path(value).resolve().relative_to(previous)
    except (ValueError, OSError):
        return value
    return str(current / relative)


def clean_stages(stages, api_key=""):
    result = {}
    if not isinstance(stages, dict):
        return result
    for key, entry in stages.items():
        if not isinstance(key, str) or not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            continue
        order = entry.get("order", (99, 0, 0))
        if not isinstance(order, (list, tuple)) or len(order) != 3 or not all(isinstance(n, (int, float)) and math.isfinite(n) for n in order):
            order = (99, 0, 0)
        cleaned = dict(path=entry["path"], title=redact(entry.get("title", key), api_key),
                           note=redact(entry.get("note", ""), api_key),
                           status=entry.get("status", "complete"), order=list(order))
        cleaned = preview_entry(key, cleaned)
        if cleaned is not None:
            result[key] = cleaned
    if "inpainting-overview" in result:
        result.pop("inpaint_masks", None)
        result = {key: entry for key, entry in result.items() if not key.endswith("-page-mask")}
    return result


class SessionStore:
    def __init__(self, path=SESSION, runs=None):
        self.path = Path(path)
        self.runs = Path(runs) if runs is not None else self.path.parent / "runs"

    def save(self, batch, selected, view, api_key=""):
        # An explicit schema prevents preferences, credentials and request
        # payloads from entering this file when application objects grow.
        view = {key: view[key] for key in ("width", "height", "maximized", "panes", "left_scroll", "center_scroll", "image_zoom") if key in view}
        snapshot = dict(version=1, workspace_root=str(self.path.parent.resolve()),
                        batch_id=batch.batch_id, manga=clean_manga(batch.manga),
                        selected=selected, view=view, ended=batch.ended,
                        running=batch.running,
                        elapsed=batch.elapsed, elapsed_incomplete=batch.elapsed_incomplete,
                        legacy_run=batch.legacy_run, billing_note=redact(batch.billing_note, api_key),
                        billing_checked_at=batch.billing_checked_at, created_at=batch.created_at,
                        enlarge_scale=batch.enlarge_scale, restarted_at=batch.restarted_at, jobs=[])
        for job in batch.jobs:
            snapshot["jobs"].append(dict(id=job.id, source=str(job.source), source_backup=job.source_backup,
                output=job.output, enlarged=job.enlarged, status=job.status, seconds=job.seconds, tokens=job.tokens,
                usage_missing=job.usage_missing, error=redact(job.error, api_key) if job.error else None,
                warnings=[redact(message, api_key) for message in job.warnings],
                input_tokens=job.input_tokens, output_tokens=job.output_tokens, cached_tokens=job.cached_tokens,
                cost_usd=job.cost_usd, cost_missing=job.cost_missing,
                allocated_cost_usd=job.allocated_cost_usd, allocated_estimate_usd=job.allocated_estimate_usd,
                billing_updated_at=job.billing_updated_at,
                responses=sorted(job.responses), stages=clean_stages(job.stages, api_key)))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(self.path.name + f".{uuid.uuid4().hex}.tmp")
        try:
            temporary.write_text(json.dumps(snapshot, ensure_ascii=False), encoding="utf-8")
            # A failed replacement leaves the last valid snapshot intact.
            temporary.replace(self.path)
        finally:
            temporary.unlink(missing_ok=True)

    def load(self, allow_legacy=True):
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict) or raw.get("version") != 1 or not isinstance(raw.get("jobs"), list):
                raise ValueError("Unknown session format")
            batch = BatchState(elapsed_base=number(raw.get("elapsed")),
                               elapsed_incomplete=bool(raw.get("elapsed_incomplete")) or bool(raw.get("running")),
                               enlarge_scale=enlarge_scale(raw.get("enlarge_scale")),
                               restarted_at=number(raw.get("restarted_at"), None))
            if isinstance(raw.get("batch_id"), str) and re.fullmatch(r"[0-9a-f]{32}", raw["batch_id"]):
                batch.batch_id = raw["batch_id"]
            batch.manga = clean_manga(raw.get("manga"))
            created = number(raw.get("created_at"), None)
            if created is not None and created > 0:
                batch.created_at = created
            batch.billing_note = raw.get("billing_note") if isinstance(raw.get("billing_note"), str) else ""
            if batch.billing_note.startswith(("Checking billing", "Reading billing baseline", "OpenAI billing so far")):
                batch.billing_note = "Billing check was interrupted; saved estimates and allocations restored."
            batch.billing_checked_at = number(raw.get("billing_checked_at"), None)
            ids = set()
            previous_root = raw.get("workspace_root")
            for item in raw["jobs"]:
                if not isinstance(item, dict) or not isinstance(item.get("id"), str) or not isinstance(item.get("source"), str) or item["id"] in ids:
                    continue
                ids.add(item["id"])
                item = dict(item)
                for key in ("source", "source_backup", "output"):
                    item[key] = relocated_path(item.get(key), previous_root, self.path.parent)
                item["stages"] = {key: dict(entry, path=relocated_path(entry["path"], previous_root, self.path.parent))
                                  for key, entry in clean_stages(item.get("stages")).items()}
                job = ImageJob(item["id"], Path(item["source"]))
                job.source_backup = item.get("source_backup") if isinstance(item.get("source_backup"), str) else None
                job.output = item.get("output") if isinstance(item.get("output"), str) else None
                job.enlarged = item.get("enlarged") is True
                job.status = item.get("status", "queued")
                job.seconds = number(item.get("seconds"), None)
                job.tokens = int(number(item.get("tokens")))
                job.usage_missing = bool(item.get("usage_missing"))
                job.input_tokens = int(number(item.get("input_tokens")))
                job.output_tokens = int(number(item.get("output_tokens")))
                job.cached_tokens = int(number(item.get("cached_tokens")))
                cost = number(item.get("cost_usd"), None)
                job.cost_usd = cost if cost is not None else 0.
                job.cost_missing = bool(item.get("cost_missing")) or job.usage_missing or (cost is None and job.tokens > 0)
                coverage = number(item.get("allocated_estimate_usd"), None)
                allocation = number(item.get("allocated_cost_usd"), None)
                checked = number(item.get("billing_updated_at"), None)
                if allocation is not None and coverage is not None and coverage <= job.cost_usd + 1e-12 and checked is not None:
                    job.allocated_cost_usd, job.allocated_estimate_usd, job.billing_updated_at = allocation, coverage, checked
                job.responses = {s for s in item.get("responses", []) if isinstance(s, str)} if isinstance(item.get("responses"), list) else set()
                job.error = item.get("error") if isinstance(item.get("error"), str) else None
                for message in item.get("warnings", []) if isinstance(item.get("warnings"), list) else []:
                    job.add_warning(message)
                job.stages = {key: entry for key, entry in clean_stages(item.get("stages")).items() if Path(entry["path"]).is_file()}
                if job.status == "complete" and (not job.output or not Path(job.output).is_file()):
                    job.status, job.output, job.error = "failed", None, "Saved output is missing. Translate this page again."
                elif job.status in {"translating", "cancelled"}:
                    job.status, job.error = "queued", "Interrupted page — ready to continue."
                elif job.status not in {"queued", "complete", "failed"}:
                    job.status = "queued"
                if job.status != "complete" and not job.input_source.is_file():
                    job.status, job.error = "failed", "Source image is missing; upload it again."
                batch.jobs.append(job)
            batch.ended = bool(raw.get("ended")) and all(job.status in {"complete", "failed"} for job in batch.jobs)
            if self.path.name != "run-stats.json":
                self.restore_checkpoints(batch, was_running=bool(raw.get("running")))
            # An older app may still be finishing its batch during migration.
            # Import its final saved files once, on the first updated launch.
            legacy_run = relocated_path(raw.get("legacy_run"), previous_root, self.path.parent)
            if isinstance(legacy_run, str):
                run = Path(legacy_run)
                if run.is_dir() and run.parent.resolve() == self.runs.resolve():
                    recover_run_outputs(batch, run)
                    batch.ended = all(job.status == "complete" for job in batch.jobs)
            selected = raw.get("selected")
            if selected not in ids:
                selected = batch.jobs[0].id if batch.jobs else None
            view = raw.get("view") if isinstance(raw.get("view"), dict) else {}
            if any(job.status == "complete" and job.seconds is None and job.usage_missing for job in batch.jobs):
                notice = "Workspace restored. Stats weren't recorded for these older images; new runs keep their stats."
            else:
                notice = "Workspace and statistics restored."
            return batch, selected, view, notice
        except (OSError, ValueError, TypeError, OverflowError):
            return self.recover_legacy() if allow_legacy else None

    def restore_checkpoints(self, batch, was_running=False):
        """Recover worker events that were saved before Qt received them."""
        checkpoints = {}
        for job in batch.jobs:
            for saved_path in (job.source_backup, job.output):
                if not saved_path:
                    continue
                run = Path(saved_path).parent.parent.parent
                path = run / "run-stats.json"
                if run.parent.resolve() != self.runs.resolve() or not path.is_file():
                    continue
                # An old translation checkpoint can still be linked by the original-image backup.
                if batch.restarted_at is not None and path.stat().st_mtime <= batch.restarted_at:
                    continue
                if path not in checkpoints:
                    # Invalid checkpoints never trigger another recovery scan.
                    checkpoints[path] = SessionStore(path, self.runs).load(allow_legacy=False)
                restored = checkpoints[path]
                if restored is None:
                    continue
                saved_batch = restored[0]
                saved = next((item for item in saved_batch.jobs if item.id == job.id
                              and item.source.resolve() == job.source.resolve()), None)
                if saved is None:
                    continue
                # Preserve flags attached to this exact saved output even if an
                # older UI writes a newer workspace without delivering the warning.
                same_output = (job.status == saved.status == "complete" and job.output and saved.output
                    and Path(job.output).resolve() == Path(saved.output).resolve()
                    and job.source_backup and saved.source_backup
                    and Path(job.source_backup).resolve() == Path(saved.source_backup).resolve())
                if same_output:
                    for message in saved.warnings:
                        job.add_warning(message)
                newer = path.stat().st_mtime_ns > self.path.stat().st_mtime_ns
                authoritative_end = was_running and saved_batch.ended
                saved_completion = (job.status != "complete" and saved.status == "complete" and saved.output
                    and Path(saved.output).is_file() and job.source_backup and saved.source_backup
                    and Path(job.source_backup).resolve() == Path(saved.source_backup).resolve())
                if not newer and not authoritative_end and not saved_completion and not (job.seconds is None and saved.seconds is not None):
                    continue
                job.tokens, job.usage_missing, job.responses = saved.tokens, saved.usage_missing, saved.responses.copy()
                job.input_tokens, job.output_tokens, job.cached_tokens = saved.input_tokens, saved.output_tokens, saved.cached_tokens
                job.cost_usd, job.cost_missing = saved.cost_usd, saved.cost_missing
                job.allocated_cost_usd, job.allocated_estimate_usd = saved.allocated_cost_usd, saved.allocated_estimate_usd
                job.billing_updated_at = saved.billing_updated_at
                if (saved_batch.billing_checked_at or 0) >= (batch.billing_checked_at or 0):
                    batch.billing_note, batch.billing_checked_at = saved_batch.billing_note, saved_batch.billing_checked_at
                job.seconds = saved.seconds
                if newer or authoritative_end or saved_completion:
                    job.status, job.output, job.error = saved.status, saved.output, saved.error
                    for message in saved.warnings:
                        job.add_warning(message)
                    job.source_backup = saved.source_backup
                batch.elapsed_base = saved_batch.elapsed_base if authoritative_end else max(batch.elapsed_base, saved_batch.elapsed_base)
                batch.elapsed_incomplete = saved_batch.elapsed_incomplete
                if saved_batch.ended:
                    batch.ended = all(item.status in {"complete", "failed"} for item in batch.jobs)
                break

    def recover_legacy(self):
        if not self.runs.is_dir():
            return None
        checkpoints = []
        for path in self.runs.glob("*/run-stats.json"):
            restored = SessionStore(path, self.runs).load(allow_legacy=False)
            if restored is not None and restored[0].jobs:
                checkpoints.append((path.stat().st_mtime, restored))
        if checkpoints:
            _, (batch, selected, view, _) = max(checkpoints, key=lambda entry: entry[0])
            for job in batch.jobs:
                if job.output:
                    run = Path(job.output).parent.parent.parent
                    if run.parent.resolve() == self.runs.resolve():
                        job.stages.update(legacy_previews(run / "previews" / job.id))
            return batch, selected, view, "Workspace and statistics recovered from the saved run."
        candidates = []
        for run in self.runs.iterdir():
            if not run.is_dir():
                continue
            sources = sorted(p for p in (run / "sources").glob("*/*") if p.is_file() and p.suffix.lower() in EXTENSIONS)
            if sources:
                candidates.append((len(sources), run.stat().st_mtime, run, sources))
        if not candidates:
            return None
        # Migration only: keep the user's full batch rather than replacing it
        # with a later small smoke run. Future openings use the session file.
        _, _, run, sources = max(candidates, key=lambda value: value[:2])
        batch = BatchState(elapsed_incomplete=True, legacy_run=str(run.resolve()))
        for index, source in enumerate(sources):
            match = re.fullmatch(r"\d+-(.+)", source.parent.name)
            page_id = match.group(1) if match else f"{index + 1:06d}"
            job = ImageJob(page_id, source.resolve(), source_backup=str(source.resolve()), usage_missing=True, cost_missing=True)
            batch.jobs.append(job)
        recover_run_outputs(batch, run)
        batch.ended = all(job.status == "complete" for job in batch.jobs)
        return batch, batch.jobs[0].id, {}, f"Recovered {len(batch.jobs)} images from the saved batch. Older statistics are incomplete."


def recover_run_outputs(batch, run):
    for job in batch.jobs:
        source = Path(job.source_backup) if job.source_backup else job.source
        if source.parent.parent.resolve() != (run / "sources").resolve():
            continue
        output = run / "images" / source.parent.name / (source.stem + "_translated.png")
        job.stages = legacy_previews(run / "previews" / job.id)
        if output.is_file():
            job.status, job.output, job.error = "complete", str(output.resolve()), None


def legacy_previews(directory):
    """Read saved images without importing the ML/Gradio inspector on startup."""
    definitions = {}
    try:
        tree = ast.parse((APP / "pipeline_inspector.py").read_text(encoding="utf-8"))
        node = next(node for node in tree.body if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "STAGES" for target in node.targets))
        definitions = {key: (title, index) for index, (key, title, _) in enumerate(ast.literal_eval(node.value))}
    except (OSError, ValueError, SyntaxError, StopIteration):
        pass
    stages = {}
    for path in sorted(directory.glob("*.png")):
        match = re.fullmatch(r"(\d\d)-(.+)", path.stem)
        if match and match.group(2) in definitions and int(match.group(1)) > 17:
            key = match.group(2)
            title, order = definitions[key]
            stages[key] = dict(title=title, path=str(path.resolve()), note="Recovered preview", status="complete", order=(order, 0, 0))
        elif re.fullmatch(r"detail-\d+", path.stem):
            index = int(path.stem[7:])
            stages[path.stem] = dict(title=f"Inpainting preview {index}", path=str(path.resolve()), note="Recovered preview", status="complete", order=(18, 0, index))
    for order, (key, title, note) in enumerate((
        ("filter-overview", "Text filtering · nested text and bubble exclusion", "Orange: retained text · Purple: removed nested text · Red: bubble exclusion"),
        ("detection-overview", "Detection · OSB text boxes, bubble masks and panels", "Pink: OSB text boxes · Blue: bubble masks · Green: panel boxes"),
        ("inpainting-overview", "Inpainting · masks and actual context bounds", "Pink: planned masks · Gold: actual Mode 11 paste mask · Blue: actual model-crop bounds"))):
        paths = sorted(directory.glob(key + "-*.png"))
        if paths:
            stages[key] = dict(title=title, path=str(paths[-1].resolve()), note=note, status="complete", order=(order, 0, 0))
    try:
        metadata = json.loads((directory / "native-previews.json").read_text(encoding="utf-8"))
        if isinstance(metadata, dict):
            paths = {entry.get("path") for entry in metadata.values() if isinstance(entry, dict)}
            stages = {key: entry for key, entry in stages.items() if entry["path"] not in paths}
            stages.update({key: entry for key, entry in clean_stages(metadata).items() if Path(entry["path"]).is_file()})
    except (OSError, ValueError, TypeError):
        pass
    return clean_stages(stages)
