"""Delete means recycling one History manga, or one of its batches, and the workspaces it owns.

Only app-owned snapshots, reading positions and page folders, and exclusive runs are collected.
User-selected input files, other manga, ratings and catalog data are preserved.
"""
import json
from pathlib import Path
import re
import time
import uuid

from .catalog import clean_manga
from .session import relocated_path


# Windows Defender and Windows Search open a file for a moment after it is written or moved,
# and a folder cannot move while a file in it is open, so the Bin is asked again for a while.
RECYCLE_WAITS = (.25, .5, 1., 2.)
# The shell's access-denied and sharing-violation errors for the folder being moved.
FILE_IN_USE = ("80270021", "80270027")


def windows_recycle(path, wait=time.sleep):
    from PyQt6.QtCore import QFile
    if not QFile.supportsMoveToTrash():
        raise OSError("The Windows Recycle Bin is unavailable.")
    for pause in (*RECYCLE_WAITS, None):
        target = QFile(path.as_posix())
        if target.moveToTrash():
            return
        if pause is not None:
            wait(pause)
    error = target.errorString()
    if any(code in error for code in FILE_IN_USE):
        error = ("a file in it stayed open in another program. Nothing was deleted; "
                 "close that program, or wait a moment, and try again.")
    raise OSError("Windows could not move this workspace to the Recycle Bin: " + error)


def checked_path(root, path):
    path = Path(path)
    resolved = path.resolve()
    if resolved == root or not resolved.is_relative_to(root):
        raise ValueError("Workspace deletion cannot move files outside its workspace folder.")
    if path.is_symlink() or path.is_junction():
        raise ValueError("Workspace deletion cannot move linked folders or files.")
    return resolved


def read_snapshot(path):
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("jobs"), list):
        raise ValueError("A saved workspace cannot be read. Nothing was deleted.")
    return raw


def run_references(root, raw, include_inputs=False, resolved_paths=None):
    values = [raw.get("legacy_run")]
    for job in raw["jobs"]:
        if not isinstance(job, dict):
            continue
        values.extend(job.get(key) for key in ("source_backup", "output"))
        if include_inputs:
            values.append(job.get("source"))
        stages = job.get("stages", {})
        if isinstance(stages, dict):
            values.extend(stage.get("path") for stage in stages.values() if isinstance(stage, dict))
    runs_root = checked_path(root, root / "runs")
    result = set()
    resolved_paths = {} if resolved_paths is None else resolved_paths
    for value in values:
        if not isinstance(value, str) or not value:
            continue
        value = relocated_path(value, raw.get("workspace_root"), root)
        if value not in resolved_paths:
            resolved_paths[value] = Path(value).resolve()
        path = resolved_paths[value]
        try:
            parts = path.relative_to(runs_root).parts
        except ValueError:
            continue
        if parts and re.fullmatch(r"[0-9a-f]{32}", parts[0]):
            result.add(runs_root / parts[0])
    # Thousands of page artifacts usually belong to the same run. Validate that
    # directory once, rather than resolving and checking it again for every file.
    return {checked_path(root, run) for run in result}


def recycle_manga(store, manga_id, current_session=None, recycle=None, batch_id=None, status=None):
    """Stage the whole manga, or only batch_id of it, then make one native Recycle Bin operation.

    A rejected recycle operation rolls the staged files back. The bundle keeps
    their original layout and recovery instructions for Windows Bin restoration.
    No permanent deletion is used for workspace files.
    """
    if not isinstance(manga_id, str) or not manga_id.strip():
        raise ValueError("A manga ID is required.")
    report = status or (lambda message: None)
    report("Checking saved files…")
    root = store.directory.resolve()
    snapshots = []
    for path in root.glob("batch-*.json"):
        raw = read_snapshot(checked_path(root, path))
        if store.session(raw.get("batch_id")).path.resolve() != path.resolve():
            raise ValueError("A saved workspace has an invalid batch ID. Nothing was deleted.")
        snapshots.append((path, raw))
    def owned(raw):
        return (clean_manga(raw.get("manga")).get("id") == manga_id
                and (batch_id is None or raw.get("batch_id") == batch_id))

    selected = [(path, raw) for path, raw in snapshots if owned(raw)]
    if not selected:
        return ()
    selected_ids = {raw["batch_id"] for _, raw in selected}
    targets = {checked_path(root, path) for path, _ in selected}
    owned_runs, protected_runs = set(), set()
    resolved_paths = {}  # Shared by batch and active-session copies, only for this deletion.
    def references(raw, include_inputs=False):
        return run_references(root, raw, include_inputs, resolved_paths)

    for _, raw in snapshots:
        inputs = dict(workspace_root=raw.get("workspace_root"),
                      jobs=[dict(source=job.get("source")) for job in raw["jobs"] if isinstance(job, dict)])
        protected_runs.update(references(inputs, include_inputs=True))
        if raw["batch_id"] in selected_ids:
            owned_runs.update(references(raw))
        else:
            protected_runs.update(references(raw, include_inputs=True))
    current = checked_path(root, current_session or root / "session.json")
    if current.exists():
        raw = read_snapshot(current)
        inputs = dict(workspace_root=raw.get("workspace_root"),
                      jobs=[dict(source=job.get("source")) for job in raw["jobs"] if isinstance(job, dict)])
        protected_runs.update(references(inputs, include_inputs=True))
        if owned(raw):
            targets.add(current)
            owned_runs.update(references(raw))
        else:
            protected_runs.update(references(raw, include_inputs=True))
    # Checkpoints identify every new run, including older attempts after a retry.
    runs_root = checked_path(root, root / "runs")
    if runs_root.exists():
        for run in runs_root.iterdir():
            if not re.fullmatch(r"[0-9a-f]{32}", run.name):
                continue
            run = checked_path(root, run)
            checkpoint = run / "run-stats.json"
            if not checkpoint.is_file():
                continue
            raw = read_snapshot(checkpoint)
            metadata = clean_manga(raw.get("manga"))
            if raw.get("batch_id") in selected_ids or (batch_id is None and metadata.get("id") == manga_id):
                owned_runs.add(run)
            elif metadata:
                protected_runs.add(run)
    for batch_id in selected_ids:
        for name in (f"reader-{batch_id}.json", f"chapters-{batch_id}.json", f"reading-{batch_id}"):
            companion = checked_path(root, root / name)
            if companion.exists():
                targets.add(companion)
    targets.update(run for run in owned_runs - protected_runs if run.exists())
    # All source and destination paths are checked before any directory move.
    targets = sorted((checked_path(root, path) for path in targets), key=str)
    title = clean_manga(selected[0][1]["manga"])["title"]
    safe_title = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", title)[:12].strip(" .") or "Manga"
    # Keep the staging prefix short for the Windows shell's nested file paths.
    staging = checked_path(root, root / ".recycle")
    staging.mkdir(exist_ok=True)
    bundle = checked_path(root, staging / f"Manga - {safe_title} - {uuid.uuid4().hex[:8]}")
    bundle.mkdir()
    moved = []
    try:
        report("Preparing saved files for the Recycle Bin…")
        manifest = dict(version=1, title=title, manga_id=manga_id, workspace_root=str(root),
                        paths=[str(path.relative_to(root)) for path in targets])
        (bundle / "restore.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        (bundle / "RESTORE.txt").write_text(
            "This folder contains the saved manga workspaces moved to the Windows Recycle Bin.\n"
            "To recover them: close Manga Translator, restore this folder in the Recycle Bin,\n"
            "then restart the development app. It restores the saved workspaces automatically.\n"
            f"Manual recovery: copy the workspace folder contents back into:\n{root}\n"
            "Your original uploaded files were not moved.\n", encoding="utf-8")
        for source in targets:
            destination = checked_path(root, bundle / "workspace" / source.relative_to(root))
            destination.parent.mkdir(parents=True, exist_ok=True)
            source.rename(destination)
            moved.append((source, destination))
        report("Moving saved files to the Recycle Bin…")
        (recycle or windows_recycle)(bundle)
        if bundle.exists():
            raise OSError("The workspace was not moved to the Recycle Bin.")
    except Exception:
        # Never overwrite anything if another process wrote to the same paths.
        for source, destination in reversed(moved):
            if destination.exists():
                if source.exists():
                    raise OSError(f"Workspace recovery needs attention. Saved files are kept in {bundle}")
                source.parent.mkdir(parents=True, exist_ok=True)
                destination.rename(source)
        remove_staging_folder(bundle)
        raise
    return tuple(sorted(selected_ids))


def remove_staging_folder(bundle):
    """Remove only metadata and empty directories after the saved files are safe."""
    if not bundle.exists():
        return
    workspace = bundle / "workspace"
    if workspace.exists():
        for directory in sorted(workspace.rglob("*"), key=lambda path: len(path.parts), reverse=True):
            directory.rmdir()
        workspace.rmdir()
    for name in ("restore.json", "RESTORE.txt"):
        (bundle / name).unlink(missing_ok=True)
    bundle.rmdir()


def restore_recycled_workspaces(store):
    """At startup, recover interrupted staging or folders restored from the Bin."""
    root = store.directory.resolve()
    staging = checked_path(root, root / ".recycle")
    if not staging.exists():
        return
    for bundle in staging.iterdir():
        bundle = checked_path(root, bundle)
        manifest_path = bundle / "restore.json"
        if not bundle.is_dir() or not manifest_path.is_file():
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict) or manifest.get("version") != 1 or not isinstance(manifest.get("paths"), list):
            raise ValueError(f"Workspace recovery needs attention: {bundle}")
        moves = []
        for value in manifest["paths"]:
            if not isinstance(value, str) or Path(value).is_absolute() or ".." in Path(value).parts:
                raise ValueError(f"Invalid workspace recovery path in {bundle}")
            source = checked_path(root, bundle / "workspace" / value)
            destination = checked_path(root, root / value)
            if not source.exists():
                continue
            if destination.exists():
                if destination == root / "session.json":
                    destination = checked_path(root, root / f"recovered-session-{uuid.uuid4().hex}.json")
                else:
                    raise OSError(f"A restored workspace already exists. Both copies are kept: {bundle}")
            moves.append((source, destination))
        for source, destination in moves:
            destination.parent.mkdir(parents=True, exist_ok=True)
            source.rename(destination)
        remove_staging_folder(bundle)
