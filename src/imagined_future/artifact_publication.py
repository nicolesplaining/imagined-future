"""Build immutable, credential-checked public shards from finished experiments."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import tarfile


ALLOWED_SUFFIXES = {".json", ".npz", ".png", ".mp4", ".pdf", ".tar"}
EPISODE_NAME = re.compile(r"task\d+_init\d+_seed\d+_")
LOCAL_ONLY = {"sync_status.json", "publication_receipt.json"}


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def eligible_file(path, relative):
    if path.is_symlink():
        raise ValueError(f"symbolic links are not publishable artifacts: {relative}")
    return path.is_file() and path.suffix in ALLOWED_SUFFIXES and not any(p.startswith(".") for p in relative.parts)


def checked_bytes(path, forbidden_values):
    content = path.read_bytes()
    for forbidden in forbidden_values:
        if forbidden and forbidden in content:
            raise ValueError(f"credential content detected in artifact: {path.name}")
    return content


def checked_json(path, forbidden_values):
    content = checked_bytes(path, forbidden_values)
    return content, json.loads(content)


def copy_if_changed(source, destination, *, content=None):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if content is not None:
        if not destination.exists() or destination.read_bytes() != content:
            temporary = destination.with_name(destination.name + ".partial")
            temporary.write_bytes(content)
            temporary.replace(destination)
    elif not destination.exists() or file_sha256(source) != file_sha256(destination):
        temporary = destination.with_name(destination.name + ".partial")
        shutil.copyfile(source, temporary)
        temporary.replace(destination)


def build_public_snapshot(source_root: Path, staging_root: Path, *, forbidden_values=()):
    source_root, staging_root = source_root.resolve(), staging_root.resolve()
    if staging_root == source_root or staging_root.is_relative_to(source_root):
        raise ValueError("public staging must be outside the source experiment tree")
    staging_root.mkdir(parents=True, exist_ok=True)
    cache_path = staging_root.parent / (staging_root.name + "_cache.json")
    try:
        cache = json.loads(cache_path.read_text()) if cache_path.exists() else {"episodes": {}}
    except json.JSONDecodeError:
        cache = {"episodes": {}}
    episodes, completed_roots, deferred, shared_states = [], set(), [], {}
    records = [*sorted(source_root.rglob("summary.json")), *sorted(source_root.rglob("interruption.json"))]
    for path in records:
        relative = path.relative_to(source_root)
        if not eligible_file(path, relative):
            continue
        if path.name == 'interruption.json' and path.parent in completed_roots:
            continue  # A valid original terminal summary takes precedence.
        try:
            content, summary = checked_json(path, forbidden_values)
        except (json.JSONDecodeError, UnicodeDecodeError):
            if path.name != 'summary.json' or not (path.parent / 'interruption.json').exists():
                deferred.append(str(relative))
            continue
        required = {"arm", "task_id", "initial_state_index", "seed", "status"}
        if not isinstance(summary, dict) or not required <= set(summary):
            continue
        if summary["status"] not in {"complete", "smoke", "error", "interrupted"}:
            continue
        if summary['status'] == 'interrupted' and not (
            path.name == 'interruption.json' and summary.get('termination_verified') is True
            and summary.get('record_origin') == 'artifact_finalizer' and summary.get('success') is None
        ):
            raise ValueError('interrupted artifacts require verified termination and an unknown outcome')
        folder = path.parent
        completed_roots.add(folder)
        episode_relative = folder.relative_to(source_root)
        if summary["status"] in {"complete", "smoke"} and "queries" in summary:
            executions = list(folder.glob("query_*/execution.json"))
            complete_copy = len(executions) == summary["queries"] and all(
                all((item.parent / name).is_file() for name in ["selection.json", "predictions.npz"])
                for item in executions
            )
            if not complete_copy:
                deferred.append(str(episode_relative) + ": incomplete local cache copy")
                continue
        files = []
        json_contents = {}
        invalid_json = False
        preserved_invalid_json = []
        for item in sorted(folder.rglob("*")):
            rel = item.relative_to(folder)
            if not eligible_file(item, rel):
                continue
            if item.suffix == ".json":
                try:
                    json_contents[item] = checked_bytes(item, forbidden_values)
                    json.loads(json_contents[item])
                except (json.JSONDecodeError, UnicodeDecodeError):
                    if summary['status'] == 'interrupted':
                        preserved_invalid_json.append(str(rel))
                        files.append(item)
                        continue  # Retain truncated bytes, after the credential check.
                    deferred.append(str(item.relative_to(source_root)))
                    invalid_json = True
                    break
            files.append(item)
        if invalid_json:
            continue
        signature = hashlib.sha256(json.dumps([
            (str(item.relative_to(folder)), item.stat().st_size, item.stat().st_mtime_ns) for item in files
        ]).encode()).hexdigest()
        archive_relative = episode_relative.parent / "episodes" / (folder.name + ".tar")
        archive = staging_root / archive_relative
        old = cache["episodes"].get(str(episode_relative), {})
        if not archive.exists() or old.get("signature") != signature:
            archive.parent.mkdir(parents=True, exist_ok=True)
            temporary = archive.with_name(archive.name + ".partial")
            with tarfile.open(temporary, "w", format=tarfile.PAX_FORMAT) as bundle:
                for item in files:
                    name = str(Path(folder.name) / item.relative_to(folder))
                    info = bundle.gettarinfo(str(item), arcname=name)
                    info.uid = info.gid = info.mtime = 0
                    info.uname = info.gname = ""
                    info.mode = 0o644
                    if item in json_contents:
                        info.size = len(json_contents[item])
                        bundle.addfile(info, io.BytesIO(json_contents[item]))
                    else:
                        with item.open("rb") as stream:
                            bundle.addfile(info, stream)
            temporary.replace(archive)
            old = {"signature": signature, "archive_sha256": file_sha256(archive)}
            cache["episodes"][str(episode_relative)] = old
        summary_relative = episode_relative.parent / "summaries" / (folder.name + ".json")
        copy_if_changed(path, staging_root / summary_relative, content=content)
        shared_state = None
        if (folder.parent / 'candidates.npz').is_file():
            shared_state = str(episode_relative.parent)
            shared_states[shared_state] = [str(episode_relative.parent / name) for name in [
                'protocol.json', 'selection.json', 'initial_request.json', 'initial_request.npz',
                'candidates.npz', 'candidate_metadata.json', 'first_chunks.npz',
                'intervention_metadata.json', 'execution_plan.json', 'repeat_audit.json',
                'ranker/ranker_input.png', 'ranker/ranker_response.json',
            ] if (folder.parent / name).is_file()]
        episodes.append({"path": str(episode_relative), "archive": str(archive_relative),
                         "summary": str(summary_relative), "archive_sha256": old["archive_sha256"],
                         "status": summary["status"], "arm": summary["arm"], "task_id": summary["task_id"],
                         "initial_state_index": summary["initial_state_index"], "seed": summary["seed"],
                         "success": summary.get("success"), "files": len(files),
                         "shared_state": shared_state,
                         "completed_queries": summary.get("queries"),
                         "preserved_invalid_json": preserved_invalid_json,
                         "recorded_execution_queries": len(list(folder.glob("query_*/execution.npz")))})
    for path in sorted(source_root.rglob("*")):
        relative = path.relative_to(source_root)
        if not eligible_file(path, relative) or path.name in LOCAL_ONLY:
            continue
        if any(parent in completed_roots for parent in path.parents):
            continue
        if any(EPISODE_NAME.match(part) or part.startswith("query_") for part in relative.parts):
            continue
        if path.suffix == ".json":
            try:
                content, _ = checked_json(path, forbidden_values)
            except json.JSONDecodeError:
                deferred.append(str(relative))
                continue
            copy_if_changed(path, staging_root / relative, content=content)
        else:
            copy_if_changed(path, staging_root / relative)
    manifest = {
        "scope": "Imagined-future capability experiments. Complete, failed, smoke, and explicitly interrupted episodes are distinguished; interrupted outcomes remain unknown.",
        "storage": "Public Hugging Face dataset is the durable artifact store; local directories are scratch or caches.",
        "source_repository": "https://github.com/nicolesplaining/imagined-future",
        "format": "One uncompressed tar shard per terminal or explicitly finalized interrupted episode, plus browseable records, protocols, analyses, and media.",
        "archive_layout": "Each shard contains an episode's saved query payloads, selections, execution records and summary. Cosmos 3 candidate futures and intervention metadata are shared across episodes and linked through shared_state_artifacts.",
        "in_progress_rule": "Live episodes are deferred. After verified writers stop and a fresh sync, unfinished payloads can be archived with an explicit interruption record; no success/failure outcome is imputed.",
        "episodes": episodes, "shared_state_artifacts": shared_states, "deferred_incomplete_json": deferred,
    }
    data = (json.dumps(manifest, indent=2, allow_nan=False) + "\n").encode()
    copy_if_changed(None, staging_root / "publication_manifest.json", content=data)
    copy_if_changed(None, cache_path, content=(json.dumps(cache, indent=2) + "\n").encode())
    return manifest
