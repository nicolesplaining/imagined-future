#!/usr/bin/env python3
"""Publish completed experiment artifacts to a public Hugging Face dataset."""

import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import time

from imagined_future.artifact_publication import build_public_snapshot
from imagined_future.artifact_verification import validate_repository_prefix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--staging-root", type=Path, required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--path-in-repo", default="", help="Isolate a campaign inside an existing public dataset.")
    parser.add_argument("--token-file", type=Path)
    parser.add_argument("--sensitive-file", type=Path, action="append", default=[])
    parser.add_argument("--source-lock", type=Path, help="Coordinate a snapshot with a local rsync/cache writer.")
    parser.add_argument("--sync-status", type=Path, help="Require a completed successful local cache synchronization.")
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()
    prefix = validate_repository_prefix(args.path_in_repo)
    args.staging_root.parent.mkdir(parents=True, exist_ok=True)
    publication_lock = (args.staging_root.parent / (args.staging_root.name + "_publisher.lock")).open("a")
    fcntl.flock(publication_lock, fcntl.LOCK_EX)
    token = args.token_file.read_text().strip() if args.token_file else os.environ.get("HF_TOKEN")
    forbidden = [path.read_bytes().strip() for path in args.sensitive_file]
    if token:
        forbidden.append(token.encode())
    with ExitStack() as stack:
        if args.source_lock:
            args.source_lock.parent.mkdir(parents=True, exist_ok=True)
            source_lock = stack.enter_context(args.source_lock.open("a"))
            fcntl.flock(source_lock, fcntl.LOCK_EX)
        if args.sync_status:
            status = json.loads(args.sync_status.read_text())
            codes = status.get("rsync_return_codes", [status.get("rsync_return_code", 0)])
            if status.get("sync_in_progress") or any(codes):
                raise RuntimeError("artifact cache has not completed a successful synchronization")
        manifest = build_public_snapshot(args.source_root, args.staging_root, forbidden_values=forbidden)
    result = {"repo_id": args.repo_id, "path_in_repo": prefix, "staged_episodes": len(manifest["episodes"]),
              "deferred_json": len(manifest["deferred_incomplete_json"]), "uploaded": False}
    if args.upload:
        from huggingface_hub import HfApi
        from huggingface_hub.utils import RepositoryNotFoundError
        api = HfApi(token=token)
        try:
            info = api.repo_info(args.repo_id, repo_type="dataset")
        except RepositoryNotFoundError:
            api.create_repo(args.repo_id, repo_type="dataset", private=False, exist_ok=True)
            info = api.repo_info(args.repo_id, repo_type="dataset")
        if info.private:
            raise RuntimeError("artifact destination must be public")
        commit = api.upload_folder(repo_id=args.repo_id, repo_type="dataset", revision="main",
                                   folder_path=args.staging_root, create_pr=False,
                                   path_in_repo=prefix or None,
                                   allow_patterns=["*.json", "*.npz", "*.tar", "*.png", "*.mp4", "*.pdf"],
                                   commit_message="data: sync completed capability experiment artifacts")
        result.update(uploaded=True, commit=commit.oid, commit_url=str(commit.commit_url),
                      uploaded_at_unix=time.time())
        receipt = args.source_root / "publication_receipt.json"
        receipt.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
