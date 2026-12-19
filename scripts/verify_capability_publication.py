#!/usr/bin/env python3
"""Verify every staged artifact against an immutable, anonymously readable HF commit."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import re
import time

from imagined_future.artifact_verification import scoped_remote_files, validate_repository_prefix, verify_staged_snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--staging-root', type=Path, required=True)
    parser.add_argument('--repo-id', required=True)
    parser.add_argument('--path-in-repo', default='')
    parser.add_argument('--revision', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    prefix = validate_repository_prefix(args.path_in_repo)
    if not re.fullmatch(r'[0-9a-f]{40}', args.revision):
        parser.error('revision must be an immutable full commit ID')
    args.staging_root = args.staging_root.resolve()
    if args.output.resolve().is_relative_to(args.staging_root):
        parser.error('verification output must be outside the staged inventory')
    from huggingface_hub import HfApi
    lock_path = args.staging_root.parent / (args.staging_root.name + '_publisher.lock')
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        info = HfApi(token=False).repo_info(args.repo_id, repo_type='dataset',
                                          revision=args.revision, files_metadata=True)
        if info.private is not False or info.sha != args.revision:
            raise RuntimeError('destination must be public and match the requested immutable commit')
        remote = {row.rfilename: {'size': row.size, 'blob_id': row.blob_id,
                                  'lfs_sha256': row.lfs.sha256 if row.lfs is not None else None}
                  for row in info.siblings}
        report = verify_staged_snapshot(args.staging_root, scoped_remote_files(remote, prefix))
    report.update(repo_id=args.repo_id, path_in_repo=prefix, commit=args.revision, anonymous=True, verified_at_unix=time.time(),
                  verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  verification_module_sha256=hashlib.sha256(
                      (Path(__file__).resolve().parents[1] / 'src/imagined_future/artifact_verification.py').read_bytes()).hexdigest())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix('.partial')
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    temporary.replace(args.output)
    print(json.dumps({key: report[key] for key in ['passed', 'commit', 'checked_files', 'matched_files', 'checked_bytes', 'errors']}))
    raise SystemExit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
