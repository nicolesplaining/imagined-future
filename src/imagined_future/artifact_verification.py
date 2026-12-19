"""Check a complete staged artifact inventory against immutable public file metadata."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath

from imagined_future.artifact_publication import eligible_file


def validate_repository_prefix(prefix: str) -> str:
    if not prefix:
        return ''
    path = PurePosixPath(prefix)
    if path.is_absolute() or any(p in ('.', '..', '') for p in prefix.split('/')) or '\\' in prefix:
        raise ValueError('repository prefix must be a normalized relative directory')
    return str(path)


def scoped_remote_files(remote_files: dict, prefix: str) -> dict:
    prefix = validate_repository_prefix(prefix)
    if not prefix:
        return remote_files
    start = prefix + '/'
    return {name[len(start):]: value for name, value in remote_files.items() if name.startswith(start)}


def verify_staged_snapshot(staging_root: Path, remote_files: dict) -> dict:
    staging_root = staging_root.resolve()
    errors, checks, expected = [], [], set()
    for path in sorted(staging_root.rglob('*')):
        relative = path.relative_to(staging_root)
        if not eligible_file(path, relative):
            continue
        name = str(relative)
        expected.add(name)
        before = path.stat()
        sha256 = hashlib.sha256()
        git_blob = hashlib.sha1(f'blob {before.st_size}\0'.encode(), usedforsecurity=False)
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                sha256.update(chunk)
                git_blob.update(chunk)
        after = path.stat()
        local = {'path': name, 'bytes': before.st_size, 'sha256': sha256.hexdigest(),
                 'git_blob_id': git_blob.hexdigest(), 'matched': False}
        remote = remote_files.get(name)
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            errors.append({'path': name, 'error': 'staged file changed during verification'})
        elif remote is None:
            errors.append({'path': name, 'error': 'missing from public commit'})
        elif remote.get('size') != before.st_size:
            errors.append({'path': name, 'error': 'public size differs', 'public_size': remote.get('size')})
        else:
            if remote.get('lfs_sha256'):
                local['public_digest_type'] = 'LFS SHA-256'
                local['matched'] = local['sha256'] == remote['lfs_sha256']
            elif remote.get('blob_id'):
                local['public_digest_type'] = 'Git blob ID'
                local['matched'] = local['git_blob_id'] == remote['blob_id']
            if not local['matched']:
                errors.append({'path': name, 'error': 'public digest missing or different'})
        checks.append(local)
    manifest_path = staging_root / 'publication_manifest.json'
    if not manifest_path.is_file():
        errors.append({'path': 'publication_manifest.json', 'error': 'staged publication manifest missing'})
    else:
        manifest = json.loads(manifest_path.read_bytes())
        local_digests = {row['path']: row['sha256'] for row in checks}
        for episode in manifest.get('episodes', []):
            if episode.get('archive_sha256') != local_digests.get(episode['archive']):
                errors.append({'path': episode['archive'], 'error': 'manifest archive checksum differs from staged bytes'})
        references = [row[key] for row in manifest.get('episodes', []) for key in ['archive', 'summary']]
        references.extend(name for names in manifest.get('shared_state_artifacts', {}).values() for name in names)
        for name in sorted(set(references)):
            reference = PurePosixPath(name)
            if reference.is_absolute() or '..' in reference.parts or name not in expected:
                errors.append({'path': name, 'error': 'manifest references an unsafe or missing staged artifact'})
        if manifest.get('deferred_incomplete_json'):
            errors.append({'error': 'publication still contains deferred artifacts',
                           'paths': manifest['deferred_incomplete_json']})
    if not checks:
        errors.append({'error': 'empty staging inventory'})
    return {
        'scope': 'Every eligible staged file is rehashed and compared with the pinned public repository metadata. Manifest references must exist, and no deferred artifacts may remain. Scientific validity and pre-staging omissions require the separate run and source audits.',
        'passed': not errors, 'checked_files': len(checks),
        'matched_files': sum(row['matched'] for row in checks),
        'checked_bytes': sum(row['bytes'] for row in checks), 'errors': errors, 'files': checks,
        'remote_only_files': sorted(set(remote_files) - expected),
    }
