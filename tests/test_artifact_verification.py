import hashlib
import json

from imagined_future.artifact_verification import verify_staged_snapshot


def inventory(root):
    files = {}
    for path in root.rglob('*'):
        if path.is_file():
            data = path.read_bytes()
            files[str(path.relative_to(root))] = {
                'size': len(data),
                'blob_id': hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest(),
                'lfs_sha256': hashlib.sha256(data).hexdigest() if path.suffix == '.tar' else None,
            }
    return files


def stage(root):
    (root / 'episode.tar').write_bytes(b'example episode archive')
    (root / 'summary.json').write_text('{"status":"complete"}\n')
    (root / 'publication_manifest.json').write_text(json.dumps({
        'episodes': [{'archive': 'episode.tar', 'summary': 'summary.json',
                      'archive_sha256': hashlib.sha256((root / 'episode.tar').read_bytes()).hexdigest()}],
        'shared_state_artifacts': {}, 'deferred_incomplete_json': [],
    }))


def test_git_and_lfs_files_match_and_same_size_corruption_is_detected(tmp_path):
    stage(tmp_path)
    remote = inventory(tmp_path)
    passed = verify_staged_snapshot(tmp_path, remote)
    assert passed['passed'] and passed['checked_files'] == passed['matched_files'] == 3
    data = (tmp_path / 'episode.tar').read_bytes()
    (tmp_path / 'episode.tar').write_bytes(b'X' + data[1:])
    failed = verify_staged_snapshot(tmp_path, remote)
    assert not failed['passed'] and failed['matched_files'] == 2
    assert {'path': 'episode.tar', 'error': 'public digest missing or different'} in failed['errors']
    assert {'path': 'episode.tar', 'error': 'manifest archive checksum differs from staged bytes'} in failed['errors']


def test_missing_public_file_cannot_be_hidden_by_matching_sizes(tmp_path):
    stage(tmp_path)
    remote = inventory(tmp_path)
    del remote['summary.json']
    report = verify_staged_snapshot(tmp_path, remote)
    assert not report['passed']
    assert {'path': 'summary.json', 'error': 'missing from public commit'} in report['errors']


def test_manifest_references_catch_missing_local_shared_payloads(tmp_path):
    stage(tmp_path)
    path = tmp_path / 'publication_manifest.json'
    manifest = json.loads(path.read_text())
    manifest['shared_state_artifacts'] = {'state': ['state/candidates.npz']}
    path.write_text(json.dumps(manifest))
    report = verify_staged_snapshot(tmp_path, inventory(tmp_path))
    assert not report['passed'] and report['matched_files'] == 3
    assert any(error.get('path') == 'state/candidates.npz' for error in report['errors'])


def test_deferred_artifacts_prevent_a_complete_backup_claim(tmp_path):
    stage(tmp_path)
    path = tmp_path / 'publication_manifest.json'
    manifest = json.loads(path.read_text())
    manifest['deferred_incomplete_json'] = ['state/selection.json']
    path.write_text(json.dumps(manifest))
    report = verify_staged_snapshot(tmp_path, inventory(tmp_path))
    assert not report['passed'] and report['matched_files'] == 3
    assert report['errors'][0]['paths'] == ['state/selection.json']


def test_a_publicly_matching_but_internally_wrong_manifest_is_rejected(tmp_path):
    stage(tmp_path)
    path = tmp_path / 'publication_manifest.json'
    manifest = json.loads(path.read_text())
    manifest['episodes'][0]['archive_sha256'] = '0' * 64
    path.write_text(json.dumps(manifest))
    report = verify_staged_snapshot(tmp_path, inventory(tmp_path))
    assert not report['passed'] and report['matched_files'] == 3
    assert report['errors'] == [{'path': 'episode.tar', 'error': 'manifest archive checksum differs from staged bytes'}]
