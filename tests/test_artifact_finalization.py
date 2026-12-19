import json
from pathlib import Path
import tarfile

import pytest

from imagined_future.artifact_finalization import record_interrupted_episodes
from imagined_future.artifact_publication import build_public_snapshot


def evidence(root, *, live=False, fresh=True):
    path = root / 'verification/generation_stop.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        'observations': [{'return_code': 0, 'observed_at_unix': 100,
                          'live_trial_writers': [123] if live else [], 'running_trial_containers': []}],
        'rsync_return_codes': [0, 0], 'synchronized_at_unix': 101 if fresh else 99,
    }))
    return path


def pending(root):
    folder = root / 'study/task2_init49_seed773_self_wrist2'
    (folder / 'query_000').mkdir(parents=True)
    (folder / 'query_000/execution.json').write_text('{"executed_steps": 16, "success": false}')
    (folder / 'query_000/predictions.npz').write_bytes(b'partial payload preserved byte-for-byte')
    (folder / 'query_001').mkdir()
    (folder / 'query_001/selection.json').write_bytes(b'{"unfinished":')
    return folder


def test_live_writers_or_stale_sync_never_finalize_a_running_episode(tmp_path):
    folder = pending(tmp_path)
    with pytest.raises(ValueError, match='observed stopped'):
        record_interrupted_episodes(tmp_path, evidence(tmp_path, live=True))
    with pytest.raises(ValueError, match='synchronization after'):
        record_interrupted_episodes(tmp_path, evidence(tmp_path, fresh=False))
    assert not (folder / 'interruption.json').exists()
    assert not (folder / 'summary.json').exists()


def test_partial_payloads_are_published_without_manufacturing_an_outcome(tmp_path):
    root, public = tmp_path / 'source', tmp_path / 'public'
    folder = pending(root)
    assert build_public_snapshot(root, public)['episodes'] == []
    report = record_interrupted_episodes(root, evidence(root))
    assert report['interrupted_count'] == 1
    marker = (folder / 'interruption.json').read_bytes()
    interrupted = json.loads(marker)
    assert interrupted['policy_steps_lower_bound'] == 16
    assert interrupted['status'] == 'interrupted' and interrupted['success'] is None
    assert interrupted['arm'] == 'self_wrist2'
    assert not (folder / 'summary.json').exists()
    record_interrupted_episodes(root, evidence(root))
    assert (folder / 'interruption.json').read_bytes() == marker
    manifest = build_public_snapshot(root, public)
    assert len(manifest['episodes']) == 1
    episode = manifest['episodes'][0]
    assert episode['success'] is None and episode['status'] == 'interrupted'
    assert episode['preserved_invalid_json'] == ['query_001/selection.json']
    with tarfile.open(public / episode['archive']) as archive:
        member = f'{folder.name}/query_001/selection.json'
        assert archive.extractfile(member).read() == b'{"unfinished":'
    assert build_public_snapshot(root, public) == manifest


def test_truncated_json_still_passes_the_credential_check(tmp_path):
    root, public = tmp_path / 'source', tmp_path / 'public'
    folder = pending(root)
    secret = b'EXAMPLE_SECRET_NOT_A_REAL_KEY'
    (folder / 'query_001/selection.json').write_bytes(b'{"secret":"' + secret)
    record_interrupted_episodes(root, evidence(root))
    with pytest.raises(ValueError, match='credential content'):
        build_public_snapshot(root, public, forbidden_values=[secret])


def test_original_terminal_summary_is_never_replaced_by_an_interruption(tmp_path):
    root, public = tmp_path / 'source', tmp_path / 'public'
    folder = pending(root)
    path = folder / 'summary.json'
    original = json.dumps({'task_id': 2, 'initial_state_index': 49, 'seed': 773,
                           'arm': 'self_wrist2', 'status': 'error', 'success': None})
    path.write_text(original)
    result = record_interrupted_episodes(root, evidence(root))
    assert result['existing_terminal_episodes'] == 1 and result['interrupted_count'] == 0
    assert path.read_text() == original and not (folder / 'interruption.json').exists()


def test_damaged_terminal_write_is_archived_as_unknown_not_dropped(tmp_path):
    root, public = tmp_path / 'source', tmp_path / 'public'
    folder = pending(root)
    (folder / 'summary.json').write_bytes(b'{"status":')
    record_interrupted_episodes(root, evidence(root))
    manifest = build_public_snapshot(root, public)
    assert len(manifest['episodes']) == 1
    assert manifest['episodes'][0]['status'] == 'interrupted'
    assert 'summary.json' in manifest['episodes'][0]['preserved_invalid_json']


def test_cosmos3_step_counts_use_chunk_steps_not_cumulative_steps(tmp_path):
    folder = pending(tmp_path)
    (folder / 'query_000/execution.json').write_text('{"steps": 32, "total_steps": 32}')
    (folder / 'query_001/execution.json').write_text('{"steps": 16, "total_steps": 48}')
    record_interrupted_episodes(tmp_path, evidence(tmp_path))
    record = json.loads((folder / 'interruption.json').read_text())
    assert record['policy_steps_lower_bound'] == 48
