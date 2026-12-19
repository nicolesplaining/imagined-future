import json
import tarfile

import pytest

from imagined_future.artifact_publication import build_public_snapshot


def complete_episode(root, status="complete"):
    folder = root / "campaign" / "pilot" / "task0_init41_seed701_native"
    folder.mkdir(parents=True)
    (folder / "summary.json").write_text(json.dumps({"arm": "native", "task_id": 0,
        "initial_state_index": 41, "seed": 701, "status": status, "success": status == "complete"}))
    (folder / "query_000").mkdir()
    (folder / "query_000/selection.json").write_text('{"selected": 0}')
    return folder


def test_only_finished_episodes_are_published_and_shards_are_stable(tmp_path):
    source, public = tmp_path / "source", tmp_path / "public"
    complete_episode(source)
    pending = source / "campaign/pilot/task1_init41_seed701_native/query_000"
    pending.mkdir(parents=True)
    (pending / "selection.json").write_text('{"selected": 0}')
    first = build_public_snapshot(source, public)
    assert len(first["episodes"]) == 1
    assert not list(public.rglob("task1*"))
    archive = public / first["episodes"][0]["archive"]
    timestamp = archive.stat().st_mtime_ns
    assert build_public_snapshot(source, public) == first
    assert archive.stat().st_mtime_ns == timestamp
    with tarfile.open(archive) as bundle:
        assert len(bundle.getnames()) == 2
        assert all(not name.startswith("/") and ".." not in name for name in bundle.getnames())


def test_errors_are_retained_without_becoming_successful_trials(tmp_path):
    source, public = tmp_path / "source", tmp_path / "public"
    complete_episode(source, status="error")
    report = build_public_snapshot(source, public)
    assert report["episodes"][0]["status"] == "error"
    assert report["episodes"][0]["success"] is False


def test_credentials_and_symlinks_fail_before_upload(tmp_path):
    source, public = tmp_path / "source", tmp_path / "public"
    folder = complete_episode(source)
    secret = b"EXAMPLE_SECRET_NOT_A_REAL_KEY"
    (folder / "query_000/selection.json").write_text(json.dumps({"credential": secret.decode()}))
    with pytest.raises(ValueError, match="credential content"):
        build_public_snapshot(source, public, forbidden_values=[secret])
    (folder / "query_000/selection.json").unlink()
    (folder / "query_000/selection.json").symlink_to(folder / "summary.json")
    with pytest.raises(ValueError, match="symbolic links"):
        build_public_snapshot(source, public)


def test_staging_inside_source_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="outside"):
        build_public_snapshot(tmp_path, tmp_path / "nested")


def test_summary_copied_before_query_artifacts_does_not_publish_partial_episode(tmp_path):
    source, public = tmp_path / "source", tmp_path / "public"
    folder = complete_episode(source)
    path = folder / "summary.json"
    summary = json.loads(path.read_text())
    summary["queries"] = 1
    path.write_text(json.dumps(summary))
    report = build_public_snapshot(source, public)
    assert report["episodes"] == []
    assert "incomplete local cache" in report["deferred_incomplete_json"][0]


def test_older_smoke_without_recorded_frames_is_retained_and_labeled(tmp_path):
    source, public = tmp_path / "source", tmp_path / "public"
    folder = complete_episode(source, status="smoke")
    path = folder / "summary.json"
    summary = json.loads(path.read_text())
    summary["queries"] = 1
    path.write_text(json.dumps(summary))
    (folder / "query_000/execution.json").write_text('{"executed_steps": 16}')
    (folder / "query_000/predictions.npz").write_bytes(b"archived predictions")
    report = build_public_snapshot(source, public)
    assert len(report["episodes"]) == 1
    assert report["episodes"][0]["recorded_execution_queries"] == 0
    assert report["episodes"][0]["status"] == "smoke"


def test_shared_candidate_futures_remain_linked_outside_episode_shard(tmp_path):
    source, public = tmp_path / 'source', tmp_path / 'public'
    folder = complete_episode(source)
    (folder.parent / 'candidates.npz').write_bytes(b'shared candidate payload')
    (folder.parent / 'selection.json').write_text('{"choices": {"progress": 2}}')
    report = build_public_snapshot(source, public)
    state = report['episodes'][0]['shared_state']
    assert state == 'campaign/pilot'
    assert state + '/candidates.npz' in report['shared_state_artifacts'][state]
    assert (public / state / 'candidates.npz').read_bytes() == b'shared candidate payload'
    with tarfile.open(public / report['episodes'][0]['archive']) as bundle:
        assert not any(name.endswith('candidates.npz') for name in bundle.getnames())
