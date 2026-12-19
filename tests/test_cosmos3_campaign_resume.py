import importlib.util
import json
from pathlib import Path

import pytest


@pytest.fixture
def campaign():
    path = Path(__file__).parents[1] / 'scripts/run_cosmos3_capability_campaign.py'
    spec = importlib.util.spec_from_file_location('cosmos3_campaign', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_adoption_requires_live_container_with_matching_task_and_mounts(campaign, tmp_path):
    output, code = tmp_path / 'results', tmp_path / 'code'
    details = {'Id': 'owned-container', 'Config': {'Image': 'test-image',
               'Cmd': ['launcher', '--task', 'Task', '--output-dir', str(output / 'Task')]},
               'Mounts': [{'Destination': '/research', 'Source': str(code)},
                          {'Destination': str(output), 'Source': str(output)}],
               'State': {'Running': True}}
    kwargs = dict(task='Task', output_dir=output, code_root=code, image='test-image')
    assert campaign.validate_adoption(details, **kwargs) == 'owned-container'
    details['Mounts'][0]['Source'] = str(tmp_path / 'unrelated')
    with pytest.raises(ValueError, match='mounts differ'):
        campaign.validate_adoption(details, **kwargs)
    details['Mounts'][0]['Source'] = str(code)
    details['State']['Running'] = False
    with pytest.raises(ValueError, match='live container'):
        campaign.validate_adoption(details, **kwargs)


def test_partial_terminal_summary_is_not_treated_as_complete(campaign, tmp_path):
    (tmp_path / 'summary.json').write_text(json.dumps({'task': 'Task', 'expected_episodes': 2,
        'episodes': [{'status': 'complete', 'success': False}]}))
    result = campaign.terminal_result(tmp_path, 'Task', 0)
    assert result['incomplete'] is True
    assert result['episode_errors'] == 0  # A scientific failure is not a runtime error.
    with pytest.raises(ValueError, match='task differs'):
        campaign.terminal_result(tmp_path, 'AnotherTask', 0)


def test_transient_observation_error_does_not_restart_or_stop_live_trial(campaign, monkeypatch):
    from types import SimpleNamespace
    responses = iter([
        SimpleNamespace(returncode=1, stdout='', stderr='connection reset'),
        SimpleNamespace(returncode=0, stdout='[{"State": {"Running": true}}]', stderr=''),
        SimpleNamespace(returncode=0, stdout='0\n', stderr=''),
    ])
    commands = []
    def run(command, **_kwargs):
        commands.append(command)
        return next(responses)
    monkeypatch.setattr(campaign.subprocess, 'run', run)
    monkeypatch.setattr(campaign.time, 'sleep', lambda _seconds: None)
    code, errors = campaign.wait_adopted_container('owned-container', campaign.time.time() + 100)
    assert code == 0 and errors == ['connection reset']
    assert [command[2] for command in commands] == ['wait', 'inspect', 'wait']
