import importlib.util
import json
from pathlib import Path


def test_validation_split_canonicalizes_relative_and_absolute_paths(tmp_path, monkeypatch):
    script=Path(__file__).resolve().parents[1]/'scripts/validate_drawer_ranker.py'
    spec=importlib.util.spec_from_file_location('drawer_validation',script)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    for group, (inside,closed) in enumerate([(True,True),(True,False),(False,False)]):
        for index in range(12):
            episode=tmp_path/'archive'/f'task3_init43_seed{group*12+index}_native'
            query=episode/'query_000';query.mkdir(parents=True)
            (episode/'summary.json').write_text(json.dumps({'status':'complete'}))
            (query/'execution.json').write_text(json.dumps({'endpoint':{'predicates':[
                {'predicate':'in','value':inside},{'predicate':'close','value':closed}]}}))
    monkeypatch.chdir(tmp_path)
    first=module.prepare(Path('archive'),tmp_path)
    manifest=tmp_path/'manifest.json';manifest.write_text(json.dumps(first))
    second=module.prepare(Path('archive'),tmp_path,manifest)
    assert not ({r['execution'] for r in first['examples']} & {r['execution'] for r in second['examples']})


def test_missing_trials_do_not_become_failures_or_support_inference(tmp_path):
    script=Path(__file__).resolve().parents[1]/'scripts/summarize_drawer_goal_campaign.py'
    spec=importlib.util.spec_from_file_location('drawer_summary',script)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    design={'seeds':[1,2],'arms':['native','drawer4_all'],'initial_state_index':43,
            'max_policy_steps':520,'primary_controls':['native'],'secondary_comparisons':[]}
    (tmp_path/'campaign_protocol.json').write_text(json.dumps({'design':design}))
    for arm,success in [('native',False),('drawer4_all',True)]:
        folder=tmp_path/'evaluation'/'shard0'/f'task3_init43_seed1_{arm}';folder.mkdir(parents=True)
        row={'task_id':3,'initial_state_index':43,'seed':1,'arm':arm,'status':'complete',
             'success':success,'inference_calls':5,'policy_steps':100,
             'final_predicates':{'predicates':[{'predicate':'in','value':True},{'predicate':'close','value':success}]}}
        (folder/'summary.json').write_text(json.dumps(row))
    report=module.summarize(tmp_path)
    assert report['completed_trials']==2
    assert report['arms']['drawer4_all']['success_rate']==1
    assert report['arms']['drawer4_all']['conditional_wilson_95ci'] is None
    assert report['primary_comparisons'][0]['exact_paired_test'] is None
    assert report['status']=='running'
    (tmp_path/'campaign_finished.json').write_text('{}')
    assert module.summarize(tmp_path)['status']=='incomplete'
    # Even a fully observed contrast must not become a fixed-sample test after
    # a stop decision informed by the observed outcomes.
    for arm,success in [('native',False),('drawer4_all',True)]:
        source=tmp_path/'evaluation'/'shard0'/f'task3_init43_seed1_{arm}'/'summary.json'
        row=json.loads(source.read_text());row['seed']=2
        target=tmp_path/'evaluation'/'shard0'/f'task3_init43_seed2_{arm}'
        target.mkdir();(target/'summary.json').write_text(json.dumps(row))
    (tmp_path/'early_stop.json').write_text(json.dumps({'decision_used_observed_outcomes':True}))
    stopped=module.summarize(tmp_path)
    assert stopped['status']=='stopped_early'
    assert stopped['primary_comparisons'][0]['exact_paired_test'] is None
    assert stopped['primary_comparisons'][0]['holm_p_value'] is None
    assert stopped['arms']['native']['conditional_wilson_95ci'] is None
    assert stopped['matched_complete_cohort']['seeds']==[1,2]
    assert stopped['matched_complete_cohort']['arms']['drawer4_all']['successes']==2
