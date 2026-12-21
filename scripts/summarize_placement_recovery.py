#!/usr/bin/env python3
"""Audit and describe a gated placement-recovery pilot without population claims."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from imagined_future.placement_recovery import direct_placement_actions, placement_target


def summarize(root):
    protocol=json.loads((root/'pilot_protocol.json').read_text());design=protocol['design']
    rows=[];errors=[];states={};first_actions={};branch_actions={};checked=0;patches=0
    for p in sorted((root/'rollouts').glob('*/summary.json')):
        row=json.loads(p.read_text());rows.append(row)
        if row['status'] not in ['complete','smoke']:continue
        key=row['seed'];digest=row['branch_state_digest']
        if key in states and states[key]!=digest:errors.append('physical branch mismatch')
        states[key]=digest;steps=0
        for selection_path in sorted(p.parent.glob('query_*/selection.json')):
            selection=json.loads(selection_path.read_text());q=selection_path.parent
            execution=json.loads((q/'execution.json').read_text());steps+=execution['executed_steps']
            if hashlib.sha256(selection_path.read_bytes()).hexdigest()!=execution['selection_sha256']:errors.append('selection hash mismatch')
            if selection['selected_at_unix']>execution['started_at_unix']:errors.append('selection after execution')
            with np.load(q/'predictions.npz') as d:
                if selection['query']==design['branch_query']:
                    native=d['candidate_actions'][0]
                    if key in first_actions and not np.array_equal(native,first_actions[key]):errors.append('native branch candidate mismatch')
                    first_actions[key]=native.copy()
                    branch_actions[key,row['arm']]=d['environment_actions'].copy()
                    if selection.get('patch'):
                        expected=placement_target(d['current_proprio'],design['placement_depth_m'])
                        if not np.allclose(expected,selection['patch']['physical_target'],rtol=0,atol=1e-8):
                            errors.append('future physical target differs from frozen placement rule')
                if not np.isfinite(d['environment_actions']).all():errors.append('nonfinite action')
                if selection['intervention_active'] and row['arm'] in ['hold_gripper','deeper_hold']:
                    if not np.all(d['environment_actions'][:,6]==1):errors.append('gripper hold not applied')
            if (q/'future_patch.npz').exists():
                with np.load(q/'future_patch.npz') as d:old=d['original'];new=d['target']
                if row['arm']=='future_self':
                    if not np.array_equal(old,new):errors.append('self target altered')
                else:
                    frame=selection['patch']['future_frame'];mask=np.zeros_like(old,dtype=bool)
                    flat=np.zeros((old.shape[0],old.shape[1]*old.shape[3]*old.shape[4]),dtype=bool)
                    for coordinate in [0,1,3]:flat[:,coordinate::9]=True
                    mask[:,:,frame]=flat.reshape(old[:,:,frame].shape)
                    if not np.array_equal(old[~mask],new[~mask]):errors.append('unselected latent coordinate altered')
                patches+=1
                clamp=selection.get('clamp') or {}
                if clamp.get('frames')!=[5] or clamp.get('applied_calls')!=list(range(5)):
                    errors.append('future proprio clamp was not applied at every prescribed solver evaluation')
            checked+=1
        if steps!=row['policy_steps']-row['branch_step']:errors.append('executed step accounting mismatch')
        if len(list(p.parent.glob('query_*/execution.json')))!=row['queries']:errors.append('query accounting mismatch')
        if row['policy_steps']>design['max_policy_steps']:errors.append('original action budget exceeded')
    for (seed,arm),actions in branch_actions.items():
        if arm not in ['hold_gripper','deeper_hold'] or (seed,'native') not in branch_actions:continue
        expected=direct_placement_actions(branch_actions[seed,'native'],arm,design['direct_inward_action_bias'])
        if not np.array_equal(actions,expected):errors.append('direct action differs from frozen override rule')
    gate_path=root/'pilot_gate.json';gate=json.loads(gate_path.read_text()) if gate_path.exists() else None
    groups={}
    for stage,seeds in [('screen',design['source_seeds'][:design['screen_states']]),('followup',design['source_seeds'][design['screen_states']:])]:
        arms={}
        for arm in design['arms']:
            complete=[r for r in rows if r['seed'] in seeds and r['arm']==arm and r['status']=='complete']
            arms[arm]={'completed':len(complete),'successes':sum(r['success'] for r in complete),'seeds':[r['seed'] for r in complete]}
        groups[stage]=arms
    return {'scope':'Exploratory conditional recovery from previously failed native trajectories. No fresh-state or end-to-end population improvement estimate.',
            'status':'finished' if (root/'pilot_finished.json').exists() else 'running','groups':groups,'gate':gate,
            'episode_statuses':dict(Counter(r['status'] for r in rows)),
            'audit':{'passed':not errors,'errors':errors,'checked_queries':checked,'checked_future_patches':patches,'physical_branch_states':len(states)},
            'outcomes':[{'seed':r['seed'],'arm':r['arm'],'status':r['status'],'success':r.get('success'),'native_branch_action_max_error_from_archive':r.get('native_branch_action_max_error_from_archive')} for r in rows],
            'limitations':['Known-failure enrollment and adaptive screening make these descriptive pilot results.',
                           'The intervention is applied at a fixed placement decision selected retrospectively.',
                           'Future-proprio targets are manually specified; predicted images are unchanged.',
                           'Simulator bowl-state edits are separate causal diagnostics, never policy successes.']}


def audit_native_replay(root, archive):
    records=[]
    for path in sorted((root/'rollouts').glob('*_native/summary.json')):
        row=json.loads(path.read_text())
        if row['status']!='complete':continue
        matches=list(archive.rglob(path.parent.name+'/summary.json'))
        if len(matches)!=1:raise ValueError('native archive source must be unique')
        source=matches[0].parent;action_error=0.;endpoint_matches=True;queries=0
        for execution_path in sorted(path.parent.glob('query_*/execution.json')):
            query=execution_path.parent.name
            with np.load(execution_path.parent/'predictions.npz') as current,np.load(source/query/'predictions.npz') as old:
                action_error=max(action_error,float(np.max(np.abs(current['environment_actions']-old['environment_actions']))))
            current=json.loads(execution_path.read_text());old=json.loads((source/query/'execution.json').read_text())
            endpoint_matches &= current['endpoint']==old['endpoint'] and current['executed_steps']==old['executed_steps']
            queries+=1
        records.append({'seed':row['seed'],'queries':queries,'maximum_action_error':action_error,
                        'all_endpoint_snapshots_equal':bool(endpoint_matches),
                        'archive_summary_sha256':hashlib.sha256(matches[0].read_bytes()).hexdigest()})
    return {'passed':all(r['maximum_action_error']==0 and r['all_endpoint_snapshots_equal'] for r in records),
            'scope':'Exact native continuation reproduction after the common archived prefix.', 'records':records}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path)
    parser.add_argument('--archive',type=Path);args=parser.parse_args()
    report=summarize(args.root);path=args.root/'pilot_results.json';temporary=path.with_suffix('.partial')
    if args.archive:
        report['native_replay_audit']=audit_native_replay(args.root,args.archive)
        if not report['native_replay_audit']['passed']:
            report['audit']['passed']=False;report['audit']['errors'].append('native continuation did not exactly reproduce archive')
    temporary.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');temporary.replace(path)
    print(json.dumps({k:report[k] for k in ['status','groups','episode_statuses','audit']}))
    if not report['audit']['passed']:raise SystemExit(1)


if __name__=='__main__':main()
