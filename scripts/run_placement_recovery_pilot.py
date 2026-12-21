#!/usr/bin/env python3
"""Small, gated same-state pilot targeting premature release during bowl placement."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np

from imagined_future.branching import state_digest
from imagined_future.capability import derived_seed,freeze_json
from imagined_future.placement_recovery import direct_placement_actions,patch_future_placement,placement_target


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--design',type=Path,required=True);parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    design=json.loads(args.design.read_text());root=args.output;root.mkdir(parents=True,exist_ok=True)
    freeze_json(root/'pilot_protocol.json',{'design':design,'design_sha256':hashlib.sha256(args.design.read_bytes()).hexdigest(),
                 'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'started_at_unix':time.time()})
    from libero.libero import benchmark
    from cosmos_policy.experiments.robot.cosmos_utils import get_model,init_t5_text_embeddings_cache,load_dataset_stats,unnormalize_actions,rescale_proprio
    from cosmos_policy.experiments.robot.libero.libero_utils import get_libero_env,get_libero_dummy_action
    from cosmos_policy.experiments.robot.libero.run_libero_eval import prepare_observation
    from imagined_future.capability_policy import CapabilityPolicy
    from imagined_future.cosmos_config import libero_policy_config
    from imagined_future.libero_semantics import goal_predicate_snapshot
    from imagined_future.model_patch import defer_hf_config_checkpoint_resolution
    cfg=libero_policy_config('libero_10',unnormalize_actions=False);stats=load_dataset_stats(cfg.dataset_stats_path)
    init_t5_text_embeddings_cache(cfg.t5_text_embeddings_path)
    with defer_hf_config_checkpoint_resolution():model,_=get_model(cfg)
    policy=CapabilityPolicy(cfg,model,stats);task=benchmark.get_benchmark_dict()['libero_10']().get_task(3)
    dummy=get_libero_dummy_action('cosmos');all_results=[];branch_digests={};first_actions={};active=list(design['arms'])
    print('PLACEMENT_MODEL_READY',flush=True)
    for state_index,seed in enumerate(design['source_seeds']):
        if time.time()>=design['generation_deadline_unix']:break
        if state_index==design['screen_states']:
            successes={arm:sum(r['status']=='complete' and r.get('success',False) and r['arm']==arm for r in all_results) for arm in active}
            complete=all(sum(r['status']=='complete' and r['arm']==arm for r in all_results)==design['screen_states'] for arm in active)
            retained=[]
            if complete:
                for arm in ['hold_gripper','deeper_hold','future_placement']:
                    comparator=max(successes['native'],successes['future_self']) if arm=='future_placement' else successes['native']
                    if successes[arm]>comparator:retained.append(arm)
            gate={'successes':successes,'all_screen_trials_complete':complete,'retained_treatments':retained,
                  'rule':'Continue a treatment only if it has more task successes than native on both screening states combined; future intervention must also exceed self-future clamp.',
                  'scope':'Prespecified exploratory go/no-go decision, not a significance test.','decided_at_unix':time.time()}
            freeze_json(root/'pilot_gate.json',gate);print('PLACEMENT_GATE '+json.dumps(gate),flush=True)
            if not retained:break
            active=['native',*retained]+(['future_self'] if 'future_placement' in retained else [])
        source=args.source/f'task3_init43_seed{seed}_native';original=json.loads((source/'summary.json').read_text())
        if original['status']!='complete' or original['success']:raise ValueError('enrollment requires an archived native failure')
        with np.load(source/'initial_state.npz') as d:initial=d['state'].copy()
        prefix=[]
        for q in range(design['branch_query']):
            with np.load(source/f'query_{q:03d}/predictions.npz') as d:prefix.extend(d['environment_actions'].tolist())
        enrollment=root/'enrollment';enrollment.mkdir(exist_ok=True)
        np.savez_compressed(enrollment/f'seed{seed}.npz',initial_state=initial,prefix_actions=np.asarray(prefix),warmup_action=dummy)
        freeze_json(enrollment/f'seed{seed}.json',{'source_summary':original,'source_summary_sha256':hashlib.sha256((source/'summary.json').read_bytes()).hexdigest(),
                     'branch_query':design['branch_query'],'prefix_steps':len(prefix)})
        order=np.random.default_rng(derived_seed(seed,20261221,97)).permutation(active)
        for arm in order:
            if time.time()>=design['generation_deadline_unix']:break
            arm=str(arm);folder=root/'rollouts'/f'task3_init43_seed{seed}_{arm}';folder.mkdir(parents=True)
            start=time.time();calls=policy.inference_calls;env=None
            row={'task_id':3,'initial_state_index':43,'seed':seed,'arm':arm,'status':'running','queries':0,
                 'policy_steps':len(prefix),'branch_step':len(prefix),'started_at_unix':start,'instruction':task.language,
                 'scope':'Conditional recovery from a known failed native trajectory; common replay prefix, unchanged total action budget.'}
            try:
                env,_=get_libero_env(task,'cosmos',resolution=256);env.reset();raw=env.set_init_state(initial.copy())
                for _ in range(10):raw,*_=env.step(dummy)
                warmed=np.asarray(env.get_sim_state()).copy()
                for action in prefix:raw,*_=env.step(action)
                digest=state_digest(env.get_sim_state())
                if seed in branch_digests and digest!=branch_digests[seed]:raise RuntimeError('branch physical state differs across arms')
                branch_digests[seed]=digest;row['branch_state_digest']=digest;row['initial_state_digest']=state_digest(warmed)
                np.savez_compressed(folder/'initial_state.npz',state=initial,warmed_state=warmed,branch_state=np.asarray(env.get_sim_state()))
                success=False;terminated=False;query=design['branch_query']
                while row['policy_steps']<design['max_policy_steps'] and not (success or terminated):
                    if time.time()>=design['generation_deadline_unix']:raise TimeoutError('pilot generation deadline')
                    obs=prepare_observation(raw,256,True);base=derived_seed(3,43,seed,query,101)
                    candidate=policy.predict(obs,task.language,base);native=np.asarray(candidate['actions']).copy()
                    if query==design['branch_query']:
                        if seed in first_actions and not np.array_equal(native,first_actions[seed]):raise RuntimeError('native branch action differs across arms')
                        first_actions[seed]=native.copy()
                        with np.load(source/f'query_{query:03d}/predictions.npz') as archived:
                            row['native_branch_action_max_error_from_archive']=float(np.max(np.abs(native-archived['candidate_actions'][0])))
                    result=candidate;patch=None
                    intervention=query==design['branch_query']
                    if intervention and arm in ['future_self','future_placement']:
                        donor=candidate
                        if arm=='future_placement':
                            physical_target=placement_target(obs['proprio'],design['placement_depth_m'])
                            donor,patch=patch_future_placement(candidate,rescale_proprio(physical_target,stats))
                            patch['physical_target']=physical_target.tolist()
                        result=policy.transplant(obs,task.language,candidate,donor,seed=base,modality='proprio')
                    normalized=np.asarray(result['actions']);actions=unnormalize_actions(normalized.copy(),stats)
                    if intervention and arm in ['hold_gripper','deeper_hold']:
                        actions=direct_placement_actions(actions,arm,design['direct_inward_action_bias'])
                    q=folder/f'query_{query:03d}';q.mkdir()
                    if intervention and arm in ['future_self','future_placement']:
                        np.savez_compressed(q/'future_patch.npz',original=candidate['generated_latent'].detach().float().cpu().numpy(),
                                            target=donor['generated_latent'].detach().float().cpu().numpy())
                    selection={'query':query,'policy_step':row['policy_steps'],'base_seed':base,'selected':0,
                               'arm':arm,'intervention_active':intervention,'patch':patch,'clamp':result.get('capability_clamp'),
                               'selected_at_unix':time.time(),'native_value':float(candidate['value_prediction'])}
                    digest_selection=freeze_json(q/'selection.json',selection)
                    np.savez_compressed(q/'predictions.npz',candidate_actions=native[None],selected_actions=normalized,
                        environment_actions=actions,current_primary=obs['primary_image'],current_wrist=obs['wrist_image'],
                        current_proprio=obs['proprio'],predicted_primary=np.asarray(candidate['future_image_predictions']['future_image'])[None],
                        predicted_wrist=np.asarray(candidate['future_image_predictions']['future_wrist_image'])[None])
                    del result,candidate
                    execution={'selection_sha256':digest_selection,'started_at_unix':time.time(),'executed_steps':0}
                    frames=[obs['primary_image']]
                    for action in actions:
                        if row['policy_steps']>=design['max_policy_steps']:break
                        raw,_,done,_=env.step(action.tolist());row['policy_steps']+=1;execution['executed_steps']+=1
                        if execution['executed_steps']%4==0:frames.append(prepare_observation(raw,256,True)['primary_image'])
                        success=bool(env.check_success());terminated=bool(done) and not success
                        if success or terminated:break
                    endpoint=prepare_observation(raw,256,True)
                    np.savez_compressed(q/'execution.npz',primary_frames=np.stack(frames),frame_stride=4,
                        endpoint_primary=endpoint['primary_image'],endpoint_wrist=endpoint['wrist_image'],endpoint_proprio=endpoint['proprio'])
                    execution.update(success=success,terminated=terminated,endpoint=goal_predicate_snapshot(env))
                    freeze_json(q/'execution.json',execution);row['queries']+=1;query+=1
                    print('PLACEMENT_QUERY '+json.dumps({'seed':seed,'arm':arm,'step':row['policy_steps'],'success':success}),flush=True)
                    if design.get('smoke_only'):break
                row.update(status='smoke' if design.get('smoke_only') else 'complete',success=success,terminated=terminated,timed_out=not(success or terminated),final_predicates=goal_predicate_snapshot(env))
            except Exception as error:
                row.update(status='error',error_type=type(error).__name__,error=str(error));(folder/'traceback.txt').write_text(traceback.format_exc());print(traceback.format_exc(),flush=True)
            finally:
                if env is not None:env.close()
            row.update(elapsed_seconds=time.time()-start,inference_calls=policy.inference_calls-calls)
            freeze_json(folder/'summary.json',row);all_results.append(row);print('PLACEMENT_EPISODE '+json.dumps(row),flush=True)
    freeze_json(root/'pilot_finished.json',{'finished_at_unix':time.time(),'completed':sum(r['status']=='complete' for r in all_results),
                'errors':sum(r['status']=='error' for r in all_results),'generation_calls':policy.inference_calls})


if __name__=='__main__':main()
