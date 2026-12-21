#!/usr/bin/env python3
"""Gate a release-triggered recovery pilot on grip-only future manipulation checks."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np

from imagined_future.branching import state_digest
from imagined_future.capability import derived_seed,freeze_json
from imagined_future.placement_recovery import direct_placement_actions,patch_future_coordinates
from imagined_future.release_recovery import evaluate_grip_gate,grip_metrics,grip_target,release_trigger


class Campaign:
    def __init__(self,design,root,inputs):
        from libero.libero import benchmark
        from cosmos_policy.experiments.robot.cosmos_utils import get_model,init_t5_text_embeddings_cache,load_dataset_stats,unnormalize_actions,rescale_proprio
        from cosmos_policy.experiments.robot.libero.libero_utils import get_libero_env,get_libero_dummy_action
        from cosmos_policy.experiments.robot.libero.run_libero_eval import prepare_observation
        from imagined_future.capability_policy import CapabilityPolicy
        from imagined_future.cosmos_config import libero_policy_config
        from imagined_future.libero_semantics import goal_predicate_snapshot
        from imagined_future.model_patch import defer_hf_config_checkpoint_resolution
        self.design,self.root,self.inputs=design,root,inputs
        self.cfg=libero_policy_config('libero_10',unnormalize_actions=False)
        self.stats=load_dataset_stats(self.cfg.dataset_stats_path)
        init_t5_text_embeddings_cache(self.cfg.t5_text_embeddings_path)
        with defer_hf_config_checkpoint_resolution():model,_=get_model(self.cfg)
        self.policy=CapabilityPolicy(self.cfg,model,self.stats)
        self.suite=benchmark.get_benchmark_dict()['libero_10']();self.task=self.suite.get_task(3)
        self.env_factory=lambda:get_libero_env(self.task,'cosmos',resolution=256)[0]
        self.dummy=get_libero_dummy_action('cosmos');self.prepare=lambda raw:prepare_observation(raw,256,True)
        self.unnormalize=lambda actions:unnormalize_actions(np.asarray(actions).copy(),self.stats)
        self.normalize=lambda p:rescale_proprio(p,self.stats);self.goals=goal_predicate_snapshot
        self.branch_states={};self.branch_candidates={};self.rows=[]

    def deadline(self):
        if time.time()>=self.design['generation_deadline_unix']:raise TimeoutError('generation deadline')

    def restore(self,initial,prefix):
        env=self.env_factory()
        try:
            env.reset();raw=env.set_init_state(initial.copy())
            for _ in range(10):raw,*_=env.step(self.dummy)
            warmed=np.asarray(env.get_sim_state()).copy()
            for action in prefix:raw,*_=env.step(action.tolist())
            return env,raw,warmed
        except BaseException:env.close();raise

    def enrollment(self,seed):
        """Generate an unselected fresh native prefix; stop before the first release."""
        self.deadline();initial=np.asarray(self.suite.get_task_init_states(3)[43]).copy()
        env,raw,warmed=self.restore(initial,[]);prefix=[];query=0;trace=[];images=[];trigger=None;candidate_actions=None
        try:
            while len(prefix)<self.design['max_policy_steps']:
                self.deadline();obs=self.prepare(raw);base=derived_seed(3,43,seed,query,101)
                candidate=self.policy.predict(obs,self.task.language,base);actions=self.unnormalize(candidate['actions'])
                trigger=release_trigger(obs['proprio'],actions,prefix,self.design['trigger'])
                images.append(obs['primary_image']);candidate_actions=np.asarray(candidate['actions']).copy()
                if trigger['triggered']:break
                executed=0
                for action in actions:
                    if len(prefix)>=self.design['max_policy_steps']:break
                    raw,_,done,_=env.step(action.tolist());prefix.append(action.tolist());executed+=1
                    if done or env.check_success():break
                trace.append({'query':query,'executed_steps':executed,'goals':self.goals(env)})
                query+=1
                if done or env.check_success():break
            meta={'seed':seed,'query':query,'branch_step':len(prefix),'trigger':trigger,
                  'triggered':bool(trigger and trigger['triggered']),
                  'prefix_success':bool(env.check_success()),'prefix_trace':trace,
                  'scope':'Fresh fixed seed; no exclusion based on native outcome or trigger availability.'}
            folder=self.root/'evaluation/enrollment';folder.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(folder/f'seed{seed}.npz',initial_state=initial,prefix_actions=np.asarray(prefix).reshape(-1,7),
                                warmed_state=warmed,branch_state=np.asarray(env.get_sim_state()),
                                expected_candidate_actions=candidate_actions,primary_frames=np.stack(images))
            freeze_json(folder/f'seed{seed}.json',meta)
            return folder/f'seed{seed}.npz',meta
        finally:env.close()

    def trial(self,phase,seed,arm,enrollment,meta):
        self.deadline();folder=self.root/phase/'rollouts'/f'task3_init43_seed{seed}_{arm}';folder.mkdir(parents=True)
        with np.load(enrollment) as d:initial=d['initial_state'].copy();prefix=d['prefix_actions'].copy();expected=d['expected_candidate_actions'].copy()
        row={'task_id':3,'initial_state_index':43,'seed':seed,'arm':arm,'phase':phase,
             'status':'running','queries':0,'policy_steps':len(prefix),'branch_step':len(prefix),
             'branch_query':meta['query'],'started_at_unix':time.time(),'triggered':meta['triggered'],
             'enrollment_sha256':hashlib.sha256(enrollment.read_bytes()).hexdigest()}
        calls=self.policy.inference_calls;env=None
        try:
            env,raw,warmed=self.restore(initial,prefix);digest=state_digest(env.get_sim_state());key=(phase,seed)
            if key in self.branch_states and self.branch_states[key]!=digest:raise RuntimeError('physical branch mismatch')
            self.branch_states[key]=digest;row['branch_state_digest']=digest;row['initial_state_digest']=state_digest(warmed)
            np.savez_compressed(folder/'initial_state.npz',state=initial,warmed_state=warmed,branch_state=np.asarray(env.get_sim_state()))
            success=bool(env.check_success());terminated=False;query=meta['query']
            while row['policy_steps']<self.design['max_policy_steps'] and not(success or terminated):
                self.deadline();obs=self.prepare(raw);base=derived_seed(3,43,seed,query,101)
                candidate=self.policy.predict(obs,self.task.language,base);native=np.asarray(candidate['actions']).copy()
                first=query==meta['query'];patch=None;result=candidate;donor=None
                if first:
                    if not np.array_equal(native,expected):raise RuntimeError('branch candidate differs from enrollment/archive')
                    if key in self.branch_candidates and not np.array_equal(native,self.branch_candidates[key]):raise RuntimeError('branch candidate differs across arms')
                    self.branch_candidates[key]=native.copy()
                    actual_trigger=release_trigger(obs['proprio'],self.unnormalize(native),prefix,self.design['trigger'])
                    if actual_trigger['triggered']!=meta['triggered']:raise RuntimeError('release trigger changed at replay')
                active=first and meta['triggered']
                if active and arm in ['future_self','future_hold','future_open']:
                    donor=candidate
                    if arm!='future_self':
                        target=grip_target(obs['proprio'],'hold' if arm=='future_hold' else 'open')
                        donor,patch=patch_future_coordinates(candidate,self.normalize(target),[0,1]);patch['physical_target']=target.tolist()
                    result=self.policy.transplant(obs,self.task.language,candidate,donor,seed=base,modality='proprio')
                normalized=np.asarray(result['actions']).copy();actions=self.unnormalize(normalized)
                if active and arm=='direct_hold':actions=direct_placement_actions(actions,'hold_gripper')
                q=folder/f'query_{query:03d}';q.mkdir()
                if donor is not None:
                    np.savez_compressed(q/'future_patch.npz',original=candidate['generated_latent'].detach().float().cpu().numpy(),target=donor['generated_latent'].detach().float().cpu().numpy())
                selection={'query':query,'policy_step':row['policy_steps'],'base_seed':base,'selected_at_unix':time.time(),
                           'arm':arm,'intervention_active':active,'trigger':meta['trigger'] if first else None,
                           'patch':patch,'clamp':result.get('capability_clamp'),'grip_metrics':grip_metrics(actions)}
                selection_hash=freeze_json(q/'selection.json',selection)
                np.savez_compressed(q/'predictions.npz',candidate_actions=native[None],selected_actions=normalized,
                                    environment_actions=actions,current_primary=obs['primary_image'],current_wrist=obs['wrist_image'],current_proprio=obs['proprio'],
                                    predicted_primary=np.asarray(candidate['future_image_predictions']['future_image'])[None],
                                    predicted_wrist=np.asarray(candidate['future_image_predictions']['future_wrist_image'])[None])
                execution={'selection_sha256':selection_hash,'started_at_unix':time.time(),'executed_steps':0};frames=[obs['primary_image']];fingers=[]
                del result,candidate,donor
                for action in actions:
                    if row['policy_steps']>=self.design['max_policy_steps']:break
                    raw,_,done,_=env.step(action.tolist());row['policy_steps']+=1;execution['executed_steps']+=1
                    fingers.append(np.asarray(raw['robot0_gripper_qpos']).copy())
                    if execution['executed_steps']%4==0:frames.append(self.prepare(raw)['primary_image'])
                    success=bool(env.check_success());terminated=bool(done) and not success
                    if success or terminated:break
                endpoint=self.prepare(raw)
                np.savez_compressed(q/'execution.npz',primary_frames=np.stack(frames),frame_stride=4,
                                    endpoint_primary=endpoint['primary_image'],endpoint_wrist=endpoint['wrist_image'],endpoint_proprio=endpoint['proprio'],
                                    per_step_gripper_qpos=np.asarray(fingers))
                execution.update(success=success,terminated=terminated,endpoint=self.goals(env));freeze_json(q/'execution.json',execution)
                row['queries']+=1;query+=1
                if first:row['grip_metrics']=selection['grip_metrics']
                print('RELEASE_QUERY '+json.dumps({'phase':phase,'seed':seed,'arm':arm,'step':row['policy_steps'],'success':success}),flush=True)
                if phase=='probes':break
            row.update(status='smoke' if phase=='probes' else 'complete',success=success,terminated=terminated,
                       final_predicates=self.goals(env),scope='One-chunk manipulation check; not a task-success test.' if phase=='probes' else 'Fresh paired seeds, release-triggered one-chunk intervention and original total action budget.')
        except Exception as error:
            row.update(status='error',error=str(error),error_type=type(error).__name__);(folder/'traceback.txt').write_text(traceback.format_exc());print(traceback.format_exc(),flush=True)
        finally:
            if env is not None:env.close()
        row.update(elapsed_seconds=time.time()-row['started_at_unix'],inference_calls=self.policy.inference_calls-calls)
        freeze_json(folder/'summary.json',row);self.rows.append(row)
        print('RELEASE_TRIAL '+json.dumps({k:row.get(k) for k in ['phase','seed','arm','status','success','grip_metrics']}),flush=True)
        return row

    def run(self):
        probes=[]
        for seed in self.design['probe_seeds']:
            meta=json.loads((self.inputs/f'seed{seed}.json').read_text());arms={}
            order=np.random.default_rng(derived_seed(seed,20261221,197)).permutation(self.design['probe_arms'])
            for arm in order:
                row=self.trial('probes',seed,str(arm),self.inputs/f'seed{seed}.npz',meta)
                if row['status']!='smoke':raise RuntimeError('probe failure; no full evaluation permitted')
                arms[str(arm)]=row['grip_metrics']
            probes.append({'seed':seed,'arms':arms})
        gate=evaluate_grip_gate(probes,**self.design['gate']);gate['decided_at_unix']=time.time()
        freeze_json(self.root/'grip_gate.json',gate);print('RELEASE_GATE '+json.dumps(gate),flush=True)
        if gate['passed']:
            for seed in self.design['evaluation_seeds']:
                enrollment,meta=self.enrollment(seed)
                order=np.random.default_rng(derived_seed(seed,20261221,197)).permutation(self.design['evaluation_arms'])
                for arm in order:self.trial('evaluation',seed,str(arm),enrollment,meta)
        return gate


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--design',type=Path,required=True)
    parser.add_argument('--inputs',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    design=json.loads(args.design.read_text());args.output.mkdir(parents=True)
    freeze_json(args.output/'protocol.json',{'design':design,'design_sha256':hashlib.sha256(args.design.read_bytes()).hexdigest(),
                'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'started_at_unix':time.time()})
    campaign=Campaign(design,args.output,args.inputs);status='error';gate=None
    try:gate=campaign.run();status='complete' if gate['passed'] else 'stopped_at_manipulation_gate'
    finally:
        freeze_json(args.output/'finished.json',{'status':status,'gate_passed':None if gate is None else gate['passed'],
                    'finished_at_unix':time.time(),'trials':len(campaign.rows),'inference_calls':campaign.policy.inference_calls})


if __name__=='__main__':main()
