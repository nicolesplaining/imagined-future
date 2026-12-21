#!/usr/bin/env python3
"""Replay archived actions and record contacts during the failed closing push."""
import argparse
import json
from pathlib import Path

import numpy as np

from imagined_future.capability import freeze_json
from imagined_future.libero_semantics import goal_predicate_snapshot


def contact_snapshot(env):
    sim=env.env.sim;rows=[]
    for index in range(sim.data.ncon):
        contact=sim.data.contact[index]
        names=[sim.model.geom_id2name(int(g)) or str(g) for g in [contact.geom1,contact.geom2]]
        if not any(any(term in name for term in ['gripper','robot','akita_black_bowl','white_cabinet']) for name in names):continue
        bodies=[sim.model.body_id2name(int(sim.model.geom_bodyid[g])) for g in [contact.geom1,contact.geom2]]
        row={'geoms':names,'bodies':bodies,'distance':float(contact.dist),'position':np.asarray(contact.pos).tolist()}
        try:
            import mujoco
            force=np.zeros(6);mujoco.mj_contactForce(sim.model._model,sim.data._data,index,force)
            row['contact_force']=force.tolist()
        except (ImportError,AttributeError,TypeError):pass
        rows.append(row)
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--episodes',type=Path,nargs='+',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--prefix-actions',type=Path,help='Enrollment NPZ with actions preceding a saved continuation.')
    parser.add_argument('--intervention',choices=['none','remove_bowl','seat_bowl'],default='none')
    parser.add_argument('--intervention-step',type=int,default=224)
    parser.add_argument('--maximum-steps',type=int,default=520);args=parser.parse_args()
    from libero.libero import benchmark
    from cosmos_policy.experiments.robot.libero.libero_utils import get_libero_env,get_libero_dummy_action
    from cosmos_policy.experiments.robot.libero.run_libero_eval import prepare_observation
    task=benchmark.get_benchmark_dict()['libero_10']().get_task(3);dummy=get_libero_dummy_action('cosmos')
    args.output.mkdir(parents=True,exist_ok=True)
    for episode in args.episodes:
        summary=json.loads((episode/'summary.json').read_text());env,_=get_libero_env(task,'cosmos',resolution=256)
        rows=[];frames=[];originals=[]
        try:
            env.reset()
            with np.load(episode/'initial_state.npz') as d:env.set_init_state(d['state'])
            for _ in range(10):raw,*_=env.step(dummy)
            step=0;maximum_error=0.;intervention=None
            if args.prefix_actions:
                with np.load(args.prefix_actions) as prefix:actions=prefix['prefix_actions'].copy()
                for action in actions:raw,*_=env.step(action.tolist());step+=1
            for query in sorted(episode.glob('query_*')):
                recorded=json.loads((query/'execution.json').read_text())
                with np.load(query/'predictions.npz') as d:actions=d['environment_actions'][:recorded['executed_steps']]
                for action in actions:
                    if step==args.intervention_step and args.intervention!='none':
                        sim=env.env.sim;before=np.asarray(sim.data.get_joint_qpos('akita_black_bowl_1_joint0')).copy()
                        target=before.copy()
                        if args.intervention=='remove_bowl':target[:3]=[.03,-.074,.8984]
                        else:
                            tray=env.env.object_states_dict['white_cabinet_1_bottom_region'].get_geom_state()['pos']
                            target[:3]=np.asarray(tray)+[0,-.015,-.02777]
                            target[4:6]=0;target[3:]/=np.linalg.norm(target[3:])
                        sim.data.set_joint_qpos('akita_black_bowl_1_joint0',target);sim.data.set_joint_qvel('akita_black_bowl_1_joint0',np.zeros(6));sim.forward()
                        intervention={'kind':args.intervention,'step':step,'before':before.tolist(),'after':target.tolist(),
                                      'scope':'Privileged physics diagnostic only; not a policy capability result.'}
                    raw,*_=env.step(action.tolist());step+=1
                    if step>=160 and step%4==0:
                        obs=prepare_observation(raw,256,True)
                        rows.append({'step':step,'drawer_qpos':float(env.env.sim.data.get_joint_qpos('white_cabinet_1_bottom_level')),
                                     'bowl_qpos':np.asarray(env.env.sim.data.get_joint_qpos('akita_black_bowl_1_joint0')).tolist(),
                                     'action':action.tolist(),'proprio':np.asarray(obs['proprio']).tolist(),'contacts':contact_snapshot(env)})
                        frames.append(obs['primary_image'])
                    if step>=args.maximum_steps:break
                goal=goal_predicate_snapshot(env)
                old={p['predicate']:p for p in recorded['endpoint']['predicates']}
                new={p['predicate']:p for p in goal['predicates']}
                error=abs(new['close']['arguments'][0]['joints']['qpos'][0][0]-old['close']['arguments'][0]['joints']['qpos'][0][0])
                if intervention is None:maximum_error=max(maximum_error,error)
                if step>=args.maximum_steps:break
            result={'source_episode':str(episode),'source_success':summary['success'],'replayed_success':bool(env.check_success()),
                    'maximum_preintervention_drawer_replay_error':maximum_error,'records':rows,'intervention':intervention,
                    'final_goals':goal_predicate_snapshot(env)}
            output=args.output/f"seed{summary['seed']}_{args.intervention}";output.mkdir(exist_ok=True)
            freeze_json(output/'contacts.json',result)
            np.savez_compressed(output/'frames.npz',primary_frames=np.stack(frames),steps=[r['step'] for r in rows])
            print(json.dumps({k:v for k,v in result.items() if k!='records'}),flush=True)
        finally:env.close()


if __name__=='__main__':main()
