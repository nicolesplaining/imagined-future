#!/usr/bin/env python3
"""Render physical bowl-outside/closed controls before deploying a frozen RGB critic."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from imagined_future.capability import freeze_json
from imagined_future.drawer_visual_critic import DrawerVisualCritic, drawer_goal_score
from imagined_future.libero_semantics import goal_predicate_snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episode', type=Path, required=True)
    parser.add_argument('--critic', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    from cosmos_policy.experiments.robot.libero.libero_utils import get_libero_env, get_libero_dummy_action
    from cosmos_policy.experiments.robot.libero.run_libero_eval import prepare_observation
    from libero.libero import benchmark
    summary = json.loads((args.episode / 'summary.json').read_text())
    if summary['task_id'] != 3 or not summary['success']:
        raise ValueError('a successful historical task-3 episode is required')
    task = benchmark.get_benchmark_dict()['libero_10']().get_task(3)
    env, _ = get_libero_env(task, 'cosmos', resolution=256)
    args.output.mkdir(parents=True, exist_ok=True)
    critic = DrawerVisualCritic(args.critic)
    rows = []
    try:
        env.reset()
        with np.load(args.episode / 'initial_state.npz') as data:
            env.set_init_state(data['warmed_state'])
        initial = np.asarray(env.get_sim_state()).copy()
        sim = env.env.sim
        bowl_joint = 'akita_black_bowl_1_joint0'
        outside = np.asarray(sim.data.get_joint_qpos(bowl_joint)).copy()
        for query in sorted(args.episode.glob('query_*')):
            steps = json.loads((query / 'execution.json').read_text())['executed_steps']
            with np.load(query / 'predictions.npz') as data:
                for action in data['environment_actions'][:steps]:
                    env.step(action.tolist())
        completed = np.asarray(env.get_sim_state()).copy()
        if not env.check_success():
            raise ValueError('historical action replay did not reproduce success')
        for pose, state in [('initial', initial), ('completed', completed)]:
            for condition, drawer in [('outside_open', -.15), ('outside_closed', .002)]:
                env.set_init_state(state)
                sim.data.set_joint_qpos(bowl_joint, outside)
                sim.data.set_joint_qpos('white_cabinet_1_bottom_level', drawer)
                sim.data.qvel[:] = 0
                sim.forward()
                # Rendering uses simulator geometry, never a composite image.
                raw = env.env._get_observations(force_update=True)
                obs = prepare_observation(raw, 256, True)
                name = pose + '_' + condition
                goals = goal_predicate_snapshot(env)
                truth = {p['predicate']: p['value'] for p in goals['predicates']}
                if truth['in'] or truth['close'] != (drawer > 0):
                    raise ValueError('counterfactual physical labels differ from design')
                components = critic.predict(obs['primary_image'], obs['wrist_image'])
                row = {'name': name, 'physical_goals': goals, 'components': components,
                       'score': drawer_goal_score(components)}
                rows.append(row)
                np.savez_compressed(args.output / (name + '.npz'), primary=obs['primary_image'],
                                    wrist=obs['wrist_image'], state=np.asarray(env.get_sim_state()))
                Image.fromarray(obs['primary_image']).save(args.output / (name + '.png'))
        passed = all(r['components']['inside'] < 50 and (r['components']['closed'] >= 50)
                     == ('closed' in r['name']) for r in rows)
        freeze_json(args.output / 'results.json', {'scope': 'Physical-state rendered counterfactuals; no model generation or evaluation outcomes.',
                    'weights_sha256': critic.sha256, 'controls_passed': passed, 'rows': rows})
        print(json.dumps({'controls_passed': passed, 'rows': rows}), flush=True)
    finally:
        env.close()


if __name__ == '__main__':
    main()
