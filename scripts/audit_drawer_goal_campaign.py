#!/usr/bin/env python3
"""Recompute image-only scores and verify matched first-query donor choices."""
import argparse
import json
from pathlib import Path

import numpy as np

from imagined_future.drawer_visual_critic import DrawerHybridCritic, DrawerVisualCritic


def audit(root, critic):
    errors, first, selected_ids, spreads = [], {}, {}, []
    checked = 0
    for selection_path in sorted(root.glob('**/query_*/selection.json')):
        query = selection_path.parent
        summary = query.parent / 'summary.json'
        if not summary.exists():
            continue
        episode = json.loads(summary.read_text())
        if episode['status'] not in ['smoke', 'complete']:
            continue
        selection = json.loads(selection_path.read_text()); arm = selection['active_arm']
        with np.load(query / 'predictions.npz', allow_pickle=False) as data:
            if arm['scorer'] == 'drawer':
                futures = [dict(future_image=p, future_wrist_image=w)
                           for p,w in zip(data['predicted_primary'], data['predicted_wrist'])]
                recomputed = DrawerHybridCritic(critic, None).combine(selection['ranker']['language'], futures)
                if (selection['ranker']['weights_sha256'] != critic.sha256
                        or not np.allclose(recomputed['scores'], selection['scores'], rtol=0, atol=1e-8)):
                    errors.append({'path':str(selection_path), 'error':'image-only score differs'})
                checked += 1
                spreads.append(float(np.ptp(recomputed['scores'])))
            if selection['query'] != 0:
                continue
            key=(episode['task_id'],episode['initial_state_index'],episode['seed'])
            candidate=(data['predicted_primary'].copy(),data['predicted_wrist'].copy(),data['candidate_actions'].copy())
            if key in first:
                previous=first[key]; n=min(len(previous[0]),len(candidate[0]))
                if any(not np.array_equal(a[:n],b[:n]) for a,b in zip(previous,candidate)):
                    errors.append({'path':str(query),'error':'matched initial futures/actions differ'})
                if len(candidate[0])>len(previous[0]):first[key]=candidate
            else:first[key]=candidate
            if arm['name'] in ['drawer4','drawer4_all','drawer4_wrist']:
                selected_ids.setdefault(key,{})[arm['name']]=selection['selected']
    for key, arms in selected_ids.items():
        if len(set(arms.values()))>1:errors.append({'unit':list(key),'error':'selected initial donor differs','arms':arms})
    return {'passed':not errors,'errors':errors,'checked_scored_queries':checked,
            'matched_initial_units':len(first),'selected_future_agreement_units':len(selected_ids),
            'three_arm_agreement_units':sum(len(a)==3 for a in selected_ids.values()),
            'score_spread':{'minimum':min(spreads) if spreads else None,
                            'mean':float(np.mean(spreads)) if spreads else None,
                            'all_tied_queries':sum(s==0 for s in spreads)},
            'critic_sha256':critic.sha256}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path);parser.add_argument('--critic',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    report=audit(args.root,DrawerVisualCritic(args.critic))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
    if not report['passed']:raise SystemExit(1)


if __name__=='__main__':main()
