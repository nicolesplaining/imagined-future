#!/usr/bin/env python3
"""Describe goal-score resolution and predicted-versus-executed selected endpoints."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path);args=parser.parse_args()
    arms=defaultdict(lambda:{'queries':0,'all_tied_queries':0,'score_spreads':[],
                             'containment_confusion':Counter(),'closure_confusion':Counter(),
                             'high_score_queries':0,'high_score_actual_joint_successes':0,
                             'first_query_action_change_from_selected_donor':[]})
    for folder in sorted((args.root/'evaluation').glob('shard*/task*')):
        if not (folder/'summary.json').exists():continue
        summary=json.loads((folder/'summary.json').read_text())
        if summary['status']!='complete':continue
        for p in sorted(folder.glob('query_*/selection.json')):
            selection=json.loads(p.read_text());ranker=selection.get('ranker')
            if not ranker or ranker.get('scorer')!='hybrid_explicit_drawer_goals':continue
            row=arms[summary['arm']];selected=selection['selected'];scores=selection['scores']
            spread=max(scores)-min(scores);row['queries']+=1;row['all_tied_queries']+=spread==0;row['score_spreads'].append(spread)
            execution=json.loads((p.parent/'execution.json').read_text())
            truth={q['predicate']:bool(q['value']) for q in execution['endpoint']['predicates']}
            for field,predicate,metric in [('inside','in','containment_confusion'),('closed','close','closure_confusion')]:
                predicted=ranker['components'][field][selected]>=50
                row[metric][('true_' if predicted==truth[predicate] else 'false_')+('positive' if predicted else 'negative')]+=1
            if scores[selected]>=80:
                row['high_score_queries']+=1;row['high_score_actual_joint_successes']+=truth['in'] and truth['close']
            if selection['query']==0:
                with np.load(p.parent/'predictions.npz') as data:
                    row['first_query_action_change_from_selected_donor'].append(float(np.linalg.norm(data['selected_actions']-data['candidate_actions'][selected])))
    for row in arms.values():
        spread=row.pop('score_spreads');row['mean_score_spread']=float(np.mean(spread)) if spread else None
    report={'scope':'Descriptive chunk-level diagnostics, not independent trial inference.',
            'interpretation':'Direct arms compare the selected predicted endpoint with its own executed action. Insertion arms execute regenerated actions, so their endpoint discrepancy also includes the intervention.',
            'high_score_threshold':80,'binary_goal_score_threshold':50,'arms':dict(arms),
            'limitations':['Scores are not calibrated probabilities.','Queries within episodes are dependent.','Only selected candidates are executed; no counterfactual success is inferred for other candidates.'],
            'reporter_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    output=args.root/'prediction_diagnostics.json';output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'arms':list(arms),'queries':sum(r['queries'] for r in arms.values())}))


if __name__=='__main__':main()
