#!/usr/bin/env python3
"""Freeze an archived-image validation set and check goal perception before rollout."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np

from imagined_future.capability import freeze_json
from imagined_future.drawer_ranker import DrawerGoalRanker


def prepare(source, output, exclude_manifest=None):
    source = source.resolve()
    buckets = {(True, True): [], (True, False): [], (False, False): []}
    for path in sorted(source.glob('**/task3_*_native/query_*/execution.json')):
        summary = path.parent.parent / 'summary.json'
        if not summary.exists() or json.loads(summary.read_text())['status'] != 'complete':
            continue
        row = json.loads(path.read_text())
        labels = {p['predicate']: p['value'] for p in row['endpoint']['predicates']}
        pair = (labels['in'], labels['close'])
        if pair in buckets:
            relative = str(path.relative_to(source))
            priority = hashlib.sha256(('drawer-goal-validation-20261220:' + relative).encode()).hexdigest()
            buckets[pair].append((priority, path))
    used = set()
    if exclude_manifest:
        used = {Path(e['execution']).resolve().parent.parent for e in json.loads(exclude_manifest.read_text())['examples']}
    examples = []
    for pair, candidates in buckets.items():
        selected = 0
        for _, path in sorted(candidates):
            episode = path.parent.parent
            if episode in used:
                continue
            used.add(episode); selected += 1
            examples.append({'id': len(examples), 'execution': str(path.resolve()),
                             'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                             'inside': pair[0], 'closed': pair[1]})
            if selected == 6:
                break
        if selected != 6:
            raise ValueError(f'insufficient independent archived episodes for label combination {pair}')
    return {'scope': 'Archived real camera transitions; one sample per native episode; no new evaluation outcomes.',
            'selection': 'Six examples per available predicate combination, fixed hash ordering; distinct episodes.',
            'examples': examples, 'gate': {'inside_balanced_accuracy_min': .8,
                'closed_balanced_accuracy_min': .8, 'joint_accuracy_min': .8},
            'missing_control': 'Closed empty drawer is absent from this archive; require a separate rendered control before rollout.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--exclude-manifest', type=Path)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--model', default='gpt-4.1-2025-04-14')
    args = parser.parse_args()
    manifest = args.output / 'manifest.json'
    if not manifest.exists():
        freeze_json(manifest, prepare(args.source, args.output, args.exclude_manifest))
    design = json.loads(manifest.read_text())
    if args.prepare_only:
        print(json.dumps({'prepared_examples': len(design['examples'])})); return
    ranker = DrawerGoalRanker(cache_dir=args.output / 'cache', max_requests=36,
                              reference_path=args.reference, model=args.model)

    def score(example):
        query = Path(example['execution']).parent
        with np.load(query / 'predictions.npz') as data:
            current = {'primary_image': data['current_primary'], 'wrist_image': data['current_wrist']}
        previous = [p for p in sorted(query.parent.glob('query_*')) if p.name < query.name][-4:]
        current['history_primary'] = []
        for directory in previous:
            with np.load(directory / 'predictions.npz') as data:
                current['history_primary'].append(data['current_primary'])
        with np.load(query / 'execution.npz') as data:
            future = {'future_image': data['endpoint_primary'], 'future_wrist_image': data['endpoint_wrist']}
        record = ranker.rank(current, [future], 'put the black bowl in the bottom drawer and close it',
                             seed=20261220, output_dir=args.output / f"example_{example['id']:02d}")
        result = dict(example, ranker=record)
        (args.output / f"example_{example['id']:02d}/result.json").write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps({'example': example['id'], 'truth': [example['inside'], example['closed']],
                          'inside': record['components']['inside'], 'closed': record['components']['closed']}), flush=True)
        return result

    with ThreadPoolExecutor(max_workers=3) as executor:
        rows = list(executor.map(score, design['examples']))
    metrics = {}
    for name in ['inside', 'closed']:
        correct = {label: [bool(row['ranker']['components'][name][0] >= 50) == label
                            for row in rows if row[name] == label] for label in [False, True]}
        metrics[name + '_balanced_accuracy'] = float(np.mean([np.mean(v) for v in correct.values()]))
    metrics['joint_accuracy'] = float(np.mean([
        (row['ranker']['components']['inside'][0] >= 50 and row['ranker']['components']['closed'][0] >= 50)
        == (row['inside'] and row['closed']) for row in rows]))
    report = {'scope': design['scope'], 'metrics': metrics,
              'archive_gate_passed': all(metrics[k.removesuffix('_min')] >= v for k, v in design['gate'].items()),
              'empty_closed_control_pending': True, 'examples': rows}
    (args.output / 'validation_results.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'examples'}), flush=True)


if __name__ == '__main__':
    main()
