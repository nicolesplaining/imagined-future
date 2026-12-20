#!/usr/bin/env python3
"""Fit explicit visual goal probes on historical episodes, excluding validation."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from imagined_future.drawer_visual_critic import image_features


def identity(summary):
    return tuple(summary[k] for k in ['task_id', 'initial_state_index', 'seed', 'arm'])


def validation_arrays(manifest):
    features, targets = [], []
    for row in json.loads(manifest.read_text())['examples']:
        with np.load(Path(row['execution']).with_suffix('.npz')) as data:
            features.append(image_features(data['endpoint_primary'], data['endpoint_wrist']))
        targets.append([row['inside'], row['closed']])
    return np.asarray(features), np.asarray(targets, dtype=float)


def metrics(prediction, targets):
    output = {}
    for index, name in enumerate(['inside', 'closed']):
        output[name + '_balanced_accuracy'] = float(np.mean([
            np.mean((prediction[targets[:, index] == label, index] >= .5) == bool(label))
            for label in [0, 1]]))
    output['joint_accuracy'] = float(np.mean(np.all(prediction[:, :2] >= .5, axis=1)
                                           == np.all(targets == 1, axis=1)))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--development', type=Path, required=True)
    parser.add_argument('--exclude', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    exclusions = set()
    for manifest in [args.development, args.exclude]:
        for row in json.loads(manifest.read_text())['examples']:
            exclusions.add(identity(json.loads((Path(row['execution']).parent.parent / 'summary.json').read_text())))
    arrays, labels, evidence, seen = [], [], [], set()
    summaries = sorted(args.source.glob('**/task3_*/summary.json'))
    for summary_path in summaries:
        summary = json.loads(summary_path.read_text())
        if summary.get('status') != 'complete' or identity(summary) in exclusions:
            continue
        for execution in sorted(summary_path.parent.glob('query_*/execution.json')):
            row = json.loads(execution.read_text())
            if 'endpoint' not in row or not execution.with_suffix('.npz').exists():
                continue
            goals = {p['predicate']: p for p in row['endpoint']['predicates']}
            if not {'in', 'close'} <= goals.keys():
                continue
            qpos = float(goals['close']['arguments'][0]['joints']['qpos'][0][0])
            with np.load(execution.with_suffix('.npz')) as data:
                primary, wrist = data['endpoint_primary'], data['endpoint_wrist']
            pixel_hash = hashlib.sha256(primary.tobytes() + wrist.tobytes()).hexdigest()
            if pixel_hash in seen:
                continue
            seen.add(pixel_hash)
            # The scorer sees only RGB; simulator labels are historical training targets.
            target = [float(goals['in']['value']), float(goals['close']['value']), float(np.clip(1 + qpos / .16, 0, 1))]
            for blur in [0., 1.2]:
                arrays.append(image_features(primary, wrist, blur)); labels.append(target)
            evidence.append({'path': str(execution.resolve()), 'pixel_sha256': pixel_hash,
                             'label_sha256': hashlib.sha256(execution.read_bytes()).hexdigest(),
                             'identity': list(identity(summary))})
    x, y = np.asarray(arrays), np.asarray(labels)
    if len(x) < 100 or not np.any(y[:, 1] == 1):
        raise ValueError('insufficient historical training examples')
    mean, scale = x.mean(0), np.maximum(x.std(0), .05)
    x = np.c_[(x - mean) / scale, np.ones(len(x))]
    dev_x, dev_y = validation_arrays(args.development)
    dev_x = np.c_[(dev_x - mean) / scale, np.ones(len(dev_x))]
    results = []
    for regularization in [10., 100., 1000.]:
        weights = []
        for column in range(3):
            balance_target = y[:, min(column, 1)]
            frequency = balance_target.mean()
            importance = np.where(balance_target == 1, .5 / frequency, .5 / (1-frequency))
            lhs = x.T @ (x * importance[:, None])
            penalty = np.eye(x.shape[1]) * regularization; penalty[-1, -1] = 0
            rhs = x.T @ (y[:, column] * importance)
            weights.append(np.linalg.solve(lhs + penalty, rhs))
        weights = np.stack(weights, axis=1)
        result = {'regularization': regularization, 'metrics': metrics(dev_x @ weights, dev_y)}
        np.savez_compressed(args.output / f'critic_lambda{int(regularization)}.npz', mean=mean, scale=scale, weights=weights)
        results.append(result); print(json.dumps(result), flush=True)
    report = {'scope': 'Historical-image supervised goal probes. Development and held-out validation episode identities excluded from training.',
              'training_images': len(evidence), 'training_rows_with_blur': len(x), 'evidence': evidence,
              'development_results': results, 'heldout_labels_used_for_model_selection': False}
    (args.output / 'training_report.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
