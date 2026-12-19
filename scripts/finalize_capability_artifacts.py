#!/usr/bin/env python3
"""Mark stopped, unfinished rollout payloads for public preservation, not analysis."""

import argparse
import json
from pathlib import Path

from imagined_future.artifact_finalization import record_interrupted_episodes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--stop-evidence', type=Path, required=True)
    args = parser.parse_args()
    report = record_interrupted_episodes(args.source_root, args.stop_evidence)
    output = args.source_root / 'verification/artifact_finalization.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix('.partial')
    temporary.write_text(json.dumps(report, indent=2) + '\n')
    temporary.replace(output)
    print(json.dumps(report))


if __name__ == '__main__':
    main()
