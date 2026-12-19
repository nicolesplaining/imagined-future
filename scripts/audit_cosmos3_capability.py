#!/usr/bin/env python3
"""Audit saved prospective Cosmos 3 inference and execution records."""
import argparse
import json
from pathlib import Path

from imagined_future.cosmos3_capability_audit import audit_campaign


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    report = audit_campaign(args.root)
    path = args.root / 'integrity_audit.json'
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)
    print(json.dumps({'passed': report['passed'], 'states': len(report['states'])}))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
