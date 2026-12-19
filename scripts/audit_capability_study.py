#!/usr/bin/env python3
"""Audit saved ranking, candidate-pool, and execution records without using a GPU."""

import argparse
import json
from pathlib import Path

from imagined_future.capability_audit import audit_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--skip-pixels", action="store_true", help="Check integrity without decoding image arrays.")
    args = parser.parse_args()
    report = audit_run(args.run_dir, include_pixels=not args.skip_pixels)
    output = args.output or args.run_dir / "integrity_audit.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "queries"}, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
