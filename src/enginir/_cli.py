"""``enginir validate METHOD`` and ``enginir run METHOD SCAN`` (method contract).

Exit codes: 0 when every limit is met (or none is set), 2 when one is not, 1 for an error.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from ._logging import enable_logging


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="enginir", description="Validate a method and run it on scans. Exit code 0: limits "
                                    "met, 2: a limit is not met, 1: error.")
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate", help="test the method's model on independent samples")
    validate.add_argument("method", help="the method file (.toml)")
    validate.add_argument("--report", metavar="HTML", help="write a report")
    validate.add_argument("--permutations", type=int, default=0, metavar="N",
                          help="add a permutation test with N permutations to the report")
    run = commands.add_parser("run", help="predict a scan and write a result file")
    run.add_argument("method", help="the method file (.toml)")
    run.add_argument("scan", help="the data file")
    run.add_argument("--output", metavar="H5", help="the result file (default: SCAN.result.h5)")
    run.add_argument("--camera", help="the camera, when the file does not say")
    run.add_argument("--report", metavar="HTML", help="write a report")
    for command in (validate, run):
        command.add_argument("--log", action="store_true", help="print the log to the terminal")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """The command line; returns the exit code."""
    args = _parser().parse_args(argv)
    if args.log:
        enable_logging()
    from ._method import NOT_MET, Method

    try:
        method = Method.load(args.method)
        print(f"{method.title} ({method.state})")
        if args.command == "validate":
            outcome = method.validate()
            if args.report:
                print(f"Report: {method.validation_report(outcome, args.report, permutations=args.permutations)}")
        else:
            outcome = method.run(args.scan, args.output, camera=args.camera)
            print(f"Result: {outcome.path}")
            if args.report:
                print(f"Report: {method.run_report(outcome, args.report)}")
    except (OSError, ValueError, KeyError) as exc:
        print(f"enginir: {exc}", file=sys.stderr)
        return 1
    for check in outcome.checks:
        value = "–" if check.value is None else f"{check.value:.4g} {check.unit}".strip()
        limit = "" if check.limit is None else f" (limit {check.limit:g})"
        verdict = {True: "ok", False: "NOT MET", None: "not checked"}[check.met]
        print(f"  {check.name}: {value}{limit}: {verdict}"
              + (f", {check.note}" if check.note else ""))
    print(outcome.status[:1].upper() + outcome.status[1:])
    return 2 if outcome.status == NOT_MET else 0


if __name__ == "__main__":
    raise SystemExit(main())
