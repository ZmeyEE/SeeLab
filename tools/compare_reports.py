"""Compare two SeeLab experiment records (experiment.json from a batch run, or a report exported from the window).

Usage:  python tools/compare_reports.py A.json B.json [--out diff.md]
Prints (or writes) what differs: parameter values, disabled nodes, nodes and wiring, software versions.
Typical use: two batch runs of the same flow with a tweaked parameter, then look at the metrics of each next to this list.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from seelab.core import report  # noqa: E402


def main(argv: list[str]) -> int:
    import argparse
    sys.stdout.reconfigure(encoding="utf-8")                          # Windows consoles default to a legacy code page that cannot show the report text
    ap = argparse.ArgumentParser(description="Compare two SeeLab experiment records")
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--out", help="write the Markdown to this file instead of printing it")
    args = ap.parse_args(argv)
    reps = []
    for p in (args.a, args.b):
        with open(p, encoding="utf-8") as f:
            reps.append(json.load(f))
    text = report.diff_to_markdown(report.diff_reports(*reps), os.path.basename(args.a), os.path.basename(args.b))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
