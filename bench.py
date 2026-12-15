"""
Run the test bench: the same sets, the same settings, every time.

    python bench.py bench.json runs/today                       # just measure
    python bench.py bench.json runs/today --baseline runs/main  # compare, exit 1 if worse
    python bench.py bench.json runs/today --only polo bmw

See src/bench.py for the bench file format. Each run writes results.json, results.md
and pictures/ per set to its folder.
"""
import argparse
import sys

from src.bench import run


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bench", help="bench file (JSON)")
    ap.add_argument("out", help="folder for this run")
    ap.add_argument("--baseline", help="an earlier run's folder to compare with")
    ap.add_argument("--only", nargs="*", help="run only these sets")
    a = ap.parse_args(argv)
    last = [""]

    def pr(f, m):
        if m != last[0]:
            print(f"[{f * 100:5.1f}%] {m}", flush=True)
            last[0] = m

    r = run(a.bench, a.out, baseline=a.baseline, only=a.only, progress=pr)
    print(open(f"{a.out}/results.md").read())
    return 1 if r.worse else 0


if __name__ == "__main__":
    sys.exit(main())
