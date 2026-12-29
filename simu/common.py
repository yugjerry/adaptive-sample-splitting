import argparse
from contextlib import nullcontext
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"
REFERENCE = Path(__file__).with_name("reference.json")
DEFAULT_REPS = 1000
DEFAULT_WORKERS = 2
SETTINGS = "ABCD"
MULTS = (0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0)
FIXED_RATIOS = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.80)
EXAMPLES = ("matched", "gaussian", "pch")


def fixed_index(rho, r):
    return int(np.argmin(np.abs(rho - r)))


def counts(rej, is_signal):
    return int((rej & is_signal).sum()), int((rej & ~is_signal).sum())


def path(example, setting, mult, output_dir=RESULTS):
    return Path(output_dir) / example / f"{setting}_c{mult:.2f}.json"


def _call(args):
    fn, setting, mult, rep = args
    return dict(rep=rep, **fn(setting, mult, rep))


def run(example, one, settings, mults, reps=DEFAULT_REPS, workers=DEFAULT_WORKERS, output_dir=RESULTS):
    context = Pool(workers) if workers > 1 else nullcontext()
    with context as pool:
        for s in settings:
            for c in mults:
                file = path(example, s, c, output_dir)
                file.parent.mkdir(parents=True, exist_ok=True)
                done = json.loads(file.read_text()) if file.exists() else []
                have = {r["rep"] for r in done}
                todo = [(one, s, c, r) for r in range(reps) if r not in have]
                rows = pool.imap_unordered(_call, todo, chunksize=2) if pool else map(_call, todo)
                for i, row in enumerate(rows, start=1):
                    done.append(row)
                    if i % 50 == 0 or i == len(todo):
                        done.sort(key=lambda z: z["rep"])
                        tmp = file.with_suffix(".tmp")
                        tmp.write_text(json.dumps(done, allow_nan=False))
                        tmp.replace(file)
                print(f"{example} {s} c={c:.2f}: {len(done)} datasets -> {file}", flush=True)


def main(example, one):
    parser = argparse.ArgumentParser()
    parser.add_argument("--settings", default=SETTINGS, help="subset of ABCD")
    parser.add_argument("--mults", type=float, nargs="+", choices=MULTS, default=MULTS)
    parser.add_argument("--reps", type=int, default=DEFAULT_REPS,
                        help="replicates per setting and multiplier (default: %(default)s)")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                        help="number of worker processes (default: %(default)s)")
    parser.add_argument("--output-dir", type=Path, default=RESULTS)
    args = parser.parse_args()
    if not args.settings or set(args.settings) - set(SETTINGS):
        parser.error("--settings must be a subset of ABCD")
    if args.workers < 1 or args.reps < 1:
        parser.error("--workers and --reps must be positive")
    run(example, one, **vars(args))
