import argparse
import json
from pathlib import Path

import numpy as np

from adaplan.planner import grid_sizes
from simu.common import EXAMPLES, FIXED_RATIOS, MULTS, REFERENCE, RESULTS, SETTINGS, path
from simu.gaussian import dgp as gaussian
from simu.matched import dgp as matched
from simu.pch import dgp as pch

DESIGNS = {"matched": matched, "gaussian": gaussian, "pch": pch}
METHODS = ["adaptive", "bonferroni", "holm"] + [f"fixed_{r:.2f}" for r in FIXED_RATIOS]


def power(rows, p1):
    out = {}
    for method in METHODS:
        if method == "adaptive":
            tp, fp = np.array([(r["tp"], r["fp"]) for r in rows]).T
        else:
            tp, fp = np.array([r["comp"][method] for r in rows]).T
        se = float(tp.std(ddof=1) / p1 / np.sqrt(len(tp))) if len(tp) > 1 else None
        out[method] = dict(power=float(tp.mean() / p1), se=se, fwer=float((fp > 0).mean()))
    return out


def summarize(ex, s, output_dir=RESULTS):
    design = DESIGNS[ex]
    units = design.I[s] if ex == "matched" else design.I
    rho = grid_sizes(units) / units
    out = dict(units=units, reps={}, power_vs_c={})
    if ex == "matched":
        out["gamma"] = design.GAMMA
    else:
        out["depth"] = design.DEPTH[s]
    for c in MULTS:
        file = path(ex, s, c, output_dir)
        if not file.exists():
            continue
        rows = json.loads(file.read_text())
        key = f"{c:.2f}"
        out["reps"][key] = len(rows)
        out["power_vs_c"][key] = power(rows, design.P1)
        if c == 1.0:
            stops = np.array([row["k_stop"] for row in rows])
            conditional = np.mean([row["D_signal"] for row in rows], axis=0) / design.P1
            out.update(rho=rho.tolist(), P_mean=conditional.tolist(),
                       stop_counts=np.bincount(stops, minlength=len(rho)).tolist(),
                       stop_median=float(np.median(rho[stops])),
                       peak_rho=float(rho[conditional.argmax()]))
    return out


def check_reference(summary):
    reference = json.loads(REFERENCE.read_text())
    if set(summary) != set(reference):
        raise ValueError("all examples and settings are required")
    for name, ref in reference.items():
        cell = summary[name]
        for key in ("units", "depth", "gamma", "reps", "rho", "stop_counts", "stop_median", "peak_rho"):
            if cell.get(key) != ref.get(key):
                raise ValueError(f"{name} differs in {key}")
        if not np.allclose(cell["P_mean"], ref["P_mean"], rtol=0, atol=1e-12):
            raise ValueError(f"{name} differs in conditional power")
        for c, methods in ref["power_vs_c"].items():
            for method, data in methods.items():
                actual = cell["power_vs_c"][c][method]["power"]
                if not np.isclose(actual, data["power"], rtol=0, atol=1e-12):
                    raise ValueError(f"{name} c={c} differs in {method} power")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=RESULTS)
    parser.add_argument("--check-reference", action="store_true", help="verify the complete simulation grid")
    args = parser.parse_args()
    summary = {}
    for ex in EXAMPLES:
        for s in SETTINGS:
            data = summarize(ex, s, args.output_dir)
            if not data["reps"]:
                continue
            name = f"{ex}_{s}"
            summary[name] = data
            if "P_mean" in data:
                print(f"{name:11s}  n={data['reps']['1.00']:4d}  best split {data['peak_rho']:.0%}"
                      f"  median stop {data['stop_median']:.0%}")
    if not summary:
        parser.error("no simulations found, run a simulation or use python -m simu.figures --reference")
    file = args.output_dir / "summary.json"
    file.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print("Wrote", file)
    if args.check_reference:
        try:
            check_reference(summary)
        except ValueError as error:
            parser.error(str(error))
        print("All plotted values match the reference.")


if __name__ == "__main__":
    main()
