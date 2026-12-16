"""Run KS selection (and all baselines) against a saved Pareto-front file.

    python -m ks_selection \
        --front results/ml-100k/predictions/omnibar_pareto_fronts.json \
        --config configs/ks_selection.yaml \
        --out results/ml-100k/ks_selection

The front file is either a list of solution records (one front) or a dict
mapping a front id (e.g. a user index) to such a list, which is what main.py
writes. Nothing is re-run: the GA is never touched.

Writes to --out:
    ks_selection_report.json   full per-front result (selections, top-k, nadir/ideal,
                               comparison, warnings, Nash-vs-KS probe)
    comparison_table.csv       one row per (front, method)
    summary.txt                aggregate over all fronts
    front_<id>.png             plots for the fronts named by --plot
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter, defaultdict

import numpy as np

from .config import SelectionConfig
from .core import METHOD_LABELS, InfeasibleFrontError, select_from_records


def _load_fronts(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return {"front": data}
    if isinstance(data, dict):
        return {str(k): v for k, v in data.items()}
    raise ValueError(f"{path}: expected a list of records or a dict of lists")


def _fmt_table(result, cfg) -> str:
    names = cfg.names
    head = (["method", "pos"] + [f"{n}" for n in names] + [f"n_{n}" for n in names]
            + ["min_n", "spread", "KS rank"])
    rows = []
    for row in result.comparison:
        rows.append([row["method"], str(row["position"])]
                    + [f"{row['raw'][n]:.4f}" for n in names]
                    + [f"{row['normalized_strict'][n]:.3f}" for n in names]
                    + [f"{row['min_normalized']:.3f}", f"{row['spread']:.3f}",
                       str(row["ks_strict_rank"])])
    widths = [max(len(r[i]) for r in [head] + rows) for i in range(len(head))]
    line = lambda r: "  ".join(c.ljust(w) if i == 0 else c.rjust(w)
                               for i, (c, w) in enumerate(zip(r, widths)))
    return "\n".join([line(head), line(["-" * w for w in widths])] + [line(r) for r in rows])


def _summary(results: dict, errors: dict, cfg) -> str:
    ok = {k: r for k, r in results.items() if r.status == "ok"}
    out = [f"fronts: {len(results) + len(errors)} total, {len(ok)} selected, "
           f"{sum(r.status == 'too_small' for r in results.values())} too small, "
           f"{len(errors)} infeasible", ""]
    if not ok:
        return "\n".join(out)

    disagree = [k for k, r in ok.items() if not r.strict_robust_agree]
    out.append(f"strict vs robust KS disagree on {len(disagree)}/{len(ok)} fronts"
               + (f": {disagree[:20]}{' ...' if len(disagree) > 20 else ''}" if disagree else ""))
    out.append("")

    agg = defaultdict(lambda: defaultdict(list))
    for r in ok.values():
        for row in r.comparison:
            a = agg[row["key"]]
            a["same"].append(row["same_as_ks_strict"])
            a["min_n"].append(row["min_normalized"])
            a["spread"].append(row["spread"])
            a["rank"].append(row["ks_strict_rank"])
            for n in cfg.names:
                a[n].append(row["raw"][n])
    names = cfg.names
    head = ["method", "=KS strict", "mean min_n", "mean spread", "median KS rank"] + \
        [f"mean {n}" for n in names]
    rows = [[METHOD_LABELS[m], f"{np.mean(a['same']):.0%}", f"{np.mean(a['min_n']):.3f}",
             f"{np.mean(a['spread']):.3f}", f"{np.median(a['rank']):.0f}"]
            + [f"{np.mean(a[n]):.4f}" for n in names]
            for m, a in agg.items()]
    widths = [max(len(r[i]) for r in [head] + rows) for i in range(len(head))]
    line = lambda r: "  ".join(c.ljust(w) if i == 0 else c.rjust(w)
                               for i, (c, w) in enumerate(zip(r, widths)))
    out += ["Per-method, averaged over fronts (normalised values use each front's strict nadir/ideal):",
            line(head), line(["-" * w for w in widths])] + [line(r) for r in rows] + [""]

    trials = [t for r in ok.values() for t in r.nash_vs_ks.get("iia_trials", []) if "skipped" not in t]
    if trials:
        ks_moved = sum(t["ks_changed"] for t in trials)
        nash_moved = sum(t["nash_changed"] for t in trials)
        fronts_moved = sum(any(t.get("ks_changed") for t in r.nash_vs_ks["iia_trials"])
                           for r in ok.values())
        out += ["Nash vs KS - IIA probe (remove the unchosen solution that defines one party's",
                "ideal, keep the nadir fixed, re-select):",
                f"  KS changed its pick in {ks_moved}/{len(trials)} trials "
                f"({fronts_moved}/{len(ok)} fronts); Nash changed in {nash_moved}/{len(trials)}.",
                f"  Nash and KS pick the same solution on "
                f"{sum(r.nash_vs_ks['same_pick'] for r in ok.values())}/{len(ok)} fronts.", ""]

    counts = Counter(w["code"] for r in results.values() for w in r.warnings)
    if counts:
        out.append("warnings: " + ", ".join(f"{c} x{n}" for c, n in sorted(counts.items())))
    return "\n".join(out)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m ks_selection", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--front", required=True, help="saved Pareto-front JSON")
    ap.add_argument("--config", default="configs/ks_selection.yaml")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--only", nargs="*", help="process only these front ids")
    ap.add_argument("--plot", nargs="*", default=None,
                    help="front ids to plot (default: the first front; pass none to skip)")
    args = ap.parse_args(argv)

    cfg = SelectionConfig.from_yaml(args.config)
    fronts = _load_fronts(args.front)
    if args.only:
        fronts = {k: fronts[k] for k in args.only}
    os.makedirs(args.out, exist_ok=True)

    results, errors, report = {}, {}, {}
    for fid, records in fronts.items():
        try:
            r = select_from_records(records, cfg)
        except InfeasibleFrontError as e:
            errors[fid] = {"status": "infeasible", "error": str(e), "report": e.report}
            report[fid] = errors[fid]
            continue
        results[fid] = r
        report[fid] = r.to_dict()

    with open(os.path.join(args.out, "ks_selection_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    with open(os.path.join(args.out, "comparison_table.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["front", "method", "position", "id"]
                   + [f"raw_{n}" for n in cfg.names] + [f"norm_{n}" for n in cfg.names]
                   + ["min_normalized", "spread", "ks_strict_rank", "same_as_ks_strict"])
        for fid, r in results.items():
            for row in r.comparison:
                w.writerow([fid, row["method"], row["position"], row["id"]]
                           + [row["raw"][n] for n in cfg.names]
                           + [row["normalized_strict"][n] for n in cfg.names]
                           + [row["min_normalized"], row["spread"], row["ks_strict_rank"],
                              row["same_as_ks_strict"]])

    summary = _summary(results, errors, cfg)
    with open(os.path.join(args.out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(summary + "\n")

    to_plot = [next(iter(results))] if args.plot is None and results else (args.plot or [])
    for fid in to_plot:
        r = results.get(fid)
        if r is None or r.status != "ok":
            print(f"[ks_selection] skip plot for front {fid}: no selection")
            continue
        from .plotting import plot_selection
        plot_selection(r, os.path.join(args.out, f"front_{fid}.png"), title=f"Front {fid}")

    if len(results) == 1 and not errors:
        (fid, r), = results.items()
        print(f"Front {fid}\n{_fmt_table(r, cfg)}\n")
        for wmsg in r.warnings:
            print(f"  warning [{wmsg['code']}]: {wmsg['message']}")
    else:
        print(summary)
    for fid, e in errors.items():
        print(f"[ks_selection] front {fid}: {e['error']}")
    print(f"\n[ks_selection] wrote {args.out}")


if __name__ == "__main__":
    main()
