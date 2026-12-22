"""Provider statistics of the KuaiRec small matrix (reviewer comment 9).

Reads the cache written by `python -m stability.experiment prepare` and writes
    results/kuairec/stability/provider_stats.json
    paper/tables/tab_provider_stats.tex
Every number comes from the data; nothing is typed by hand.

Run:  python -m stability.provider_stats
"""
import json
import os

import numpy as np

from .paths import CACHE, DATASET, OUT

OUT_JSON = os.path.join(OUT, "provider_stats.json")
# KuaiRec: the paper's table. Any other dataset is staged outside paper/ until the paper is updated.
OUT_TEX = (os.path.join("paper", "tables", "tab_provider_stats.tex") if DATASET == "kuairec"
           else os.path.join("paper_pending", "tables", f"tab_provider_stats_{DATASET}.tex"))
STRATEGIC_FRACTION = 0.3   # rho in configs/stability.yaml


def _gini(x):
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return float("nan")
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def compute(d):
    owner, r = d["owner"], d["r"]
    eligible = d["eligible"].astype(bool)
    proxy = d["proxy_clickbait"]
    n_prov = len(d["provider_ids"])
    counts = np.bincount(owner, minlength=n_prov)
    # Mean true quality of each provider's videos (over all users) and mean short-play share.
    if "cand" in d:      # slate data: average over the users who can be shown the video
        vid_quality = (r * d["cand"]).sum(axis=0) / np.maximum(d["cand"].sum(axis=0), 1)
    else:
        vid_quality = r.mean(axis=0)
    q_sum = np.bincount(owner, weights=vid_quality, minlength=n_prov)
    p_sum = np.bincount(owner, weights=proxy, minlength=n_prov)
    prov_quality = q_sum / np.maximum(counts, 1)
    prov_short = p_sum / np.maximum(counts, 1)

    def desc(a):
        return {"mean": float(np.mean(a)), "sd": float(np.std(a)), "median": float(np.median(a)),
                "min": float(np.min(a)), "max": float(np.max(a))}

    return {
        "n_users": int(r.shape[0]),
        "n_videos": int(r.shape[1]),
        "n_providers": int(n_prov),
        "n_eligible": int(eligible.sum()),
        "n_strategic_per_seed": int(round(STRATEGIC_FRACTION * eligible.sum())),
        "single_video_providers": int((counts == 1).sum()),
        "videos_per_provider": desc(counts),
        "videos_per_eligible_provider": desc(counts[eligible]),
        "video_share_of_eligible": float(counts[eligible].sum() / counts.sum()),
        "gini_videos_per_provider": _gini(counts),
        "quality_per_provider_all": desc(prov_quality),
        "quality_per_provider_eligible": desc(prov_quality[eligible]),
        "short_play_share_all": desc(prov_short),
        "short_play_share_eligible": desc(prov_short[eligible]),
    }


def _row(label, a, b, fmt):
    return f"{label} & {fmt.format(a)} & {fmt.format(b)} \\\\"


def write_table(s, path=OUT_TEX):
    va, ve = s["videos_per_provider"], s["videos_per_eligible_provider"]
    qa, qe = s["quality_per_provider_all"], s["quality_per_provider_eligible"]
    sa, se = s["short_play_share_all"], s["short_play_share_eligible"]
    lines = [
        "\\begin{tabular}{lrr}", "\\toprule",
        "Statistic & All providers & Eligible ($\\geq 3$ videos) \\\\", "\\midrule",
        f"Number of providers & {s['n_providers']:,} & {s['n_eligible']:,} \\\\".replace(",", "{,}"),
        _row("Videos per provider, mean", va["mean"], ve["mean"], "{:.2f}"),
        _row("Videos per provider, median", va["median"], ve["median"], "{:.0f}"),
        _row("Videos per provider, max", va["max"], ve["max"], "{:.0f}"),
        _row("Mean true quality of videos, mean", qa["mean"], qe["mean"], "{:.3f}"),
        _row("Mean true quality of videos, sd", qa["sd"], qe["sd"], "{:.3f}"),
        _row("Short-play share, mean", sa["mean"], se["mean"], "{:.3f}"),
        "\\bottomrule", "\\end{tabular}",
    ]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def main():
    if not os.path.exists(CACHE):
        raise SystemExit(f"{CACHE} not found. Run `python -m stability.experiment prepare` first.")
    d = np.load(CACHE, allow_pickle=True)
    s = compute({k: d[k] for k in d.files})
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(s, fh, indent=2)
    write_table(s)
    print(json.dumps(s, indent=2))
    print(f"wrote {OUT_JSON} and {OUT_TEX}")


if __name__ == "__main__":
    main()
