"""Calibrate the cheating and detector parameters from KuaiRec (plan Section 7.4).

    python -m stability.calibrate

KuaiRec has no cheater labels, so each parameter is tied to a measurable proxy:

delta  Observed-score boost. Cheating makes the platform over-predict a provider's items. We use
       the largest systematic over-prediction the recommender actually makes today: the 95th
       percentile, over eligible providers, of mean(s_hat - r) across the provider's videos.
q      True-quality drop. The gap in mean true quality between the 10% most clickbait-like
       videos (highest share of short plays) and the rest.
a, f   Detector rates. A logistic regression on KuaiRec's per-video behavioural signals
       (short-play share, "reduce similar" rate, completion rate, log play count) predicts which
       providers are among the 10% most over-predicted. Video scores are averaged per provider;
       a and f are the true- and false-positive rates, from out-of-fold (5-fold) predictions, at
       the threshold that maximises a - f among thresholds with f <= MAX_F.

Note: the plan's recipe (compare the score gap of high-proxy videos with the rest) gives a
negative delta on KuaiRec, because the recommender is trained on watch ratio and so is not fooled
by short-play clickbait. That result is reported in calibration.json.

Writes configs/stability_calibrated.yaml and results/kuairec/stability/calibration.json.
"""
import json
import os

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict

CACHE = os.path.join("data", "kuairec", "prepared.npz")
BASE_CFG = os.path.join("configs", "stability.yaml")
OUT_CFG = os.path.join("configs", "stability_calibrated.yaml")
OUT_JSON = os.path.join("results", "kuairec", "stability", "calibration.json")
MAX_F = 0.2   # largest false-flag rate accepted for the detector's operating point


def signals(root, video_ids):
    cols = ["video_id", "play_cnt", "short_time_play_cnt", "reduce_similar_cnt", "complete_play_cnt", "report_cnt"]
    it = pd.read_csv(os.path.join(root, "item_daily_features.csv"), usecols=cols)
    it = it.groupby("video_id")[cols[1:]].sum().reindex(video_ids)
    if it.isna().any(axis=1).any():
        raise ValueError("some small-matrix videos have no daily features")
    play = np.maximum(it["play_cnt"].to_numpy(dtype=float), 1.0)
    return pd.DataFrame({
        "short_share": it["short_time_play_cnt"].to_numpy() / play,
        "reduce_rate": it["reduce_similar_cnt"].to_numpy() / play,
        "complete_rate": it["complete_play_cnt"].to_numpy() / play,
        "log_play": np.log1p(play),
        "report_rate": it["report_cnt"].to_numpy() / play,
    })


def provider_mean(values, owner, n):
    return np.bincount(owner, weights=values, minlength=n) / np.maximum(np.bincount(owner, minlength=n), 1)


def main():
    with open(BASE_CFG, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    d = np.load(CACHE, allow_pickle=True)
    s_hat, r, owner, eligible, video_ids = d["s_hat"], d["r"], d["owner"], d["eligible"], d["video_ids"]
    n_prov = int(owner.max()) + 1
    sd_s, sd_r = float(s_hat.std()), float(r.std())

    sig = signals(cfg["data"]["root"], video_ids)
    gap = s_hat.mean(axis=0) - r.mean(axis=0)              # per-video over-prediction
    quality = r.mean(axis=0)

    # delta: tail of systematic over-prediction, provider level (cheating boosts all of a provider's items)
    prov_gap = provider_mean(gap, owner, n_prov)
    delta = float(np.percentile(prov_gap[eligible], 95))

    # q: true-quality drop of clickbait-like videos
    clickbait = sig["short_share"].to_numpy() >= np.percentile(sig["short_share"], 90)
    q = float(quality[~clickbait].mean() - quality[clickbait].mean())

    # the plan's original recipe, for the record: score-gap difference of high-proxy videos
    plan_delta = float(gap[clickbait].mean() - gap[~clickbait].mean())

    # a, f: detector built from the behavioural signals
    feats = ["short_share", "reduce_rate", "complete_rate", "log_play"]
    X = sig[feats].to_numpy()
    X = (X - X.mean(0)) / X.std(0)
    y = (gap >= np.percentile(gap, 90)).astype(int)
    p = cross_val_predict(LogisticRegression(max_iter=1000), X, y,
                          cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    video_auc = float(roc_auc_score(y, p))
    prov_score = provider_mean(p, owner, n_prov)[eligible]
    prov_label = (prov_gap[eligible] >= np.percentile(prov_gap[eligible], 90)).astype(int)
    prov_auc = float(roc_auc_score(prov_label, prov_score))
    fpr, tpr, _ = roc_curve(prov_label, prov_score)
    # Operating point: best a - f among points that flag at most MAX_F of honest providers. The
    # unconstrained Youden point flags far too many honest providers to be a credible deployed
    # detector, so it is only recorded.
    youden = int(np.argmax(tpr - fpr))
    allowed = np.flatnonzero(fpr <= MAX_F)
    best = int(allowed[np.argmax(tpr[allowed] - fpr[allowed])])
    a, f = float(tpr[best]), float(fpr[best])

    record = {
        "delta": delta, "delta_sd_multiple": delta / sd_s,
        "q": q, "q_sd_multiple": q / sd_r,
        "catch_rate_a": a, "false_flag_rate_f": f, "a_minus_f": a - f,
        "default": {"delta": cfg["population"]["boost_sd_multiple"] * sd_s,
                    "q": cfg["population"]["quality_drop_sd_multiple"] * sd_r,
                    "a": cfg["population"]["catch_rate"], "f": cfg["population"]["false_flag_rate"]},
        "evidence": {
            "sd_s_hat": sd_s, "sd_r": sd_r,
            "video_gap_percentiles_50_90_95_99": np.percentile(gap, [50, 90, 95, 99]).tolist(),
            "eligible_provider_gap_percentiles_50_90_95": np.percentile(prov_gap[eligible], [50, 90, 95]).tolist(),
            "clickbait_videos_true_quality": float(quality[clickbait].mean()),
            "other_videos_true_quality": float(quality[~clickbait].mean()),
            "plan_recipe_delta": plan_delta,
            "corr_with_gap": {c: float(np.corrcoef(sig[c], gap)[0, 1]) for c in sig.columns},
            "detector_video_auc": video_auc,
            "detector_provider_auc": prov_auc,
            "detector_eligible_providers": int(eligible.sum()),
            "detector_positive_providers": int(prov_label.sum()),
            "detector_operating_point_rule": f"max a - f subject to f <= {MAX_F}",
            "detector_unconstrained_youden_point": {"a": float(tpr[youden]), "f": float(fpr[youden])},
        },
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as fjson:
        json.dump(record, fjson, indent=2)

    cal = dict(cfg)
    cal["population"] = dict(cfg["population"],
                             boost_sd_multiple=round(delta / sd_s, 4),
                             quality_drop_sd_multiple=round(q / sd_r, 4),
                             catch_rate=round(a, 4), false_flag_rate=round(f, 4))
    header = ("# Calibrated from KuaiRec by stability/calibrate.py (see results/kuairec/stability/calibration.json).\n"
              "# Only the population block differs from configs/stability.yaml.\n")
    with open(OUT_CFG, "w", encoding="utf-8") as fyaml:
        fyaml.write(header + yaml.safe_dump(cal, sort_keys=False))

    print(json.dumps({k: v for k, v in record.items() if k != "evidence"}, indent=2))
    print("evidence:", json.dumps(record["evidence"], indent=2))


if __name__ == "__main__":
    main()
