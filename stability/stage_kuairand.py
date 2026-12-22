"""Stage the second-dataset (KuaiRand) tables for the paper WITHOUT touching paper/.

    $env:STABILITY_DATASET = "kuairand"
    python -m stability.compare_all --config configs/stability_kuairand.yaml    # first
    python -m stability.stage_kuairand

Reads results/kuairand/stability/all_methods_*.csv and writes into paper_pending/tables/:
    tab_kr_main.tex, tab_kr_stakeholders.tex, tab_kr_significance.tex
(The provider statistics table is written by `python -m stability.provider_stats`.)
These are tables only. The prose for the second dataset is written after the numbers are seen.
"""
import os

import numpy as np
import pandas as pd

from . import make_paper_assets as mpa
from .paths import DATASET, OUT

ORDER = ["nsga2_stability", "nsga2_stability_objective", "nsga2_fixed_penalty", "nsga2_plain", "nsga3_plain",
         "moead_plain", "weighted_sum", "relevance_only", "cpfair", "cpfair_strong", "pmmf", "pmoea_ms", "oracle"]
PROPOSED = "nsga2_stability"
STAGE = os.path.join("paper_pending", "tables")


def main():
    if DATASET == "kuairec":
        raise SystemExit("Set STABILITY_DATASET=kuairand: this script must not overwrite the KuaiRec staging.")
    os.makedirs(STAGE, exist_ok=True)
    per = pd.read_csv(os.path.join(OUT, "all_methods_per_seed.csv")).drop(columns=["seed"])
    per = per.replace([np.inf, -np.inf], np.nan)
    sig = pd.read_csv(os.path.join(OUT, "all_methods_significance.csv"))

    mpa.table(per, [
        ("auc_true_ndcg", "AUC$_{\\text{TU}}\\uparrow$", "max", 3, True),
        ("late_true_ndcg", "Late NDCG$\\uparrow$", "max", 3, True),
        ("final_honest_share", "$x(T)\\uparrow$", "max", 3, True),
        ("honest_share_auc", "$\\bar x\\uparrow$", "max", 3, True),
        ("observed_minus_true", "Decep.\\ gap$\\downarrow$", "min", 3, True),
        ("cheater_exposure_share", "Cheater exp.\\ share$\\downarrow$", "min", 3, True),
        ("p10_user_true_ndcg", "P10 user NDCG$\\uparrow$", "max", 3, True),
    ], os.path.join(STAGE, "tab_kr_main.tex"), methods=ORDER)

    mpa.table(per, [
        ("mean_gini", "Exposure Gini$\\downarrow$", "min", 3, False),
        ("mean_coverage", "Coverage$\\uparrow$", "max", 3, False),
        ("provider_exposure_entropy", "Exposure entropy$\\uparrow$", "max", 3, False),
        ("top10pct_provider_share", "Top-10\\% share$\\downarrow$", "min", 3, False),
        ("user_ndcg_gini", "User NDCG Gini$\\downarrow$", "min", 3, False),
        ("quality_exposure_corr", "Quality--exposure corr.$\\uparrow$", "max", 3, False),
        ("mean_seconds_per_round", "s/round", None, 1, False),
    ], os.path.join(STAGE, "tab_kr_stakeholders.tex"), methods=ORDER)

    mpa.sig_table(sig, [("auc_true_ndcg", "AUC$_{\\text{TU}}$"), ("final_honest_share", "$x(T)$"),
                        ("cheater_exposure_share", "Cheater exp.\\ share"),
                        ("p10_user_true_ndcg", "P10 user NDCG"),
                        ("deception_gap_late", "Late decep.\\ gap")],
                  os.path.join(STAGE, "tab_kr_significance.tex"),
                  base=[m for m in ORDER if m not in (PROPOSED, "oracle")])
    print("staged:", sorted(f for f in os.listdir(STAGE) if f.startswith("tab_kr_")))


if __name__ == "__main__":
    main()
