"""List-level metrics of one deployment round, shared by the replay and the re-ranker runs.

`compute` is the code that used to sit inside `extra_metrics.replay`, moved here unchanged
(the first block of keys), plus four multi-stakeholder metrics (the second block):

  provider_exposure_entropy   normalised entropy of provider exposure (1 = perfectly even)
  top10pct_provider_share     share of exposure going to the 10% most exposed providers
  user_ndcg_gini              consumer-side inequality: Gini of per-user true NDCG
  quality_exposure_corr       provider-side merit: Pearson correlation between a provider's
                              exposure and the mean true quality of its videos
"""
import numpy as np

from . import sim

SATISFIED = 0.5      # r >= 0.5  <=>  watch_ratio >= 1: the video was watched in full


def compute(world, lists, z, flags, r_true, E):
    theta = world.theta
    owners = world.owner[lists]                                   # (m, K) provider of each slot
    cheat_slot = (z[owners] == 1)                                 # slot filled by a cheater's item
    gains = np.take_along_axis(r_true, lists, axis=1)
    ideal = np.sort(np.partition(r_true, r_true.shape[1] - world.K, axis=1)[:, -world.K:], axis=1)[:, ::-1]
    user_ndcg = (gains * theta).sum(1) / np.maximum((ideal * theta).sum(1), 1e-12)

    honest = z == 0
    cheat_s = world.strategic & (z == 1)
    honest_s = world.strategic & honest
    hf, hu = honest & (flags == 1), honest & (flags == 0)
    out = {
        # share of position-weighted exposure captured by cheating providers
        "cheater_exposure_share": float((cheat_slot * theta).sum() / (theta.sum() * len(lists))),
        # share of users with at least one cheater item in their top-K
        "users_exposed_to_cheaters": float(cheat_slot.any(axis=1).mean()),
        # mean true quality of recommended items, and share that were watched in full
        "true_quality_at_k": float(gains.mean()),
        "satisfied_rate_at_k": float((gains >= SATISFIED).mean()),
        # user-side fairness: the worst-served 10% of users
        "p10_user_true_ndcg": float(np.percentile(user_ndcg, 10)),
        # mean normalised exposure of a cheating vs an honest strategic provider
        "cheater_mean_exposure": float(E[cheat_s].mean()) if cheat_s.any() else np.nan,
        "honest_strategic_mean_exposure": float(E[honest_s].mean()) if honest_s.any() else np.nan,
        # collateral damage: exposure of wrongly flagged honest providers relative to
        # unflagged honest providers (1 = no damage, 0 = wrongly flagged lose everything)
        "false_flag_exposure_ratio": float(E[hf].mean() / E[hu].mean())
        if hf.any() and hu.any() and E[hu].mean() > 0 else np.nan,
    }

    # --- multi-stakeholder metrics ------------------------------------------------------------
    N = world.n_providers
    p = E / E.sum() if E.sum() > 0 else np.full(N, 1.0 / N)
    nz = p[p > 0]
    out["provider_exposure_entropy"] = float(-(nz * np.log(nz)).sum() / np.log(N))
    top = max(1, int(round(0.1 * N)))
    out["top10pct_provider_share"] = float(np.sort(p)[::-1][:top].sum())
    out["user_ndcg_gini"] = sim.gini(user_ndcg)
    counts = np.bincount(world.owner, minlength=N)
    if world.cand is None:
        vid_q = r_true.mean(axis=0)
    else:       # mean over the users for whom the video is a candidate
        vid_q = (r_true * world.cand).sum(axis=0) / np.maximum(world.cand.sum(axis=0), 1)
    prov_q = np.bincount(world.owner, weights=vid_q, minlength=N) / np.maximum(counts, 1)
    if E.std() > 0 and prov_q.std() > 0:
        out["quality_exposure_corr"] = float(np.corrcoef(E, prov_q)[0, 1])
    else:
        out["quality_exposure_corr"] = np.nan
    return out
