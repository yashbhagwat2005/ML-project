"""
main.py
=======
Single entry point for the entire study.

Running ``python main.py`` will, for EACH dataset (ML-100K and ML-1M):

  1. Load the dataset and build one canonical train/test split.
  2. Train the NCF model if no checkpoint exists yet (cached per dataset; reused
     on subsequent runs).
  3. Run the OMNI-BAR pipeline (PSNR-filtered NSGA-II over the DOPM / serendipity /
     CAPE fairness objectives).
  4. Run all 3 baselines (FairRec, FairRec+, CPFair) on the SAME split, each
     wrapping its paper's official implementation. All three are two-sided
     fairness re-rankers and are handed the SAME NCF scores OMNI-BAR re-ranks, so
     the only difference from OMNI-BAR is the re-ranking strategy.
  5. Evaluate every model on ALL THREE stakeholders from the paper's
     multi-stakeholder framing (Section 5 / 5.6.4):
        - Consumer (users)  : Precision, Recall, F1, MAP, NDCG, Novelty,
                              Serendipity, Genre Entropy, ILD, Diversity,
                              Explainability
        - Producer (items)  : DOPM, Provider Reach, Catalog/Long-tail Coverage,
                              Mean Provider Exposure, Provider Gini,
                              Provider Exposure Error (Eq. 12)
        - System (platform) : Fairness (Eq. 7), Exposure Gini, JS Divergence,
                              Genre Coverage, System Utility
     then emit the comparison tables, the 13 comparison figures, a long-format
     CSV of every metric, and paired significance tests of each baseline
     against OMNI-BAR.

Results are written into a per-dataset folder:

    results/ml-100k/{tables, figures, predictions}/
    results/ml-1m/{tables, figures, predictions}/

Useful environment variables
-----------------------------
    DATASETS=ml-100k,ml-1m     which datasets to run (default: both)
    EVAL_USER_LIMIT=200        cap the number of evaluation users (speed)
    OMNIBAR_POP_SIZE / OMNIBAR_GENERATIONS / OMNIBAR_VARIATIONS ...  (OMNI-BAR pipeline)
"""

import json
import os


import time

import numpy as np
import torch
from sklearn.model_selection import train_test_split

from data_loader import MovieLensData
from dataset_linker import DatasetLinker
from dopm import DOPMRecommender
from fairness import CAPEFairness
from genetic_algorithm import run_nsga2_optimization
from ncf_inference import get_pure_signal, load_trained_model
from ncf_trainer import model_path as ncf_model_path, train_ncf
from psnr_filter import filter_by_psnr_sweetspot
from serendipity import SerendipityModel
from weighted_roulette import generate_weighted_roulette_lists

from compare_models import run_full_comparison

def _env(name: str, default: str) -> str:
    """Read OMNIBAR_<name>, falling back to the legacy MSRS_<name>.

    The model was renamed from MSRS to OMNI-BAR. Run scripts and shell history
    predating the rename still export MSRS_*, so both spellings are honoured
    and OMNIBAR_* wins when both are set.
    """
    return os.environ.get(f"OMNIBAR_{name}", os.environ.get(f"MSRS_{name}", default))

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")

SEED = 42
N_MAX_REC = 30
N_CANDIDATE_POOL = int(_env("CANDIDATE_POOL", "200"))

OMNIBAR_VARIATIONS = int(_env("VARIATIONS", "1000"))
OMNIBAR_ROULETTE_POOL_SIZE = int(_env("ROULETTE_POOL_SIZE", "50"))
OMNIBAR_POP_SIZE = int(_env("POP_SIZE", "50"))
OMNIBAR_GENERATIONS = int(_env("GENERATIONS", "200"))

# Number of evaluation users whose full NSGA-II Pareto front (DOPM / Serendipity
# per non-dominated solution) is retained for the Pareto plot.
OMNIBAR_PARETO_SAMPLE = int(_env("PARETO_SAMPLE", "100"))

# Kalai-Smorodinsky selection (ks_selection/). When on, each user's Pareto front is
# ALSO read by the KS bargaining selector and its list is evaluated as a separate
# model, "OMNI-BAR (KS)", next to "OMNI-BAR" (the existing closest-to-ideal
# heuristic). Both come from the same NSGA-II run: only the selector differs.
OMNIBAR_KS_SELECTION = _env("KS_SELECTION", "1") == "1"
OMNIBAR_KS_CONFIG = _env("KS_CONFIG", os.path.join(BASE_DIR, "configs", "ks_selection.yaml"))
# CAPE is stateful across users: the list committed for one user shifts the
# fairness objective of every later user, so only ONE selector's pick can be
# committed. "existing" (default) keeps the search identical to runs without KS;
# "ks" lets the KS pick drive CAPE instead.
OMNIBAR_CAPE_DRIVER = _env("CAPE_DRIVER", "existing") if OMNIBAR_KS_SELECTION else "existing"
if OMNIBAR_CAPE_DRIVER not in ("existing", "ks"):
    raise ValueError(f"OMNIBAR_CAPE_DRIVER must be 'existing' or 'ks', got {OMNIBAR_CAPE_DRIVER!r}")

# CAPE fairness objective (fairness.py). Defaults from the CAPE report, S5.14.
CAPE_BETA = float(os.environ.get("CAPE_BETA", "0.0"))      # 0 = equality, 1 = demand-proportional
CAPE_GAMMA = float(os.environ.get("CAPE_GAMMA", "1.5"))    # relief decay past target
CAPE_ETA = float(os.environ.get("CAPE_ETA", "0.5"))        # 0 = catalogue anchor, 1 = user history
CAPE_DELTA = float(os.environ.get("CAPE_DELTA", "0.25"))   # activation width
CAPE_LAMBDAS = tuple(
    float(x) for x in os.environ.get("CAPE_LAMBDAS", "0.5,0.3,0.2").split(",")
)  # (equity, calibration, activation)

DATASETS = [d.strip() for d in os.environ.get("DATASETS", "ml-100k,ml-1m").split(",") if d.strip()]

# Per-dataset hold-out fraction (paper: 80/20 for 100K, 75/25 for 1M)
TEST_FRAC = {"ml-100k": 0.2, "ml-1m": 0.25}


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def dataset_out_dir(dataset):
    return os.path.join(RESULTS_DIR, dataset)


def predictions_dir(dataset):
    return os.path.join(dataset_out_dir(dataset), "predictions")


def save_json(path, payload):
    def convert(value):
        if isinstance(value, dict):
            return {str(key): convert(val) for key, val in value.items()}
        if isinstance(value, (list, tuple)):
            return [convert(item) for item in value]
        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (np.floating,)):
            return float(value)
        return value

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(convert(payload), handle, indent=2)


def generate_full_r_hat(model, n_users, n_items, batch_size=65536):
    """Generate the shared NCF score matrix once, without retraining."""
    total_pairs = n_users * n_items
    scores = np.empty(total_pairs, dtype=np.float32)

    with torch.no_grad():
        for start in range(0, total_pairs, batch_size):
            end = min(start + batch_size, total_pairs)
            flat_idx = torch.arange(start, end, dtype=torch.long)
            users = flat_idx // n_items
            items = flat_idx % n_items
            batch_scores = model(users, items).detach().cpu().numpy()
            scores[start:end] = batch_scores.astype(np.float32)

    return scores.reshape(n_users, n_items)


# ---------------------------------------------------------------------------
# Canonical train/test split (shared by OMNI-BAR and the comparison framework)
# ---------------------------------------------------------------------------

def build_canonical_split(data, test_frac):
    """
    Build ONE split used by every model so the comparison is fair.

    Side effects:
      - data.user_history is overwritten with TRAIN-only history (idx-space),
        which keeps held-out relevant items eligible for recommendation.
      - data.set_canonical_split() rebuilds the NCF train/val tensors from the
        train positives only (no leakage of held-out items into NCF training).

    Returns a dict with both idx-space (for OMNI-BAR) and id-space (for baselines)
    views of the split.
    """
    ratings_df = data.ratings_df

    train_df, holdout_df = train_test_split(
        ratings_df, test_size=test_frac, random_state=SEED
    )

    # Train-only history (idx-space)
    train_history = (
        train_df.groupby("user_idx")["item_idx"]
        .apply(lambda values: set(int(v) for v in values))
        .to_dict()
    )
    for user_idx in range(data.n_users):
        train_history.setdefault(user_idx, set())
    data.user_history = train_history

    # Ground truth = held-out items rated >= 4 (idx-space)
    relevant_holdout = holdout_df[holdout_df["rating"] >= 4]
    ground_truth = (
        relevant_holdout.groupby("user_idx")["item_idx"]
        .apply(lambda values: set(int(v) for v in values))
        .to_dict()
    )
    for user_idx in range(data.n_users):
        ground_truth.setdefault(user_idx, set())

    eval_users = [u for u in range(data.n_users) if ground_truth[u]]
    limit = os.environ.get("EVAL_USER_LIMIT")
    if limit:
        eval_users = eval_users[: max(0, int(limit))]

    # Rebuild NCF train/val from train positives only
    data.set_canonical_split(train_df[["user_idx", "item_idx", "rating"]])

    # ---- id-space views for the comparison framework ----
    train_df_id = train_df[["user_id", "item_id", "rating", "timestamp"]].copy()

    eval_user_set = set(eval_users)
    ground_truth_id = {
        data.idx2user[u]: {data.idx2item[i] for i in ground_truth[u]}
        for u in eval_users
    }
    train_history_id = {
        data.idx2user[u]: [data.idx2item[i] for i in hist]
        for u, hist in train_history.items()
    }

    return {
        "train_df_id": train_df_id,
        "ground_truth_id": ground_truth_id,
        "train_history_id": train_history_id,
        "ground_truth_idx": ground_truth,
        "eval_users_idx": eval_users,
    }


# ---------------------------------------------------------------------------
# OMNI-BAR support models
# ---------------------------------------------------------------------------

def initialize_shared_models(data, linker):
    """Initialize the OMNI-BAR stakeholder models once for a dataset."""
    print("\n=== Initializing shared stakeholder models ===")
    movie_genres = {
        item_idx: data.items_df.loc[data.idx2item[item_idx], "genres"].split("|")
        for item_idx in range(data.n_items)
    }

    dopm_model = DOPMRecommender()
    dopm_model.fit(data.user_history, movie_genres)

    serendipity_model = SerendipityModel(data=data, linker=linker)

    # CAPE is fitted later (in run_msrs_pipeline) because it needs every user's
    # candidate pool to compute addressable demand d(i).
    fairness_model = CAPEFairness(
        beta=CAPE_BETA, gamma=CAPE_GAMMA, eta=CAPE_ETA,
        delta=CAPE_DELTA, lambdas=CAPE_LAMBDAS,
    )

    return dopm_model, serendipity_model, fairness_model


def ensure_recommendation_length(rec_list, fallback_pool, n=N_MAX_REC):
    """Deduplicate and fill short recommendation lists from a fallback pool."""
    seen = set()
    cleaned = []
    for item_idx in rec_list:
        item_idx = int(item_idx)
        if item_idx not in seen:
            cleaned.append(item_idx)
            seen.add(item_idx)
        if len(cleaned) >= n:
            return cleaned

    for item_idx in fallback_pool:
        item_idx = int(item_idx)
        if item_idx not in seen:
            cleaned.append(item_idx)
            seen.add(item_idx)
        if len(cleaned) >= n:
            break
    return cleaned


def run_msrs_pipeline(data, R_hat, eval_users, dopm_model, serendipity_model, fairness_model):
    """Run the PSNR-filtered OMNI-BAR NSGA-II pipeline for the evaluation users (idx-space).

    Returns (omnibar_recs, ks_recs, pareto_fronts, psnr_stats, ks_stats). omnibar_recs
    are the existing heuristic's picks and ks_recs the Kalai-Smorodinsky picks from
    the same fronts (empty when OMNIBAR_KS_SELECTION=0). pareto_fronts holds the full set of
    non-dominated (DOPM, Serendipity, CAPE) solutions found for a sample of users
    (OMNIBAR_PARETO_SAMPLE), used to draw the Pareto front (pareto3d.py).

    CAPE is stateful across users: its exposure state is frozen while one user's
    NSGA-II runs and committed once that user's list is chosen (CAPE report,
    Stage 9). A pre-pass over every user's candidate pool is therefore required
    before the GA starts, to compute addressable demand d(i).
    """
    # ---- CAPE Phase 1: pre-compute every user's candidate pool, then fit ----
    # d(i) = how many users' pools contain item i, so this needs all pools up
    # front. Pools are cached and reused in the main loop (no double work).
    print("\n=== [CAPE] Pre-computing candidate pools for the fairness objective ===")
    pools, pool_scores = {}, {}
    for user_idx in eval_users:
        sig = get_pure_signal(R_hat[user_idx], data.user_history.get(user_idx, set()))
        pools[int(user_idx)] = sig["item_indices"][:N_CANDIDATE_POOL]
        pool_scores[int(user_idx)] = np.asarray(
            sig["scores"][:N_CANDIDATE_POOL], dtype=np.float64
        )
    movie_genres = {
        item_idx: data.items_df.loc[data.idx2item[item_idx], "genres"].split("|")
        for item_idx in range(data.n_items)
    }
    fairness_model.fit(
        pools=pools,
        item_genres=movie_genres,
        user_histories={u: data.user_history.get(u, set()) for u in eval_users},
        K=N_MAX_REC,
    )
    print(f"[CAPE] reachable items: {len(fairness_model.reachable)} / {data.n_items}"
          f"   budget B = {fairness_model.B:.0f}")

    print("\n=== [OMNI-BAR] Running PSNR-filtered NSGA-II optimization per user ===")
    omnibar_recs = {}
    pareto_fronts = {}

    ks_config = None
    if OMNIBAR_KS_SELECTION:
        from ks_selection import SelectionConfig
        ks_config = SelectionConfig.from_yaml(OMNIBAR_KS_CONFIG)
        print(f"[OMNI-BAR/KS] KS selection on (config {OMNIBAR_KS_CONFIG}); "
              f"CAPE driven by the '{OMNIBAR_CAPE_DRIVER}' selector")
    ks_recs = {}
    ks_stats = {
        "cape_driver": OMNIBAR_CAPE_DRIVER,
        "users_selected": 0,            # users whose front both selectors read
        "same_as_existing": 0,          # KS picked the same solution as the heuristic
        "strict_robust_disagree": 0,    # KS strict vs robust disagreed (untrustworthy front)
        "fallback": {},                 # reason -> count; KS fell back to the heuristic's list
    }

    # Diagnostics only — records how much work the PSNR sweet-spot filter is
    # actually doing. Purely observational: nothing here feeds back into the
    # pipeline. Written to results/<dataset>/psnr_filter_stats.json.
    psnr_stats = {
        "users_filtered": 0,      # users that reached the PSNR stage
        "users_fallback": 0,      # users where every variant was rejected
        "variants_in": 0,         # roulette variants offered to the filter
        "variants_accepted": 0,   # variants that survived the filter
        "per_user_accept_rate": [],
    }

    for pos, user_idx in enumerate(eval_users, start=1):
        print(f"  OMNI-BAR user {user_idx} ({pos}/{len(eval_users)})", end="\r")
        candidate_pool = pools[int(user_idx)]
        candidate_scores = pool_scores[int(user_idx)]

        if len(candidate_pool) == 0:
            omnibar_recs[int(user_idx)] = []
            if ks_config is not None:
                ks_recs[int(user_idx)] = []
            continue

        rec_size = min(N_MAX_REC, len(candidate_pool))
        if len(candidate_pool) <= rec_size:
            omnibar_recs[int(user_idx)] = [int(item_idx) for item_idx in candidate_pool]
            if ks_config is not None:
                ks_recs[int(user_idx)] = list(omnibar_recs[int(user_idx)])
            continue

        movie_scores_dict = {
            int(item_idx): float(score)
            for item_idx, score in zip(candidate_pool, candidate_scores)
        }

        roulette_lists = generate_weighted_roulette_lists(
            pure_signal_scores=candidate_scores.reshape(1, -1),
            user_watch_matrix=np.zeros((1, len(candidate_pool)), dtype=np.int8),
            users=[int(user_idx)],
            movies=candidate_pool,
            N=rec_size,
            variations=OMNIBAR_VARIATIONS,
            pool_size=min(OMNIBAR_ROULETTE_POOL_SIZE, len(candidate_pool)),
        )

        original_ncf_list = candidate_pool[:rec_size]
        accepted_variants, _, _ = filter_by_psnr_sweetspot(
            original_list=original_ncf_list,
            variant_lists=roulette_lists.get(int(user_idx), []),
            movie_scores_dict=movie_scores_dict,
            lower_percentile=10,
            upper_percentile=90,
            max_val=1.0,
        )

        initial_variants = [
            ensure_recommendation_length(variant["list"], candidate_pool, rec_size)
            for variant in accepted_variants
            if variant.get("list")
        ]

        # --- diagnostics (observational only) ---
        n_offered = len(roulette_lists.get(int(user_idx), []))
        psnr_stats["users_filtered"] += 1
        psnr_stats["variants_in"] += n_offered
        psnr_stats["variants_accepted"] += len(initial_variants)
        if n_offered:
            psnr_stats["per_user_accept_rate"].append(len(initial_variants) / n_offered)
        if not initial_variants:
            psnr_stats["users_fallback"] += 1
        # --- end diagnostics ---

        if not initial_variants:
            initial_variants = [original_ncf_list]

        # CAPE Phase 2: freeze the exposure state and cache the pool's weights.
        fairness_model.begin_user(int(user_idx), candidate_pool)

        np.random.seed(SEED + int(user_idx))
        ga_out = run_nsga2_optimization(
            user_idx=int(user_idx),
            candidate_pool=candidate_pool,
            ncf_scores=R_hat[user_idx],
            dopm_recommender=dopm_model,
            serendipity_model=serendipity_model,
            fairness_model=fairness_model,
            user_history=list(data.user_history.get(user_idx, set())),
            initial_population_variants=initial_variants,
            N=rec_size,
            pop_size=OMNIBAR_POP_SIZE,
            n_generations=OMNIBAR_GENERATIONS,
            ks_config=ks_config,
        )
        best_list, pareto_metrics = ga_out[0], ga_out[1]
        omnibar_recs[int(user_idx)] = ensure_recommendation_length(
            best_list, candidate_pool, N_MAX_REC,
        )
        committed = omnibar_recs[int(user_idx)]
        if ks_config is not None:
            ks_info = ga_out[2]
            ks_recs[int(user_idx)] = ensure_recommendation_length(
                ks_info["list"], candidate_pool, N_MAX_REC,
            )
            if ks_info["fallback"]:
                reason = ks_info["fallback"]
                ks_stats["fallback"][reason] = ks_stats["fallback"].get(reason, 0) + 1
            else:
                ks_stats["users_selected"] += 1
                ks_stats["same_as_existing"] += int(ks_info["position"] == ks_info["existing_position"])
                ks_stats["strict_robust_disagree"] += int(not ks_info["strict_robust_agree"])
            if OMNIBAR_CAPE_DRIVER == "ks":
                committed = ks_recs[int(user_idx)]
        # CAPE Phase 4: commit this user's exposure and re-anneal rho.
        fairness_model.commit(int(user_idx), committed)
        if pareto_metrics and len(pareto_fronts) < OMNIBAR_PARETO_SAMPLE:
            pareto_fronts[int(user_idx)] = pareto_metrics

    print(f"\n[OMNI-BAR] Complete for {len(eval_users)} users.")

    # PSNR filter diagnostics — how much the sweet-spot filter actually did.
    filtered = psnr_stats["users_filtered"]
    if filtered:
        fallback = psnr_stats["users_fallback"]
        offered = psnr_stats["variants_in"]
        kept = psnr_stats["variants_accepted"]
        rates = psnr_stats["per_user_accept_rate"]
        psnr_stats["overall_accept_rate"] = (kept / offered) if offered else 0.0
        psnr_stats["mean_per_user_accept_rate"] = float(np.mean(rates)) if rates else 0.0
        psnr_stats["fallback_rate"] = fallback / filtered

        print(f"[OMNI-BAR/PSNR] users reaching filter : {filtered}")
        print(f"[OMNI-BAR/PSNR] variants offered      : {offered:,}")
        print(f"[OMNI-BAR/PSNR] variants accepted     : {kept:,} "
              f"({psnr_stats['overall_accept_rate']:.1%})")
        print(f"[OMNI-BAR/PSNR] mean per-user accept  : {psnr_stats['mean_per_user_accept_rate']:.1%}")
        print(f"[OMNI-BAR/PSNR] users falling back to plain NCF top-N : "
              f"{fallback} ({psnr_stats['fallback_rate']:.1%})")
        if fallback == filtered:
            print("[OMNI-BAR/PSNR] WARNING: every user fell back — the PSNR filter "
                  "contributed nothing to this run.")

    if ks_config is not None:
        n_sel = ks_stats["users_selected"]
        print(f"[OMNI-BAR/KS] users selected by KS         : {n_sel}")
        if n_sel:
            print(f"[OMNI-BAR/KS] same pick as the heuristic   : {ks_stats['same_as_existing']} "
                  f"({ks_stats['same_as_existing'] / n_sel:.1%})")
            print(f"[OMNI-BAR/KS] strict/robust KS disagree    : {ks_stats['strict_robust_disagree']} "
                  f"({ks_stats['strict_robust_disagree'] / n_sel:.1%})")
        if ks_stats["fallback"]:
            print(f"[OMNI-BAR/KS] fell back to heuristic's list: {ks_stats['fallback']}")

    return omnibar_recs, ks_recs, pareto_fronts, psnr_stats, ks_stats


def get_or_run_msrs(data, R_hat, eval_users, dopm_model, serendipity_model,
                    fairness_model, dataset):
    """Load cached OMNI-BAR predictions (+ KS picks, Pareto fronts), or run and cache them.

    Returns (omnibar_recs, ks_recs, pareto_fronts); ks_recs is {} when KS is off.
    The cache is reused only if it was produced with the same CAPE driver and
    (when KS is on) contains the KS picks; otherwise the pipeline is re-run.
    """
    pred_path = os.path.join(predictions_dir(dataset), "omnibar_recommendations.json")
    ks_path = os.path.join(predictions_dir(dataset), "omnibar_ks_recommendations.json")
    meta_path = os.path.join(predictions_dir(dataset), "omnibar_selection_meta.json")
    pareto_path = os.path.join(predictions_dir(dataset), "omnibar_pareto_fronts.json")

    cache_ok = os.path.exists(pred_path)
    if cache_ok:
        cached_meta = {"cape_driver": "existing"}   # caches from before KS existed
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                cached_meta = json.load(f)
        if cached_meta.get("cape_driver") != OMNIBAR_CAPE_DRIVER:
            print(f"\n[OMNI-BAR] Cached predictions were made with CAPE driver "
                  f"'{cached_meta.get('cape_driver')}', this run wants '{OMNIBAR_CAPE_DRIVER}' "
                  f"-> re-running OMNI-BAR")
            cache_ok = False
        elif OMNIBAR_KS_SELECTION and not os.path.exists(ks_path):
            print(f"\n[OMNI-BAR] No cached KS picks at {ks_path} -> re-running OMNI-BAR "
                  f"(the Pareto fronts are needed to select from)")
            cache_ok = False

    if cache_ok:
        print(f"\n[OMNI-BAR] Loading existing predictions from {pred_path}")
        with open(pred_path, "r", encoding="utf-8") as f:
            omnibar_recs = {int(k): v for k, v in json.load(f).items()}
        ks_recs = {}
        if OMNIBAR_KS_SELECTION:
            with open(ks_path, "r", encoding="utf-8") as f:
                ks_recs = {int(k): v for k, v in json.load(f).items()}
        pareto_fronts = {}
        if os.path.exists(pareto_path):
            with open(pareto_path, "r", encoding="utf-8") as f:
                pareto_fronts = {int(k): v for k, v in json.load(f).items()}
        else:
            print(f"[OMNI-BAR] No cached Pareto fronts at {pareto_path} "
                  f"(re-run OMNI-BAR to backfill — Pareto plot will be skipped).")
        return omnibar_recs, ks_recs, pareto_fronts

    omnibar_recs, ks_recs, pareto_fronts, psnr_stats, ks_stats = run_msrs_pipeline(
        data, R_hat, eval_users, dopm_model, serendipity_model, fairness_model,
    )
    stats_path = os.path.join(dataset_out_dir(dataset), "psnr_filter_stats.json")
    save_json(stats_path, psnr_stats)
    print(f"[OMNI-BAR/PSNR] Saved filter diagnostics to {stats_path}")
    save_json(pred_path, omnibar_recs)
    print(f"[OMNI-BAR] Saved predictions to {pred_path}")
    save_json(meta_path, {"cape_driver": OMNIBAR_CAPE_DRIVER,
                          "ks_selection": OMNIBAR_KS_SELECTION})
    if ks_recs:
        save_json(ks_path, ks_recs)
        print(f"[OMNI-BAR/KS] Saved KS picks to {ks_path}")
        ks_stats_path = os.path.join(dataset_out_dir(dataset), "ks_selection_stats.json")
        save_json(ks_stats_path, ks_stats)
        print(f"[OMNI-BAR/KS] Saved selector diagnostics to {ks_stats_path}")
    if pareto_fronts:
        save_json(pareto_path, pareto_fronts)
        print(f"[OMNI-BAR] Saved Pareto fronts ({len(pareto_fronts)} users) to {pareto_path}")
    return omnibar_recs, ks_recs, pareto_fronts


# ---------------------------------------------------------------------------
# Per-dataset driver
# ---------------------------------------------------------------------------

def run_dataset(dataset, linker):
    print("\n" + "#" * 78)
    print(f"#  DATASET: {dataset}")
    print("#" * 78)

    out_dir = dataset_out_dir(dataset)
    os.makedirs(predictions_dir(dataset), exist_ok=True)

    # 1. Load + canonical split
    print(f"\n=== Loading {dataset} ===")
    data = MovieLensData(dataset=dataset)
    split = build_canonical_split(data, TEST_FRAC.get(dataset, 0.2))
    eval_users = split["eval_users_idx"]
    if not eval_users:
        raise RuntimeError(f"[{dataset}] No evaluation users with relevant held-out items.")
    print(f"Evaluation users: {len(eval_users)}")

    # 2. Train / load NCF (per dataset, cached)
    ckpt = ncf_model_path(dataset)
    if os.path.exists(ckpt):
        print(f"\n=== Loading cached NCF checkpoint: {ckpt} ===")
        model = load_trained_model(data, save_path=ckpt)
    else:
        print(f"\n=== No NCF checkpoint found — training NCF for {dataset} ===")
        model, data = train_ncf(data, save_path=ckpt)

    print("\n=== Generating shared R_hat ===")
    t0 = time.perf_counter()
    R_hat = generate_full_r_hat(model, data.n_users, data.n_items)
    print(f"R_hat shape {R_hat.shape} in {time.perf_counter() - t0:.2f}s")

    # 3. OMNI-BAR pipeline
    dopm_model, serendipity_model, fairness_model = initialize_shared_models(data, linker)
    omnibar_recs_idx, ks_recs_idx, pareto_fronts = get_or_run_msrs(
        data, R_hat, eval_users, dopm_model, serendipity_model, fairness_model, dataset,
    )

    # 3b. Real Pareto front for OMNI-BAR only (DOPM / Serendipity).
    if pareto_fronts:
        try:
            from pareto3d import generate_msrs_pareto_front
            generate_msrs_pareto_front(dataset, pareto_fronts, out_dir=out_dir)
        except Exception as e:
            print(f"  WARNING: OMNI-BAR Pareto front generation failed: {e}")
    else:
        print("  (no Pareto fronts captured — skipping 3D Pareto plot)")

    # 4. Convert OMNI-BAR recs idx-space -> id-space for unified evaluation
    def to_id_space(recs_idx):
        recs_id = {
            data.idx2user[int(u)]: [data.idx2item[int(i)] for i in recs]
            for u, recs in recs_idx.items()
            if int(u) in data.idx2user
        }
        pred_r_id = {
            data.idx2user[int(u)]: {
                data.idx2item[int(i)]: float(R_hat[int(u), int(i)])
                for i in recs
            }
            for u, recs in recs_idx.items()
            if int(u) in data.idx2user
        }
        return recs_id, pred_r_id

    omnibar_recs_id, omnibar_pred_r_id = to_id_space(omnibar_recs_idx)
    # Same Pareto fronts, Kalai-Smorodinsky selector -> its own evaluated model.
    extra_omnibar = {"OMNI-BAR (KS)": to_id_space(ks_recs_idx)} if ks_recs_idx else None

    # 5. Items metadata for the evaluator (id-space, pipe-separated genres)
    items_for_eval = data.items_df.reset_index()[["item_id", "genres"]]

    # 6a. Base relevance scores for the re-ranking baselines. FairRec, FairRec+
    # and CPFair all re-rank an existing recommender's scores rather than
    # learning their own model, so they are handed the SAME NCF matrix OMNI-BAR
    # re-ranks. Converted here from idx-space R_hat into id-space.
    from baselines import BaseScores
    base_user_ids = [data.idx2user[u] for u in range(data.n_users)]
    base_item_ids = [data.idx2item[i] for i in range(data.n_items)]
    base_scores = BaseScores(R_hat, base_user_ids, base_item_ids)

    # 6b. Full comparison: baselines + OMNI-BAR -> tables + figures
    print(f"\n=== Running baselines + OMNI-BAR comparison for {dataset} ===")
    run_full_comparison(
        dataset=dataset,
        train_df=split["train_df_id"],
        items_df=items_for_eval,
        ground_truth=split["ground_truth_id"],
        user_train_histories=split["train_history_id"],
        out_dir=out_dir,
        omnibar_recs=omnibar_recs_id,
        omnibar_predicted_ratings=omnibar_pred_r_id,
        extra_omnibar=extra_omnibar,
        n_recommend=N_MAX_REC,
        seed=SEED,
        base_scores=base_scores,
    )
    print(f"\n=== Finished {dataset}. Results in {out_dir} ===")


def main():
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    start_all = time.perf_counter()

    os.makedirs(RESULTS_DIR, exist_ok=True)

    # IMDb review linker (used by the OMNI-BAR serendipity model). It is built once
    # and reused across datasets; its mapping only applies to ML-100K item ids,
    # other datasets fall back to title/genre text embeddings automatically.
    print("=== Initializing dataset linker (IMDb reviews) ===")
    linker = DatasetLinker()

    for dataset in DATASETS:
        try:
            run_dataset(dataset, linker)
        except FileNotFoundError as e:
            print(f"\n[WARN] Skipping {dataset}: {e}")
        except Exception as e:
            print(f"\n[WARN] {dataset} failed: {e}")
            raise

    print(f"\n[OK] All datasets complete. Total runtime: {time.perf_counter() - start_all:.2f}s")


if __name__ == "__main__":
    main()
