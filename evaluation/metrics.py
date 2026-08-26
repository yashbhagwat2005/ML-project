"""
Consumer-stakeholder (accuracy / ranking + list-experience) and shared genre
fairness metrics from the paper:
"Developing Fairness, Accuracy, and Serendipity Objective Functions for
Recommendation System" (FAS-MOEA, IPM 2026).

Producer- and system-stakeholder metrics live in ``stakeholder_metrics.py``.
All formulas reference equations in the paper.
"""

import math
from collections import Counter
from typing import Dict, List, Set

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


# ---------------------------------------------------------------------------
# Accuracy / Ranking metrics  (Eqs. 23-28)
# ---------------------------------------------------------------------------

def precision_at_k(recommended: List, relevant: Set, k: int) -> float:
    """Eq. 23 — fraction of top-k recs that are relevant."""
    top_k = recommended[:k]
    hits = sum(1 for item in top_k if item in relevant)
    return hits / k if k > 0 else 0.0


def recall_at_k(recommended: List, relevant: Set, k: int) -> float:
    """Eq. 24 — fraction of relevant items captured in top-k."""
    if not relevant:
        return 0.0
    top_k = recommended[:k]
    hits = sum(1 for item in top_k if item in relevant)
    return hits / len(relevant)


def ndcg_at_k(recommended: List, relevant: Set, k: int) -> float:
    """Eq. 25 — Normalised Discounted Cumulative Gain."""
    top_k = recommended[:k]
    dcg = sum(
        1.0 / math.log2(rank + 2)
        for rank, item in enumerate(top_k)
        if item in relevant
    )
    # Ideal DCG: all |relevant| hits at the top positions
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(rank + 2) for rank in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def average_precision_at_k(recommended: List, relevant: Set, k: int) -> float:
    """Eq. 27 — A@P_k for a single user."""
    if not relevant:
        return 0.0
    hits = 0
    precision_sum = 0.0
    for rank, item in enumerate(recommended[:k], start=1):
        if item in relevant:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / len(relevant)


def map_at_k(recommended_lists: List[List], relevant_sets: List[Set], k: int) -> float:
    """Eq. 26 — Mean Average Precision."""
    n = len(recommended_lists)
    if n == 0:
        return 0.0
    return sum(
        average_precision_at_k(rec, rel, k)
        for rec, rel in zip(recommended_lists, relevant_sets)
    ) / n


def f1_score(prec: float, rec: float) -> float:
    """Eq. 28 — harmonic mean of precision and recall."""
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)


# ---------------------------------------------------------------------------
# Beyond-accuracy metrics  (Table 4, Eqs. 7, 14, 29, 30, 16)
# ---------------------------------------------------------------------------

def novelty(recommended: List, item_popularity: Dict, max_popularity: int) -> float:
    """
    Eq. 14 — average novelty of recommended items.
    N(m) = 1 - log(popularity(m)+1) / log(max_popularity+1)
    """
    if not recommended or max_popularity == 0:
        return 0.0
    log_max = math.log(max_popularity + 1)
    scores = []
    for item in recommended:
        pop = item_popularity.get(item, 0)
        scores.append(1.0 - math.log(pop + 1) / log_max)
    return float(np.mean(scores))


def diversity(recommended: List, item_features: np.ndarray,
              item_index: Dict) -> float:
    """
    Eq. 29 — intra-list diversity = 1 - mean pairwise cosine similarity.
    item_features: (n_items, n_features) feature matrix.
    item_index: mapping item_id -> row in item_features.
    """
    indices = [item_index[i] for i in recommended if i in item_index]
    if len(indices) < 2:
        return 0.0
    vecs = item_features[indices]
    sim_matrix = cosine_similarity(vecs)
    n = len(indices)
    total_sim = 0.0
    count = 0
    for i in range(n):
        for j in range(i + 1, n):
            total_sim += sim_matrix[i, j]
            count += 1
    avg_sim = total_sim / count if count > 0 else 0.0
    return 1.0 - avg_sim


def explainability(recommended: List, user_history: List,
                   item_features: np.ndarray, item_index: Dict) -> float:
    """
    Eq. 30 — cosine similarity between recommended items and user history items,
    normalised by the maximum possible similarity.
    """
    rec_indices = [item_index[i] for i in recommended if i in item_index]
    hist_indices = [item_index[i] for i in user_history if i in item_index]
    if not rec_indices or not hist_indices:
        return 0.0
    rec_vecs = item_features[rec_indices]
    hist_vecs = item_features[hist_indices]
    sim_matrix = cosine_similarity(rec_vecs, hist_vecs)
    # Per-recommended-item max similarity to any history item
    per_item_sim = sim_matrix.max(axis=1).mean()
    return float(np.clip(per_item_sim, 0.0, 1.0))



def serendipity_ungated(
    recommended: List,
    user_history: List,
    item_popularity: Dict,
    max_popularity: int,
    item_features: np.ndarray,
    item_index: Dict,
) -> float:
    """Serendipity WITHOUT the ground-truth relevance gate.

    ``serendipity()`` above only credits an item if it is a held-out
    ground-truth hit, which makes that measure **upper-bounded by precision**:
    a model cannot be serendipitous on items it never retrieves. Decomposed, it
    behaves like ``hits x novelty``, so an accuracy-only ranker can win it by
    hitting more rather than by being more surprising.

    This variant measures the *construct* instead of the hits::

        S_ungated(u, C) = (1/|C|) * sum_{i in C} novelty(i) * unexpectedness(i, H_u)

        novelty(i)            = 1 - log(pop(i)+1) / log(pop_max+1)
        unexpectedness(i,H_u) = 1 - max_{j in H_u} cos(v_i, v_j)

    ``v`` are the shared SVD item features already used for Diversity and
    Explainability -- deliberately NOT any model's own embedding space, so no
    model is scored on a quantity it optimised directly. Unexpectedness is the
    exact complement of ``explainability()``: how far the list sits from what
    the user has already seen.

    HONEST CAVEAT: without a relevance gate this is **gameable** -- recommending
    the most obscure items in the catalogue maximises it while being useless.
    It is therefore a diagnostic to report *alongside* the gated measure, never
    a replacement for it. Reported together they separate "was the list
    surprising?" from "was the surprise useful?".
    """
    rec_indices = [item_index[i] for i in recommended if i in item_index]
    if not rec_indices:
        return 0.0

    log_max = math.log(max_popularity + 1) if max_popularity > 0 else 1.0
    novelty_scores = np.array([
        1.0 - math.log(item_popularity.get(i, 0) + 1) / log_max
        for i in recommended if i in item_index
    ])

    hist_indices = [item_index[i] for i in user_history if i in item_index]
    if hist_indices:
        sim = cosine_similarity(item_features[rec_indices], item_features[hist_indices])
        unexpected = 1.0 - np.clip(sim.max(axis=1), 0.0, 1.0)
    else:
        # No history: nothing can be "expected", so unexpectedness is maximal.
        unexpected = np.ones(len(rec_indices))

    return float(np.clip(np.mean(novelty_scores * unexpected), 0.0, 1.0))


def producer_hdb_fairness(
    recommended: List,
    user_history: List,
    item_popularity: Dict,
    max_popularity: int,
    item_features: np.ndarray,
    item_index: Dict,
) -> float:
    """Producer (HDB) Fairness — Harmonic Dual Balance, averaged over the list.

    Enforces balance **per item** rather than per list::

        n_i = novelty(i)      / max_{k in C} novelty(k)
        s_i = serendipity(i)  / max_{k in C} serendipity(k)

        HDB(i) = 2 * n_i * s_i / (n_i + s_i + eps),      eps = 1e-8
        F(C)   = (1/|C|) * sum_{i in C} HDB(i)

    The harmonic mean is dominated by its smaller argument, so an item scores
    only if it is novel AND surprising. A list split into pure-novelty and
    pure-serendipity specialists looks perfectly balanced under an arithmetic
    mean but scores near zero here -- which is the whole point of the measure.

    DEVIATION from OMNIBAR_EXPLAINED.md S10.4: the objective form of HDB feeds on
    ``DOPMRecommender`` and ``SerendipityModel`` (BERT + Jaccard). Those are
    OMNI-BAR's own internals, so scoring every model with them would grade the
    baselines on a quantity only OMNI-BAR optimises. This metric therefore uses the
    same model-independent axes the rest of this module already uses -- the
    popularity novelty of ``novelty()`` and the SVD-feature serendipity of
    ``serendipity_ungated()``. The HDB structure (within-list normalisation,
    then harmonic mean, then average) is unchanged.

    Inherits the caveat of ``serendipity_ungated``: there is no relevance gate,
    so this measures balance of surprise, not usefulness of surprise. Report it
    beside the gated measures, not instead of them.
    """
    kept = [i for i in recommended if i in item_index]
    if not kept:
        return 0.0

    log_max = math.log(max_popularity + 1) if max_popularity > 0 else 1.0
    nov = np.array([
        1.0 - math.log(item_popularity.get(i, 0) + 1) / log_max for i in kept
    ])

    rec_indices = [item_index[i] for i in kept]
    hist_indices = [item_index[i] for i in user_history if i in item_index]
    if hist_indices:
        sim = cosine_similarity(item_features[rec_indices], item_features[hist_indices])
        unexpected = 1.0 - np.clip(sim.max(axis=1), 0.0, 1.0)
    else:
        unexpected = np.ones(len(rec_indices))
    ser = nov * unexpected

    # Within-list normalisation by the maxima; if a max is 0 the values pass
    # through unchanged, matching the objective-side implementation.
    n_max, s_max = nov.max(), ser.max()
    n_i = nov / n_max if n_max > 0 else nov
    s_i = ser / s_max if s_max > 0 else ser

    hdb = 2.0 * n_i * s_i / (n_i + s_i + 1e-8)
    return float(np.clip(np.mean(hdb), 0.0, 1.0))


def genre_entropy(recommended: List, item_genres: Dict[int, List[str]]) -> float:
    """Normalised Shannon entropy of the genre distribution of one list.

    H = -sum_g p(g) log p(g), divided by log(n_distinct_genres) so the result is
    in [0, 1] and comparable across lists of different genre breadth. Higher
    means the list spreads its genre mass more evenly.
    """
    dist = _genre_distribution(recommended, item_genres)
    probs = [p for p in dist.values() if p > 0]
    if len(probs) < 2:
        return 0.0
    entropy = -sum(p * math.log(p) for p in probs)
    return float(entropy / math.log(len(probs)))


def ild_genre_diversity(recommended: List, item_genres: Dict[int, List[str]]) -> float:
    """Intra-list distance over genres — mean pairwise (1 - Jaccard similarity).

    Genre-based counterpart to :func:`diversity`, which measures distance in the
    latent item-feature space instead. Higher means the recommended items share
    fewer genres with each other.
    """
    genre_sets = [set(item_genres.get(item, [])) for item in recommended]
    genre_sets = [g for g in genre_sets if g]
    if len(genre_sets) < 2:
        return 0.0

    total, count = 0.0, 0
    for i in range(len(genre_sets)):
        for j in range(i + 1, len(genre_sets)):
            union = genre_sets[i] | genre_sets[j]
            jaccard = len(genre_sets[i] & genre_sets[j]) / len(union) if union else 0.0
            total += 1.0 - jaccard
            count += 1
    return float(total / count) if count else 0.0


def _genre_distribution(items: List, item_genres: Dict[int, List[str]]) -> Counter:
    """Count genre occurrences across items, normalised to a probability distribution."""
    counts: Counter = Counter()
    for item in items:
        for genre in item_genres.get(item, []):
            counts[genre] += 1
    total = sum(counts.values())
    if total > 0:
        return Counter({g: c / total for g, c in counts.items()})
    return counts


def fairness(
    recommendations: Dict[int, List],
    user_histories: Dict[int, List],
    item_genres: Dict[int, List[str]],
    global_genre_dist: Dict[str, float],
) -> float:
    """
    Eq. 7 — weighted per-user genre fairness.

    F = 1 - (1/(2N)) * sum_u [ w_Ui * sum_g |P_Ui(g) - P_global(g)| ]

    w_Ui (Eq. 10) = user's genre preference weight from watch history.
    P_Ui(g) (Eq. 8) = proportion of genre g in user Ui's recommendations.
    P_global(g) (Eq. 9) = global genre distribution.
    """
    n_users = len(recommendations)
    if n_users == 0:
        return 0.0

    all_genres = set(global_genre_dist.keys())
    total_deviation = 0.0

    for user_id, recs in recommendations.items():
        if not recs:
            continue

        # P_Ui(g): genre distribution of this user's recommendations
        rec_dist = _genre_distribution(recs, item_genres)

        # w_Ui(g): genre preference weights from history (Eq. 10)
        hist = user_histories.get(user_id, [])
        hist_counts: Counter = Counter()
        for item in hist:
            for genre in item_genres.get(item, []):
                hist_counts[genre] += 1
        hist_total = sum(hist_counts.values())

        # genre-level deviation weighted by user preference
        deviation = 0.0
        for genre in all_genres:
            p_rec = rec_dist.get(genre, 0.0)
            p_global = global_genre_dist.get(genre, 0.0)
            if hist_total > 0:
                w = hist_counts.get(genre, 0) / hist_total
            else:
                w = 1.0 / max(len(all_genres), 1)
            deviation += w * abs(p_rec - p_global)

        total_deviation += deviation

    return float(1.0 - total_deviation / (2.0 * n_users))


def serendipity(
    recommendations: Dict[int, List],
    user_histories: Dict[int, List],
    ground_truth: Dict[int, Set],
    item_popularity: Dict[int, int],
    max_popularity: int,
    interaction_hours: Dict[int, int],
    predicted_ratings: Dict[int, Dict[int, float]] = None,
    threshold: float = 3.5,
) -> float:
    """
    Eqs. 14-16 — context-sensitive serendipity.

    For each user Ui and recommended item m, the item contributes when it is
    both *unexpected* (not in the user's history) and *relevant*:
      - item must not be in user history
      - item must be relevant — a held-out ground-truth item for the user.
        (Relevance is taken from ground truth rather than a predicted-rating
        threshold: model prediction scores are on incompatible scales, so an
        absolute 3.5 gate silently zeroed serendipity for every non-CF-scale
        model. ``predicted_ratings``/``threshold`` are retained only as an
        optional fallback when no ground truth is supplied.)
      - contribution = novelty(m) * c_Ui
    where c_Ui (Eq. 15) is the time-of-day context multiplier.

    Final score normalised by 10 * len(solutions).
    """
    def _context_multiplier(hour: int) -> float:
        if 18 <= hour <= 23:
            return 1.2
        if 6 <= hour <= 12:
            return 1.0
        return 0.8

    log_max = math.log(max_popularity + 1) if max_popularity > 0 else 1.0
    ground_truth = ground_truth or {}
    predicted_ratings = predicted_ratings or {}
    use_ground_truth = len(ground_truth) > 0

    total_score = 0.0
    n_solutions = len(recommendations)

    for user_id, recs in recommendations.items():
        hist = set(user_histories.get(user_id, []))
        c_ui = _context_multiplier(interaction_hours.get(user_id, 12))
        relevant = ground_truth.get(user_id, set())
        user_preds = predicted_ratings.get(user_id, {})

        for item in recs:
            if item in hist:
                continue
            # Relevance gate: ground-truth membership (preferred) or, only if no
            # ground truth is available, the predicted-rating threshold.
            if use_ground_truth:
                if item not in relevant:
                    continue
            elif user_preds.get(item, 0.0) < threshold:
                continue
            pop = item_popularity.get(item, 0)
            n_m = 1.0 - math.log(pop + 1) / log_max
            total_score += n_m * c_ui

    norm = 10.0 * n_solutions if n_solutions > 0 else 1.0
    return float(total_score / norm)


# ---------------------------------------------------------------------------
# Convenience: compute all metrics for one model's output
# ---------------------------------------------------------------------------

def compute_all_metrics(
    recommendations: Dict[int, List],
    ground_truth: Dict[int, Set],
    user_histories: Dict[int, List],
    item_popularity: Dict[int, int],
    max_popularity: int,
    item_features: np.ndarray,
    item_index: Dict[int, int],
    item_genres: Dict[int, List[str]],
    global_genre_dist: Dict[str, float],
    predicted_ratings: Dict[int, Dict[int, float]],
    interaction_hours: Dict[int, int],
    k: int = 10,
    serendipity_threshold: float = 3.5,
) -> Dict[str, float]:
    """Return all system-stakeholder metrics at cutoff k."""
    all_recs = list(recommendations.values())
    all_rel = [ground_truth.get(uid, set()) for uid in recommendations]

    prec = float(np.mean([
        precision_at_k(r, rel, k) for r, rel in zip(all_recs, all_rel)
    ]))
    rec = float(np.mean([
        recall_at_k(r, rel, k) for r, rel in zip(all_recs, all_rel)
    ]))
    ndcg = float(np.mean([
        ndcg_at_k(r, rel, k) for r, rel in zip(all_recs, all_rel)
    ]))
    _map = map_at_k(all_recs, all_rel, k)
    f1 = f1_score(prec, rec)

    div = float(np.mean([
        diversity(r, item_features, item_index) for r in all_recs
    ]))
    ild = float(np.mean([
        ild_genre_diversity(r, item_genres) for r in all_recs
    ]))
    g_entropy = float(np.mean([
        genre_entropy(r, item_genres) for r in all_recs
    ]))
    nov = float(np.mean([
        novelty(r, item_popularity, max_popularity) for r in all_recs
    ]))
    expl = float(np.mean([
        explainability(r, user_histories.get(uid, []), item_features, item_index)
        for uid, r in recommendations.items()
    ]))
    fair = fairness(recommendations, user_histories, item_genres, global_genre_dist)
    seren = serendipity(
        recommendations, user_histories, ground_truth,
        item_popularity, max_popularity, interaction_hours,
        predicted_ratings=predicted_ratings, threshold=serendipity_threshold,
    )
    seren_ungated = float(np.mean([
        serendipity_ungated(
            r, user_histories.get(uid, []), item_popularity, max_popularity,
            item_features, item_index,
        )
        for uid, r in recommendations.items()
    ])) if recommendations else 0.0
    hdb_fair = float(np.mean([
        producer_hdb_fairness(
            r, user_histories.get(uid, []), item_popularity, max_popularity,
            item_features, item_index,
        )
        for uid, r in recommendations.items()
    ])) if recommendations else 0.0

    return {
        f"Precision@{k}": round(prec, 4),
        f"Recall@{k}": round(rec, 4),
        f"NDCG@{k}": round(ndcg, 4),
        f"MAP@{k}": round(_map, 4),
        f"F1@{k}": round(f1, 4),
        f"Diversity@{k}": round(div, 4),
        f"ILD@{k}": round(ild, 4),
        f"GenreEntropy@{k}": round(g_entropy, 4),
        f"Explainability@{k}": round(expl, 4),
        f"Novelty@{k}": round(nov, 4),
        f"Fairness@{k}": round(fair, 4),
        f"Serendipity@{k}": round(seren, 4),
        f"SerendipityUngated@{k}": round(seren_ungated, 4),
        f"ProducerHDBFairness@{k}": round(hdb_fair, 4),
    }
