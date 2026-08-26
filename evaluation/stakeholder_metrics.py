"""
Producer- and system-stakeholder evaluation metrics from the paper:
"Developing Fairness, Accuracy, and Serendipity Objective Functions for
Recommendation System" (FAS-MOEA, IPM 2026), Section 5 and Section 5.6.4.

The paper adopts an explicit multi-stakeholder framing (p.19–20) distinguishing:

  * Consumers (users)        — the end users receiving the recommendations.
  * Providers (item-side)    — the entities that supply items. For MovieLens we
                               treat each distinct movie (item ID) as a provider
                               (Table 2: "providers (items) IDs = 1,682").
  * System (platform)        — the recommender that must balance consumer utility
                               and provider exposure.

Consumer-centric metrics (precision, NDCG, ...) live in ``metrics.py``. This
module implements the *provider-exposure* measures (§5.6.4) and the *system-level*
indices ("exposure Gini, provider reach", plus Jensen-Shannon divergence vs the
global supply distribution and a composite balance index).

All formulas reference equations / sections in the paper.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Dict, Iterable, List, Sequence, Set

import numpy as np


# ---------------------------------------------------------------------------
# Stakeholder metric groupings (used to slice the flat metric dict into the
# per-stakeholder tables / figures produced by compare_models + plot_results).
# ---------------------------------------------------------------------------

# Consumer: accuracy / ranking + the user's personal list experience.
CONSUMER_ACCURACY_METRICS = ["Precision", "Recall", "F1", "MAP", "NDCG"]
CONSUMER_BEYOND_METRICS = [
    "Novelty", "Serendipity", "SerendipityUngated", "GenreEntropy", "ILD",
    "CatalogCoverage", "LongTailCoverage",
]
CONSUMER_METRICS = CONSUMER_ACCURACY_METRICS + [
    "Novelty", "Serendipity", "SerendipityUngated", "GenreEntropy", "ILD",
    "Diversity", "Explainability",
]

# Producer / provider: item-side exposure equity (§5.6.4) plus DOPM.
PRODUCER_METRICS = [
    "DOPM", "ProducerHDBFairness", "ProviderReach", "CatalogCoverage", "LongTailCoverage",
    "MeanProviderExposure", "ProviderGini", "ProviderExposureError",
]

# System / platform: aggregate balancing indices.
SYSTEM_METRICS = [
    "Fairness", "ExposureGini", "JSDivergence", "GenreCoverage", "SystemUtility",
]

# The 13 metrics reported in the OMNI-BAR-vs-baselines comparison figures.
REPORTED_METRICS = [
    "Precision", "Recall", "F1", "MAP", "NDCG",
    "Novelty", "Serendipity", "SerendipityUngated", "ILD", "GenreEntropy",
    "LongTailCoverage", "CatalogCoverage", "Fairness", "DOPM",
    "ProducerHDBFairness",
]

# Metrics for which lower is better (used when styling tables / picking winners).
LOWER_IS_BETTER = {"ProviderGini", "ProviderExposureError", "ExposureGini", "JSDivergence"}

# Metrics that decompose to a per-user value, so OMNI-BAR can be compared against a
# baseline with a paired significance test. Everything else in the metric dict
# is a cross-user aggregate (coverage, Gini, divergence) with a single value per
# model, which no paired test applies to.
PAIRED_TESTABLE_METRICS = [
    "Precision", "Recall", "F1", "MAP", "NDCG",
    "Novelty", "Serendipity", "SerendipityUngated", "GenreEntropy", "ILD", "DOPM",
    "ProducerHDBFairness",
]


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

def _provider_exposure_counts(
    recommendations: Dict[int, List],
    providers_of_item: Dict[int, int],
    k: int,
) -> Counter:
    """Count how many recommended slots each provider occupies across all users.

    ``providers_of_item`` maps item_id -> provider_id. Items with no known
    provider are skipped.
    """
    counts: Counter = Counter()
    for recs in recommendations.values():
        for item in recs[:k]:
            provider = providers_of_item.get(item)
            if provider is not None:
                counts[provider] += 1
    return counts


def gini_coefficient(values: Sequence[float]) -> float:
    """Gini coefficient of a non-negative distribution (0 = perfectly equal).

    Used for provider / exposure inequality. Lower indicates more equal exposure.
    """
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        return 0.0
    if np.all(arr == 0):
        return 0.0
    arr = np.sort(np.clip(arr, 0.0, None))
    n = arr.size
    cum = np.cumsum(arr)
    # Standard Gini via the ranked formulation.
    return float((2.0 * np.sum((np.arange(1, n + 1)) * arr) - (n + 1) * cum[-1]) / (n * cum[-1]))


def jensen_shannon_divergence(p: Dict, q: Dict) -> float:
    """Jensen-Shannon divergence (base 2, range [0, 1]) between two distributions.

    Used to compare the realised provider-exposure distribution ``p`` against the
    global catalog supply distribution ``q`` (§5.6.1 item 5).
    """
    keys = set(p) | set(q)
    if not keys:
        return 0.0
    pv = np.array([p.get(key, 0.0) for key in keys], dtype=np.float64)
    qv = np.array([q.get(key, 0.0) for key in keys], dtype=np.float64)
    if pv.sum() == 0 or qv.sum() == 0:
        return 0.0
    pv /= pv.sum()
    qv /= qv.sum()
    m = 0.5 * (pv + qv)

    def _kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))

    return 0.5 * _kl(pv, m) + 0.5 * _kl(qv, m)


def _harmonic_mean(values: Iterable[float]) -> float:
    """Harmonic mean of a set of scores in [0, 1]; 0 if any component is 0."""
    vals = [max(0.0, float(v)) for v in values]
    if not vals or any(v == 0 for v in vals):
        return 0.0
    return float(len(vals) / sum(1.0 / v for v in vals))


# ---------------------------------------------------------------------------
# Producer / provider-stakeholder metrics  (§5.6.4)
# ---------------------------------------------------------------------------

def provider_reach(exposure_counts: Counter, all_providers: Set) -> float:
    """Reach@K — fraction of providers receiving >=1 recommendation (higher better)."""
    if not all_providers:
        return 0.0
    reached = sum(1 for p in all_providers if exposure_counts.get(p, 0) > 0)
    return reached / len(all_providers)


def catalog_coverage(recommendations: Dict[int, List], all_items: Set, k: int) -> float:
    """Fraction of the item catalog that appears in at least one recommendation list."""
    if not all_items:
        return 0.0
    shown = set()
    for recs in recommendations.values():
        shown.update(recs[:k])
    shown &= all_items
    return len(shown) / len(all_items)


def long_tail_coverage(
    recommendations: Dict[int, List],
    item_popularity: Dict[int, int],
    k: int,
    head_fraction: float = 0.2,
) -> float:
    """Fraction of recommended slots occupied by long-tail (non-popular) items.

    The top ``head_fraction`` of items by popularity are the "head"; everything
    else is long-tail. Higher indicates less popularity bias (producer-friendly).
    """
    if not item_popularity:
        return 0.0
    ranked = sorted(item_popularity.items(), key=lambda kv: kv[1], reverse=True)
    n_head = max(1, int(len(ranked) * head_fraction))
    head_items = {item for item, _ in ranked[:n_head]}

    total, tail = 0, 0
    for recs in recommendations.values():
        for item in recs[:k]:
            total += 1
            if item not in head_items:
                tail += 1
    return tail / total if total > 0 else 0.0


def provider_exposure_error(
    exposure_counts: Counter,
    all_providers: Set,
    supply_dist: Dict,
) -> float:
    """Eq. 12 — ProviderExposureError.

    (1/|P|) * sum_p | exposure(p) - supply(p) |, where exposure(p) is provider
    p's share of recommendation slots and supply(p) is its catalog share. Lower
    is better (recommendation exposure tracks catalog supply).
    """
    if not all_providers:
        return 0.0
    total_slots = sum(exposure_counts.values())
    if total_slots == 0:
        return float(np.mean([supply_dist.get(p, 0.0) for p in all_providers]))
    error = 0.0
    for provider in all_providers:
        exposure = exposure_counts.get(provider, 0) / total_slots
        supply = supply_dist.get(provider, 0.0)
        error += abs(exposure - supply)
    return error / len(all_providers)


def mean_provider_exposure(exposure_counts: Counter, all_providers: Set) -> float:
    """Mean per-provider exposure share across all providers (incl. unreached)."""
    if not all_providers:
        return 0.0
    total_slots = sum(exposure_counts.values())
    if total_slots == 0:
        return 0.0
    return float(np.mean([exposure_counts.get(p, 0) / total_slots for p in all_providers]))


def build_genre_igf(item_genres: Dict[int, List[str]]) -> Dict[str, float]:
    """Eq. 1 — Inverse Genre Frequency, IGF(g) = 1 + log(|T| / |T_g|).

    Rare genres carry more weight, so exposing them counts for more.
    """
    n_items = len(item_genres)
    if n_items == 0:
        return {}
    counts: Counter = Counter()
    for genres in item_genres.values():
        for g in genres:
            counts[g] += 1
    return {g: 1.0 + math.log(n_items / c) for g, c in counts.items() if c > 0}


def dopm_at_k(
    recommendations: Dict[int, List],
    user_histories: Dict[int, List],
    item_genres: Dict[int, List[str]],
    genre_igf: Dict[str, float],
    k: int,
    epsilon: float = 0.01,
) -> float:
    """Eqs. 1-3 — Diversity-Oriented Personalised Metric, averaged over users.

    For each recommended item, its genres are scored by the user's remaining
    appetite for that genre (1 - the share of their history in it, floored at
    ``epsilon``) weighted by the genre's IGF, then averaged over the item's
    genres. Higher means the list serves genres the user is not already
    saturated with, favouring under-exposed genres.

    Unlike ``dopm.DOPMRecommender`` (the OMNI-BAR optimisation objective, which
    multiplies by the model's predicted rating), this evaluation-side version
    omits the rating factor: raw scores are on incompatible scales across model
    families, so including them would compare units rather than behaviour. This
    mirrors the reasoning already applied to the serendipity relevance gate.
    """
    if not recommendations:
        return 0.0

    user_scores = []
    for user_id, recs in recommendations.items():
        top_k = recs[:k]
        if not top_k:
            continue

        # Genre fatigue from the user's training history (Eq. 2).
        hist_counts: Counter = Counter()
        for item in user_histories.get(user_id, []):
            for g in item_genres.get(item, []):
                hist_counts[g] += 1
        hist_total = sum(hist_counts.values())

        item_scores = []
        for item in top_k:
            genres = item_genres.get(item, [])
            if not genres:
                continue
            total = 0.0
            for g in genres:
                fatigue = hist_counts.get(g, 0) / hist_total if hist_total else 0.0
                total += max(epsilon, 1.0 - fatigue) * genre_igf.get(g, 1.0)
            item_scores.append(total / len(genres))

        if item_scores:
            user_scores.append(float(np.mean(item_scores)))

    return float(np.mean(user_scores)) if user_scores else 0.0


def compute_producer_metrics(
    recommendations: Dict[int, List],
    providers_of_item: Dict[int, int],
    all_providers: Set,
    supply_dist: Dict,
    all_items: Set,
    item_popularity: Dict[int, int],
    k: int,
    user_histories: Dict[int, List] = None,
    item_genres: Dict[int, List[str]] = None,
    genre_igf: Dict[str, float] = None,
) -> Dict[str, float]:
    """All producer/provider-stakeholder metrics at cutoff ``k``."""
    exposure_counts = _provider_exposure_counts(recommendations, providers_of_item, k)

    reach = provider_reach(exposure_counts, all_providers)
    cov = catalog_coverage(recommendations, all_items, k)
    lt_cov = long_tail_coverage(recommendations, item_popularity, k)
    mean_exp = mean_provider_exposure(exposure_counts, all_providers)

    # Provider exposure inequality (include unreached providers as 0 exposure).
    exposure_vector = [exposure_counts.get(p, 0) for p in all_providers]
    p_gini = gini_coefficient(exposure_vector)
    p_error = provider_exposure_error(exposure_counts, all_providers, supply_dist)

    dopm = dopm_at_k(
        recommendations, user_histories or {}, item_genres or {}, genre_igf or {}, k,
    )

    return {
        f"DOPM@{k}": round(dopm, 4),
        f"ProviderReach@{k}": round(reach, 4),
        f"CatalogCoverage@{k}": round(cov, 4),
        f"LongTailCoverage@{k}": round(lt_cov, 4),
        f"MeanProviderExposure@{k}": round(mean_exp, 6),
        f"ProviderGini@{k}": round(p_gini, 4),
        f"ProviderExposureError@{k}": round(p_error, 6),
    }


# ---------------------------------------------------------------------------
# System / platform-stakeholder metrics
# ---------------------------------------------------------------------------

def genre_coverage(
    recommendations: Dict[int, List],
    item_genres: Dict[int, List[str]],
    all_genres: Set,
    k: int,
) -> float:
    """Fraction of genre categories represented across recommendations."""
    if not all_genres:
        return 0.0
    shown = set()
    for recs in recommendations.values():
        for item in recs[:k]:
            shown.update(item_genres.get(item, []))
    shown &= all_genres
    return len(shown) / len(all_genres)


def compute_system_metrics(
    recommendations: Dict[int, List],
    providers_of_item: Dict[int, int],
    all_providers: Set,
    supply_dist: Dict,
    item_genres: Dict[int, List[str]],
    all_genres: Set,
    consumer_metrics: Dict[str, float],
    fairness_value: float,
    k: int,
) -> Dict[str, float]:
    """All system/platform-stakeholder metrics at cutoff ``k``.

    The platform's job is to balance consumer utility against provider exposure,
    so ``SystemUtility`` is the harmonic mean of a consumer-utility index
    (F1-Score), the genre-aware Fairness index, and a provider-equity index
    (1 - ExposureGini). Higher is better.
    """
    exposure_counts = _provider_exposure_counts(recommendations, providers_of_item, k)
    total_slots = sum(exposure_counts.values())

    exposure_vector = [exposure_counts.get(p, 0) for p in all_providers]
    exposure_gini = gini_coefficient(exposure_vector)

    exposure_dist = (
        {p: c / total_slots for p, c in exposure_counts.items()} if total_slots else {}
    )
    js_div = jensen_shannon_divergence(exposure_dist, supply_dist)

    g_cov = genre_coverage(recommendations, item_genres, all_genres, k)

    consumer_utility = consumer_metrics.get(f"F1@{k}", 0.0)
    provider_equity = 1.0 - exposure_gini
    system_utility = _harmonic_mean([consumer_utility, fairness_value, provider_equity])

    return {
        f"Fairness@{k}": round(fairness_value, 4),
        f"ExposureGini@{k}": round(exposure_gini, 4),
        f"JSDivergence@{k}": round(js_div, 4),
        f"GenreCoverage@{k}": round(g_cov, 4),
        f"SystemUtility@{k}": round(system_utility, 4),
    }
