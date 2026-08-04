"""
FAS-MOEA objective functions: Accuracy, Fairness, Serendipity.
Reference: Khaitan & Shrivastava (2026), IPM 104604.

Eqs. 4-10, 14-16 from the paper.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Dict, List, Optional, Set, Tuple

import numpy as np


class FASMOEAObjectives:
    """
    Holds the dataset-level context needed to evaluate all three FAS-MOEA
    objective functions for any candidate recommendation solution.

    Parameters
    ----------
    predicted_ratings    : {user_id -> {item_id -> float}} CF predicted ratings
    item_genres          : {item_id -> [genre, ...]}
    global_genre_dist    : {genre -> probability}
    user_genre_weights   : {user_id -> {genre -> weight}}   (Eq. 10)
    item_popularity      : {item_id -> int}
    max_popularity       : maximum item popularity count
    user_histories       : {user_id -> [item_id, ...]}
    interaction_hours    : {user_id -> dominant interaction hour (0-23)}
    long_tail_items      : set of long-tail item IDs
    alpha                : long-tail accuracy weight  (default 0.5, Eq. 4)
    serendipity_threshold: predicted rating gate λ   (default 3.5, Eq. 16)
    """

    def __init__(
        self,
        predicted_ratings: Dict[int, Dict[int, float]],
        item_genres: Dict[int, List[str]],
        global_genre_dist: Dict[str, float],
        user_genre_weights: Dict[int, Dict[str, float]],
        item_popularity: Dict[int, int],
        max_popularity: int,
        user_histories: Dict[int, List[int]],
        interaction_hours: Dict[int, int],
        long_tail_items: Set[int],
        alpha: float = 0.5,
        serendipity_threshold: float = 3.5,
    ):
        self.pred = predicted_ratings
        self.item_genres = item_genres
        self.global_genre_dist = global_genre_dist
        self.user_genre_weights = user_genre_weights
        self.item_popularity = item_popularity
        self.max_popularity = max(max_popularity, 1)
        self.user_histories = user_histories
        self.interaction_hours = interaction_hours
        self.long_tail_items = long_tail_items
        self.alpha = alpha
        self.serendipity_threshold = serendipity_threshold
        self._log_max_pop = math.log(self.max_popularity + 1)

    # ------------------------------------------------------------------
    # Algorithm 1 — Accuracy (Eqs. 4-6)
    # ------------------------------------------------------------------

    def accuracy(self, solution: Dict[int, List[int]]) -> float:
        """
        Eq. 4: A = α * A_longtail + (1-α) * A_relevant
        Eqs. 5-6: normalised mean predicted rating over long-tail / relevant items.
        """
        total_lt_sum = 0.0
        total_lt_cnt = 0
        total_gen_sum = 0.0
        total_gen_cnt = 0

        for uid, recs in solution.items():
            if not recs:
                continue
            user_preds = self.pred.get(uid, {})
            for item in recs:
                r = user_preds.get(item, 0.0)
                if item in self.long_tail_items:
                    total_lt_sum += r
                    total_lt_cnt += 1
                else:
                    total_gen_sum += r
                    total_gen_cnt += 1

        n = max(sum(len(v) for v in solution.values()), 1)
        a_lt = (total_lt_sum / n) / 5.0 if total_lt_cnt > 0 else 0.0
        a_gen = (total_gen_sum / n) / 5.0 if total_gen_cnt > 0 else 0.0
        return float(self.alpha * a_lt + (1.0 - self.alpha) * a_gen)

    # Per-user accuracy (for per-user optimisation)
    def accuracy_user(self, uid: int, recs: List[int]) -> float:
        user_preds = self.pred.get(uid, {})
        lt_sum, lt_cnt, gen_sum, gen_cnt = 0.0, 0, 0.0, 0
        n = max(len(recs), 1)
        for item in recs:
            r = user_preds.get(item, 0.0)
            if item in self.long_tail_items:
                lt_sum += r; lt_cnt += 1
            else:
                gen_sum += r; gen_cnt += 1
        a_lt = (lt_sum / n) / 5.0 if lt_cnt > 0 else 0.0
        a_gen = (gen_sum / n) / 5.0 if gen_cnt > 0 else 0.0
        return float(self.alpha * a_lt + (1.0 - self.alpha) * a_gen)

    # ------------------------------------------------------------------
    # Algorithm 2 — Fairness (Eqs. 7-10)
    # ------------------------------------------------------------------

    def fairness(self, solution: Dict[int, List[int]]) -> float:
        """
        Eq. 7: F = 1 - (1/2N) * Σ_u [w_Ui * Σ_g |P_Ui(g) - P_global(g)|]
        """
        N = len(solution)
        if N == 0:
            return 0.0
        all_genres = set(self.global_genre_dist.keys())
        total_deviation = 0.0

        for uid, recs in solution.items():
            if not recs:
                continue
            # Eq. 8: P_Ui(g) — genre distribution of user's recommendations
            rec_genre_counts: Counter = Counter()
            for item in recs:
                for g in self.item_genres.get(item, []):
                    rec_genre_counts[g] += 1
            rec_total = sum(rec_genre_counts.values()) or 1
            p_ui = {g: c / rec_total for g, c in rec_genre_counts.items()}

            # Eq. 10: w_Ui — user genre preference weights from history
            w_ui = self.user_genre_weights.get(uid, {})
            if not w_ui:
                w_total = 1.0 / max(len(all_genres), 1)
                w_ui = {g: w_total for g in all_genres}

            deviation = sum(
                w_ui.get(g, 0.0) * abs(p_ui.get(g, 0.0) - self.global_genre_dist.get(g, 0.0))
                for g in all_genres
            )
            total_deviation += deviation

        return float(1.0 - total_deviation / (2.0 * N))

    def fairness_user(self, uid: int, recs: List[int]) -> float:
        """Per-user fairness for per-user NSGA-II."""
        return self.fairness({uid: recs})

    # ------------------------------------------------------------------
    # Algorithm 3 — Serendipity (Eqs. 14-16)
    # ------------------------------------------------------------------

    def _novelty_score(self, item: int) -> float:
        """Eq. 14: N(m) = 1 - log(pop+1) / log(max_pop+1)"""
        pop = self.item_popularity.get(item, 0)
        return 1.0 - math.log(pop + 1) / self._log_max_pop

    def _context_multiplier(self, uid: int) -> float:
        """Eq. 15: c_Ui based on user's dominant interaction hour."""
        h = self.interaction_hours.get(uid, 12)
        if 18 <= h <= 23:
            return 1.2
        if 6 <= h <= 12:
            return 1.0
        return 0.8

    def serendipity(self, solution: Dict[int, List[int]]) -> float:
        """
        Eq. 16 + Algorithm 3:
        S = (1 / 10*|Solutions|) * Σ_u Σ_m [
            (m not in H_u AND r̂_um >= λ) * novelty(m) * c_Ui
        ]
        """
        n_solutions = len(solution)
        if n_solutions == 0:
            return 0.0
        total = 0.0
        for uid, recs in solution.items():
            history = set(self.user_histories.get(uid, []))
            c_ui = self._context_multiplier(uid)
            user_preds = self.pred.get(uid, {})
            for item in recs:
                if item in history:
                    continue
                if user_preds.get(item, 0.0) < self.serendipity_threshold:
                    continue
                total += self._novelty_score(item) * c_ui
        return float(total / (10.0 * n_solutions))

    def serendipity_user(self, uid: int, recs: List[int]) -> float:
        return self.serendipity({uid: recs})

    # ------------------------------------------------------------------
    # Combined evaluation
    # ------------------------------------------------------------------

    def evaluate(
        self, solution: Dict[int, List[int]]
    ) -> Tuple[float, float, float]:
        """Return (accuracy, fairness, serendipity) for a solution dict."""
        return (
            self.accuracy(solution),
            self.fairness(solution),
            self.serendipity(solution),
        )

    def evaluate_user(
        self, uid: int, recs: List[int]
    ) -> Tuple[float, float, float]:
        """Per-user evaluation (faster for per-user NSGA-II loop)."""
        return (
            self.accuracy_user(uid, recs),
            self.fairness_user(uid, recs),
            self.serendipity_user(uid, recs),
        )


# ---------------------------------------------------------------------------
# Helpers for building objective context from a ratings DataFrame
# ---------------------------------------------------------------------------

def build_user_genre_weights(
    user_histories: Dict[int, List[int]],
    item_genres: Dict[int, List[str]],
) -> Dict[int, Dict[str, float]]:
    """Eq. 10: w_Ui(g) = count(g in H(Ui)) / Σ_j count(g_j in H(Ui))"""
    weights: Dict[int, Dict[str, float]] = {}
    for uid, hist in user_histories.items():
        counts: Counter = Counter()
        for item in hist:
            for g in item_genres.get(item, []):
                counts[g] += 1
        total = sum(counts.values()) or 1
        weights[uid] = {g: c / total for g, c in counts.items()}
    return weights


def build_global_genre_dist(
    item_genres: Dict[int, List[str]],
) -> Dict[str, float]:
    """Eq. 9: P_global(g) = count(g in I) / Σ_j count(g_j in I)"""
    counts: Counter = Counter()
    for genres in item_genres.values():
        for g in genres:
            counts[g] += 1
    total = sum(counts.values()) or 1
    return {g: c / total for g, c in counts.items()}


def derive_interaction_hours(
    ratings_df,
) -> Dict[int, int]:
    """
    Extract dominant interaction hour per user from timestamps.
    Falls back to hour 12 if no timestamps available.
    """
    import datetime
    if "timestamp" not in ratings_df.columns:
        return {int(uid): 12 for uid in ratings_df["user_id"].unique()}

    hours: Dict[int, Counter] = {}
    for _, row in ratings_df.iterrows():
        uid = int(row["user_id"])
        try:
            ts = int(row["timestamp"])
            hour = datetime.datetime.utcfromtimestamp(ts).hour
        except Exception:
            hour = 12
        hours.setdefault(uid, Counter())[hour] += 1

    return {uid: counts.most_common(1)[0][0] for uid, counts in hours.items()}
