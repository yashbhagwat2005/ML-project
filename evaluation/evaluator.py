"""
Unified evaluator: wraps a model's recommendation output and computes all
system-stakeholder metrics using the shared metric functions.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Set

import numpy as np
import pandas as pd

from .metrics import compute_all_metrics
from .stakeholder_metrics import compute_producer_metrics, compute_system_metrics


class Evaluator:
    """
    Holds all shared evaluation context derived from the dataset once, then
    evaluates any model by accepting its recommendation dict.

    Parameters
    ----------
    ratings_df      : user-item rating DataFrame (user_id, item_id, rating, [timestamp])
    items_df        : item metadata DataFrame (item_id, genres as list or pipe-separated str)
    train_users     : set of user_ids used for training
    test_ground_truth : {user_id -> set of relevant item_ids} from held-out set
    user_train_histories : {user_id -> list of item_ids seen during training}
    item_features   : (n_items, n_features) np.ndarray for diversity / explainability
    item_index      : {item_id -> row in item_features}
    interaction_hours : {user_id -> most frequent interaction hour (0-23)}
    serendipity_threshold : minimum predicted rating for serendipity gate (default 3.5)
    """

    def __init__(
        self,
        ratings_df: pd.DataFrame,
        items_df: pd.DataFrame,
        test_ground_truth: Dict[int, Set],
        user_train_histories: Dict[int, List],
        item_features: np.ndarray,
        item_index: Dict[int, int],
        interaction_hours: Dict[int, int],
        serendipity_threshold: float = 3.5,
    ):
        self.test_ground_truth = test_ground_truth
        self.user_train_histories = user_train_histories
        self.item_features = item_features
        self.item_index = item_index
        self.interaction_hours = interaction_hours
        self.serendipity_threshold = serendipity_threshold

        # Item popularity (train ratings count)
        pop_series = ratings_df.groupby("item_id")["rating"].count()
        self.item_popularity: Dict[int, int] = pop_series.to_dict()
        self.max_popularity = int(pop_series.max()) if len(pop_series) > 0 else 1

        # Genre info
        self.item_genres = self._parse_genres(items_df)
        self.global_genre_dist = self._compute_global_genre_dist(ratings_df)

        # ---- Provider / system stakeholder context ----
        # Providers = item IDs (paper Table 2: "providers (items)"). The full
        # catalog is the union of items with metadata and items seen in training.
        self.all_items: Set = set(self.item_genres) | set(self.item_popularity)
        # Identity provider map: each catalog item is its own provider.
        self.providers_of_item: Dict[int, int] = {i: i for i in self.all_items}
        self.all_providers: Set = set(self.all_items)
        # Catalog supply share of each provider (uniform: one item per provider).
        n_providers = max(len(self.all_providers), 1)
        self.supply_dist: Dict = {p: 1.0 / n_providers for p in self.all_providers}
        self.all_genres: Set = set(self.global_genre_dist)

    # ------------------------------------------------------------------
    def _parse_genres(self, items_df: pd.DataFrame) -> Dict[int, List[str]]:
        genre_col = None
        for col in ["genres", "genre", "Genres", "Genre"]:
            if col in items_df.columns:
                genre_col = col
                break
        if genre_col is None:
            return {}
        result = {}
        for _, row in items_df.iterrows():
            item_id = int(row["item_id"]) if "item_id" in row.index else int(row.name)
            raw = row[genre_col]
            if isinstance(raw, list):
                genres = raw
            elif isinstance(raw, str):
                genres = [g.strip() for g in raw.replace("|", ",").split(",") if g.strip()]
            else:
                genres = []
            result[item_id] = genres
        return result

    def _compute_global_genre_dist(self, ratings_df: pd.DataFrame) -> Dict[str, float]:
        from collections import Counter
        counts: Counter = Counter()
        for item_id, genres in self.item_genres.items():
            for g in genres:
                counts[g] += 1
        total = sum(counts.values())
        if total == 0:
            return {}
        return {g: c / total for g, c in counts.items()}

    # ------------------------------------------------------------------
    def evaluate(
        self,
        recommendations: Dict[int, List],
        predicted_ratings: Optional[Dict[int, Dict[int, float]]] = None,
        k: int = 10,
    ) -> Dict[str, float]:
        """
        Compute all metrics for ``recommendations`` at cutoff k, across the three
        stakeholders (consumer / producer / system), returned as one flat dict.

        recommendations : {user_id -> [item_id, ...]} ordered list of top-N items
        predicted_ratings : {user_id -> {item_id -> score}} — used for serendipity gate.
                            Defaults to all zeros if None.
        k : recommendation cutoff
        """
        if predicted_ratings is None:
            predicted_ratings = {}

        # Filter to users that appear in ground truth
        eval_recs = {
            uid: recs for uid, recs in recommendations.items()
            if uid in self.test_ground_truth
        }

        # 1. Consumer-stakeholder metrics (accuracy/ranking + list experience).
        consumer = compute_all_metrics(
            recommendations=eval_recs,
            ground_truth=self.test_ground_truth,
            user_histories=self.user_train_histories,
            item_popularity=self.item_popularity,
            max_popularity=self.max_popularity,
            item_features=self.item_features,
            item_index=self.item_index,
            item_genres=self.item_genres,
            global_genre_dist=self.global_genre_dist,
            predicted_ratings=predicted_ratings,
            interaction_hours=self.interaction_hours,
            k=k,
            serendipity_threshold=self.serendipity_threshold,
        )

        # 2. Producer/provider-stakeholder metrics (item-side exposure equity).
        producer = compute_producer_metrics(
            recommendations=eval_recs,
            providers_of_item=self.providers_of_item,
            all_providers=self.all_providers,
            supply_dist=self.supply_dist,
            all_items=self.all_items,
            item_popularity=self.item_popularity,
            k=k,
        )

        # 3. System/platform-stakeholder metrics (balancing indices). The
        # genre-aware Fairness value (Eq. 7) is computed in the consumer pass.
        fairness_value = consumer.get("Fairness", 0.0)
        system = compute_system_metrics(
            recommendations=eval_recs,
            providers_of_item=self.providers_of_item,
            all_providers=self.all_providers,
            supply_dist=self.supply_dist,
            item_genres=self.item_genres,
            all_genres=self.all_genres,
            consumer_metrics=consumer,
            fairness_value=fairness_value,
            k=k,
        )

        # Flat dict containing all three stakeholders' metrics. ``Fairness`` is
        # kept for backward compatibility (previously a system-stakeholder key).
        merged = dict(consumer)
        merged.update(producer)
        merged.update(system)
        return merged

    def evaluate_model(
        self,
        model,
        k: int = 10,
        n_recommend: int = 30,
    ) -> Dict[str, float]:
        """Convenience: call model.recommend() for each test user then evaluate."""
        recommendations = {}
        predicted_ratings = {}
        for uid in self.test_ground_truth:
            history = set(self.user_train_histories.get(uid, []))
            recs, scores = model.recommend(uid, n=n_recommend, exclude=history)
            recommendations[uid] = recs
            predicted_ratings[uid] = dict(zip(recs, scores))
        return self.evaluate(recommendations, predicted_ratings, k=k)
