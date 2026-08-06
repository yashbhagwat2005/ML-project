"""
Top-N evaluator: computes all metrics at multiple cutoffs (k = 5, 10, 15, 20, 25, 30)
for each model, enabling the scatter-plot figures (Fig. 5, Fig. 6) from the paper.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from .evaluator import Evaluator


TOP_N_VALUES = [5, 10, 15, 20, 25, 30]


class TopNEvaluator:
    """
    Wraps an Evaluator and computes metrics across multiple cutoffs.

    Usage
    -----
    tn_eval = TopNEvaluator(evaluator)
    results = tn_eval.evaluate_all(model_recommendations, predicted_ratings)
    # results: {k: {metric: value, ...}, ...}
    """

    def __init__(self, evaluator: Evaluator, top_n_values: List[int] = None):
        self.evaluator = evaluator
        self.top_n_values = top_n_values or TOP_N_VALUES

    def evaluate_all(
        self,
        recommendations: Dict[int, List],
        predicted_ratings: Dict[int, Dict[int, float]] = None,
    ) -> Dict[int, Dict[str, float]]:
        """
        Returns {k: metrics_dict} for each k in top_n_values.
        Recommendations should already be the full top-30 (or max k) list.
        """
        results = {}
        for k in self.top_n_values:
            truncated = {uid: recs[:k] for uid, recs in recommendations.items()}
            results[k] = self.evaluator.evaluate(truncated, predicted_ratings, k=k)
        return results

    def evaluate_per_user_all(
        self,
        recommendations: Dict[int, List],
        predicted_ratings: Dict[int, Dict[int, float]] = None,
    ) -> Dict[int, Dict[str, Dict[int, float]]]:
        """Per-user metric values at every cutoff: ``{k: {metric: {user: value}}}``."""
        return {
            k: self.evaluator.evaluate_per_user(recommendations, predicted_ratings, k=k)
            for k in self.top_n_values
        }

    def evaluate_model(
        self,
        model,
        n_recommend: int = 30,
    ) -> Dict[int, Dict[str, float]]:
        """Convenience: run model.recommend() for each test user then evaluate all k."""
        recommendations = {}
        predicted_ratings = {}
        for uid in self.evaluator.test_ground_truth:
            history = set(self.evaluator.user_train_histories.get(uid, []))
            recs, scores = model.recommend(uid, n=n_recommend, exclude=history)
            recommendations[uid] = recs
            predicted_ratings[uid] = dict(zip(recs, scores))
        return self.evaluate_all(recommendations, predicted_ratings)

    def to_dataframe(
        self,
        results_by_model: Dict[str, Dict[int, Dict[str, float]]],
        metric: str,
    ) -> pd.DataFrame:
        """
        Build a DataFrame suitable for paper-style scatter/line plots.

        Columns: model names
        Index  : top-n values
        """
        rows = {}
        for model_name, topn_results in results_by_model.items():
            rows[model_name] = {
                k: topn_results[k].get(metric, np.nan)
                for k in self.top_n_values
            }
        return pd.DataFrame(rows, index=self.top_n_values)

    def summary_table(
        self,
        results_by_model: Dict[str, Dict[int, Dict[str, float]]],
        k: int = 10,
    ) -> pd.DataFrame:
        """Return a DataFrame of all metrics at a single cutoff k for all models."""
        records = {}
        for model_name, topn_results in results_by_model.items():
            records[model_name] = topn_results.get(k, {})
        return pd.DataFrame(records).T
