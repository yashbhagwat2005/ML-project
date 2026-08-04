"""Abstract base class shared by all baseline recommenders."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd


class BaseRecommender(ABC):
    """
    Common interface for every baseline model.

    Subclasses must implement:
        fit(ratings_df, items_df)
        recommend(user_id, n, exclude) -> (item_list, score_list)
    """

    name: str = "BaseRecommender"

    # ------------------------------------------------------------------
    @abstractmethod
    def fit(self, ratings_df: pd.DataFrame, items_df: pd.DataFrame) -> None:
        """Train the model on the provided rating data."""

    @abstractmethod
    def recommend(
        self,
        user_id: int,
        n: int = 10,
        exclude: Optional[Set[int]] = None,
    ) -> Tuple[List[int], List[float]]:
        """
        Return (items, scores) for the top-n recommendations for user_id.
        Items in `exclude` must not appear in the output.
        """

    # ------------------------------------------------------------------
    def recommend_all(
        self,
        user_ids: List[int],
        n: int = 30,
        user_histories: Optional[Dict[int, List[int]]] = None,
    ) -> Tuple[Dict[int, List[int]], Dict[int, Dict[int, float]]]:
        """
        Run recommend() for every user and return consolidated dicts.

        Returns
        -------
        recommendations   : {user_id -> [item_id, ...]}
        predicted_ratings : {user_id -> {item_id -> score}}
        """
        recommendations: Dict[int, List[int]] = {}
        predicted_ratings: Dict[int, Dict[int, float]] = {}

        for uid in user_ids:
            exclude = set(user_histories[uid]) if user_histories and uid in user_histories else set()
            items, scores = self.recommend(uid, n=n, exclude=exclude)
            recommendations[uid] = items
            predicted_ratings[uid] = dict(zip(items, scores))

        return recommendations, predicted_ratings
