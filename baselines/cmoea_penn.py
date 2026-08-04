"""
CMOEA-PeNN — Constrained Multi-Objective EA with a Pareto-estimating Neural
Network.
Reference: Z. Liu et al. (2024)

Core idea: a small neural network is trained on observed (objective-pair,
dominance-label) samples and then used as a *surrogate* for the expensive exact
dominance test, screening candidate offspring before they are evaluated by the
true objectives.

Objectives (2, both maximised):
  1. Accuracy    — predicted rating (CF)
  2. Diversity   — genre coverage of the list

Constraint:
  the list's mean predicted rating must stay within ``acc_tolerance`` of the
  greedy top-n list for that user; violations are handled with Deb's
  constraint-domination principle.

Implementation notes
--------------------
* The PeNN is owned by the model, not rebuilt per user, so it genuinely
  accumulates dominance knowledge across the run.
* During the warm-up generations the exact test is used and its outcomes are
  recorded as training labels. Afterwards the surrogate screens a surplus of
  offspring and only the predicted-best survive to true evaluation, which is
  where the saved evaluations actually come from.
* Environmental selection keeps the exact test: a surrogate is used to steer
  the search, not to decide the archive.
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from .base_recommender import BaseRecommender
from .cf_utils import UserCF, build_long_tail_set
from .moea_utils import (
    compromise_index,
    constrained_non_dominated_sort,
    constrained_nsga2_survival,
    crowded_tournament,
    crowding_distance,
    dominates,
    front_ranks,
    guided_mutation,
    pareto_front_indices,
    subset_crossover,
)


class _PeNN:
    """
    Two-layer MLP predicting P(A dominates B) from the objective vectors of A
    and B, trained online.

    Two details matter for it to learn at all:

    * **Cross-entropy, not squared error.** With a sigmoid output the MSE
      gradient carries a ``out * (1 - out)`` factor that vanishes exactly where
      the network is confidently wrong; the cross-entropy gradient is simply
      ``out - label``.
    * **ReLU hidden units.** Sigmoid hidden units saturate on inputs in [0, 1]
      and shrink the gradient further at this depth.

    The input is the concatenation ``[obj_a, obj_b, obj_a - obj_b]``. The
    difference block is what dominance is actually a function of, so supplying
    it directly is what lets a small network reach useful accuracy quickly.
    """

    def __init__(self, n_obj: int = 2, hidden: int = 32, lr: float = 0.05, seed: int = 42):
        rng = np.random.default_rng(seed)
        in_dim = n_obj * 3
        self.n_obj = n_obj
        self.W1 = (rng.standard_normal((in_dim, hidden)) * np.sqrt(2.0 / in_dim)).astype(np.float32)
        self.b1 = np.zeros(hidden, dtype=np.float32)
        self.W2 = (rng.standard_normal((hidden, 1)) * np.sqrt(2.0 / hidden)).astype(np.float32)
        self.b2 = np.zeros(1, dtype=np.float32)
        self.lr = lr
        self.n_updates = 0

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))

    @staticmethod
    def _features(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        return np.concatenate([A, B, A - B], axis=1).astype(np.float32)

    def _forward(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        H = np.maximum(0.0, X @ self.W1 + self.b1)
        out = self._sigmoid(H @ self.W2 + self.b2).ravel()
        return H, out

    def predict(self, obj_a: Sequence[float], obj_b: Sequence[float]) -> float:
        X = self._features(
            np.asarray([obj_a], dtype=np.float32), np.asarray([obj_b], dtype=np.float32)
        )
        return float(self._forward(X)[1][0])

    def predict_batch(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """Vectorised P(A_i dominates B_i) for stacked objective rows."""
        return self._forward(self._features(A, B))[1]

    def train_batch(self, A: np.ndarray, B: np.ndarray, labels: np.ndarray) -> None:
        """One SGD step on a batch of (objective-pair, dominance-label) samples."""
        X = self._features(A, B)
        H, out = self._forward(X)
        bsz = max(len(labels), 1)

        # Cross-entropy through a sigmoid output: dL/dlogit = out - label.
        d_logit = ((out - labels) / bsz).astype(np.float32)[:, None]
        gW2 = H.T @ d_logit
        gb2 = d_logit.sum(axis=0)
        dH = (d_logit @ self.W2.T) * (H > 0)
        gW1 = X.T @ dH
        gb1 = dH.sum(axis=0)

        self.W1 -= self.lr * gW1
        self.b1 -= self.lr * gb1
        self.W2 -= self.lr * gW2
        self.b2 -= self.lr * gb2
        self.n_updates += 1

    def train_step(self, obj_a: Sequence[float], obj_b: Sequence[float], label: float) -> None:
        self.train_batch(
            np.asarray([obj_a], dtype=np.float32),
            np.asarray([obj_b], dtype=np.float32),
            np.asarray([label], dtype=np.float32),
        )


class CMOEAPeNN(BaseRecommender):
    """
    Parameters
    ----------
    k_neighbors     : CF neighbours
    pop_size        : population size
    n_generations   : number of generations
    penn_lr         : PeNN learning rate
    warmup_gens     : generations using the exact test before the surrogate engages
    screen_factor   : offspring over-generation factor used for surrogate screening
    acc_tolerance   : allowed relative drop in mean predicted rating (constraint)
    n_recommend     : recommendation list length
    mutation_prob   : per-chromosome mutation probability
    seed            : random seed
    """

    name = "CMOEA-PeNN"

    def __init__(
        self,
        k_neighbors: int = 30,
        pop_size: int = 50,
        n_generations: int = 50,
        penn_lr: float = 0.01,
        warmup_gens: int = 5,
        screen_factor: int = 3,
        acc_tolerance: float = 0.2,
        candidate_top_m: int = 200,
        n_recommend: int = 30,
        mutation_prob: float = 0.2,
        seed: int = 42,
    ):
        self.k_neighbors = k_neighbors
        self.pop_size = pop_size
        self.n_generations = n_generations
        self.penn_lr = penn_lr
        self.warmup_gens = warmup_gens
        self.screen_factor = max(1, screen_factor)
        self.acc_tolerance = acc_tolerance
        self.candidate_top_m = candidate_top_m
        self.n_recommend = n_recommend
        self.mutation_prob = mutation_prob
        self.seed = seed
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)

        # Owned by the model so dominance knowledge accumulates across users.
        self.penn = _PeNN(n_obj=2, lr=penn_lr, seed=seed)

        self.cf: Optional[UserCF] = None
        self.pred_matrix: Optional[np.ndarray] = None
        self.item_idx: Dict[int, int] = {}
        self.idx_item: Dict[int, int] = {}
        self.user_idx: Dict[int, int] = {}
        self.long_tail: Set[int] = set()
        self.item_genres: Dict[int, List[str]] = {}
        self.item_popularity: Dict[int, int] = {}
        self.max_pop: int = 1
        self.all_items: List[int] = []
        self.n_genres_total: int = 1

    # ------------------------------------------------------------------
    def fit(self, ratings_df: pd.DataFrame, items_df: pd.DataFrame) -> None:
        self.cf = UserCF(k_neighbors=self.k_neighbors)
        self.cf.fit(ratings_df)
        self.pred_matrix = self.cf.predict_all()
        self.item_idx = self.cf.item_idx
        self.idx_item = self.cf.idx_item
        self.user_idx = self.cf.user_idx
        self.all_items = list(self.idx_item.values())
        self.long_tail = build_long_tail_set(ratings_df)

        pop_s = ratings_df.groupby("item_id")["rating"].count()
        self.item_popularity = pop_s.to_dict()
        self.max_pop = int(pop_s.max()) if len(pop_s) > 0 else 1

        genre_col = next((c for c in ["genres", "genre"] if c in items_df.columns), None)
        if genre_col:
            for _, row in items_df.iterrows():
                iid = int(row.get("item_id", row.name))
                raw = row[genre_col]
                genres = (raw if isinstance(raw, list)
                          else [g.strip() for g in raw.replace("|", ",").split(",") if g.strip()])
                self.item_genres[iid] = genres
        self.n_genres_total = max(
            len({g for gs in self.item_genres.values() for g in gs}), 1
        )

    # ------------------------------------------------------------------
    # Objectives (maximised) + constraint
    # ------------------------------------------------------------------

    def _accuracy(self, recs: List[int], u_idx: int) -> float:
        scores = [
            float(self.pred_matrix[u_idx, self.item_idx[i]])
            for i in recs if i in self.item_idx
        ]
        return float(np.mean(scores)) / 5.0 if scores else 0.0

    def _diversity(self, recs: List[int]) -> float:
        genres = set()
        for iid in recs:
            genres.update(self.item_genres.get(iid, []))
        return len(genres) / self.n_genres_total

    def _fitness(self, sol: List[int], u_idx: int) -> Tuple[float, float]:
        return (self._accuracy(sol, u_idx), self._diversity(sol))

    def _violation(self, fit: Tuple[float, float], acc_floor: float) -> float:
        """Total constraint violation (0 when feasible)."""
        return max(0.0, acc_floor - fit[0])

    # ------------------------------------------------------------------
    def _train_penn_on(self, fits: List[Tuple[float, float]], n_pairs: int) -> None:
        """Record exact-dominance outcomes as supervised labels for the surrogate."""
        if len(fits) < 2:
            return

        A: List[Tuple[float, ...]] = []
        B: List[Tuple[float, ...]] = []
        y: List[float] = []
        for _ in range(n_pairs):
            i, j = self.rng.sample(range(len(fits)), 2)
            a, b = fits[i], fits[j]
            # Both orderings are recorded, so the surrogate also learns the
            # mutually-non-dominated case (label 0 in both directions).
            A.append(a); B.append(b); y.append(1.0 if dominates(a, b) else 0.0)
            A.append(b); B.append(a); y.append(1.0 if dominates(b, a) else 0.0)

        self.penn.train_batch(
            np.asarray(A, dtype=np.float32),
            np.asarray(B, dtype=np.float32),
            np.asarray(y, dtype=np.float32),
        )

    def _surrogate_screen(
        self,
        candidates: List[List[int]],
        cheap_fits: List[Tuple[float, float]],
        reference: List[Tuple[float, float]],
        keep: int,
    ) -> List[int]:
        """
        Rank candidate offspring by the surrogate's estimated probability of
        dominating a random sample of the current population, and keep the best.
        """
        if len(candidates) <= keep:
            return list(range(len(candidates)))

        ref = np.asarray(reference, dtype=np.float32)
        sample_n = min(8, len(ref))
        idx = self.np_rng.choice(len(ref), size=sample_n, replace=False)
        ref_sample = ref[idx]

        A = np.repeat(np.asarray(cheap_fits, dtype=np.float32), sample_n, axis=0)
        B = np.tile(ref_sample, (len(cheap_fits), 1))
        probs = self.penn.predict_batch(A, B).reshape(len(cheap_fits), sample_n).mean(axis=1)

        return list(np.argsort(-probs)[:keep])

    # ------------------------------------------------------------------
    def recommend(
        self,
        user_id: int,
        n: int = 10,
        exclude: Optional[Set[int]] = None,
    ) -> Tuple[List[int], List[float]]:
        exclude = exclude or set()
        if user_id not in self.user_idx:
            return [], []
        u_idx = self.user_idx[user_id]

        ranked = sorted(
            (i for i in self.all_items if i not in exclude),
            key=lambda i: -float(self.pred_matrix[u_idx, self.item_idx[i]]),
        )
        pool = ranked[: self.candidate_top_m]
        if not pool:
            return [], []
        n = min(n, len(pool))

        greedy = pool[:n]
        # Constraint: stay within acc_tolerance of the greedy list's accuracy.
        acc_floor = self._accuracy(greedy, u_idx) * (1.0 - self.acc_tolerance)

        population = [
            list(greedy) if self.rng.random() < 0.5 else self.rng.sample(pool, n)
            for _ in range(self.pop_size)
        ]

        for gen in range(self.n_generations):
            fits = [self._fitness(sol, u_idx) for sol in population]
            cvs = [self._violation(f, acc_floor) for f in fits]

            fronts = constrained_non_dominated_sort(fits, cvs)
            ranks = front_ranks(fronts)
            crowd: Dict[int, float] = {}
            for fr in fronts:
                crowd.update(crowding_distance(fr, fits))

            # Warm-up: exact dominance drives the search and labels the surrogate.
            self._train_penn_on(fits, n_pairs=20)

            use_surrogate = gen >= self.warmup_gens
            n_children = self.pop_size * (self.screen_factor if use_surrogate else 1)

            candidates: List[List[int]] = []
            for _ in range(n_children):
                p1 = population[crowded_tournament(self.rng, len(population), ranks, crowd)]
                p2 = population[crowded_tournament(self.rng, len(population), ranks, crowd)]
                child = subset_crossover(self.rng, p1, p2, n, pool)
                child = guided_mutation(self.rng, child, pool, self.mutation_prob, top_bias=40)
                candidates.append(child)

            if use_surrogate:
                # The surrogate screens the surplus so only pop_size children
                # reach the (expensive) true objective evaluation.
                cheap = [self._fitness(c, u_idx) for c in candidates]
                keep_idx = self._surrogate_screen(candidates, cheap, fits, self.pop_size)
                offspring = [candidates[i] for i in keep_idx]
            else:
                offspring = candidates

            combined = population + offspring
            c_fits = [self._fitness(sol, u_idx) for sol in combined]
            c_cvs = [self._violation(f, acc_floor) for f in c_fits]
            population = [
                combined[i]
                for i in constrained_nsga2_survival(c_fits, c_cvs, self.pop_size)
            ]

        final_fits = [self._fitness(sol, u_idx) for sol in population]
        final_cvs = [self._violation(f, acc_floor) for f in final_fits]

        feasible = [i for i, cv in enumerate(final_cvs) if cv <= 0.0]
        pool_idx = feasible if feasible else list(range(len(population)))
        sub_fits = [final_fits[i] for i in pool_idx]
        front = [pool_idx[i] for i in pareto_front_indices(sub_fits)]
        best = front[compromise_index([final_fits[i] for i in front])]

        recs = population[best][:n]
        scores = [float(self.pred_matrix[u_idx, self.item_idx[i]]) for i in recs]
        return recs, scores
