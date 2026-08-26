"""
CAPE — Capacity-Aware Progressive Exposure equity.

OMNI-BAR's third objective (f3), replacing the previous HDB x GEP x Quality
formulation. Specified in "A New Fairness Objective Function for the OMNI-BAR
Pipeline" (CAPE report, August 2026); equation numbers below refer to it.

Why this and not the old objective
----------------------------------
The previous f3 was a function of f1 (DOPM) and f2 (Serendipity) -- HDB is
their harmonic mean -- so it added no dominance information and collapsed the
Pareto front. CAPE reuses none of DOPM, Serendipity, GEP or Quality. It is
built from three quantities none of them touch:

  * addressable demand d(i)  -- how many users' candidate pools contain i.
    A property of the RETRIEVAL stage, not of the item's rating history.
  * realised exposure eps(i) -- position-weighted attention actually served
    so far, across users. This makes fairness a property of the joint
    allocation rather than of a single list.
  * genre calibration        -- the list's attention split across genres vs a
    catalogue/user blend. This is the quantity the reported Fairness metric
    measures, which nothing in OMNI-BAR previously optimised.

Structure (CAPE report Part D)
------------------------------
  Stage 1  position-weighted exposure  p_k = 1/log2(1+k), budget B      Eq. 22-23
  Stage 2  addressable demand d(i), reachable set R                     Eq. 24
  Stage 3  merit-neutral entitlement + water-filling capacity projection Eq. 25-27
  Stage 4  saturation sigma = eps/tau, relief kernel w = (1+sigma)^-gamma Eq. 28
  Stage 5  Component I  F_E : rank-elastic, feasibility-normalised equity Eq. 29-31
  Stage 6  Component II F_C : dual-anchored genre calibration            Eq. 32-34
  Stage 7  Component III F_A: catalogue activation                       Eq. 35
  Stage 8  self-annealing power mean, exponent rho = 1 - 2*Gini          Eq. 36-38
  Stage 9  freeze within a user, commit between users

Usage (mirrors the report's Algorithm 4 phases)::

    fair = CAPEFairness().fit(pools, item_genres, user_histories, K)
    ...
    fair.begin_user(u)                     # Phase 2: freeze state, cache
    fair.compute_fairness(chromosome, u)   # Phase 3: called inside the GA
    fair.commit(u, chosen_list)            # Phase 4: after the Pareto pick

``compute_fairness`` deliberately takes only ``(chromosome, user_idx)`` -- it
never receives DOPM or serendipity scores, which is structural proof that it is
not a re-mix of the other two objectives.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np


class CAPEFairness:
    """Capacity-Aware Progressive Exposure equity (CAPE).

    Parameters follow the report's Section 5.14 defaults.

    beta   : entitlement dial. 0 = strict equality across reachable items,
             1 = demand-proportional equity.
    gamma  : relief decay. Higher concentrates help on the most starved items.
    eta    : calibration anchor. 0 = pure catalogue supply (producer view),
             1 = pure user history (consumer view).
    delta  : activation width. Smaller = stricter "first touch only".
    lambdas: (equity, calibration, activation) weights; must sum to 1.
    eps0   : numerical floor, also the denominator guard.
    """

    def __init__(
        self,
        beta: float = 0.0,
        gamma: float = 1.5,
        eta: float = 0.5,
        delta: float = 0.25,
        lambdas: Sequence[float] = (0.5, 0.3, 0.2),
        eps0: float = 1e-6,
    ):
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.eta = float(eta)
        self.delta = float(delta)
        lam = np.asarray(lambdas, dtype=np.float64)
        self.lambdas = lam / lam.sum()
        self.eps0 = float(eps0)

        self._is_fit = False
        # per-user cache populated by begin_user()
        self._cur_user: Optional[int] = None
        self._omega: Dict[int, float] = {}
        self._activation: Dict[int, float] = {}
        self._g_min = 0.0
        self._g_max = 0.0
        self._pi: Dict[str, float] = {}

    # ------------------------------------------------------------------
    # Phase 1 — offline pre-computation (once, before the GA)
    # ------------------------------------------------------------------
    def fit(
        self,
        pools: Dict[int, Sequence[int]],
        item_genres: Dict[int, List[str]],
        user_histories: Dict[int, Iterable[int]],
        K: int,
    ) -> "CAPEFairness":
        """Pre-compute everything that does not depend on the chromosome.

        pools          : {user_idx -> candidate pool (item_idx list)} for every
                         user that will be served. Determines d(i) and R.
        item_genres    : {item_idx -> [genre, ...]}
        user_histories : {user_idx -> iterable of item_idx} (training only)
        K              : recommendation list length
        """
        self.K = int(K)
        self.item_genres = item_genres

        # --- Stage 1: position weights and the round budget (Eq. 22-23) ---
        self.p = np.array([1.0 / math.log2(1.0 + k) for k in range(1, self.K + 1)])
        self.p_sum = float(self.p.sum())
        m = len(pools)
        self.B = m * self.p_sum

        # --- Stage 2: addressable demand and reachable set (Eq. 24) ---
        demand: Dict[int, int] = {}
        for pool in pools.values():
            for item in pool:
                demand[int(item)] = demand.get(int(item), 0) + 1
        self.demand = demand
        self.reachable = [i for i, d in demand.items() if d > 0]

        # --- Stage 3: entitlement + water-filling projection (Eq. 25-27) ---
        d_arr = np.array([demand[i] for i in self.reachable], dtype=np.float64)
        w = d_arr ** self.beta if self.beta != 0.0 else np.ones_like(d_arr)
        tau_tilde = self.B * w / w.sum()
        ceiling = self.p[0] * d_arr                      # c(i) = p_1 * d(i)

        tau = self._water_fill(tau_tilde, ceiling, self.B)
        self.tau = {i: float(t) for i, t in zip(self.reachable, tau)}

        # --- Stage 6 inputs: catalogue genre supply, multiplicity-corrected ---
        self.all_genres = sorted({g for gs in item_genres.values() for g in gs})
        self.supply = self._genre_share(item_genres.keys())

        # per-user history genre share -> dual anchor pi_u (Eq. 33)
        self.pi_by_user: Dict[int, Dict[str, float]] = {}
        for u in pools:
            hist = list(user_histories.get(u, []))
            h_u = self._genre_share(hist) if hist else dict(self.supply)
            self.pi_by_user[u] = {
                g: (1.0 - self.eta) * self.supply.get(g, 0.0) + self.eta * h_u.get(g, 0.0)
                for g in self.all_genres
            }

        # --- state (Stage 9) ---
        self.exposure: Dict[int, float] = {i: 0.0 for i in self.reachable}
        self.gini = 0.0
        self.rho = 1.0

        self._is_fit = True
        return self

    # ------------------------------------------------------------------
    @staticmethod
    def _water_fill(tau_tilde: np.ndarray, ceiling: np.ndarray, B: float) -> np.ndarray:
        """Capacity projection (Eq. 27): tau(i) = min(c(i), theta* * tau~(i)).

        theta* is the unique root of sum_i min(c(i), theta*tau~(i)) = B, found by
        sorting the breakpoints c(i)/tau~(i) and scanning once -- O(n log n).
        """
        if ceiling.sum() <= B:
            # Budget exceeds total capacity: everything saturates (Prop. 1's
            # precondition fails). Every item gets its ceiling.
            return ceiling.copy()

        safe = np.where(tau_tilde > 0, tau_tilde, np.inf)
        ratio = ceiling / safe                       # breakpoint per item
        order = np.argsort(ratio)
        r_sorted = ratio[order]
        c_sorted = ceiling[order]
        t_sorted = tau_tilde[order]

        prefix_c = np.concatenate([[0.0], np.cumsum(c_sorted)])
        total_t = t_sorted.sum()
        suffix_t = total_t - np.concatenate([[0.0], np.cumsum(t_sorted)])

        theta = None
        for k in range(len(r_sorted) + 1):
            # k items saturated (the k smallest ratios)
            rem = B - prefix_c[k]
            if suffix_t[k] <= 0:
                continue
            cand = rem / suffix_t[k]
            lo = r_sorted[k - 1] if k > 0 else 0.0
            hi = r_sorted[k] if k < len(r_sorted) else np.inf
            if lo <= cand <= hi:
                theta = cand
                break
        if theta is None:                            # numerical fallback
            theta = B / max(total_t, 1e-12)

        return np.minimum(ceiling, theta * tau_tilde)

    def _genre_share(self, items: Iterable[int]) -> Dict[str, float]:
        """Multiplicity-corrected genre share (Eq. 32 form, unweighted)."""
        acc: Dict[str, float] = {}
        total = 0.0
        for item in items:
            genres = self.item_genres.get(int(item), [])
            if not genres:
                continue
            share = 1.0 / len(genres)
            for g in genres:
                acc[g] = acc.get(g, 0.0) + share
            total += 1.0
        if total <= 0:
            return {}
        return {g: v / total for g, v in acc.items()}

    # ------------------------------------------------------------------
    # Phase 2 — per user, before the GA run (state frozen)
    # ------------------------------------------------------------------
    def begin_user(self, user_idx: int, candidate_pool: Sequence[int]) -> None:
        """Freeze the exposure state and cache everything the GA loop needs."""
        if not self._is_fit:
            raise RuntimeError("CAPEFairness.fit() must be called before begin_user().")

        self._cur_user = int(user_idx)
        self._pi = self.pi_by_user.get(int(user_idx), self.supply)

        omega, activation = {}, {}
        for item in candidate_pool:
            i = int(item)
            tau_i = self.tau.get(i, 0.0)
            if tau_i > 0.0:
                sigma = self.exposure.get(i, 0.0) / tau_i
                omega[i] = (1.0 + sigma) ** (-self.gamma)          # Eq. 28
                activation[i] = math.exp(
                    -self.exposure.get(i, 0.0) / (self.delta * tau_i)
                )                                                   # Eq. 35
            else:
                # tau = 0 -> sigma = +inf -> no relief, no activation credit.
                omega[i] = 0.0
                activation[i] = 0.0
        self._omega = omega
        self._activation = activation

        # Attainable range of the relief gain on THIS pool (Eq. 30), by the
        # rearrangement inequality: best = top-K weights paired with top ranks.
        vals = sorted(omega.values(), reverse=True)
        k = min(self.K, len(vals))
        if k == 0:
            self._g_max = self._g_min = 0.0
            return
        self._g_max = float(np.dot(self.p[:k], vals[:k]))
        self._g_min = float(np.dot(self.p[:k], sorted(vals)[:k]))

    # ------------------------------------------------------------------
    # Phase 3 — fitness of one chromosome (inside the GA loop)
    # ------------------------------------------------------------------
    def compute_fairness(self, chromosome: Sequence[int], user_idx: int = None) -> float:
        """CAPE score of one recommendation list. Returns a scalar in (0, 1]."""
        if not chromosome:
            return 0.0
        if self._cur_user is None:
            raise RuntimeError("begin_user() must be called before compute_fairness().")

        items = [int(i) for i in chromosome][: self.K]
        n = len(items)
        p = self.p[:n]

        # --- Component I: exposure equity (Eq. 29-31) ---
        gain = float(sum(p[k] * self._omega.get(items[k], 0.0) for k in range(n)))
        span = self._g_max - self._g_min
        if span < self.eps0:
            f_e = 1.0
        else:
            f_e = (gain - self._g_min) / (span + self.eps0)
        f_e = min(max(f_e, 0.0), 1.0)

        # --- Component II: dual-anchored genre calibration (Eq. 32-34) ---
        q: Dict[str, float] = {}
        p_total = float(p.sum())
        for k in range(n):
            genres = self.item_genres.get(items[k], [])
            if not genres:
                continue
            share = p[k] / len(genres)
            for g in genres:
                q[g] = q.get(g, 0.0) + share
        if p_total > 0:
            q = {g: v / p_total for g, v in q.items()}
        deviation = sum(
            abs(q.get(g, 0.0) - self._pi.get(g, 0.0))
            for g in set(q) | set(self._pi)
        )
        f_c = min(max(1.0 - 0.5 * deviation, 0.0), 1.0)

        # --- Component III: catalogue activation (Eq. 35) ---
        f_a = float(sum(p[k] * self._activation.get(items[k], 0.0) for k in range(n)))
        f_a = min(max(f_a / p_total if p_total > 0 else 0.0, 0.0), 1.0)

        # --- Stage 8: self-annealing power mean (Eq. 38) ---
        return self._power_mean((f_e, f_c, f_a))

    def _power_mean(self, components: Sequence[float]) -> float:
        """Weighted generalised power mean with exponent rho (Eq. 38)."""
        vals = np.maximum(np.asarray(components, dtype=np.float64), self.eps0)
        rho = self.rho
        if abs(rho) < 1e-9:                      # limiting case: geometric mean
            return float(np.exp(np.sum(self.lambdas * np.log(vals))))
        return float(np.sum(self.lambdas * vals ** rho) ** (1.0 / rho))

    # ------------------------------------------------------------------
    # Phase 4 — commit after the user's Pareto solution is chosen
    # ------------------------------------------------------------------
    def commit(self, user_idx: int, chosen_list: Sequence[int]) -> None:
        """Add this user's served exposure to the state and re-anneal rho."""
        for k, item in enumerate(list(chosen_list)[: self.K]):
            i = int(item)
            if i in self.exposure:
                self.exposure[i] += float(self.p[k])
        self.gini = self._gini(np.fromiter(self.exposure.values(), dtype=np.float64))
        self.rho = 1.0 - 2.0 * self.gini            # Eq. 37
        self._cur_user = None

    @staticmethod
    def _gini(values: np.ndarray) -> float:
        """Gini of the realised exposure vector (Eq. 36)."""
        if values.size == 0:
            return 0.0
        total = values.sum()
        if total <= 0:
            return 0.0
        x = np.sort(values)
        n = x.size
        r = np.arange(1, n + 1)
        return float(max(0.0, min(1.0, (2.0 * np.sum(r * x) - (n + 1) * total) / (n * total))))


#: Backwards-compatible alias -- the old class name used by earlier revisions.
FairnessObjective = CAPEFairness
