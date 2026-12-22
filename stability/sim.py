"""Provider game, ranking, exposure and stability margins (plan Sections 3-6).

Everything works on dense (users x items) matrices and is vectorised per evaluation.
Notation follows the plan: z_j = 1 if strategic provider j cheats, phi_j the detector flag,
w = (w1, w2, w3) the ranking policy, theta_k = 1 / log2(k + 1).
"""
from dataclasses import dataclass, field

import numpy as np


def position_weights(K):
    return 1.0 / np.log2(np.arange(1, K + 1) + 1.0)


@dataclass
class World:
    """Static data plus the parameters of the provider population."""
    s_hat: np.ndarray        # (m, n) predicted relevance
    r: np.ndarray            # (m, n) true quality
    owner: np.ndarray        # (n,) provider index
    n_providers: int
    strategic: np.ndarray    # (N,) bool
    K: int
    delta: float             # observed-score boost from cheating
    q: float                 # true-quality drop from cheating
    effort_cost: float       # c
    value: float             # v
    catch_rate: float        # a
    false_flag: float        # f
    # (m, n) bool, the videos each user may be shown (slate data). None = all videos (KuaiRec).
    # Rows of s_hat / r for non-candidates are never ranked: see minmax_rows and scores.
    cand: "np.ndarray | None" = None
    theta: np.ndarray = field(init=False)

    def __post_init__(self):
        self.theta = position_weights(self.K)


# ---------------------------------------------------------------------------
# Observed and true scores, detector
# ---------------------------------------------------------------------------

def observed_scores(world, z, users=None):
    """s_tilde = s_hat + delta * z[owner]  (only the platform sees this)."""
    s = world.s_hat if users is None else world.s_hat[users]
    return s + world.delta * z[world.owner][None, :]


def true_quality(world, z, users=None):
    """r_tilde = clip(r - q * z[owner], 0, 1)  (only users experience this)."""
    r = world.r if users is None else world.r[users]
    return np.clip(r - world.q * z[world.owner][None, :], 0.0, 1.0)


def draw_flags(world, z, rng):
    """phi_j ~ Bernoulli(a) for cheaters, Bernoulli(f) for honest providers (all providers)."""
    p = np.where(z == 1, world.catch_rate, world.false_flag)
    return (rng.random(world.n_providers) < p).astype(np.float64)


def minmax_rows(S, mask=None):
    """Row-wise min-max normalisation, in float32 (scores only feed rankings).

    With `mask` (bool, same shape) only the candidates take part in the minimum and maximum, and
    every non-candidate is set to -1, below the [0, 1] range of the candidates, so that
    `scores` can recognise it."""
    S = np.asarray(S, dtype=np.float32)
    if mask is None:
        lo = S.min(axis=1, keepdims=True)
        hi = S.max(axis=1, keepdims=True)
        return (S - lo) / np.maximum(hi - lo, np.float32(1e-12))
    big = np.float32(np.finfo(np.float32).max)
    lo = np.where(mask, S, big).min(axis=1, keepdims=True)
    hi = np.where(mask, S, -big).max(axis=1, keepdims=True)
    out = (S - lo) / np.maximum(hi - lo, np.float32(1e-12))
    return np.where(mask, out, np.float32(-1.0))


# ---------------------------------------------------------------------------
# Ranking and exposure
# ---------------------------------------------------------------------------

def scores(world, w, s_obs_norm, boost, flags):
    """score_ui = w1 norm_u(s_tilde) + w2 b_o(i) - w3 phi_o(i)   (plan Section 3.4)."""
    item_term = (w[1] * boost[world.owner] - w[2] * flags[world.owner]).astype(np.float32)
    S = np.float32(w[0]) * s_obs_norm + item_term[None, :]
    if world.cand is not None:      # a non-candidate (normalised value -1) is never ranked
        S = np.where(s_obs_norm >= 0, S, np.float32(-np.inf))
    return S


def top_k(S, K):
    """(rows, K) item indices, best first. Ties broken by item index for determinism."""
    part = np.argpartition(-S, K - 1, axis=1)[:, :K]
    vals = np.take_along_axis(S, part, axis=1)
    order = np.lexsort((part, -vals), axis=1)
    return np.take_along_axis(part, order, axis=1)


def exposure(world, lists):
    """Normalised exposure E_j = N e_j / sum_l e_l (mean 1 over providers)."""
    owners = world.owner[lists]                                   # (m, K)
    e = np.bincount(owners.ravel(), weights=np.broadcast_to(world.theta, owners.shape).ravel(),
                    minlength=world.n_providers)
    total = e.sum()
    return world.n_providers * e / total if total > 0 else e


def payoffs(world, E, z):
    """Pi_j = v E_j - c (1 - z_j)."""
    return world.value * E - world.effort_cost * (1.0 - z)


def margin(world, E, z):
    """Delta = mean payoff of honest strategic providers - mean payoff of cheating ones."""
    pi = payoffs(world, E, z)
    honest = world.strategic & (z == 0)
    cheat = world.strategic & (z == 1)
    if not honest.any() or not cheat.any():
        return np.nan
    return pi[honest].mean() - pi[cheat].mean()


def boost_from(E_prev):
    """b_j = 1 - E_j(t-1) / max_k E_k(t-1); zero in round 0 (E_prev is None)."""
    if E_prev is None:
        return None
    mx = E_prev.max()
    return 1.0 - E_prev / mx if mx > 0 else np.zeros_like(E_prev)


# ---------------------------------------------------------------------------
# Objectives (observable only) and metrics (true quality)
# ---------------------------------------------------------------------------

def gini(E):
    """sum_j sum_l |E_j - E_l| / (2 N^2 mean(E)), computed in O(N log N) from the sorted values."""
    E = np.sort(np.asarray(E, dtype=np.float64))
    n, total = len(E), E.sum()
    if total <= 0:
        return 0.0
    ranks = np.arange(1, n + 1)
    return float((2.0 * (ranks * E).sum() / (n * total)) - (n + 1.0) / n)


def observed_utility(world, lists, s_obs_norm):
    """F1: mean position-weighted normalised observed score of the lists."""
    vals = np.take_along_axis(s_obs_norm, lists, axis=1)
    return float((vals * world.theta).sum(1).mean() / world.theta.sum())


def true_ndcg(world, lists, r_true):
    """TrueNDCG@K on true quality r_tilde; IDCG from each user's best K true items."""
    gains = np.take_along_axis(r_true, lists, axis=1)
    dcg = (gains * world.theta).sum(1)
    ideal = np.sort(np.partition(r_true, r_true.shape[1] - world.K, axis=1)[:, -world.K:], axis=1)[:, ::-1]
    idcg = (ideal * world.theta).sum(1)
    return float(np.mean(np.where(idcg > 0, dcg / np.maximum(idcg, 1e-12), 0.0)))


def coverage(E):
    return float((E > 0).mean())


# ---------------------------------------------------------------------------
# Strategy update: imitation (Fermi) dynamics
# ---------------------------------------------------------------------------

def imitation_update(world, z, pi, eta, beta, rng):
    """Each strategic provider revises with prob eta; copies a random strategic provider k
    with probability 1 / (1 + exp(-beta (pi_k - pi_j)))."""
    z = z.copy()
    strategic = np.flatnonzero(world.strategic)
    revise = strategic[rng.random(len(strategic)) < eta]
    if len(revise) == 0:
        return z
    models = rng.choice(strategic, size=len(revise))
    p = 1.0 / (1.0 + np.exp(np.clip(-beta * (pi[models] - pi[revise]), -500, 500)))
    adopt = rng.random(len(revise)) < p
    z_new = z.copy()
    z_new[revise[adopt]] = z[models[adopt]]
    return z_new
