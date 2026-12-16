"""Closed-form stability results (plan Section 5) and the frozen-exposure simulation.

Closed-form model (plan 5.2): unflagged honest exposure E0, cheating multiplies unflagged
exposure by (1 + kappa), a flag cuts exposure by a fraction P, exposures do not depend on x.
With c_hat = c / (v E0):
    Delta / (v E0) = P [(1 + kappa) a - f] - kappa - c_hat            (scaled margin)
    P* = (kappa + c_hat) / ((1 + kappa) a - f)                        (Proposition 2)
    a = f  =>  Delta < 0 for every P                                  (Proposition 3)
"""
import numpy as np


def scaled_margin(P, a, f, kappa=0.0, c_hat=0.2):
    return P * ((1.0 + kappa) * a - f) - kappa - c_hat


def min_penalty(a, f, kappa=0.0, c_hat=0.2):
    """P* of Proposition 2; inf when (1 + kappa) a <= f (no penalty can work)."""
    denom = (1.0 + kappa) * a - f
    return (kappa + c_hat) / denom if denom > 0 else np.inf


def honesty_attainable(a, f, kappa=0.0, c_hat=0.2):
    """P* < 1  <=>  a - f > kappa (1 - a) + c_hat."""
    return a - f > kappa * (1.0 - a) + c_hat


def replicator_step(x, pi_h, pi_c, background=1.0):
    """Discrete replicator update of plan 4.2 with background fitness B."""
    num = x * (pi_h + background)
    return num / (num + (1.0 - x) * (pi_c + background))


def frozen_simulation(n_providers, rounds, P, a, f, kappa, c_hat, eta, beta, x0, seed):
    """Imitation dynamics with exposures fixed by the closed-form model (sanity check 1).

    Returns (honest share per round, measured margin per round). v E0 = 1.
    """
    rng = np.random.default_rng(seed)
    z = (rng.random(n_providers) >= x0).astype(float)          # 1 = cheat
    shares, margins = [], []
    for _ in range(rounds):
        flags = rng.random(n_providers) < np.where(z == 1, a, f)
        E = (1.0 + kappa * z) * (1.0 - P * flags)
        pi = E - c_hat * (1.0 - z)
        honest, cheat = z == 0, z == 1
        margins.append(pi[honest].mean() - pi[cheat].mean() if honest.any() and cheat.any() else np.nan)
        shares.append(float(honest.mean()))
        revise = np.flatnonzero(rng.random(n_providers) < eta)
        if len(revise):
            models = rng.integers(0, n_providers, size=len(revise))
            p = 1.0 / (1.0 + np.exp(-beta * (pi[models] - pi[revise])))
            adopt = rng.random(len(revise)) < p
            z_new = z.copy()
            z_new[revise[adopt]] = z[models[adopt]]
            z = z_new
    return np.array(shares), np.array(margins)
