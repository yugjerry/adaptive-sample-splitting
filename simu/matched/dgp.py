from functools import lru_cache

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr

from adaplan.planner import zup

M, P1, STRENGTH = 1000, 12, (1.5, 3.5)
SIGMA, GAMMA_GEN, GAMMA, CLIP = 4.0, 2.0, 2.0, 2.7
I = {"A": 2000, "B": 1200, "C": 700, "D": 450}


@lru_cache(maxsize=128)
def moments(theta, ngrid=60001):
    kg = GAMMA_GEN / (1 + GAMMA_GEN)
    s = SIGMA * np.sqrt(2.0)
    y = np.linspace(min(theta - 1, theta + 1) - 12 * s, max(theta - 1, theta + 1) + 12 * s, ngrid)
    dens = (kg * np.exp(-0.5 * ((y - theta - 1) / s) ** 2)
            + (1 - kg) * np.exp(-0.5 * ((y - theta + 1) / s) ** 2)) / (s * np.sqrt(2 * np.pi))
    w = dens * (y[1] - y[0])
    q = np.minimum(np.abs(y) / CLIP, 1.0)
    xi = np.sign(y) * q
    return dict(E_xi=np.sum(w * xi), E_q=np.sum(w * q), E_q2=np.sum(w * q * q), E_xiq=np.sum(w * xi * q),
                E_q3=np.sum(w * q ** 3), E_xiq2=np.sum(w * xi * q * q), E_q4=np.sum(w * q ** 4))


def strength(theta):
    b = 2 * GAMMA / (1 + GAMMA) - 1
    mo = moments(theta)
    mu = mo["E_xi"] - b * mo["E_q"]
    e2 = mo["E_q2"] - 2 * b * mo["E_xiq"] + b * b * mo["E_q2"]
    return mu / np.sqrt(e2 - mu * mu)


@lru_cache(maxsize=None)
def _signals(n_pairs, mult):
    targets = np.linspace(mult * STRENGTH[0], mult * STRENGTH[1], P1)
    return tuple(brentq(lambda t: strength(t) - z / np.sqrt(n_pairs), 0.0, 8.0, xtol=1e-7) for z in targets)


def setting(name, mult=1.0):
    theta = np.concatenate([np.round(np.array(_signals(I[name], mult)), 4), np.zeros(M - P1)])
    return theta, np.arange(M) < P1


def simulate(theta, n_pairs, m, rng):
    edges = np.concatenate([[0], m, [n_pairs]])
    out = {key: np.empty((edges.size - 1, theta.size)) for key in ("Y", "xi", "q", "q2", "xiq")}
    U = np.where(rng.random(n_pairs) < GAMMA_GEN / (1 + GAMMA_GEN), 1.0, -1.0)
    for b in range(edges.size - 1):
        a, e = edges[b], edges[b + 1]
        Y = rng.standard_normal((e - a, theta.size))
        Y *= SIGMA * np.sqrt(2.0)
        Y += theta[None, :]
        Y += U[a:e, None]
        q = np.minimum(np.abs(Y) / CLIP, 1.0)
        sg = np.sign(Y)
        out["Y"][b], out["xi"][b], out["q"][b] = Y.sum(0), (sg * q).sum(0), q.sum(0)
        q2 = q * q
        out["q2"][b], out["xiq"][b] = q2.sum(0), (sg * q2).sum(0)
    return {key: np.cumsum(v, axis=0) for key, v in out.items()}


def reject_prob(mo, n, a, d, bG, vG):
    Ew = d * mo["E_xi"] - bG * mo["E_q"]
    Ew2 = mo["E_q2"] - 2 * bG * d * mo["E_xiq"] + bG * bG * mo["E_q2"]
    Ev, Ev2 = mo["E_q2"], mo["E_q4"]
    Ewv = d * mo["E_xiq2"] - bG * mo["E_q3"]
    Vw, Vv, Cwv = Ew2 - Ew ** 2, Ev2 - Ev ** 2, Ewv - Ew * Ev
    cn = zup(a) * np.sqrt(vG / n)
    mean_f = Ew - cn * np.sqrt(Ev)
    var_f = Vw - (cn / np.sqrt(Ev)) * Cwv + (cn ** 2 / (4 * Ev)) * Vv
    return ndtr(np.sqrt(n) * mean_f / np.sqrt(np.maximum(var_f, 1e-300)))


class Truth:
    def __init__(self, theta, is_signal, test, alpha):
        self.signals = is_signal
        moments_by_signal = [moments(t) for t in theta[is_signal]]
        self.mom = {key: np.array([mo[key] for mo in moments_by_signal]) for key in moments_by_signal[0]}
        self.test, self.alpha = test, alpha

    def signal_reward(self, sel, d, n):
        q = int(sel.sum())
        if not q:
            return 0.0
        p = reject_prob(self.mom, n, self.alpha / q, d[self.signals], self.test.bG, self.test.vG)
        return float(p[sel[self.signals]].sum())
