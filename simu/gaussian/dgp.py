import numpy as np
from scipy.special import ndtr

from adaplan.planner import zup

I, P1, SIGNALS = 400, 12, (2.0, 3.0)
N_BOUNDARY, N_INTERIOR = 1, 487
DEPTH = {"A": 12.0, "B": 8.0, "C": 6.0, "D": 5.0}


def setting(name, mult=1.0):
    delta = np.concatenate([np.linspace(*SIGNALS, P1), np.zeros(N_BOUNDARY), -DEPTH[name] * np.ones(N_INTERIOR)])
    is_signal = np.arange(delta.size) < P1
    if mult != 1.0:
        delta[is_signal] *= mult
    return delta[:, None] / np.sqrt(I), is_signal


def simulate(mu, m, I, rng):
    lens = np.diff(np.concatenate([[0], m, [I]])).astype(float)
    Z = rng.standard_normal((lens.size,) + mu.shape)
    Z *= np.sqrt(lens)[:, None, None]
    Z += lens[:, None, None] * mu[None, :, :]
    return np.cumsum(Z, axis=0)


def signal_reward(mu, sel, is_signal, n, alpha):
    q = int(sel.sum())
    if not q:
        return 0.0
    z = np.sqrt(n) * mu[sel & is_signal] - zup(alpha / q)
    return float(ndtr(z).prod(axis=1).sum())
