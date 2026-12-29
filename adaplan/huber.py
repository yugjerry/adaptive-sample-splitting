import numpy as np
from scipy.special import ndtr
from .scores import ScorePlanner
from .planner import METHOD, zup, holm_reject

KEYS = ("xi", "q", "q2", "xiq")


class Huber:
    def __init__(self, gamma, meth=METHOD):
        k = gamma / (1 + gamma)
        self.bG, self.vG, self.meth = 2 * k - 1, 4 * k / (1 + gamma), meth

    def statistics(self, y, clip):
        xi = np.clip(y / clip, -1, 1)
        q = np.abs(xi)
        return self._moments(xi.sum(0), q.sum(0), (q * q).sum(0), (xi * q).sum(0), 1, len(y))

    def summaries(self, S, a, b, d, size):
        xi, q, q2, xiq = (S[key][b] - (S[key][a] if a >= 0 else 0.0) for key in KEYS)
        return self._moments(xi, q, q2, xiq, d, size)

    def _moments(self, xi, q, q2, xiq, d, size):
        bG = self.bG
        eta = (d * xi - bG * q) / size
        e2 = ((1 + bG * bG) * q2 - 2 * bG * d * xiq) / size
        sd = np.sqrt(np.maximum(e2 - eta * eta, 1e-12))
        om = np.sqrt(self.vG * np.maximum(q2, 0) / size)
        return eta, sd, om, q

    @staticmethod
    def zscore(eta, om, weight, size):
        return np.divide(np.sqrt(size) * eta, om, out=np.full_like(eta, -np.inf),
                         where=(weight > 0) & (om > 0))

    def screen(self, S, k, m, d):
        eta, sd, om, Q1 = self.summaries(S, -1, k, d, m)
        return self.zscore(eta, om, Q1, m) >= zup(self.meth["alpha_screen"])

    def confirm(self, S, k, n, d, sel):
        q = int(sel.sum())
        rej = np.zeros(sel.size, dtype=bool)
        if q:
            eta, sd, om, Q1 = self.summaries(S, k, len(S["xi"]) - 1, d, n)
            z = self.zscore(eta, om, Q1, n)
            rej[sel] = z[sel] >= zup(self.meth["alpha"] / q)
        return rej

    def full_data(self, S, I):
        xi, q, q2 = S["xi"][-1], S["q"][-1], S["q2"][-1]
        with np.errstate(divide="ignore", invalid="ignore"):
            sdn = np.sqrt(self.vG * q2) / I
            tp = ndtr(-(xi / I - self.bG * q / I) / sdn)
            tn = ndtr(-(-xi / I - self.bG * q / I) / sdn)
            p = np.where(q > 0, np.minimum(1.0, 2 * np.minimum(tp, tn)), 1.0)
        alpha = self.meth["alpha"]
        return p <= alpha / p.size, holm_reject(p, alpha)


class HuberPlanner(ScorePlanner):
    def __init__(self, test, m_grid, n_grid):
        super().__init__(m_grid, n_grid, test.meth)
        self.test = test

    def assess(self, k, S, d):
        stats = self.test.summaries(S, -1, k, d, int(self.m[k]))
        return self.assess_scores(k, *stats)
