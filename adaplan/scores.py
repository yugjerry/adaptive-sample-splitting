import numpy as np
from scipy.special import ndtr

from .npmle import Prior1D, atom_cdf, bin_1d
from .planner import METHOD, zup


class ScorePlanner:
    def __init__(self, m_grid, n_grid, meth=METHOD, null_scale=None):
        self.m, self.n, self.meth = m_grid, n_grid, meth
        self.null_scale = null_scale or (lambda pilot_scale, size: pilot_scale)
        self.prior = None

    def reward(self, x, s, sd, om, sel, n):
        q = int(sel.sum())
        if not q:
            return 0.0
        om = self.null_scale(om, n)
        zc = zup(self.meth["alpha"] / q)
        w = self.prior.post(x[sel], s[sel])
        psd = np.sqrt(sd[sel] * sd[sel] / n)
        return float(np.sum(w * ndtr((self.prior.u[None, :] - zc * om[sel, None] / np.sqrt(n)) / psd[:, None])))

    def assess_scores(self, k, x, sd, om, Q1):
        meth = self.meth
        m, n = int(self.m[k]), int(self.n[k])
        eligible = (Q1 > 0) & (sd > 0) & (om > 0)
        self.sel = np.zeros_like(eligible)
        x, sd, om = x[eligible], sd[eligible], om[eligible]
        s = sd / np.sqrt(m)
        self.x, self.sd, self.om, self.s = x, sd, om, s
        if not x.size:
            return 0.0
        if self.prior is None:
            self.prior = Prior1D(x, float(np.median(s)), meth["npmle_atoms"])
        self.prior.fit_het(x, s, meth["npmle_bins"])
        selected = np.sqrt(m) * x / om >= zup(meth["alpha_screen"])
        self.sel[eligible] = selected
        return self.reward(x, s, sd, om, selected, n)

    def _lookahead(self, k, x, sd, om, ns=6):
        meth, u = self.meth, self.prior.u
        mk = int(self.m[k])
        zs = zup(meth["alpha_screen"])
        out = np.full(self.m.size, -np.inf)
        ctr, _, ix = bin_1d(x, meth["lookahead_bins"])
        sc, _, js = bin_1d(np.log(sd), ns)
        uk, inv, cnt = np.unique(ix * ns + js, return_inverse=True, return_counts=True)
        xb = ctr[uk // ns]
        omb = np.bincount(inv, weights=om) / cnt
        sdb = np.sqrt(np.bincount(inv, weights=sd * sd) / cnt)
        w = self.prior.post(xb, np.exp(sc[uk % ns]) / np.sqrt(mk)) * cnt[:, None]
        for j in range(k + 1, self.m.size):
            mj, nj = self.m[j], self.n[j]
            dm = mj - mk
            WP = w * ndtr(-(zs * self.null_scale(omb, mj)[:, None] * np.sqrt(mj) - mk * xb[:, None] - dm * u[None, :])
                          / (sdb[:, None] * np.sqrt(dm)))
            zc = zup(meth["alpha"] / max(WP.sum(), 1.0))
            r = ndtr((u[None, :] - zc * self.null_scale(omb, nj)[:, None] / np.sqrt(nj)) / np.sqrt(sdb * sdb / nj)[:, None])
            out[j] = float(np.sum(WP * r))
        return out.max()

    def lookahead(self, k):
        return self._lookahead(k, self.x, self.sd, self.om)

    def rollout(self, k, rng):
        if k + 1 >= self.m.size:
            return -np.inf
        x, sd, om, u = self.x, self.sd, self.om, self.prior.u
        mk, m1, n1 = int(self.m[k]), int(self.m[k + 1]), int(self.n[k + 1])
        dm = m1 - mk
        zs = zup(self.meth["alpha_screen"])
        cw = atom_cdf(self.prior.post(x, self.s))
        vals = np.empty(self.meth["rollout_draws"])
        for p in range(vals.size):
            mu = u[(rng.random((x.size, 1)) >= cw).sum(axis=1)]
            x1 = (mk * x + dm * mu + np.sqrt(dm) * sd * rng.standard_normal(x.size)) / m1
            D1 = self.reward(x1, sd / np.sqrt(m1), sd, om, np.sqrt(m1) * x1 / self.null_scale(om, m1) >= zs, n1)
            L1 = self._lookahead(k + 1, x1, sd, om) if k + 2 < self.m.size else -np.inf
            vals[p] = max(D1, L1)
        return float(vals.mean())
