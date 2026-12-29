import numpy as np
from scipy.special import ndtr
from .npmle import Prior1D, Prior2D, atom_cdf, bin_1d, _gauss
from .planner import METHOD, zup, holm_reject

MIN_PRODUCT = np.sqrt(np.finfo(float).tiny)


def _marginal(weights, index, size):
    out = np.zeros((weights.shape[0], size))
    np.add.at(out.T, index, weights.T)
    return out


def screen(x, m, meth=METHOD):
    return np.all(np.sqrt(m) * x >= zup(meth["alpha_screen"]), axis=1)


def confirm(S, k, n, sel, meth=METHOD):
    return confirm_sum(S[-1] - S[k], n, sel, meth)


def confirm_sum(heldout, n, sel, meth=METHOD):
    q = int(sel.sum())
    rej = np.zeros_like(sel, dtype=bool)
    if q:
        z = heldout[sel] / np.sqrt(n)
        rej[sel] = np.all(z >= zup(meth["alpha"] / q), axis=1)
    return rej


def full_data(S, N, meth=METHOD):
    p = ndtr(-(S[-1] / np.sqrt(N))).max(axis=1)
    return p <= meth["alpha"] / p.size, holm_reject(p, meth["alpha"])


class NormalPlanner:
    def __init__(self, m_grid, n_grid, meth=METHOD):
        self.m, self.n, self.meth = m_grid, n_grid, meth
        self.prior = None

    def expected_power(self, x, s, n, zc):
        pr, rn = self.prior, np.sqrt(n)
        if x.shape[1] == 1:
            return pr.post(x[:, 0], s).dot(ndtr(rn * pr.u - zc))
        A1, A2, f = pr.post_factors(x, s)
        r1, r2 = ndtr(rn * pr.u1 - zc), ndtr(rn * pr.u2 - zc)
        power = np.einsum("ig,gh,ih->i", A1 * r1, pr.Pi, A2 * r2)
        small = f < MIN_PRODUCT
        np.divide(power, f, out=power, where=~small)
        if small.any():
            a, b, weights = pr.joint_post(x[small], s)
            power[small] = weights @ (r1[a] * r2[b])
        return power

    def reward(self, x, m, n):
        sel = screen(x, m, self.meth)
        q = int(sel.sum())
        D = float(np.sum(self.expected_power(x[sel], 1.0 / np.sqrt(m), n, zup(self.meth["alpha"] / q)))) if q else 0.0
        return D, sel

    def assess(self, k, x):
        meth = self.meth
        m, n = int(self.m[k]), int(self.n[k])
        s = 1.0 / np.sqrt(m)
        if x.shape[1] == 1:
            if self.prior is None:
                self.prior = Prior1D(x[:, 0], s, meth["npmle_atoms"])
            self.prior.fit(x[:, 0], s, meth["npmle_bins"])
        else:
            if self.prior is None:
                self.prior = Prior2D(x, s, meth["npmle_atoms"])
            self.prior.fit(x, s, meth["npmle_bins_2d"])
        D, sel = self.reward(x, m, n)
        self.x, self.sel = x, sel
        return D

    def _lookahead(self, k, x):
        meth, pr = self.meth, self.prior
        mk = int(self.m[k])
        s, zs, alpha = 1.0 / np.sqrt(mk), zup(meth["alpha_screen"]), meth["alpha"]
        out = np.full(self.m.size, -np.inf)
        if x.shape[1] == 1:
            ctr, cnt, _ = bin_1d(x[:, 0], meth["lookahead_bins"])
            keep = cnt > 0
            ctr, cnt = ctr[keep], cnt[keep]
            w = pr.post(ctr, s) * cnt[:, None]
            for j in range(k + 1, self.m.size):
                mj, nj = self.m[j], self.n[j]
                dm = mj - mk
                WP = w * ndtr(-(zs * np.sqrt(mj) - mk * ctr[:, None] - dm * pr.u[None, :]) / np.sqrt(dm))
                zc = zup(alpha / max(WP.sum(), 1.0))
                out[j] = float(WP.sum(axis=0) @ ndtr(np.sqrt(nj) * pr.u - zc))
            return out.max()
        c1, c2, W = pr.binned(x, meth["npmle_bins_2d"])
        A1, A2 = _gauss(c1, pr.u1, s), _gauss(c2, pr.u2, s)
        f = A1.dot(pr.Pi).dot(A2.T)
        Wf = np.zeros_like(W)
        msk = (W > 0) & (f >= MIN_PRODUCT)
        Wf[msk] = W[msk] * x.shape[0] / f[msk]
        i1, i2 = np.nonzero((W > 0) & (f < MIN_PRODUCT))
        if i1.size:
            a, b, weights = pr.joint_post(np.column_stack((c1[i1], c2[i2])), s)
            weights *= (W[i1, i2] * x.shape[0])[:, None]
        for j in range(k + 1, self.m.size):
            mj, nj = self.m[j], self.n[j]
            dm = mj - mk
            p1 = ndtr(-(zs * np.sqrt(mj) - mk * c1[:, None] - dm * pr.u1[None, :]) / np.sqrt(dm))
            p2 = ndtr(-(zs * np.sqrt(mj) - mk * c2[:, None] - dm * pr.u2[None, :]) / np.sqrt(dm))
            B1, B2 = A1 * p1, A2 * p2
            count = np.sum(Wf * (B1.dot(pr.Pi).dot(B2.T)))
            if i1.size:
                screened = (weights * p1[i1[:, None], a] * p2[i2[:, None], b]).sum(axis=0)
                count += screened.sum()
            zc = zup(alpha / max(float(count), 1.0))
            r1, r2 = ndtr(np.sqrt(nj) * pr.u1 - zc), ndtr(np.sqrt(nj) * pr.u2 - zc)
            out[j] = float(np.sum(Wf * ((B1 * r1[None, :]).dot(pr.Pi).dot((B2 * r2[None, :]).T))))
            if i1.size:
                out[j] += screened @ (r1[a] * r2[b])
        return out.max()

    def lookahead(self, k):
        return self._lookahead(k, self.x)

    def rollout(self, k, rng):
        if k + 1 >= self.m.size:
            return -np.inf
        pr, x = self.prior, self.x
        mk, m1, n1 = int(self.m[k]), int(self.m[k + 1]), int(self.n[k + 1])
        s, dm, M = 1.0 / np.sqrt(mk), m1 - mk, x.shape[0]
        vals = np.empty(self.meth["rollout_draws"])
        if x.shape[1] == 1:
            cdf = atom_cdf(pr.post(x[:, 0], s))
        else:
            A1, A2, f = pr.post_factors(x, s)
            marginal = A1 * pr.Pi.dot(A2.T).T
            small = f < MIN_PRODUCT
            if small.any():
                a, b, weights = pr.joint_post(x[small], s)
                marginal[small] = _marginal(weights, a, pr.u1.size)
            cdf = atom_cdf(marginal)
        for p in range(vals.size):
            g = (rng.random((M, 1)) >= cdf).sum(axis=1)
            if x.shape[1] == 1:
                mu = pr.u[g, None]
            else:
                conditional = pr.Pi[g, :] * A2
                if small.any():
                    subset = weights * (a == g[small, None])
                    conditional[small] = _marginal(subset, b, pr.u2.size)
                g2 = (rng.random((M, 1)) >= atom_cdf(conditional)).sum(axis=1)
                mu = np.stack([pr.u1[g], pr.u2[g2]], axis=1)
            x1 = (mk * x + dm * mu + np.sqrt(dm) * rng.standard_normal(x.shape)) / m1
            D1, _ = self.reward(x1, m1, n1)
            L1 = self._lookahead(k + 1, x1) if k + 2 < self.m.size else -np.inf
            vals[p] = max(D1, L1)
        return float(vals.mean())
