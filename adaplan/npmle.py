"""Gaussian mixture estimation with bivariate support reduction (Wang, 2007)."""

import numpy as np
from scipy.optimize import nnls


def cnm(L, W, pi, maxit=200, tol=1e-7, zeta=1e2):
    sw = np.sqrt(W)
    f = L.dot(pi)
    if not np.all(np.isfinite(f) & (f > 0)):
        raise ArithmeticError("nonpositive or nonfinite mixture likelihood")
    ll = float(W @ np.log(f))
    G = L.shape[1]
    for _ in range(maxit):
        d = L.T.dot(W / f)
        if d.max() <= 1.0 + tol:
            break
        A = np.vstack([sw[:, None] * (L / f[:, None]), np.full((1, G), zeta)])
        if not (np.all(np.isfinite(A)) and np.all(np.isfinite(d))):
            break
        gam, _ = nnls(A, np.concatenate([2.0 * sw, [zeta]]), maxiter=50 * G)
        if gam.sum() <= 0:
            break
        gam /= gam.sum()
        dirn = gam - pi
        slope = float(dirn @ d)
        t, ok = 1.0, False
        while t > 1e-8:
            pt = pi + t * dirn
            ft = L.dot(pt)
            if np.all(ft > 0):
                llt = float(W @ np.log(ft))
                if llt >= ll + 0.25 * t * slope - 1e-14:
                    ok = True
                    break
            t *= 0.5
        if not ok:
            break
        pi_new = np.where(pt > 1e-12, pt, 0.0)
        pi_new /= pi_new.sum()
        f_new = L.dot(pi_new)
        if not np.all(f_new > 0):
            pi_new = pt / pt.sum()
            f_new = L.dot(pi_new)
        pi, f = pi_new, f_new
        gain = llt - ll
        ll = float(W @ np.log(f))
        if gain < 1e-13:
            break
    return pi, ll


def bin_1d(x, nb):
    lo, hi = float(x.min()), float(x.max())
    edges = np.linspace(lo, hi, nb + 1)
    if hi == lo:
        idx = np.zeros(x.size, dtype=int)
    else:
        pos = nb * (x - lo) / (hi - lo)
        nearest = np.rint(pos)
        tied = np.abs(pos - nearest) <= 32 * nb * np.finfo(float).eps
        idx = np.clip(np.where(tied, nearest, pos).astype(int), 0, nb - 1)
    cnt = np.bincount(idx, minlength=nb).astype(float)
    return 0.5 * (edges[1:] + edges[:-1]), cnt, idx


def _gauss(x, u, s):
    z = (x[:, None] - u[None, :]) / s
    lg = -0.5 * z * z
    lg -= lg.max(axis=1, keepdims=True)
    return np.exp(lg)


def atom_cdf(weights):
    cdf = np.cumsum(weights, axis=1)
    cdf /= cdf[:, -1:]
    return cdf


def _support_weights(d, s, mass):
    near = d.min(axis=1, keepdims=True)
    with np.errstate(over="ignore", invalid="ignore"):
        lw = -0.5 * ((d - near) / s) * ((d + near) / s)
    lw[d == near] = 0
    lw += np.log(mass)
    w = np.exp(lw - lw.max(axis=1, keepdims=True))
    return w / w.sum(axis=1, keepdims=True)


class Prior1D:
    def __init__(self, x, s, n_atoms=150):
        self.u = np.linspace(x.min() - 2 * s, x.max() + 2 * s, n_atoms)
        self.pi = np.full(n_atoms, 1.0 / n_atoms)

    def fit(self, x, s, nb):
        ctr, cnt, _ = bin_1d(x, nb)
        keep = cnt > 0
        self.pi, self.loglik = cnm(_gauss(ctr[keep], self.u, s), cnt[keep] / cnt.sum(), 0.9 * self.pi + 0.1 / self.u.size)
        return self

    def fit_het(self, x, s, nb, ns=8):
        ctr, _, ix = bin_1d(x, nb)
        sc, _, js = bin_1d(np.log(s), ns)
        uk, cnt = np.unique(ix * ns + js, return_counts=True)
        L = _gauss(ctr[uk // ns], self.u, np.exp(sc[uk % ns])[:, None])
        self.pi, self.loglik = cnm(L, cnt / cnt.sum(), 0.9 * self.pi + 0.1 / self.u.size)
        return self

    def fit_exact(self, x, s):
        if x.min() < self.u.min() or x.max() > self.u.max():
            sm = float(np.median(s))
            self.u = np.linspace(min(self.u.min(), x.min() - 2 * sm), max(self.u.max(), x.max() + 2 * sm), self.u.size)
            self.pi = np.full(self.u.size, 1.0 / self.u.size)
        W = np.full(x.size, 1.0 / x.size)
        self.pi, self.loglik = cnm(_gauss(x, self.u, np.broadcast_to(s, x.shape)[:, None]), W,
                                   0.9 * self.pi + 0.1 / self.u.size)
        return self

    def post(self, x, s):
        active = self.pi > 0
        x = np.asarray(x, float)
        s = np.broadcast_to(np.asarray(s, float), x.shape)[:, None]
        d = np.abs(x[:, None] - self.u[active])
        result = np.zeros((x.size, self.pi.size))
        result[:, active] = _support_weights(d, s, self.pi[active])
        return result


class Prior2D:
    def __init__(self, x, s, n_cands=150):
        self.c1 = np.linspace(x[:, 0].min() - 2 * s, x[:, 0].max() + 2 * s, n_cands)
        self.c2 = np.linspace(x[:, 1].min() - 2 * s, x[:, 1].max() + 2 * s, n_cands)
        self.u1, self.u2 = self.c1, self.c2
        self.Pi = np.full((self.u1.size, self.u2.size), 1.0 / (self.u1.size * self.u2.size))
        self.S = self.w = None

    @staticmethod
    def binned(x, nb):
        c1, _, i1 = bin_1d(x[:, 0], nb)
        c2, _, i2 = bin_1d(x[:, 1], nb)
        W = np.zeros((nb, nb))
        np.add.at(W, (i1, i2), 1.0)
        return c1, c2, W / W.sum()

    def fit(self, x, s, nb, maxit=200, tol=1e-6, max_new=25):
        from scipy.ndimage import maximum_filter
        c1, c2, W = self.binned(x, nb)
        A1, A2 = _gauss(c1, self.c1, s), _gauss(c2, self.c2, s)
        b1, b2 = np.nonzero(W)
        wb = W[b1, b2]
        sw = np.sqrt(wb)
        A1b, A2b = A1[b1], A2[b2]
        G2 = self.c2.size

        def cols(S):
            g1, g2 = np.divmod(S, G2)
            return A1b[:, g1] * A2b[:, g2]

        if self.S is None:
            g1, g2 = np.arange(0, self.c1.size, 8), np.arange(0, self.c2.size, 8)
            S = (g1[:, None] * G2 + g2[None, :]).ravel()
            pi = np.full(S.size, 1.0 / S.size)
        else:
            S, pi = self.S.copy(), self.w.copy()
        L = cols(S)
        f = L.dot(pi)
        if np.any(f < 1e-6 * wb):
            nearest = A1b.argmax(axis=1) * G2 + A2b.argmax(axis=1)
            add = np.setdiff1d(nearest, S)
            S = np.concatenate([S, add])
            pi = 0.9 * np.concatenate([pi, np.zeros(add.size)]) + 0.1 / S.size
            L = cols(S)
            f = L.dot(pi)
        if not np.all(np.isfinite(f) & (f > 0)):
            raise ArithmeticError("nonpositive or nonfinite joint mixture likelihood")
        ll = float(wb @ np.log(f))
        zeta = 1e2
        for _ in range(maxit):
            Rm = np.zeros_like(W)
            Rm[b1, b2] = wb / f
            d = A1.T.dot(Rm).dot(A2)
            if d.max() <= 1.0 + tol:
                break
            new = np.flatnonzero((d >= maximum_filter(d, size=3, mode="nearest")) & (d > 1.0 + tol))
            if new.size > max_new:
                new = new[np.argsort(d.ravel()[new])[::-1][:max_new]]
            new = np.setdiff1d(new, S)
            S1 = np.concatenate([S, new])
            p0 = np.concatenate([pi, np.zeros(new.size)])
            L1 = np.hstack([L, cols(new)]) if new.size else L
            A = np.vstack([sw[:, None] * (L1 / f[:, None]), np.full((1, S1.size), zeta)])
            gam, _ = nnls(A, np.concatenate([2.0 * sw, [zeta]]), maxiter=50 * S1.size)
            if gam.sum() <= 0:
                break
            gam /= gam.sum()
            dirn = gam - p0
            slope = float(dirn @ d.ravel()[S1])
            t, ok = 1.0, False
            while t > 1e-8:
                pt = p0 + t * dirn
                ft = L1.dot(pt)
                if np.all(ft > 0):
                    llt = float(wb @ np.log(ft))
                    if llt >= ll + 0.25 * t * slope - 1e-14:
                        ok = True
                        break
                t *= 0.5
            if not ok:
                break
            keep = pt > 1e-12
            S, pi, L = S1[keep], pt[keep] / pt[keep].sum(), L1[:, keep]
            f = L.dot(pi)
            if not np.all(f > 0):
                keep = pt > 0
                S, pi, L = S1[keep], pt[keep] / pt[keep].sum(), L1[:, keep]
                f = L.dot(pi)
            improve = llt - ll
            ll = float(wb @ np.log(f))
            if improve < 1e-12 and d.max() <= 1.0 + 1e3 * tol:
                break
        self.S, self.w = S, pi
        g1, g2 = np.divmod(S, G2)
        r1, i1 = np.unique(g1, return_inverse=True)
        r2, i2 = np.unique(g2, return_inverse=True)
        self.u1, self.u2 = self.c1[r1], self.c2[r2]
        self.Pi = np.zeros((r1.size, r2.size))
        np.add.at(self.Pi, (i1, i2), pi)
        self.loglik = ll
        return self

    def post_factors(self, x, s):
        A1, A2 = _gauss(x[:, 0], self.u1, s), _gauss(x[:, 1], self.u2, s)
        return A1, A2, np.einsum("ig,gh,ih->i", A1, self.Pi, A2)

    def joint_post(self, x, s):
        a, b = np.nonzero(self.Pi)
        d = np.hypot(x[:, 0, None] - self.u1[a], x[:, 1, None] - self.u2[b])
        return a, b, _support_weights(d, s, self.Pi[a, b])
