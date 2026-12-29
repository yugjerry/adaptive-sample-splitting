import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr

from .npmle import Prior1D, atom_cdf
from .planner import plan, rollout_streams, validate_grid, validate_options, zup


def contributions(dz, dr):
    dz, dr = np.asarray(dz, float), np.asarray(dr, float)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        denominator = np.mean(dz ** 2)
        v = dz * dr / denominator
    if not np.isfinite(denominator) or not np.isfinite(v).all():
        raise ValueError("nonfinite slope contributions, rescale the inputs")
    return v


def _bounds(gamma, dz):
    try:
        with np.errstate(over="raise", invalid="raise"):
            return np.power(float(gamma), dz)
    except FloatingPointError as exc:
        raise ValueError("pair-specific sensitivity bounds exceed the numerical range") from exc


def _scaled(x):
    scale = np.max(np.abs(x), initial=0)
    return x / scale if scale else x


def score(w, G):
    w, G = np.asarray(w, float), np.asarray(G, float)
    if not np.all(np.isfinite(G) & (G >= 1)):
        raise ValueError("pair-specific sensitivity bounds must be finite and at least one")
    with np.errstate(over="ignore", invalid="ignore"):
        K = w * (1 + np.where(w >= 0, 1 / G, G))
    if not np.isfinite(K).all():
        raise ValueError("nonfinite weak-null score, rescale the inputs")
    return K


def weak_p(w, G, zero_tol=1e-12):
    K = _scaled(score(w, G))
    if K.size < 2:
        raise ValueError("at least two pairs are required")
    sd = np.std(K, ddof=1)
    if sd <= zero_tol:
        return np.nan
    return float(ndtr(-np.mean(K) * np.sqrt(K.size) / sd))


def test(dz, dr, gamma, direction=None):
    v, G = contributions(dz, dr), _bounds(gamma, dz)
    if direction is not None:
        return weak_p(direction * v, G)
    return float(np.minimum(1.0, 2 * np.minimum(weak_p(v, G), weak_p(-v, G))))


def freeze(dz, dr):
    d = np.full(dr.shape[1], np.nan)
    for l in range(dr.shape[1]):
        ok = np.isfinite(dr[:, l])
        if ok.sum() >= 2:
            v = contributions(dz[ok], dr[ok, l])
            with np.errstate(over="ignore", invalid="ignore"):
                slope = np.mean(v)
            if not np.isfinite(slope):
                raise ValueError("nonfinite pilot slope, rescale the inputs")
            d[l] = 1.0 if slope >= 0 else -1.0
    return d


def confirm(dz, dr, direction, selected, gammas, alpha=0.10):
    q = int(selected.sum())
    rej = np.zeros((len(gammas), dr.shape[1]), dtype=bool)
    for l in np.flatnonzero(selected):
        ok = np.isfinite(dr[:, l])
        if ok.sum() >= 2:
            d = None if np.isnan(direction[l]) else direction[l]
            rej[:, l] = [test(dz[ok], dr[ok, l], g, d) <= alpha / q for g in gammas]
    return rej


def sensval_stats(x, alpha_plan):
    m, q = x.size, np.abs(x)
    qs = q.sum()
    if not np.isfinite(qs) or qs <= 0 or m < 2:
        return dict(valid=False)
    T = min(1.0, max(0.0, q[x > 0].sum() / qs))
    sq = np.sqrt(m * np.sum(q ** 2) / qs ** 2)
    zp = zup(alpha_plan)
    c = zp * sq / np.sqrt(m)
    if T == 0:
        kappa = 0.0 if c >= 0 else c * c / (1 + c * c)
    elif T == 1:
        kappa = 1 / (1 + c * c) if c > 0 else 1.0
    else:
        kappa = brentq(lambda k: k + c * np.sqrt(k * (1 - k)) - T, 0.0, 1.0, xtol=1e-10)
    rv = np.sqrt(kappa * (1 - kappa))
    if rv == 0:
        sF = 0.0
    else:
        der = 1 + c * (1 - 2 * kappa) / (2 * rv)
        sF = sq * rv / abs(der) if abs(der) >= 1e-8 else np.nan
    return dict(valid=bool(np.isfinite(sF) and sq > 0), m=m, scale=qs / m, sigma_q=sq,
                kappa=kappa, sigma_F=sF)


def _cutoff(A, B, k0):
    eps = 1e-8
    margin = lambda k: k + A * np.sqrt(max(k * (1 - k), 0)) + B - k0
    st = np.nan if A == 0 else (1 + np.sign(A) / np.sqrt(1 + A * A)) / 2
    nodes = [eps] + ([st] if np.isfinite(st) and eps < st < 1 - eps else []) + [1 - eps]
    vals = [margin(k) for k in nodes]
    if not np.all(np.isfinite(vals)):
        return np.nan, False
    if max(vals) <= 0:
        return np.inf, True
    if min(vals) > 0:
        return -np.inf, True
    if vals[-1] <= 0 or (vals[0] > 0 and min(vals) <= 0):
        return np.nan, False
    i = max(j for j, v in enumerate(vals) if v <= 0)
    cut = brentq(margin, nodes[i], nodes[i + 1], xtol=1e-10)
    der = 1 + A * (1 - 2 * cut) / (2 * np.sqrt(max(cut * (1 - cut), 1e-16)))
    return cut, bool(der >= 0)


def _AB(st, n, alpha_local, alpha_plan, alpha_cov):
    m = st["m"]
    A = zup(alpha_plan) * st["sigma_q"] / np.sqrt(m) - zup(alpha_local) * st["sigma_q"] / np.sqrt(n)
    B = st["sigma_F"] * zup(alpha_cov) * np.sqrt((m + n) / (m * n))
    return A, B


def screen_one(st, n, alpha_local, gamma, alpha_plan, alpha_cov):
    if not np.isfinite(n) or n <= 1 or not st["valid"]:
        return False
    A, B = _AB(st, n, alpha_local, alpha_plan, alpha_cov)
    k = st["kappa"]
    return bool(k + A * np.sqrt(k * (1 - k)) + B >= gamma / (1 + gamma))


def screen(stats, n_target, gamma, alpha=0.10, max_iter=50):
    def at(d):
        return np.array([st is not None and screen_one(st, n_target[l], alpha / d, gamma, alpha, alpha)
                         for l, st in enumerate(stats)])
    d, prev, seen = len(stats), None, set()
    for _ in range(max_iter):
        sel = at(d)
        key = sel.tobytes()
        if prev is not None and np.array_equal(sel, prev):
            return sel
        if key in seen:
            break
        seen.add(key)
        if not sel.any():
            return sel
        prev, d = sel, int(sel.sum())
    for d in range(1, len(stats) + 1):
        sel = at(d)
        if sel.sum() <= d:
            return sel


def pilot(dz, dr, direction, total, gamma, alpha=0.10):
    m, M = dr.shape
    stats, n, items = [None] * M, np.zeros(M), []
    for l in range(M):
        ok = np.isfinite(dr[:, l])
        n[l] = (total - m) * ok.sum() / m
        if np.isnan(direction[l]) or ok.sum() < 2 or n[l] <= 1:
            continue
        v = _scaled(contributions(dz[ok], dr[ok, l]))
        if np.mean(v ** 2) == 0 or np.mean((v - np.mean(v)) ** 2) <= 1e-12 * np.mean(v ** 2):
            continue
        w = direction[l] * v
        stats[l] = sensval_stats(w, alpha)
        items.append(dict(l=l, w=w, G=_bounds(gamma, dz[ok]), stats=stats[l], n=n[l]))
    sel = screen(stats, n, gamma, alpha)
    for it in items:
        it["selected"] = bool(sel[it["l"]])
    return sel, items


def sensval_tau(st, m, n, alpha_local, gamma, alpha_plan, alpha_cov):
    if not st["valid"] or not np.isfinite(n) or n <= 1:
        return np.inf
    zp = zup(alpha_plan)
    A, B = _AB(dict(st, m=m), n, alpha_local, alpha_plan, alpha_cov)
    k0 = gamma / (1 + gamma)
    kc, ray = _cutoff(A, B, k0)
    if ray:
        if np.isinf(kc):
            return kc
        return st["scale"] * (2 * (kc + zp * st["sigma_q"] * np.sqrt(max(kc * (1 - kc), 0) / m)) - 1)
    margin = lambda k: k + A * np.sqrt(max(k * (1 - k), 0)) + B - k0
    sta = np.nan if A == 0 else (1 + np.sign(A) / np.sqrt(1 + A * A)) / 2
    if not np.isfinite(sta) or A >= 0 or margin(sta) > 0 or margin(1 - 1e-12) <= 0:
        return np.inf
    kc = sta if margin(sta) == 0 else brentq(margin, sta, 1 - 1e-12, xtol=1e-12)
    cp = zp * st["sigma_q"] / np.sqrt(m)
    if kc >= 1 / (1 + cp * cp):
        return np.inf
    return st["scale"] * (2 * (kc + cp * np.sqrt(kc * (1 - kc))) - 1)


class WeakNullPlanner:
    def __init__(self, grid, total, M, gamma, alpha=0.10, n_atoms=150, draws=16, iters=5):
        self.grid, self.total, self.M, self.gamma, self.alpha = grid, total, M, gamma, alpha
        self.n_atoms, self.draws, self.iters = n_atoms, draws, iters
        self.prior = None

    def assess(self, k, items):
        if not items:
            self.st = None
            return 0.0
        K = [score(it["w"], it["G"]) for it in items]
        a = [1 + (it["G"] + 1 / it["G"]) / 2 for it in items]
        scales = np.array([np.max(np.abs(x)) for x in K])
        K = [x / s for x, s in zip(K, scales)]
        st = dict(prefix=self.grid[k], m=np.array([it["w"].size for it in items], float),
                  Kbar=np.array([np.mean(x) for x in K]), sdK=np.array([np.std(x, ddof=1) for x in K]),
                  wbar=np.array([np.mean(it["w"]) for it in items]),
                  lam=np.array([ai @ (np.abs(it["w"]) / np.sum(np.abs(it["w"]))) for ai, it in zip(a, items)]),
                  stats=[it["stats"] for it in items], sel=np.array([it["selected"] for it in items], bool),
                  n=np.array([it["n"] for it in items], float))
        if np.any(st["sdK"] <= 1e-12 * np.abs(st["Kbar"])):
            raise ValueError("degenerate weak-null score")
        st["lam"] /= scales
        st["x"], st["comp"] = st["Kbar"] / st["sdK"], st["m"] / st["prefix"]
        st["s"] = 1 / np.sqrt(st["m"])
        if self.prior is None:
            self.prior = Prior1D(st["x"], float(np.median(st["s"])), self.n_atoms)
        self.prior.fit_exact(st["x"], st["s"])
        self.st, self.w, self.cache = st, self.prior.post(st["x"], st["s"]), {}
        return self._reward(self.w, st["sel"], st["n"])

    def _reward(self, w, sel, n):
        q = int(sel.sum())
        if q == 0:
            return 0.0
        r = np.where(np.isfinite(n) & (n > 1), zup(self.alpha / q) / np.sqrt(n), np.inf)
        pw = ndtr(np.sqrt(n)[:, None] * (self.prior.u[None, :] - r[:, None]))
        pw[~np.isfinite(r)] = 0.0
        return float(np.sum((w * pw).sum(axis=1)[sel]))

    def _thresholds(self, prefix, d, m, base):
        key = (prefix, d)
        if key not in self.cache:
            st = self.st
            mj, nj = m + (prefix - base) * st["comp"], (self.total - prefix) * st["comp"]
            tau = np.array([sensval_tau(s, mj[l], nj[l], self.alpha / d, self.gamma, self.alpha, self.alpha)
                            for l, s in enumerate(st["stats"])])
            self.cache[key] = (st["Kbar"] + st["lam"] * (tau - st["wbar"])) / st["sdK"]
        return self.cache[key]

    def _lookahead(self, w, x, m, prefix, sel, future):
        st, u = self.st, self.prior.u
        out = []
        for pj in future:
            dm = (pj - prefix) * st["comp"]
            mj, nj = m + dm, (self.total - pj) * st["comp"]
            d = max(1, int(sel.sum()))
            for _ in range(self.iters):
                t = self._thresholds(pj, d, m, prefix)
                P = ndtr((m[:, None] * x[:, None] + dm[:, None] * u[None, :] - mj[:, None] * t[:, None])
                         / np.sqrt(dm)[:, None])
                P[~np.isfinite(t) & (t > 0)] = 0.0
                qbar = np.sum(w * P)
                d_new = max(1, int(round(qbar)))
                if d_new == d:
                    break
                d = d_new
            r = np.where(np.isfinite(nj) & (nj > 1), zup(self.alpha / max(qbar, 1)) / np.sqrt(nj), np.inf)
            pw = ndtr(np.sqrt(nj)[:, None] * (u[None, :] - r[:, None]))
            pw[~np.isfinite(r)] = 0.0
            out.append(np.sum(w * P * pw))
        return max(out) if out else -np.inf

    def lookahead(self, k):
        if self.st is None:
            return 0.0
        st = self.st
        return self._lookahead(self.w, st["x"], st["m"], st["prefix"], st["sel"], self.grid[k + 1:])

    def rollout(self, k, rng):
        if k + 1 >= len(self.grid):
            return -np.inf
        if self.st is None:
            return 0.0
        st, u, prior = self.st, self.prior.u, self.prior
        nxt, after = self.grid[k + 1], self.grid[k + 2:]
        dm = (nxt - st["prefix"]) * st["comp"]
        m1, n1 = st["m"] + dm, (self.total - nxt) * st["comp"]
        cw = atom_cdf(self.w)
        vals = []
        for _ in range(self.draws):
            g = (rng.random((len(st["m"]), 1)) >= cw).sum(axis=1)
            x1 = (st["m"] * st["x"] + dm * u[g] + np.sqrt(dm) * rng.standard_normal(len(g))) / m1
            d, prev, seen = self.M, None, set()
            for _ in range(50):
                sel = x1 >= self._thresholds(nxt, min(d, self.M), st["m"], st["prefix"])
                if prev is not None and np.array_equal(sel, prev):
                    break
                if sel.tobytes() in seen or not sel.any():
                    break
                seen.add(sel.tobytes())
                prev, d = sel, int(sel.sum())
            s1 = st["s"] * np.sqrt(st["m"] / m1)
            w1 = prior.post(x1, s1)
            D1 = self._reward(w1, sel, n1)
            L1 = self._lookahead(w1, x1, m1, nxt, sel, after) if len(after) else -np.inf
            vals.append(max(D1, L1))
        return float(np.mean(vals))


def plan_split(dz, dr, direction, grid, gamma, alpha=0.10, *, warmup=False, draws=16, seed=None):
    dz, dr, direction = (np.asarray(a, dtype=float) for a in (dz, dr, direction))
    if dr.ndim != 2 or not dr.shape[1] or dz.shape != (len(dr),) or direction.shape != (dr.shape[1],):
        raise ValueError("expected an exposure gap per pair and a direction per outcome")
    if not np.all(np.isfinite(dz) & (dz > 0)) or np.isinf(dr).any():
        raise ValueError("exposure gaps must be positive and finite, outcomes may be missing (NaN)")
    if not np.all(np.isnan(direction) | (np.abs(direction) == 1)):
        raise ValueError("directions must be +1, -1 or NaN")
    validate_options(alpha, draws, gamma)
    grid = validate_grid(grid, len(dr))
    model = WeakNullPlanner(grid, *dr.shape, gamma, alpha, draws=draws)
    streams = rollout_streams(seed, len(grid))

    def assess(k):
        m = grid[k]
        selected, items = pilot(dz[:m], dr[:m], direction, len(dr), gamma, alpha)
        return model.assess(k, items), selected

    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            return plan(grid, assess, model.lookahead, lambda k: model.rollout(k, streams[k]),
                        warmup=warmup)
    except FloatingPointError as exc:
        raise ValueError("weak-null planning exceeded the numerical range, check the sensitivity bounds") from exc
