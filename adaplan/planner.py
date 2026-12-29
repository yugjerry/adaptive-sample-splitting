from dataclasses import dataclass

import numpy as np
from scipy.special import ndtri

METHOD = dict(
    alpha=0.10,
    alpha_screen=0.75,
    rho_grid=tuple(np.arange(10, 81, 2) / 100),
    npmle_atoms=150, npmle_bins=300, lookahead_bins=200, npmle_bins_2d=64, rollout_draws=16,
)


@dataclass
class Split:
    """Selected pilot size, full-family screen and decisions made before confirmation."""

    pilot: int
    selected: np.ndarray
    checkpoints: list[dict]


def zup(p):
    return -ndtri(p)


def pair_count(fraction, n):
    v = np.asarray(fraction, dtype=float) * n
    near = np.abs(v - np.round(v)) <= 32 * np.finfo(float).eps * np.maximum(1, np.abs(v))
    return np.ceil(np.where(near, np.round(v), v)).astype(int)


def rollout_streams(seed, count):
    return np.random.default_rng(seed).spawn(count)


def grid_sizes(n, rho_grid=METHOD["rho_grid"], *, minimum=2):
    """Round pilot fractions up to distinct sizes with at least minimum rows per side."""
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("sample size must be a positive integer")
    ratios = np.asarray(rho_grid, dtype=float)
    if ratios.ndim != 1 or ratios.size == 0 or not np.all((0 < ratios) & (ratios < 1)):
        raise ValueError("pilot fractions must lie in (0, 1)")
    if not isinstance(minimum, (int, np.integer)) or minimum < 2:
        raise ValueError("minimum must be an integer of at least two")
    if n < 2 * minimum:
        raise ValueError(f"a split needs at least {minimum} observations on each side")
    return np.unique(np.clip(pair_count(ratios, n), minimum, n - minimum))


def validate_grid(grid, total=None, *, minimum=2):
    if grid is None and total is not None:
        return grid_sizes(total, minimum=minimum)
    m = np.asarray(grid)
    if (m.ndim != 1 or not m.size or m.dtype.kind not in "iu" or
            m[0] < 1 or np.any(m[1:] <= m[:-1])):
        raise ValueError("pilot sizes must be strictly increasing positive integers")
    if total is not None and (m[0] < minimum or m[-1] > total - minimum):
        raise ValueError(f"a split needs at least {minimum} observations on each side")
    return m.astype(int)


def warmup_grid(grid, warmup, total, *, minimum=2):
    """Start the pilot sizes with a warm-up pilot holding a fraction of the rows.

    Return the pilot sizes and whether they start with a warm-up pilot,
    which has at least minimum rows. A fixed split has no warm-up.
    """
    if not 0 <= warmup < 1:
        raise ValueError("warmup must be a fraction in [0, 1)")
    if warmup == 0 or grid.size == 1:
        return grid, False
    first = max(minimum, int(pair_count(warmup, total)))
    later = grid[grid > first]
    if not later.size:
        raise ValueError(f"the warm-up pilot has {first} rows, but grid has no larger pilot size")
    return np.concatenate(([first], later)), True


def validate_options(alpha, draws, gamma=1.0):
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0, 1)")
    if not isinstance(draws, (int, np.integer)) or draws < 1:
        raise ValueError("draws must be a positive integer")
    if not np.isfinite(gamma) or gamma < 1:
        raise ValueError("gamma must be finite and at least one")


def adaplan(checkpoints, reward, lookahead, rollout=None, *, warmup=False, can_stop=None):
    """Return the first eligible checkpoint where stopping matches or beats continuing.

    Each callback gets a checkpoint index and may use only the current pilot.
    The reward must reach lookahead(k) and, if supplied, rollout(k).
    With warmup=True, the first checkpoint is a warm-up pilot for
    exploration and no stopping decision is made on it. If can_stop(k) is
    false, both forecasts are skipped. The final checkpoint always ends
    the pilot.
    """
    ks = list(checkpoints)
    if len(ks) <= int(warmup):
        raise ValueError("at least one decision checkpoint is required")
    for i, k in enumerate(ks):
        value = reward(k)
        if i == len(ks) - 1:
            return k
        if (i == 0 and warmup) or (can_stop is not None and not can_stop(k)):
            continue
        if value >= lookahead(k) and (rollout is None or value >= rollout(k)):
            return k


def plan(grid, assess, lookahead, rollout=None, *, warmup=False, can_stop=None):
    """Choose a pilot size and return a Split with the screen and stopping path.

    At checkpoint k, assess(k) returns a reward and a Boolean mask covering
    the entire family. Each callback may use only the first grid[k] rows
    and independent random draws. With warmup=True, grid[0] is a warm-up
    pilot for exploration. The final checkpoint always ends the pilot.
    """
    grid = validate_grid(grid)
    history = []
    selected = None

    def reward(k):
        nonlocal selected
        value, mask = assess(k)
        mask = np.asarray(mask)
        if mask.ndim != 1 or mask.dtype.kind != "b" or (selected is not None and mask.shape != selected.shape):
            raise ValueError("each screen must be a boolean vector for the full family")
        selected = mask
        history.append(dict(pilot=int(grid[k]), selected=int(selected.sum()), D_hat=float(value),
                            lookahead=None, rollout=None))
        return value

    def record(name, fn):
        def evaluate(k):
            value = float(fn(k))
            history[-1][name] = value
            return value
        return evaluate

    k = adaplan(range(len(grid)), reward, record("lookahead", lookahead),
                record("rollout", rollout) if rollout is not None else None,
                warmup=warmup, can_stop=can_stop)
    return Split(int(grid[k]), selected.copy(), history)


def holm_reject(p, alpha):
    p = np.asarray(p, dtype=float)
    M = p.size
    order = np.argsort(p, kind="mergesort")
    ok = p[order] <= alpha / (M - np.arange(M))
    k = M if ok.all() else int(np.argmin(ok))
    rej = np.zeros(M, dtype=bool)
    rej[order[:k]] = True
    return rej
