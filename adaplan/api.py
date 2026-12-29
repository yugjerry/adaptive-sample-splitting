from dataclasses import dataclass

import numpy as np

from . import normal, weaknull
from .huber import Huber
from .planner import (METHOD, Split, plan, rollout_streams, validate_grid, validate_options,
                      warmup_grid, zup)
from .scores import ScorePlanner


@dataclass
class Result(Split):
    """Full-length selection and rejection masks in the original column order."""

    rejected: np.ndarray
    direction: np.ndarray | None = None


def _options(alpha, alpha_screen, draws, gamma=1.0):
    validate_options(alpha, draws, gamma)
    if not 0 < alpha_screen < 1:
        raise ValueError("alpha_screen must lie in (0, 1)")
    return dict(METHOD, alpha=alpha, alpha_screen=alpha_screen, rollout_draws=draws)


def gaussian_test(y, *, grid=None, alpha=0.10, alpha_screen=0.75, draws=16, seed=None):
    """Test positive means in one or both independent studies with known unit variances.

    Use shape (N, M) for one study or (N, M, 2) for two studies with
    matching outcome columns. Specify pilot sizes as rows per study in grid.
    """
    y = np.asarray(y, dtype=float)
    if y.ndim == 2:
        y = y[:, :, None]
    if y.ndim != 3 or not y.shape[1] or y.shape[2] not in (1, 2) or not np.isfinite(y).all():
        raise ValueError("expected finite data with shape (N, M) or (N, M, 1 or 2)")
    grid = validate_grid(grid, len(y))
    opts = _options(alpha, alpha_screen, draws)
    model = normal.NormalPlanner(grid, len(y) - grid, opts)
    streams = rollout_streams(seed, len(grid))

    def assess(k):
        reward = model.assess(k, y[:grid[k]].mean(axis=0))
        return reward, model.sel

    split = plan(grid, assess, model.lookahead, lambda k: model.rollout(k, streams[k]))
    heldout = y[split.pilot:]
    rejected = normal.confirm_sum(heldout.sum(axis=0), len(heldout), split.selected, opts)
    return Result(**vars(split), rejected=rejected)


def _rank_scores(y, bias, scale):
    n, m = y.shape
    g = np.empty_like(y, dtype=float)
    for j, col in enumerate(y.T):
        if np.any(col == 0) or np.unique(np.abs(col)).size != n:
            raise ValueError("signed ranks require continuous differences without zeros or absolute ties")
        below = np.searchsorted(np.sort(col), -col)
        g[:, j] = (n - 2 * below - np.sign(col)) / (n - 1)
    return g.mean(0) - bias, np.maximum(2 * g.std(0), 1e-6), scale(np.ones(m), n), np.ones(m)


def matched_test(y, *, gamma=1.0, clip=1.0, statistic="huber", direction=None, grid=None,
                 alpha=0.10, alpha_screen=0.75, draws=16, seed=None, warmup=0.1):
    """Test ordered paired differences, one outcome per column.

    Use a fixed positive clipping scale per outcome for Huber scores, or
    statistic="signed_rank" for continuous differences with at least four
    pairs on each side, no zeros and no ties in absolute value. Omit direction
    to fix the signs from the first pilot.

    The first warmup fraction of the pairs forms a warm-up pilot for
    exploration. No stopping decision is made on the warm-up pilot. Set
    warmup=0 to omit it.
    """
    y = np.asarray(y, dtype=float)
    if y.ndim != 2 or not y.shape[1] or not np.isfinite(y).all():
        raise ValueError("expected finite differences of shape (pairs, outcomes)")
    minimum = 4 if statistic == "signed_rank" else 2
    grid, warm = warmup_grid(validate_grid(grid, len(y), minimum=minimum), warmup, len(y), minimum=minimum)
    opts = _options(alpha, alpha_screen, draws, gamma)
    if direction is None:
        direction = np.where(y[:grid[0]].sum(0) >= 0, 1.0, -1.0)
    direction = np.broadcast_to(np.asarray(direction, dtype=float), (y.shape[1],))
    if not np.all(np.abs(direction) == 1):
        raise ValueError("directions must be +1 or -1")
    test = Huber(gamma, opts)
    if statistic == "huber":
        clip = np.broadcast_to(np.asarray(clip, dtype=float), direction.shape)
        if not np.all(np.isfinite(clip) & (clip > 0)):
            raise ValueError("clip must be finite and positive")
        scale = None

        def scores(block, columns=slice(None)):
            return test.statistics(block[:, columns] * direction[columns], clip[columns])
    elif statistic == "signed_rank":
        def scale(pilot_scale, size):
            return np.full_like(pilot_scale, np.sqrt(test.vG * 2 * (2 * size - 1) / (3 * (size - 1))))

        def scores(block, columns=slice(None)):
            return _rank_scores(block[:, columns] * direction[columns], test.bG, scale)
    else:
        raise ValueError("statistic must be 'huber' or 'signed_rank'")

    model = ScorePlanner(grid, len(y) - grid, opts, scale)
    streams = rollout_streams(seed, len(grid))

    def assess(k):
        reward = model.assess_scores(k, *scores(y[:grid[k]]))
        return reward, model.sel

    split = plan(grid, assess, model.lookahead, lambda k: model.rollout(k, streams[k]),
                 warmup=warm, can_stop=lambda k: bool(model.x.size))
    rejected = np.zeros_like(split.selected)
    if split.selected.any():
        x, _, om, weight = scores(y[split.pilot:], split.selected)
        z = test.zscore(x, om, weight, len(y) - split.pilot)
        rejected[split.selected] = z >= zup(alpha / split.selected.sum())
    return Result(**vars(split), rejected=rejected, direction=direction)


def dose_test(dz, dr, *, gamma=1.0, grid=None, alpha=0.10, draws=16, seed=None, warmup=0.1):
    """Test matched slopes at a fixed sensitivity level, allowing missing outcomes.

    Supply one positive exposure gap per pair and high-minus-low outcome
    differences in matching row order. Use NaN for missing outcomes. The
    first pilot fixes the directions. Sens-Val screening precedes the
    studentized weak-null test on the remaining rows.

    The first warmup fraction of the pairs forms a warm-up pilot for
    exploration. No stopping decision is made on the warm-up pilot. Set
    warmup=0 to omit it.
    """
    dz, dr = np.asarray(dz, dtype=float), np.asarray(dr, dtype=float)
    if dr.ndim != 2 or dz.shape != (len(dr),):
        raise ValueError("expected (N,) exposure gaps and (N, M) outcome differences")
    grid, warm = warmup_grid(validate_grid(grid, len(dr)), warmup, len(dr))
    direction = weaknull.freeze(dz[:grid[0]], dr[:grid[0]])
    split = weaknull.plan_split(dz, dr, direction, grid, gamma, alpha,
                                warmup=warm, draws=draws, seed=seed)
    m = split.pilot
    rejected = weaknull.confirm(dz[m:], dr[m:], direction, split.selected, [gamma], alpha)[0]
    return Result(**vars(split), rejected=rejected, direction=direction)
