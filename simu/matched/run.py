import numpy as np

from adaplan.huber import Huber, HuberPlanner
from adaplan.planner import METHOD, adaplan, grid_sizes
from simu.common import FIXED_RATIOS, counts, fixed_index, main
from simu.matched import dgp

SEED = 20261160


def directions(S, k):
    return np.where(S["Y"][k] >= 0, 1.0, -1.0)


def one(setting, mult, rep):
    theta, is_signal = dgp.setting(setting, mult)
    I = dgp.I[setting]
    m = grid_sizes(I)
    n, K = I - m, m.size
    ss_data, ss_roll = np.random.SeedSequence([11, 21, round(1000 * mult), rep, SEED]).spawn(2)
    roll = ss_roll.spawn(K)
    S = dgp.simulate(theta, I, m, np.random.default_rng(ss_data))
    test = Huber(dgp.GAMMA)
    d = directions(S, 0)
    plan = HuberPlanner(test, m, n)
    k = adaplan(range(K), lambda j: plan.assess(j, S, d), plan.lookahead,
                lambda j: plan.rollout(j, np.random.default_rng(roll[j])), warmup=True,
                can_stop=lambda j: bool(plan.x.size))
    tp, fp = counts(test.confirm(S, k, n[k], d, plan.sel), is_signal)
    comp = {}
    for r in FIXED_RATIOS:
        j = fixed_index(m / I, r)
        dj = directions(S, j)
        comp[f"fixed_{r:.2f}"] = counts(test.confirm(S, j, n[j], dj, test.screen(S, j, m[j], dj)), is_signal)
    b, h = test.full_data(S, I)
    comp["bonferroni"], comp["holm"] = counts(b, is_signal), counts(h, is_signal)
    truth = dgp.Truth(theta, is_signal, test, METHOD["alpha"])
    D_signal = [truth.signal_reward(test.screen(S, j, m[j], d), d, n[j]) for j in range(K)]
    return dict(k_stop=k, tp=tp, fp=fp, comp=comp, D_signal=D_signal)


if __name__ == "__main__":
    main("matched", one)
