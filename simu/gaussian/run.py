import numpy as np

from adaplan import normal as nm
from adaplan.planner import METHOD, adaplan, grid_sizes
from simu.common import FIXED_RATIOS, counts, fixed_index, main
from simu.gaussian import dgp

SEED = 20261120


def one_dataset(mu, is_signal, I, rng):
    m = grid_sizes(I)
    n, K = I - m, m.size
    S = dgp.simulate(mu, m, I, rng)
    plan = nm.NormalPlanner(m, n)
    k = adaplan(range(K), lambda j: plan.assess(j, S[j] / m[j]), plan.lookahead,
                lambda j: plan.rollout(j, rng))
    tp, fp = counts(nm.confirm(S, k, n[k], plan.sel), is_signal)
    comp = {}
    for r in FIXED_RATIOS:
        j = fixed_index(m / I, r)
        comp[f"fixed_{r:.2f}"] = counts(nm.confirm(S, j, n[j], nm.screen(S[j] / m[j], m[j])), is_signal)
    b, h = nm.full_data(S, I)
    comp["bonferroni"], comp["holm"] = counts(b, is_signal), counts(h, is_signal)
    D_signal = [dgp.signal_reward(mu, nm.screen(S[j] / m[j], m[j]), is_signal, n[j], METHOD["alpha"])
                for j in range(K)]
    return dict(k_stop=k, tp=tp, fp=fp, comp=comp, D_signal=D_signal)


def one(setting, mult, rep):
    mu, is_signal = dgp.setting(setting, mult)
    ss = np.random.SeedSequence([1, "ABCD".index(setting) + 1, 1 if mult == 1.0 else 2, round(1000 * mult), rep, SEED])
    return one_dataset(mu, is_signal, dgp.I, np.random.default_rng(ss))


if __name__ == "__main__":
    main("gaussian", one)
