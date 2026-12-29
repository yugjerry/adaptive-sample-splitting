import numpy as np

from simu.common import main
from simu.gaussian.run import one_dataset
from simu.pch import dgp

SEED = 20261120


def one(setting, mult, rep):
    mu, is_signal = dgp.setting(setting, mult)
    ss = np.random.SeedSequence([2, "ABCD".index(setting) + 1, 1 if mult == 1.0 else 2, round(1000 * mult), rep, SEED])
    return one_dataset(mu, is_signal, dgp.I, np.random.default_rng(ss))


if __name__ == "__main__":
    main("pch", one)
