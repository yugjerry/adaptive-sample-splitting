import numpy as np

I, P1, SIGNALS, NU = 400, 12, (2.5, 3.5), 6.0
N_BOUNDARY, N_INTERIOR = 1, 487
DEPTH = {"A": 12.0, "B": 8.0, "C": 6.0, "D": 5.0}
PLACEMENT_SEED = 12345


def setting(name, mult=1.0):
    th = np.linspace(*SIGNALS, P1)
    nn = N_BOUNDARY + N_INTERIOR
    nulls = np.full((nn, 2), NU)
    fail = np.random.default_rng(PLACEMENT_SEED).integers(0, 2, nn)
    nulls[np.arange(nn), fail] = np.where(np.arange(nn) < N_BOUNDARY, 0.0, -DEPTH[name])
    delta = np.concatenate([np.stack([th, th], axis=1), nulls])
    is_signal = np.arange(delta.shape[0]) < P1
    if mult != 1.0:
        delta[is_signal] *= mult
    return delta / np.sqrt(I), is_signal
