import numpy as np
import pandas as pd


def read_pairs(path, trt, outcomes):
    """Return sorted pair IDs, positive exposure gaps, and an (n_pairs, n_outcomes) array.

    A CSV must contain exactly two rows per `subclass` and a numeric exposure
    column named by `trt`. Each contrast is higher minus lower exposure.
    If either outcome is missing, its contrast is NaN for that pair.
    """
    if isinstance(outcomes, str):
        outcomes = [outcomes]
    outcomes = list(outcomes)
    columns = ["subclass", trt, *outcomes]
    if not outcomes or len(set(columns)) != len(columns):
        raise ValueError("Specify at least one outcome and distinct ID, exposure and outcome columns.")

    frame = pd.read_csv(path, float_precision="round_trip", usecols=columns)
    ids = frame["subclass"]
    if frame.empty or ids.isna().any() or not ids.value_counts().eq(2).all():
        raise ValueError("Each subclass must have a nonmissing ID and exactly two rows.")

    frame[trt] = frame[trt].to_numpy(dtype=float)
    frame = frame.sort_values(["subclass", trt])
    exposure = frame[trt].to_numpy()
    values = frame[outcomes].to_numpy(dtype=float)
    if not np.isfinite(exposure).all() or np.any(exposure[1::2] == exposure[::2]):
        raise ValueError("Each pair must have two distinct finite exposures.")
    with np.errstate(over="ignore", invalid="ignore"):
        dz = exposure[1::2] - exposure[::2]
        dr = values[1::2] - values[::2]
    if not np.isfinite(dz).all():
        raise ValueError("Exposure gaps must be finite.")
    if np.isinf(values).any() or np.isinf(dr).any():
        raise ValueError("Outcome values must be finite or missing.")
    return frame["subclass"].to_numpy()[::2], dz, dr
