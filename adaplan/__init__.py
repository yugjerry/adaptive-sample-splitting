"""AdaPlan: adaptive sample splitting for large-scale testing of composite hypotheses."""

from .api import Result, dose_test, gaussian_test, matched_test
from .data import read_pairs
from .planner import Split, adaplan, grid_sizes, plan

__all__ = [
    "Result", "Split", "adaplan", "dose_test", "gaussian_test", "grid_sizes",
    "matched_test", "plan", "read_pairs",
]
