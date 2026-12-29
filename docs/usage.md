# Using AdaPlan in Python

The [introductory example](../README.md#python) tests 20 Gaussian means.
This guide shows how to arrange the data, interpret a fitted result and specify the pilot schedule.
It also covers [matched-pair data](#reading-matched-pairs) and the [simulations](#simulation-runs) in the paper.

Use Python 3.10 or later and run the commands from the repository root.
Install the package with `python -m pip install .` or include the plotting dependencies with `python -m pip install -r requirements.txt`.
For the corresponding R functions, see [AdaPlan in R and Python](methods.md).

## Preparing the data

Use one row per independent observation or matched pair and one column per outcome.
Choose the row order independently of the outcomes.
For a pilot of size $m$, AdaPlan uses the first $m$ rows for screening and the rest for confirmation.

In the table, $N$ is the number of rows per study and $M$ is the number of outcomes.

| Function | Input | Alternative |
| --- | --- | --- |
| `gaussian_test(y)` | $N \times M$ observations with unit variances | Positive mean |
| `gaussian_test(y)` | $N \times M \times 2$ observations from two independent studies with unit variances | Positive mean in both studies |
| `matched_test(y)` | $N \times M$ paired differences and a prespecified positive clipping scale per outcome or one common scale | Effect in the chosen direction, tested with Huber scores |
| `matched_test(y, statistic="signed_rank")` | Continuous paired differences without zeros or ties in absolute value | Effect in the chosen direction, tested with signed ranks |
| `dose_test(dz, dr)` | $N$ positive exposure gaps and $N \times M$ high-minus-low outcome differences, with `NaN` for missing values | Slope in the chosen direction, using the studentized weak-null test |

## Reading matched pairs

Use `read_pairs` for a CSV with two rows per pair.
The `subclass` column identifies the pair.
Choose a numeric exposure column and one or more outcome columns.

```python
from io import StringIO
from adaplan import read_pairs

pairs = StringIO("""subclass,exposure,score,time
1,0,5,12
1,1,8,10
2,3,9,11
2,1,7,14
""")
ids, dz, dr = read_pairs(pairs, trt="exposure", outcomes=["score", "time"])
```

The function sorts the pairs by ID and subtracts the lower-exposure row from the higher-exposure row in each pair.
Here the exposure gaps `dz` are 1 and 2, and the rows of `dr` are `[3, -2]` and `[2, -3]`.
If either observation is missing for an outcome, its paired difference is `NaN`.
`matched_test` requires finite differences, while `dose_test` uses the complete pairs for each outcome.

For your own data, pass the CSV path in place of `pairs`.
If you reorder the pairs before analysis, apply the same permutation to all three arrays.

To prepare a CSV in R, use [`write_pairs()`](../loaders/write_pairs.R) with your exposure and outcome column names.
For the paper’s observational studies, see the [study loaders](loaders.md).

## Replication in two studies

Suppose two independent studies measure the same 12 outcomes in 120 participants each.
The first two population means are positive in both studies.
For every other outcome the means have opposite signs.

```python
import numpy as np
from adaplan import gaussian_test

rng = np.random.default_rng(2)
east = rng.normal(size=(120, 12))
west = rng.normal(size=(120, 12))
east[:, :2] += [0.5, 0.4]
west[:, :2] += [0.4, 0.5]
east[:, 2:] += np.tile([0.3, -0.3], 5)
west[:, 2:] += np.tile([-0.3, 0.3], 5)

y = np.stack((east, west), axis=2)
fit = gaussian_test(y, seed=9)
print(fit.pilot, fit.selected.sum(), np.flatnonzero(fit.rejected))
print(fit.checkpoints)
```

Stacking the matrices along the last axis gives an array of shape `(120, 12, 2)`.
Column $j$ must refer to the same outcome in each study.
The pilot stops after 12 rows per study and selects five outcomes.
The remaining 108 rows per study confirm positive means in columns 0 and 1.

Each test returns a `Result`.
The Boolean arrays `fit.selected` and `fit.rejected` follow the original column order.
Use `np.flatnonzero` to obtain the corresponding zero-based indices.

In this example, the first entry in `fit.checkpoints` explains why the pilot stopped.
The predicted number of discoveries from stopping (`D_hat`) was 0.779.
The estimates for continuing were 0.681 for `lookahead` and 0.691 for `rollout`.
A value of `None` means that AdaPlan skipped that calculation.

## Setting the pilot schedule

Use `grid` to specify increasing integer pilot sizes.
The default schedule starts at 10% of the sample and advances by two percentage points up to 80%.
For example, the first pilot uses 40 of 400 rows and each new block adds eight.

The default family-wise error target is `alpha=0.10`.
Gaussian and matched tests screen raw p-values at `alpha_screen=0.75`.
The dose test uses Sens-Val screening.

### Warm-up

For matched pairs and continuous exposures, `warmup` sets the fraction of pairs in a warm-up pilot for exploration.
With the default `warmup=0.1`, the first 10% of the pairs fix the test directions.
AdaPlan makes no stopping decision on the warm-up pilot and starts deciding at the next pilot size.
Set `warmup=0` to omit the warm-up, so that the first pilot size is already a decision step.
A single pilot size in `grid` gives a fixed split without a warm-up.

### Rollout draws

Each rollout simulates the next block of observations 16 times by default.
Increase `draws` for a more precise estimate and set `seed` to reproduce a run.
When look-ahead already favors continuing, the [stopping rule](../README.md#when-to-stop) skips the rollout.
Each checkpoint has its own random stream, so skipping a rollout leaves later draws unchanged.

### Directions and sensitivity bounds

For matched pairs, `matched_test` uses the sign of the mean difference in the first pilot for each outcome unless you supply `direction`.
For continuous doses, `dose_test` uses the sign of the first pilot’s slope through the origin, computed from the complete pairs for each outcome.
Directions stay fixed through confirmation.

Signed ranks require at least four pairs on each side of the split.
Use `grid_sizes(n, minimum=4)` to construct a suitable grid.

Both tests use a sensitivity bound $\Gamma \geq 1$ set by `gamma`, which defaults to 1.
For a continuous exposure gap $\Delta z_i$, the bound for pair $i$ is $\Gamma^{\Delta z_i}$.
For missing outcomes, the dose test uses the complete pairs for each outcome separately.

### Custom screens

The function `plan(grid, assess, lookahead, rollout)` calls each function with a zero-based checkpoint index `k`.
Return the predicted number of discoveries and a Boolean array for the full family from `assess(k)`.
Return a single number from each of `lookahead(k)` and `rollout(k)`.
Pass `warmup=True` to use the first pilot size as a warm-up pilot.

At step `k`, use only the first `grid[k]` rows and independent randomness.
After `plan` returns a split, apply your confirmation tests to the selected hypotheses on the remaining rows.
The p-values must be valid conditional on the pilot, and the correction must cover the selected family.

## Simulation runs

The paper compares matched pairs, Gaussian means and replication in two studies.
Each design has four settings and seven signal multipliers.
For each combination of design, setting and signal multiplier, all methods use the same 1,000 simulated datasets.
The full run covers 84 combinations and 84,000 datasets.

| Goal | Command | Destination |
| --- | --- | --- |
| Rebuild the paper plots and diagram | `bash run_all.sh figures` | `output/figs/` |
| Rerun, summarize and plot all simulations | `bash run_all.sh simulations` | `simu/results/` |
| Rerun and build all three figures | `bash run_all.sh all` | Both directories |
| Compare a complete run with the saved estimates | `python -m simu.summarize --check-reference` | Console |

Use `figures` to redraw the plots from [saved estimates](../simu/reference.json) or `all` to compute new estimates first.
To rebuild the [flowchart](../figures/flowchart.pdf) from its [TeX source](../figures/flowchart.tex), use `pdflatex` with TikZ, `standalone`, `lmodern`, `helvet` and `sansmath`.

Simulations use two workers by default.
Set `WORKERS` when running `run_all.sh` or pass `--workers` to an individual simulation.

For a short example, run two replicates of Gaussian setting A in a separate directory.

```sh
python -m simu.gaussian.run --settings A --mults 1 --reps 2 --output-dir output/example
python -m simu.summarize --output-dir output/example
```

Use `simu.matched.run` or `simu.pch.run` with the same options for matched pairs or partial conjunction.
Runs resume by replicate ID, so keep trial results separate from the full run.

### Reading the power curves

The curves against pilot fraction average the conditional rejection probabilities of the 12 signals.
For matched pairs, these probabilities use a delta-method approximation.
The curves against signal strength show the average fraction of the 12 signals rejected.

In the matched design, AdaPlan fixes the directions on a 10% warm-up pilot.
Each fixed-split method sets directions using its own pilot.
