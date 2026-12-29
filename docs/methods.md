# AdaPlan in R and Python

The [R package](https://github.com/yugjerry/adaplan) and the [Python package](usage.md) both choose a pilot size and test the selected hypotheses on the remaining rows.
You can install either package independently.

## Choosing an interface

| Task | R | Python |
| --- | --- | --- |
| Positive Gaussian means | `adaplan(Y, gaussian_test())` accepts known standard deviations. Use `adaplan(Y)` for Student t tests with unknown standard deviations. | `gaussian_test(y)` uses known unit variances. |
| Replication | `pch_test(r = 2)` tests for an effect in at least two independent studies. The default requires all studies. | `gaussian_test(y)` with two study slices tests for positive means in both studies. |
| Matched pairs | `matched_test()` uses Huber scores or signed ranks. Directions can be fixed or chosen from the first pilot. | `matched_test(y)` takes the same types of scores and accepts a direction per outcome. |
| Continuous exposures | `adaplan(dr, dose_test(dz))` takes outcome differences first. | `dose_test(dz, dr)` takes exposure gaps first. |
| Custom tests | Combine row scores, symmetric kernels, replication tests and custom confirmation functions in a named family. | `plan()` accepts callbacks for screening, reward and continuation. The caller implements confirmation. |
| Schedule | Use `step` for a fraction of the full sample or `grid` for exact pilot sizes. Optional shuffling keeps whole rows together. | Supply ordered arrays and an integer `grid`. Use `grid_sizes()` to convert fractions. |
| Warm-up | `warmup` sets the fraction of rows in a warm-up pilot for exploration. The default is 0.1. | `matched_test` and `dose_test` take the same `warmup` fraction. `gaussian_test` has no warm-up. |
| Output | `fit$pilot_rows` and `fit$confirm_rows` use one-based indices. The result includes raw and adjusted p-values and test status. | `fit.pilot` is a count. Boolean masks follow column order. NumPy indices start at zero. |

Choose the hypotheses, direction rules, preprocessing, pilot schedule and seed before looking at the outcomes.
Keep each independent unit or matched pair in one row and align the study columns before splitting.
For Huber scores, set the clipping scale in advance.

## Warm-up and adaptive expansion

A warm-up pilot holds a chosen fraction of the rows and serves exploration.
Tests without a prespecified direction take their direction from it, and AdaPlan makes no stopping decision on it.
After the warm-up, the pilot grows through the larger candidate sizes, and AdaPlan decides at each one whether to stop.
By default, the first 10% of the rows form the warm-up pilot (`warmup = 0.1` in R and `warmup=0.1` in Python).
Set `warmup` to zero to omit the warm-up, so that the first candidate size is already a decision step.
A fixed split with a single pilot size has no warm-up.

## Simulation settings

The [paper’s simulations](../README.md#simulation-results) use a family-wise error target of 0.10, a raw screening cutoff of 0.75 and 16 draws per rollout.
The candidate pilot fractions run from 10% to 80% in increments of two percentage points.

| Design | R | Python |
| --- | --- | --- |
| Gaussian means, known unit variance | `adaplan(Y, gaussian_test(), warmup = 0)` | `gaussian_test(y)` |
| Positive means in both studies | `adaplan(list(east, west), pch_test(), warmup = 0)` | `gaussian_test(np.stack((east, west), axis=2))` |
| Matched pairs | `adaplan(D, matched_test(gamma = 2, clip = 2.7))` | `matched_test(d, gamma=2, clip=2.7)` |

The Gaussian and replication simulations make a stopping decision at every candidate size, so the R calls set `warmup = 0`.
In the matched design, the first 10% of pairs form the warm-up pilot and set the test directions.
In R, omitting `gaussian_test()` in the first example gives a Student t-test for each mean with unknown variance.
The [simulation guide](usage.md#simulation-runs) explains how to rerun the simulations and read the power curves.

## What the planner estimates

At each candidate split, the [stopping rule](../README.md#when-to-stop) predicts how many discoveries to expect if screening ends.
The prior uses all eligible pilot estimates, including those for outcomes that failed screening.
Algorithm 1 of the paper gives the stopping rule, and both packages follow the implementation in Appendix F.1.
Look-ahead predicts how many discoveries we could make by committing now to the best later split.
One-step rollout simulates another pilot block before choosing whether to stop or commit to a later split.
AdaPlan compares the predicted reward for stopping with the larger of these two estimates.

Increasing `draws` reduces Monte Carlo error in the rollout.
Each checkpoint has its own random stream, and `seed` makes a run reproducible.
R and NumPy generate different draws from the same seed.

### Row scores and kernels

Before pooling scalar scores, AdaPlan centers them, sets their direction and rescales them.
If the outcomes have different units, choose a `scale` for each test in R before examining the data.

For a degree-$d$ U-statistic, let $g_i$ be the average kernel value over all tuples containing row $i$.
The estimate is the mean of the $g_i$ values, with standard error $d s_g / \sqrt{m}$ for a block of $m$ rows and sample standard deviation $s_g$.
An exact per-row `projection` can avoid enumerating tuples.

### Replication across studies

For partial conjunction, R fits a separate joint prior for each combination of the number of studies and the replication requirement.
For replication in at least $r$ of $J$ studies, the combined p-value is the $r$th smallest p-value multiplied by $J-r+1$ and capped at one.
Each replicated outcome counts once toward the family size, even when combined with other tests.

### Continuous exposures

Continuous-dose tests form a separate family.
The first pilot sets the direction of each test from the sign of the fitted slope through the origin.
AdaPlan uses Sens-Val screening ([Bekerman et al., 2026](https://doi.org/10.1093/biomet/asaf078)) and a studentized test of the weak null at confirmation.

## Conditions for error control

Keep the confirmation data out of all pilot calculations, including custom callbacks.
Proposition 3.2 of the paper assumes that the confirmation tests are valid conditional on the pilot and the planning draws at each candidate split.
Gaussian z and Student t tests meet this condition in finite samples under their respective Gaussian models.
The tests for matched pairs, U-statistics and continuous exposures rely on large-sample normal approximations.
