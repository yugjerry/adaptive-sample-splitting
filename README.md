# Adaptive sample splitting with AdaPlan

How should we balance **exploration and confirmation** when testing many hypotheses?
A larger pilot sample can help identify promising hypotheses, but it leaves fewer observations to test them.

AdaPlan expands the pilot one block at a time, tracking the optimal split fraction without assuming a parametric distribution for the effects.
It tests the selected hypotheses on the remaining observations, using a Bonferroni correction to control the family-wise error rate.
Under suitable separation conditions on population effects, AdaPlan nearly matches the power of the best fixed split.

[![AdaPlan compares the predicted discoveries from stopping and continuing. Where the curves meet, the pilot ends and confirmation begins.](figures/flowchart.png)](figures/flowchart.pdf)

## When to stop

At step $k$, AdaPlan compares two predictions for the number of discoveries.

- $\widehat{D}_k$ if we **stop now** and test the selected hypotheses on the remaining data.
- $\widehat{C}_k$ if we **continue** and choose the best time to stop later.

AdaPlan stops at the first eligible step where

```math
\widehat{D}_k \geq \widehat{C}_k.
```

In practice, AdaPlan approximates $\widehat{C}_k$ by taking the larger of the look-ahead estimate $\widehat{L}_k$ and the one-step rollout estimate $\widehat{L}_k^{(\mathrm{roll})}$.

## Getting started

Which of 20 outcomes have positive population means?
We simulate 200 participants, each with 20 Gaussian measurements of known unit variance.
Only the first three means are positive.

### R

Install the [R package](https://github.com/yugjerry/adaplan) from GitHub.

```r
install.packages("remotes")
remotes::install_github("yugjerry/adaplan")
```

```r
library(adaplan)

set.seed(7)
Y <- matrix(rnorm(200 * 20), nrow = 200)
Y[, 1:3]  <- Y[, 1:3]  + 0.30
Y[, 4:20] <- Y[, 4:20] - 0.20

fit <- adaplan(Y, gaussian_test(), alpha = 0.05, seed = 42)
fit$pilot
which(fit$results$rejected)
```

### Python

From the repository root, install the package and plotting dependencies with Python 3.10 or later.

```sh
python -m pip install -r requirements.txt
```

```python
import numpy as np
from adaplan import gaussian_test

y = np.random.default_rng(7).normal(size=(200, 20))
y[:, :3] += 0.30
y[:, 3:] -= 0.20

fit = gaussian_test(y, alpha=0.05, seed=42)
print(fit.pilot, np.flatnonzero(fit.rejected))
```

The two simulations use different random samples, but both identify the first three outcomes (1–3 in R and 0–2 in Python).

The [methods guide](docs/methods.md) covers matched pairs, continuous exposures and replication across studies.
See the [R package](https://github.com/yugjerry/adaplan) and the [Python guide](docs/usage.md) for details.
To analyze a matched observational study, see [Applying AdaPlan to real data](docs/real.md).

## Simulation results

For each design, setting and signal strength, all methods use the same 1,000 simulated datasets.
In the Gaussian simulations, screening gets harder as the null means approach zero.
From setting A to D, the best fixed pilot fraction rises from 10% to 32%.
Over the same settings, AdaPlan’s median pilot fraction rises from 12% to 28%.

![Power by pilot fraction for matched pairs, Gaussian means and replication. Stars mark the best fixed splits and diamonds mark the median adaptive splits.](figures/split_curves_power.png)

Run `bash run_all.sh figures` to redraw the figures from the [saved estimates](simu/reference.json), including the [power curves by signal strength](figures/power_grid.png).
The [reproduction guide](docs/usage.md#simulation-runs) explains how to run a small example or repeat the full simulations.

## Paper

Yu Gui, Michal Engelman, Pamela Herd, Kamil Sicinski, Dylan Small and Zhimei Ren (2026). [*Adaptive sample splitting for large-scale testing of composite hypotheses*](https://arxiv.org/abs/2612.44988).

See [Preparing the study data](docs/loaders.md) for the paper’s observational studies.
The code is available under the [MIT license](LICENSE).
