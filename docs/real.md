# Applying AdaPlan to real data

This guide applies AdaPlan to two public studies from the paper with the [R package](https://github.com/yugjerry/adaplan) and shows the [results](#results).
It also explains how to analyze [your own study](#using-your-own-study).

| Study | Exposure | Outcomes | Source |
| --- | --- | --- | --- |
| NHANES | High or low fish consumption | Laboratory measurements such as blood mercury | [Zhao et al. (2018)](https://doi.org/10.1080/01621459.2017.1407770) |
| Bangladesh floods | Exposure to the 1998 flood | Household outcomes such as food prices, credit and illness | [Household survey, 1998–99](https://doi.org/10.7910/DVN/UJA9N5) |

## Preparing the pairs

Install the two R packages listed in [Preparing the study data](loaders.md#binary-exposures).
Then choose a directory for the data and run the loaders from the repository root.

```sh
export ADAPLAN_DATA_DIR="$HOME/adaplan-data"
Rscript loaders/nhanes.R
Rscript loaders/flood.R
```

Each loader writes the matched pairs and the outcome names to its own folder, `nhanes/` or `flood/`.

## Running the analysis

Install the [R package](https://github.com/yugjerry/adaplan) from GitHub.
The function below reads the files of a study, puts the pairs in random order and applies `adaplan_dose()` at one sensitivity bound $\Gamma$.
The loops in the next two sections reproduce the AdaPlan results in the paper.

```r
library(adaplan)

analyze <- function(study, gamma, seed) {
  files <- file.path(Sys.getenv("ADAPLAN_DATA_DIR", "~/adaplan-data"), study, study)
  outcomes <- read.csv(paste0(files, "_outcomes.csv"))$outcome
  pairs <- read.csv(paste0(files, "_pairs.csv"), check.names = FALSE)
  pairs <- pairs[order(pairs$subclass, pairs$treat), c("treat", outcomes)]
  gaps <- pairs[c(FALSE, TRUE), ] - pairs[c(TRUE, FALSE), ]

  total <- nrow(gaps)
  set.seed(seed)
  gaps <- gaps[sample.int(total), ]
  grid <- seq(total %/% 10, 0.8 * total, by = total %/% 50)
  fit <- adaplan_dose(gaps$treat, gaps[outcomes], gamma = gamma, grid = grid,
                      warmup = grid[1] / total, seed = 20261114)

  cat("\n", study, ", gamma = ", gamma, ": ", fit$pilot, " pilot pairs, ",
      sum(fit$results$selected), " outcomes tested\n", sep = "")
  print(subset(fit$results, rejected, c(hypothesis, alternative)), row.names = FALSE)
}
```

At each bound, the analysis has three steps.

1. The first 10% of the pairs form a warm-up pilot, which fixes the direction of each test.
2. The pilot grows by 2% of the pairs at a time, rounded down to whole pairs and up to 80%, until the [stopping rule](../README.md#when-to-stop) is met.
3. The selected outcomes are tested on the remaining pairs with a Bonferroni correction at level 0.1.

## Reading the output

For each bound, the function prints the pilot size, the number of outcomes tested and the rejected outcomes.

```r
for (gamma in c(1, 2, 9, 13)) analyze("nhanes", gamma, seed = 69)
```

For example, this is the NHANES output at $\Gamma = 2$.

```text
nhanes, gamma = 2: 83 pilot pairs, 4 outcomes tested
 hypothesis alternative
   o_LBXTHG     greater
   o_LBXIHG     greater
   o_LBXBGM     greater
```

An outcome labeled `greater` increases with the exposure, and one labeled `less` decreases.
At $\Gamma = 1$, the tests assume no unmeasured confounding.
At $\Gamma = 2$, they allow for unmeasured confounding that changes the odds of exposure within a pair by a factor of up to two.
AdaPlan chooses a pilot size at each bound separately.

## Results

The tables show the outcomes that AdaPlan rejects, with the direction of each effect.
They are a demonstration for one order of the pairs.

### NHANES

| | Name in the data | $\Gamma = 1$ | $\Gamma = 2$ | $\Gamma = 9$ | $\Gamma = 13$ |
| --- | --- | --- | --- | --- | --- |
| Pilot pairs | | 27 | 83 | 35 | 35 |
| Outcomes tested | | 40 | 4 | 3 | 3 |
| Blood methylmercury | `o_LBXBGM` | greater | greater | greater | greater |
| Total blood mercury | `o_LBXTHG` | greater | greater | greater | greater |
| Blood inorganic mercury | `o_LBXIHG` | greater | greater | | |
| Blood selenium | `o_LBXBSE` | greater | | | |

### Bangladesh floods

```r
for (gamma in c(1, 1.5, 2.5, 4)) analyze("flood", gamma, seed = 65)
```

| | Name in the data | $\Gamma = 1$ | $\Gamma = 1.5$ | $\Gamma = 2.5$ | $\Gamma = 4$ |
| --- | --- | --- | --- | --- | --- |
| Pilot pairs | | 25 | 25 | 53 | 37 |
| Outcomes tested | | 77 | 63 | 17 | 13 |
| Days under flood water | `days.water` | greater | greater | greater | greater |
| Flood-water depth | `ft.water` | greater | greater | greater | greater |
| Days displaced from home | `days.away.home` | greater | greater | greater | greater |
| Tube well for cooking water | `tubewell.cooking` | less | less | less | |
| Tube well for washing water | `tubewell.washing` | less | less | | |
| Food price index | `food.price.idx` | greater | greater | | |
| Value of credit taken | `credit.val` | greater | | | |
| Food bought on credit per capita | `food.credit.val.pc` | greater | greater | | |
| Budget share on pulses | `pulses.budget` | greater | greater | | |
| Days ill | `days.ill` | greater | greater | | |
| Food produced per capita | `food.produced.val.pc` | less | | | |

## Using your own study

Call `adaplan_dose()` with two inputs that have one row per pair.

| Input | Contents |
| --- | --- |
| `dz` | Exposure gap of each pair, higher minus lower exposure (1 for a binary exposure) |
| `dr` | Outcome differences in the same direction, with one named column per outcome and `NA` for missing values |

```r
fit <- adaplan_dose(dz, dr, gamma = 2, seed = 65)
fit
```

Choose the order of the pairs, the bound and the seed before looking at the outcomes.
Printing `fit` gives a summary, and `fit$results` has one row per outcome.

For a continuous exposure, the bound for a pair depends on its [exposure gap](usage.md#directions-and-sensitivity-bounds).
To work in Python, call [`read_pairs`](usage.md#reading-matched-pairs) and `dose_test`.
