# Preparing the study data

These R scripts prepare matched pairs for the paper’s observational studies.
If you already have matched pairs, go directly to [Reading matched pairs](usage.md#reading-matched-pairs).

Run the scripts from the repository root.
Set `ADAPLAN_DATA_DIR` to a private directory for inputs and outputs, or use the default location returned by `tools::R_user_dir("adaplan", "data")` in R.
The input and output paths below are relative to that directory.

## Binary exposures

| Study | Source | Command |
| --- | --- | --- |
| NHANES | R package `CrossScreening` | `Rscript loaders/nhanes.R` |
| Bangladesh floods | R package `planning.for.gold` | `Rscript loaders/flood.R` |
| Wisconsin Longitudinal Study (WLS), childhood abuse | `wls/raw/wls_rl_15_2.dta` | `Rscript loaders/wls_abuse.R` |

The first two studies are public, and their data come with R packages.

```r
install.packages("remotes")
remotes::install_version("CrossScreening", "0.1.1")
remotes::install_github("WillBekerman/planning-for-gold-R")
```

The NHANES loader leaves out the survey weight `WTSH2YR` and puts the outcomes on the log2 scale.
The flood loader keeps the outcomes observed for more than 80% of the matched households.
The WLS childhood abuse analysis requires `haven`, `dplyr` and `MatchIt`.

## WLS and the 1940 Census

Install `haven`, `dplyr` and `nbpMatching`.
Place `ipums40_g_hhper.dta`, `census_indices.dta`, `wls_outs.dta`, `wls_rl_15_2.dta`, `economic.dta` and `physical.dta` in `wls/raw/`.
The first script links the records and saves `wls/cohort.rds`.
The second matches graduates on age and sex.

```sh
Rscript loaders/wls_01_load.R
Rscript loaders/wls_02_preprocess.R
```

If the outcome files have different names or locations, pass both paths to the first script in the order shown.

```sh
Rscript loaders/wls_01_load.R /path/to/economic.dta /path/to/physical.dta
```

## Output

Each study directory (`nhanes/`, `flood/`, `wls_abuse/` or `wls/`) contains a `<study>_pairs.csv` file with two rows per pair and a `<study>_outcomes.csv` file listing the outcome names and types.
When calling [`read_pairs`](usage.md#reading-matched-pairs), use `trt="treat"` for binary exposures and `trt="zsesind_v2"` for the Census linkage.
[Applying AdaPlan to real data](real.md) shows how to analyze a prepared study.
