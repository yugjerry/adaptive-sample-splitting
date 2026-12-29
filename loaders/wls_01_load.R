suppressPackageStartupMessages(library(dplyr))
source("loaders/write_pairs.R")

dir <- study_dir("wls")
raw_dir <- file.path(dir, "raw")
outcome_paths <- commandArgs(trailingOnly = TRUE)
if (!length(outcome_paths))
  outcome_paths <- file.path(raw_dir, c("economic.dta", "physical.dta"))
if (length(outcome_paths) != 2L || any(!nzchar(outcome_paths)))
  stop("Usage: Rscript loaders/wls_01_load.R [economic.dta physical.dta]")

read_source <- function(path, columns) {
  if (!file.exists(path)) stop("Missing ", path, ". See docs/loaders.md.")
  haven::read_dta(path, col_select = all_of(c("idpriv", columns)))
}

graduates <- function(path, columns) {
  x <- read_source(path, c("rtype", columns))
  x <- x[which(as.character(x$rtype) == "g"), c("idpriv", columns)]
  stopifnot(nrow(x) > 0L, !anyNA(x$idpriv), !anyDuplicated(x$idpriv))
  as.data.frame(lapply(x, as.numeric))
}

census <- read_source(file.path(raw_dir, "ipums40_g_hhper.dta"), c(
  "who", "numperhh", "hhtype", "cpi99", "urban", "sizepl", "farm",
  "ownershp", "rent", "multgen", "famsize", "nchild", "nsibs"
))
parents <- census[census$who %in% c(3, 4), ]
stopifnot(!anyNA(parents$idpriv), !anyDuplicated(parents[c("idpriv", "who")]))
parents <- parents[complete.cases(parents), ]
cohort <- intersect(as.numeric(parents$idpriv[parents$who == 3]),
                    as.numeric(parents$idpriv[parents$who == 4]))
stopifnot(length(cohort) > 0L)

index <- graduates(file.path(raw_dir, "census_indices.dta"), character())
binary <- c("sum_hypertension", "sum_diabetes", "sum_cancer", "sum_LungDisease",
            "sum_HeartDisease", "sum_stroke")
core <- graduates(file.path(raw_dir, "wls_outs.dta"), c(
  "McArdleRasch11", "ADLs", "imp_ImRec04", "imp_ImRec11", "imp_DelRec04", "imp_DelRec11",
  "imp_LetFlu04", "imp_LetFlu11", "imp_CatFlu04", "imp_CatFlu11", "imp_DigOrd04",
  "imp_DigOrd11", "imp_McArdleSimple11", "imp_wais6item04", "imp_wais6item11",
  "std_TICS20", "depression04", binary, "ADL_walking", "ADL_dressing", "ADL_bathing"
))
stopifnot(identical(core$ADLs, core$ADL_walking + core$ADL_dressing + core$ADL_bathing),
          all(is.na(core$ADLs) | core$ADLs %in% 0:3))
core <- core |>
  select(-ADL_walking, -ADL_dressing, -ADL_bathing) |>
  mutate(n_chronic_conditions = sum_stroke + sum_HeartDisease + sum_hypertension + sum_LungDisease)

survey_map <- c(
  big5_agree = "z_ih009rec", big5_consc = "z_ih017rec", big5_extra = "z_ih001rec",
  big5_neuro = "z_ih025rec", big5_open = "z_ih032rec", ryff_auton = "z_in001rec",
  ryff_envmast = "z_in010rec", ryff_matter = "z_in072rec", ryff_pgrow = "z_in019rec",
  hui_vision = "z_gx203sre", hui_hearing = "z_gx204sre", hui_speech = "z_gx205sre",
  hui_ambulation = "z_gx206sre", hui_dexterity = "z_gx207sre", hui_emotion = "z_gx208sre",
  hui_cognition = "z_gx209sre", hui_pain = "z_gx210sre", hui_overall = "z_ax202bma",
  srh_now_05 = "z_ix001rer", srh_peers_05 = "z_ix002rer", appearance_chg10_05 = "z_ix004rer",
  srh_now_06 = "z_jx001rer", srh_peers_06 = "z_jx002rer", appearance_chg5_06 = "z_jx004rer",
  age = "agersp", sex = "z_sexrsp", n_children_bio = "z_kidsno", age_first_marriage = "z_agrfm"
)
survey <- graduates(file.path(raw_dir, "wls_rl_15_2.dta"), unname(survey_map)) |>
  rename(all_of(survey_map)) |>
  mutate(across(-c(idpriv, hui_overall), function(x) replace(x, x < 0, NA_real_)),
         hui_overall = replace(hui_overall, hui_overall < -1, NA_real_),
         age_first_marriage = age_first_marriage / 10)

economic <- graduates(outcome_paths[1], c(
  "zsesind_v2", "ihsTHI92imp", "ihsNW04imp", "zFinLitInd", "positive_rel", "purp_in_life",
  "zRiskGainInd", "zRiskLossInd", "zTimePrefInd", "edyrs_base92"
))
physical <- graduates(outcome_paths[2], c(
  "cBMI92", "chair_rise", "grip_strength", "walking_speed", "lung_strength"
))

linked <- core |>
  filter(idpriv %in% cohort, idpriv %in% index$idpriv) |>
  inner_join(survey, by = "idpriv") |>
  inner_join(economic, by = "idpriv") |>
  inner_join(physical, by = "idpriv") |>
  select(-idpriv) |>
  relocate(n_children_bio, age_first_marriage, .after = last_col())
stopifnot(nrow(linked) == length(cohort), all(linked$sex %in% 1:2), all(is.na(linked$age) | linked$age %in% 15:20))

saveRDS(list(data = linked, binary = binary), file.path(dir, "cohort.rds"))
