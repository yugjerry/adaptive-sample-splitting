suppressPackageStartupMessages(library(dplyr))
source("loaders/write_pairs.R")

path <- file.path(study_dir("wls"), "raw", "wls_rl_15_2.dta")
if (!file.exists(path)) stop("Missing ", path, ". See docs/loaders.md.")
covariates <- c("z_sexrsp", "z_brdxdy", "bmmaedu", "bmfaedu", "bmpin1",
                "bmfoc3u", "sibstt", "relfml", "rlur57", "natfth")
outcome_map <- c(
  ph_health = "z_mx001rer", ph_energy = "mx016rer", ph_smoke = "z_mx012rer",
  ph_symptoms = "z_mx082rec", ph_illness = "z_mx117rec", mh_cesd = "z_mu001rec",
  mh_blues = "z_mu003rer", mh_lonely = "z_mu008rer", mh_nogo = "z_mu022rer",
  mh_anger = "nua34rec", mh_anxiety = "nua33rec", wb_selfacc = "z_mn046rec",
  wb_voice = "z_mn007rer", wb_manage = "z_mn014rer", wb_convo = "z_mn031rer",
  wb_mistakes = "z_mn052rer", ir_friends = "z_mz023rer", ir_relatives = "z_mz024rer",
  ir_sibclose = "z_rk062ssd", su_everdrank = "z_ru025re", su_guilt = "z_ru030re",
  su_criticized = "z_ru031re", su_workprob = "z_ru032re", su_famprob = "z_ru033re",
  su_help = "z_ru035re", ec_income = "rp015ree"
)
fields <- c("z_iv219rer", "z_hhstat92p", "z_hhstat92m", covariates, unname(outcome_map))
raw <- haven::read_dta(path, col_select = all_of(fields))
data <- as.data.frame(lapply(raw, as.numeric)) |>
  filter(z_hhstat92p == 1, z_hhstat92m == 1, z_iv219rer %in% 1:4) |>
  mutate(across(everything(), function(x) replace(x, x < 0, NA_real_)),
         treat = as.integer(z_iv219rer > 1), cov_sex = z_sexrsp,
         cov_birthyr = z_brdxdy, cov_maedu = bmmaedu, cov_faedu = bmfaedu,
         cov_logpinc = log(replace(bmpin1, bmpin1 == 0, NA_real_)),
         cov_fasei = bmfoc3u, cov_nsibs = sibstt, cov_townpop = rlur57,
         cov_natfth = case_when(
           natfth == 14 ~ "German",
           natfth %in% c(1:4, 40) ~ "British_Isles",
           natfth %in% c(5:7, 9, 22) ~ "Scandinavian",
           natfth %in% c(15:21, 26:28) ~ "Eastern_European",
           is.na(natfth) ~ "Missing", TRUE ~ "Other"
         ),
         cov_relfml = case_when(
           relfml == 1 ~ "Catholic", relfml == 39 ~ "Lutheran",
           relfml == 43 ~ "Methodist", relfml == 44 ~ "Baptist",
           relfml == 7 ~ "Jewish", relfml == 76 ~ "None",
           relfml >= 17 & relfml <= 75 ~ "Other_Protestant",
           is.na(relfml) ~ "Missing", TRUE ~ "Other"
         ))

numeric_covs <- c("cov_birthyr", "cov_maedu", "cov_faedu", "cov_logpinc",
                  "cov_fasei", "cov_nsibs", "cov_townpop")
categorical <- c("cov_natfth", "cov_relfml")
for (v in numeric_covs) {
  missing <- is.na(data[[v]])
  data[[paste0(v, "_miss")]] <- as.integer(missing)
  if (any(missing)) data[[v]][missing] <- mean(data[[v]], na.rm = TRUE)
}
data <- data |>
  filter(!is.na(cov_sex)) |>
  mutate(across(all_of(categorical), factor)) |>
  rename(all_of(outcome_map))
indicators <- paste0(numeric_covs, "_miss")
indicators <- indicators[vapply(data[indicators], function(x) length(unique(x)) > 1L, logical(1))]

binary <- c("ph_energy", "ph_smoke", "su_everdrank", "su_guilt", "su_criticized",
            "su_workprob", "su_famprob", "su_help")
for (v in binary) data[[v]] <- match(data[[v]], c(2, 1)) - 1L
data <- data |>
  mutate(ir_contact = ir_friends + ir_relatives,
         su_workhome = pmax(su_workprob, su_famprob, na.rm = TRUE),
         ec_income = log1p(ec_income))
outcomes <- append(names(outcome_map), "ir_contact", after = match("ir_relatives", names(outcome_map)))
outcomes <- append(outcomes, "su_workhome", after = match("su_help", outcomes))

set.seed(2026)
formula <- reformulate(c("cov_sex", numeric_covs, categorical, indicators), response = "treat")
matching <- MatchIt::matchit(
  formula, data = data, method = "nearest", distance = "glm", link = "logit",
  caliper = 0.2, std.caliper = TRUE, exact = ~ cov_sex, ratio = 1, replace = FALSE
)
pairs <- MatchIt::match.data(matching, data = data)
write_pairs(pairs, study_dir("wls_abuse"), "wls_abuse", "treat",
            outcomes, binary = c(binary, "su_workhome"))
