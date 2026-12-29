source("loaders/write_pairs.R")

if (!requireNamespace("planning.for.gold", quietly = TRUE))
  stop("Install the planning.for.gold package. See docs/loaders.md.")
flood <- planning.for.gold::bangladesh_floods

outcomes <- as.data.frame(flood$data_outcomes)
# values beyond 1e15 are missing-data codes
outcomes[] <- lapply(outcomes, function(x) {
  x <- as.numeric(x)
  x[abs(x) > 1e15] <- NA_real_
  x
})
treated <- as.integer(flood$treated_idx)
control <- as.integer(flood$control_idx)
# keep the outcomes observed for more than 80% of the matched households
observed <- colMeans(!is.na(outcomes[c(treated, control), , drop = FALSE]))
outcomes <- outcomes[observed > 0.8]

pairs <- binary_pairs(outcomes, treated, control)
write_pairs(pairs, study_dir("flood"), "flood", "treat", names(outcomes))
