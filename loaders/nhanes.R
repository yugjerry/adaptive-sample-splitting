source("loaders/write_pairs.R")

if (!requireNamespace("CrossScreening", quietly = TRUE))
  stop("Install the CrossScreening package. See docs/loaders.md.")
data("nhanes.fish", "nhanes.fish.match", package = "CrossScreening")

outcomes <- nhanes.fish[startsWith(names(nhanes.fish), "o.")]
# WTSH2YR is a survey weight
outcomes$o.WTSH2YR <- NULL
names(outcomes) <- sub("^o[.]", "o_", names(outcomes))
# log2 scale, adding one to outcomes whose minimum is zero
outcomes[] <- lapply(outcomes, function(x) {
  offset <- as.integer(min(x, na.rm = TRUE) == 0)
  x[x < 0] <- NA_real_
  log2(x + offset)
})

pairs <- binary_pairs(outcomes, nhanes.fish.match$treated, nhanes.fish.match$control)
write_pairs(pairs, study_dir("nhanes"), "nhanes", "treat", names(outcomes))
