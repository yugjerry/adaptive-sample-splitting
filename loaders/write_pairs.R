study_dir <- function(study) {
  root <- Sys.getenv("ADAPLAN_DATA_DIR", unset = tools::R_user_dir("adaplan", "data"))
  if (!nzchar(root)) stop("Set ADAPLAN_DATA_DIR to your private data directory.")
  file.path(path.expand(root), study)
}

binary_pairs <- function(outcomes, treated, control) {
  n <- length(treated)
  stopifnot(n > 0L, length(control) == n)
  indices <- as.vector(rbind(treated, control))
  stopifnot(!anyDuplicated(indices), all(indices %in% seq_len(nrow(outcomes))))
  data.frame(subclass = rep(seq_len(n), each = 2L), treat = rep(1:0, n),
             outcomes[indices, , drop = FALSE], check.names = FALSE)
}

write_pairs <- function(data, dir, stem, exposure, outcomes, binary = NULL) {
  columns <- c("subclass", exposure, outcomes)
  stopifnot(length(outcomes) > 0L, !anyDuplicated(columns))
  pairs <- as.data.frame(data)[, columns, drop = FALSE]
  if (!nrow(pairs) || anyNA(pairs$subclass) || any(table(pairs$subclass) != 2L))
    stop("Each subclass must have a nonmissing ID and exactly two rows.")
  z <- pairs[[exposure]]
  if (!is.numeric(z) || !all(is.finite(z)) || anyDuplicated(pairs[c("subclass", exposure)]))
    stop("Each pair must have two distinct finite exposures.")
  valid <- function(x) is.numeric(x) && !any(is.infinite(x))
  if (!all(vapply(pairs[outcomes], valid, logical(1))))
    stop("Outcome values must be numeric and finite or missing.")

  if (is.null(binary)) {
    is_binary <- function(x) setequal(x[!is.na(x)], c(0, 1))
    binary <- outcomes[vapply(pairs[outcomes], is_binary, logical(1))]
  }
  stopifnot(all(binary %in% outcomes),
            all(vapply(pairs[binary], function(x) all(is.na(x) | x %in% 0:1), logical(1))))
  manifest <- data.frame(outcome = outcomes, type = ifelse(outcomes %in% binary, "binary", "continuous"))

  numeric_cols <- vapply(pairs, is.numeric, logical(1))
  pairs[numeric_cols] <- lapply(pairs[numeric_cols], function(x) ifelse(is.na(x), NA, sprintf("%.17g", x)))
  dir.create(dir, recursive = TRUE, showWarnings = FALSE)
  quote_fields <- any(grepl('[,"\r\n]', c(columns, as.character(pairs$subclass))))
  write.csv(pairs, file.path(dir, paste0(stem, "_pairs.csv")), row.names = FALSE, na = "", quote = quote_fields)
  write.csv(manifest, file.path(dir, paste0(stem, "_outcomes.csv")), row.names = FALSE)
}
