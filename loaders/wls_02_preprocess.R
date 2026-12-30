source("loaders/write_pairs.R")

dir <- study_dir("wls")
path <- file.path(dir, "cohort.rds")
if (!file.exists(path)) stop("Run Rscript loaders/wls_01_load.R first.")
cohort <- readRDS(path)
x <- cohort$data
exposure <- "zsesind_v2"
covariates <- c("sex", "age")
fields <- c(covariates, exposure)

# Assess eligibility on all 64 measures (at least 52 observed per graduate).
# On expert advice, omit the two appearance items only from the 62-outcome analysis.
panel <- setdiff(names(x), fields)
outcomes <- setdiff(panel, c("appearance_chg10_05", "appearance_chg5_06"))
stopifnot(length(panel) == 64L, length(outcomes) == 62L)

complete <- complete.cases(x[fields])
eligible <- complete & rowSums(!is.na(x[panel])) >= ceiling(0.8 * length(panel))
graduates <- x[eligible, ]
stopifnot(nrow(graduates) >= 2L)

set.seed(42)
distance <- as.matrix(dist(scale(graduates[covariates])))
matching <- nbpMatching::nonbimatch(nbpMatching::distancematrix(distance))
halves <- as.data.frame(matching$halves)
first <- as.integer(halves$Group1.Row)
second <- as.integer(halves$Group2.Row)
valid <- first < second & second <= nrow(graduates)
indices <- as.vector(rbind(first[valid], second[valid]))
stopifnot(length(indices) == 2L * (nrow(graduates) %/% 2L), !anyDuplicated(indices),
          all(indices %in% seq_len(nrow(graduates))))
pairs <- graduates[indices, ]
pairs$subclass <- rep(seq_len(nrow(pairs) %/% 2L), each = 2L)
pairs <- pairs[order(pairs$subclass, -pairs[[exposure]]), ]

write_pairs(pairs, dir, "wls", exposure, outcomes, binary = cohort$binary)
