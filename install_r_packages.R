# Installs the R packages used by the notebook at the versions it was run with.
if (!requireNamespace("remotes", quietly = TRUE)) install.packages("remotes", repos = "https://cloud.r-project.org")
versions <- c(lme4 = "1.1-37", emmeans = "1.11.2")
for (pkg in names(versions)) {
  remotes::install_version(pkg, version = versions[[pkg]], repos = "https://cloud.r-project.org", upgrade = "never")
}
