project_root <- normalizePath(file.path(dirname(commandArgs(trailingOnly = FALSE)[1]), ".."), mustWork = FALSE)
if (!file.exists(file.path(project_root, "results", "model_predictions_test.csv"))) {
  project_root <- normalizePath(getwd())
}

prediction_file <- file.path(project_root, "results", "model_predictions_test.csv")
table_dir <- file.path(project_root, "results", "tables")
figure_dir <- file.path(project_root, "results", "figures")

target <- "elevated_chronic_risk"
threshold <- 0.50
random_state <- 2026
n_bootstrap <- 5000
z_975 <- qnorm(0.975)

subgroup_vars <- c(
  "sex",
  "age_group",
  "income_group",
  "education",
  "race_ethnicity"
)

wilson_interval <- function(successes, total) {
  if (total == 0) {
    return(c(NA_real_, NA_real_))
  }
  proportion <- successes / total
  denominator <- 1 + z_975^2 / total
  center <- (proportion + z_975^2 / (2 * total)) / denominator
  half_width <- z_975 * sqrt(
    proportion * (1 - proportion) / total + z_975^2 / (4 * total^2)
  ) / denominator
  c(max(0, center - half_width), min(1, center + half_width))
}

stratified_bootstrap_auc <- function(y_true, y_probability, seed) {
  set.seed(seed)
  positive_indices <- which(y_true == 1)
  negative_indices <- which(y_true == 0)
  estimates <- numeric(n_bootstrap)

  for (index in seq_len(n_bootstrap)) {
    sampled_indices <- c(
      sample(positive_indices, length(positive_indices), replace = TRUE),
      sample(negative_indices, length(negative_indices), replace = TRUE)
    )
    estimates[index] <- as.numeric(
      pROC::auc(
        y_true[sampled_indices],
        y_probability[sampled_indices],
        levels = c(0, 1),
        direction = "<",
        quiet = TRUE
      )
    )
  }
  as.numeric(quantile(estimates, c(0.025, 0.975), names = FALSE))
}

predictions <- read.csv(prediction_file, check.names = FALSE)
model_names <- unique(predictions$model)

overall_rows <- vector("list", length(model_names))
for (model_index in seq_along(model_names)) {
  model_name <- model_names[model_index]
  model_frame <- predictions[predictions$model == model_name, ]
  y_true <- as.integer(model_frame[[target]])
  y_probability <- model_frame$predicted_risk
  y_predicted <- as.integer(model_frame$predicted_class)

  true_positive <- sum(y_true == 1 & y_predicted == 1)
  false_negative <- sum(y_true == 1 & y_predicted == 0)
  true_negative <- sum(y_true == 0 & y_predicted == 0)
  false_positive <- sum(y_true == 0 & y_predicted == 1)

  auc_value <- as.numeric(
    pROC::auc(
      y_true,
      y_probability,
      levels = c(0, 1),
      direction = "<",
      quiet = TRUE
    )
  )
  auc_ci <- stratified_bootstrap_auc(
    y_true,
    y_probability,
    random_state + model_index - 1
  )
  sensitivity_ci <- wilson_interval(true_positive, true_positive + false_negative)
  specificity_ci <- wilson_interval(true_negative, true_negative + false_positive)
  fnr_ci <- wilson_interval(false_negative, false_negative + true_positive)

  overall_rows[[model_index]] <- data.frame(
    model = model_name,
    threshold = threshold,
    n = nrow(model_frame),
    auc = auc_value,
    auc_ci_low = auc_ci[1],
    auc_ci_high = auc_ci[2],
    accuracy = mean(y_true == y_predicted),
    sensitivity = true_positive / (true_positive + false_negative),
    sensitivity_ci_low = sensitivity_ci[1],
    sensitivity_ci_high = sensitivity_ci[2],
    specificity = true_negative / (true_negative + false_positive),
    specificity_ci_low = specificity_ci[1],
    specificity_ci_high = specificity_ci[2],
    false_negative_rate = false_negative / (false_negative + true_positive),
    false_negative_rate_ci_low = fnr_ci[1],
    false_negative_rate_ci_high = fnr_ci[2],
    brier_score = mean((y_probability - y_true)^2),
    true_negatives = true_negative,
    false_positives = false_positive,
    false_negatives = false_negative,
    true_positives = true_positive
  )
}
overall_table <- do.call(rbind, overall_rows)

subgroup_rows <- list()
row_index <- 1
for (model_name in model_names) {
  model_frame <- predictions[predictions$model == model_name, ]
  for (subgroup in subgroup_vars) {
    subgroup_values <- as.character(model_frame[[subgroup]])
    subgroup_values[is.na(subgroup_values) | subgroup_values == ""] <- "Missing"
    for (level in unique(subgroup_values)) {
      subset <- model_frame[subgroup_values == level, ]
      outcome_positive <- subset[subset[[target]] == 1, ]
      false_negative <- sum(outcome_positive$predicted_class == 0)
      true_positive <- sum(outcome_positive$predicted_class == 1)
      denominator <- false_negative + true_positive
      fnr_ci <- wilson_interval(false_negative, denominator)
      sensitivity_ci <- wilson_interval(true_positive, denominator)

      subgroup_rows[[row_index]] <- data.frame(
        model = model_name,
        subgroup = subgroup,
        level = level,
        n = nrow(subset),
        outcome_positive = denominator,
        false_negatives = false_negative,
        true_positives = true_positive,
        false_negative_rate = ifelse(denominator == 0, NA, false_negative / denominator),
        false_negative_rate_ci_low = fnr_ci[1],
        false_negative_rate_ci_high = fnr_ci[2],
        sensitivity = ifelse(denominator == 0, NA, true_positive / denominator),
        sensitivity_ci_low = sensitivity_ci[1],
        sensitivity_ci_high = sensitivity_ci[2],
        observed_outcome_prevalence = mean(subset[[target]]),
        mean_predicted_risk = mean(subset$predicted_risk)
      )
      row_index <- row_index + 1
    }
  }
}
subgroup_table <- do.call(rbind, subgroup_rows)

write.csv(
  overall_table,
  file.path(table_dir, "model_performance_with_ci.csv"),
  row.names = FALSE
)
write.csv(
  subgroup_table,
  file.path(table_dir, "subgroup_false_negative_rates_with_ci.csv"),
  row.names = FALSE
)

plot_data <- subgroup_table[
  subgroup_table$model == "logistic_regression" &
    subgroup_table$outcome_positive >= 20,
]
plot_data <- plot_data[order(plot_data$subgroup, -plot_data$false_negative_rate), ]
plot_data$label <- paste(
  gsub("_", " ", plot_data$subgroup),
  plot_data$level,
  sep = ": "
)
plot_data$label <- factor(plot_data$label, levels = rev(plot_data$label))
plot_data$subgroup_display <- tools::toTitleCase(
  gsub("_", " ", plot_data$subgroup)
)

fnr_plot <- ggplot2::ggplot(
  plot_data,
  ggplot2::aes(x = false_negative_rate, y = label, fill = subgroup_display)
) +
  ggplot2::geom_col(width = 0.78, show.legend = TRUE) +
  ggplot2::labs(
    x = "False negative rate among outcome-positive participants",
    y = NULL,
    title = "False negative rate by subgroup: logistic regression",
    fill = "Subgroup"
  ) +
  ggplot2::coord_cartesian(
    xlim = c(0, min(1, max(0.05, max(plot_data$false_negative_rate) * 1.2)))
  ) +
  ggplot2::theme_minimal(base_size = 11) +
  ggplot2::theme(
    panel.grid.major.y = ggplot2::element_blank(),
    legend.position = "bottom"
  )
ggplot2::ggsave(
  file.path(figure_dir, "false_negative_rate_by_subgroup_logistic_regression.png"),
  fnr_plot,
  width = 10,
  height = max(6, 0.35 * nrow(plot_data)),
  dpi = 200
)

calibration_rows <- list()
row_index <- 1
for (model_name in model_names) {
  model_frame <- predictions[predictions$model == model_name, ]
  ranks <- rank(model_frame$predicted_risk, ties.method = "first")
  model_frame$risk_bin <- cut(
    ranks,
    breaks = 10,
    labels = FALSE,
    include.lowest = TRUE
  )
  bins <- aggregate(
    cbind(predicted_risk, model_frame[[target]]) ~ risk_bin,
    data = model_frame,
    FUN = mean
  )
  names(bins)[3] <- "observed_outcome_prevalence"
  bins$model <- gsub("_", " ", model_name)
  calibration_rows[[row_index]] <- bins
  row_index <- row_index + 1
}
calibration_data <- do.call(rbind, calibration_rows)

calibration_plot <- ggplot2::ggplot(
  calibration_data,
  ggplot2::aes(
    x = predicted_risk,
    y = observed_outcome_prevalence,
    color = model
  )
) +
  ggplot2::geom_abline(
    intercept = 0,
    slope = 1,
    linetype = "dashed",
    color = "black",
    linewidth = 0.5
  ) +
  ggplot2::geom_line(linewidth = 0.7) +
  ggplot2::geom_point(size = 2) +
  ggplot2::coord_equal(xlim = c(0, 1), ylim = c(0, 1)) +
  ggplot2::labs(
    x = "Mean predicted risk",
    y = "Observed composite outcome prevalence",
    title = "Overall calibration by predicted-risk decile",
    color = NULL
  ) +
  ggplot2::theme_minimal(base_size = 11) +
  ggplot2::theme(legend.position = "bottom")
ggplot2::ggsave(
  file.path(figure_dir, "calibration_overall.png"),
  calibration_plot,
  width = 7,
  height = 6,
  dpi = 200
)

cat("Confidence intervals and revised figures created from existing predictions.\n")
print(overall_table)
