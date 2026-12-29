# R/train_model.R
# Trains and evaluates a Loan Default prediction model on credit_risk_dataset.csv
# Outputs:
#   models/credit_workflow.rds   - Fitted tidymodels workflow for live predictions
#   models/model_metrics.rds     - ROC curve, AUC, importance, and test predictions

suppressPackageStartupMessages({
  library(tidyverse)
  library(tidymodels)
  library(ranger)
})

# ------------------------------------------------------------------------------
# 1. Load & Inspect Raw Data
# ------------------------------------------------------------------------------
loans_raw <- read_csv("data/credit_risk_dataset.csv", show_col_types = FALSE)

cat("Raw dataset:", nrow(loans_raw), "rows x", ncol(loans_raw), "columns\n")
cat("Missing values per column:\n")
print(colSums(is.na(loans_raw)))

# ------------------------------------------------------------------------------
# 2. Data Cleaning & Outlier Removal
# ------------------------------------------------------------------------------
# Known issues in credit_risk_dataset.csv:
# - Exact duplicate rows
# - Unrealistic ages (e.g., 123, 144)
# - Unrealistic employment lengths (e.g., 123 years)
# - Missing values in person_emp_length and loan_int_rate (imputed in recipe below)

loans_clean <- loans_raw %>%
  distinct() %>%
  filter(
    person_age <= 100,
    is.na(person_emp_length) | person_emp_length <= 60
  ) %>%
  mutate(
    # Target factor: put "Default" first so yardstick treats it as the positive class
    loan_status = factor(
      if_else(loan_status == 1, "Default", "Paid"),
      levels = c("Default", "Paid")
    ),
    # Explicit factor levels so Shiny inputs always match training levels
    person_home_ownership = factor(
      person_home_ownership,
      levels = c("RENT", "OWN", "MORTGAGE", "OTHER")
    ),
    loan_intent = factor(
      loan_intent,
      levels = c("PERSONAL", "EDUCATION", "MEDICAL", "VENTURE",
                 "HOMEIMPROVEMENT", "DEBTCONSOLIDATION")
    ),
    loan_grade = factor(
      loan_grade,
      levels = c("A", "B", "C", "D", "E", "F", "G")
    ),
    cb_person_default_on_file = factor(
      cb_person_default_on_file,
      levels = c("Y", "N")
    )
  )

cat("Cleaned dataset:", nrow(loans_clean), "rows\n")
cat("Class distribution:\n")
print(prop.table(table(loans_clean$loan_status)))

# ------------------------------------------------------------------------------
# 3. Stratified Train / Test Split
# ------------------------------------------------------------------------------
set.seed(123)
loan_split <- initial_split(loans_clean, prop = 0.80, strata = loan_status)
train_data <- training(loan_split)
test_data  <- testing(loan_split)

# ------------------------------------------------------------------------------
# 4. Preprocessing Recipe
# ------------------------------------------------------------------------------
# Imputation happens inside the recipe so there is zero data leakage from test_data
loan_recipe <- recipe(loan_status ~ ., data = train_data) %>%
  step_impute_median(all_numeric_predictors()) %>%
  step_impute_mode(all_nominal_predictors()) %>%
  step_dummy(all_nominal_predictors()) %>%
  step_zv(all_predictors()) %>%
  step_normalize(all_numeric_predictors())

# ------------------------------------------------------------------------------
# 5. Model Specification & Workflow
# ------------------------------------------------------------------------------
rf_spec <- rand_forest(
  trees = 300,
  min_n = 10
) %>%
  set_engine("ranger", importance = "impurity") %>%
  set_mode("classification")

loan_workflow <- workflow() %>%
  add_recipe(loan_recipe) %>%
  add_model(rf_spec)

cat("\nTraining Random Forest model...\n")
fitted_wf <- fit(loan_workflow, data = train_data)
cat("Training complete.\n")

# ------------------------------------------------------------------------------
# 6. Evaluate on Test Set
# ------------------------------------------------------------------------------
test_preds <- predict(fitted_wf, test_data, type = "prob") %>%
  bind_cols(predict(fitted_wf, test_data)) %>%
  bind_cols(test_data %>% select(loan_status))

roc_auc_val  <- roc_auc(test_preds, truth = loan_status, .pred_Default)
roc_curve_df <- roc_curve(test_preds, truth = loan_status, .pred_Default)
conf_mat_val <- conf_mat(test_preds, truth = loan_status, estimate = .pred_class)
acc_val      <- accuracy(test_preds, truth = loan_status, estimate = .pred_class)

cat("\n--- Test Set Performance ---\n")
print(bind_rows(roc_auc_val, acc_val))
print(conf_mat_val)

# Extract variable importance directly from ranger (no vip package needed)
rf_engine <- extract_fit_engine(fitted_wf)
importance_df <- tibble(
  Variable   = names(rf_engine$variable.importance),
  Importance = as.numeric(rf_engine$variable.importance)
) %>%
  arrange(desc(Importance))

# ------------------------------------------------------------------------------
# 7. Save Artifacts for Shiny App
# ------------------------------------------------------------------------------
dir.create("models", showWarnings = FALSE)

saveRDS(fitted_wf, "models/credit_workflow.rds")
saveRDS(
  list(
    auc        = roc_auc_val,
    accuracy   = acc_val,
    roc_df     = roc_curve_df,
    test_preds = test_preds,
    importance = importance_df
  ),
  "models/model_metrics.rds"
)

cat("\nSaved:\n  - models/credit_workflow.rds\n  - models/model_metrics.rds\n")