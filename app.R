# app.R
# Loan Default & Credit Risk Scorer Dashboard
# Requires:
#   models/credit_workflow.rds
#   models/model_metrics.rds

library(shiny)
library(shinydashboard)
library(tidyverse)
library(tidymodels)
library(ranger)
library(DT)

# ------------------------------------------------------------------------------
# 1. Load Pre-trained Model & Evaluation Artifacts
# ------------------------------------------------------------------------------
fitted_wf     <- readRDS("models/credit_workflow.rds")
model_metrics <- readRDS("models/model_metrics.rds")

roc_auc_val   <- round(model_metrics$auc$.estimate, 3)
test_acc_val  <- round(model_metrics$accuracy$.estimate * 100, 1)
roc_df        <- model_metrics$roc_df
test_preds    <- model_metrics$test_preds
importance_df <- model_metrics$importance

# Explicit factor levels matching R/train_model.R
home_levels   <- c("RENT", "OWN", "MORTGAGE", "OTHER")
intent_levels <- c("PERSONAL", "EDUCATION", "MEDICAL", "VENTURE",
                   "HOMEIMPROVEMENT", "DEBTCONSOLIDATION")
grade_levels  <- c("A", "B", "C", "D", "E", "F", "G")
def_levels    <- c("Y", "N")

# Helper to standardize uploaded CSVs to match training schema
prep_applicant_data <- function(df) {
  df %>%
    mutate(
      person_age                 = as.numeric(person_age),
      person_income              = as.numeric(person_income),
      person_home_ownership      = factor(person_home_ownership, levels = home_levels),
      person_emp_length          = as.numeric(person_emp_length),
      loan_intent                = factor(loan_intent, levels = intent_levels),
      loan_grade                 = factor(loan_grade, levels = grade_levels),
      loan_amnt                  = as.numeric(loan_amnt),
      loan_int_rate              = as.numeric(loan_int_rate),
      loan_percent_income        = if ("loan_percent_income" %in% names(.)) {
        as.numeric(loan_percent_income)
      } else {
        as.numeric(loan_amnt) / pmax(as.numeric(person_income), 1)
      },
      cb_person_default_on_file  = factor(cb_person_default_on_file, levels = def_levels),
      cb_person_cred_hist_length = as.numeric(cb_person_cred_hist_length)
    )
}

# ------------------------------------------------------------------------------
# 2. UI Definition
# ------------------------------------------------------------------------------
ui <- dashboardPage(
  skin = "blue",
  dashboardHeader(title = "Loan Default Scorer"),
  
  dashboardSidebar(
    sidebarMenu(
      id = "tabs",
      menuItem("Risk Scorer", tabName = "scorer", icon = icon("user-check")),
      menuItem("Model Performance", tabName = "performance", icon = icon("chart-line")),
      menuItem("Batch CSV Scoring", tabName = "batch", icon = icon("file-csv"))
    ),
    hr(),
    sliderInput(
      "threshold",
      label = "Decision Threshold",
      min = 0.05, max = 0.95, value = 0.50, step = 0.01
    ),
    helpText(
      style = "padding: 0 15px; color: #b8c7ce; font-size: 12px;",
      "Applicants with a default probability at or above this threshold are flagged as High Risk."
    )
  ),
  
  dashboardBody(
    tabItems(
      # ------------------------------------------------------------------------
      # TAB 1: Single Applicant Risk Scorer
      # ------------------------------------------------------------------------
      tabItem(
        tabName = "scorer",
        fluidRow(
          box(
            title = "Applicant & Loan Details",
            status = "primary",
            solidHeader = TRUE,
            width = 4,
            numericInput("age", "Age (years)", value = 30, min = 18, max = 100),
            numericInput("income", "Annual Income ($)", value = 55000, min = 1000, step = 1000),
            selectInput("home", "Home Ownership", choices = home_levels, selected = "RENT"),
            numericInput("emp_length", "Employment Length (years)", value = 5, min = 0, max = 60, step = 0.5),
            selectInput("intent", "Loan Intent", choices = intent_levels, selected = "PERSONAL"),
            selectInput("grade", "Loan Grade", choices = grade_levels, selected = "B"),
            numericInput("loan_amnt", "Loan Amount ($)", value = 10000, min = 500, step = 500),
            numericInput("int_rate", "Interest Rate (%)", value = 11.5, min = 1, max = 30, step = 0.1),
            selectInput("prev_default", "Prior Default on File?", choices = c("No" = "N", "Yes" = "Y"), selected = "N"),
            numericInput("cred_hist", "Credit History Length (years)", value = 6, min = 0, max = 50),
            actionButton("score_btn", "Score Applicant", icon = icon("calculator"), class = "btn-primary btn-block")
          ),
          
          column(
            width = 8,
            fluidRow(
              valueBoxOutput("prob_box", width = 4),
              valueBoxOutput("tier_box", width = 4),
              valueBoxOutput("decision_box", width = 4)
            ),
            fluidRow(
              box(
                title = "Applicant Risk Summary",
                status = "info",
                width = 12,
                tableOutput("applicant_summary")
              )
            ),
            fluidRow(
              box(
                title = "Top Drivers in the Model (Variable Importance)",
                status = "primary",
                width = 12,
                plotOutput("vip_plot", height = "290px")
              )
            )
          )
        )
      ),
      
      # ------------------------------------------------------------------------
      # TAB 2: Model Performance & Threshold Trade-off
      # ------------------------------------------------------------------------
      tabItem(
        tabName = "performance",
        fluidRow(
          valueBox(roc_auc_val, "Test Set ROC AUC", icon = icon("award"), color = "purple", width = 3),
          valueBoxOutput("sens_box", width = 3),
          valueBoxOutput("spec_box", width = 3),
          valueBoxOutput("acc_box", width = 3)
        ),
        fluidRow(
          box(
            title = "ROC Curve (Test Set)",
            status = "primary",
            solidHeader = TRUE,
            width = 6,
            plotOutput("roc_plot", height = "340px")
          ),
          box(
            title = "Live Confusion Matrix (Updates with Threshold)",
            status = "primary",
            solidHeader = TRUE,
            width = 6,
            plotOutput("conf_mat_plot", height = "340px")
          )
        ),
        fluidRow(
          box(
            title = "Default Probability Distribution (Actual Paid vs. Default)",
            status = "info",
            width = 12,
            plotOutput("prob_dist_plot", height = "260px")
          )
        )
      ),
      
      # ------------------------------------------------------------------------
      # TAB 3: Batch CSV Scoring
      # ------------------------------------------------------------------------
      tabItem(
        tabName = "batch",
        fluidRow(
          box(
            title = "Upload Applicants CSV",
            status = "primary",
            solidHeader = TRUE,
            width = 4,
            fileInput("batch_file", "Choose CSV File", accept = c(".csv")),
            helpText(
              "Required columns: person_age, person_income, person_home_ownership, ",
              "person_emp_length, loan_intent, loan_grade, loan_amnt, loan_int_rate, ",
              "cb_person_default_on_file, cb_person_cred_hist_length. ",
              "(loan_percent_income is calculated automatically if omitted.)"
            ),
            downloadButton("download_scored", "Download Scored CSV", class = "btn-success btn-block")
          ),
          box(
            title = "Batch Scoring Summary",
            status = "info",
            width = 8,
            fluidRow(
              valueBoxOutput("batch_total_box", width = 4),
              valueBoxOutput("batch_flagged_box", width = 4),
              valueBoxOutput("batch_avg_prob_box", width = 4)
            )
          )
        ),
        fluidRow(
          box(
            title = "Scored Applicants",
            status = "primary",
            width = 12,
            DTOutput("batch_table")
          )
        )
      )
    ),
    
    tags$footer(
      style = "text-align: center; color: #777; font-size: 12px; padding: 10px;",
      "Educational demonstration only — predictions are based on historical Kaggle Credit Risk data and are not real financial or lending advice."
    )
  )
)

# ------------------------------------------------------------------------------
# 3. Server Logic
# ------------------------------------------------------------------------------
server <- function(input, output, session) {
  
  # --- TAB 1: Single Applicant Scoring ---
  scored_applicant <- eventReactive(input$score_btn, {
    new_applicant <- tibble(
      person_age                 = as.numeric(input$age),
      person_income              = as.numeric(input$income),
      person_home_ownership      = factor(input$home, levels = home_levels),
      person_emp_length          = as.numeric(input$emp_length),
      loan_intent                = factor(input$intent, levels = intent_levels),
      loan_grade                 = factor(input$grade, levels = grade_levels),
      loan_amnt                  = as.numeric(input$loan_amnt),
      loan_int_rate              = as.numeric(input$int_rate),
      loan_percent_income        = as.numeric(input$loan_amnt) / max(as.numeric(input$income), 1),
      cb_person_default_on_file  = factor(input$prev_default, levels = def_levels),
      cb_person_cred_hist_length = as.numeric(input$cred_hist)
    )
    
    prob <- predict(fitted_wf, new_applicant, type = "prob")$.pred_Default
    list(data = new_applicant, prob = prob)
  }, ignoreNULL = FALSE)
  
  output$prob_box <- renderValueBox({
    prob <- scored_applicant()$prob
    color <- if (prob >= input$threshold) "red" else if (prob >= input$threshold * 0.6) "yellow" else "green"
    valueBox(
      paste0(round(prob * 100, 1), "%"),
      "Predicted Default Prob.",
      icon = icon("percent"),
      color = color
    )
  })
  
  output$tier_box <- renderValueBox({
    prob <- scored_applicant()$prob
    if (prob >= input$threshold) {
      valueBox("High Risk", "Risk Tier", icon = icon("exclamation-triangle"), color = "red")
    } else if (prob >= input$threshold * 0.6) {
      valueBox("Medium Risk", "Risk Tier", icon = icon("exclamation-circle"), color = "yellow")
    } else {
      valueBox("Low Risk", "Risk Tier", icon = icon("check-circle"), color = "green")
    }
  })
  
  output$decision_box <- renderValueBox({
    prob <- scored_applicant()$prob
    if (prob >= input$threshold) {
      valueBox("Decline / Review", paste("Threshold:", input$threshold), icon = icon("ban"), color = "red")
    } else {
      valueBox("Approve", paste("Threshold:", input$threshold), icon = icon("thumbs-up"), color = "green")
    }
  })
  
  output$applicant_summary <- renderTable({
    df <- scored_applicant()$data
    tibble(
      Metric = c("Loan Amount", "Annual Income", "Debt-to-Income Ratio", "Interest Rate", "Loan Grade"),
      Value  = c(
        scales::dollar(df$loan_amnt),
        scales::dollar(df$person_income),
        paste0(round(df$loan_percent_income * 100, 1), "%"),
        paste0(df$loan_int_rate, "%"),
        as.character(df$loan_grade)
      )
    )
  })
  
  output$vip_plot <- renderPlot({
    importance_df %>%
      slice_max(order_by = Importance, n = 12) %>%
      mutate(Variable = fct_reorder(Variable, Importance)) %>%
      ggplot(aes(x = Importance, y = Variable)) +
      geom_col(fill = "#3c8dbc") +
      theme_minimal(base_size = 12) +
      labs(x = "Importance (Impurity)", y = NULL)
  }, res = 96)
  
  # --- TAB 2: Live Model Performance ---
  threshold_preds <- reactive({
    test_preds %>%
      mutate(
        pred_class = factor(
          if_else(.pred_Default >= input$threshold, "Default", "Paid"),
          levels = c("Default", "Paid")
        )
      )
  })
  
  output$sens_box <- renderValueBox({
    val <- sens(threshold_preds(), truth = loan_status, estimate = pred_class)$.estimate
    valueBox(paste0(round(val * 100, 1), "%"), "Sensitivity (Recall)", icon = icon("bullseye"), color = "blue")
  })
  
  output$spec_box <- renderValueBox({
    val <- spec(threshold_preds(), truth = loan_status, estimate = pred_class)$.estimate
    valueBox(paste0(round(val * 100, 1), "%"), "Specificity", icon = icon("filter"), color = "teal")
  })
  
  output$acc_box <- renderValueBox({
    val <- accuracy(threshold_preds(), truth = loan_status, estimate = pred_class)$.estimate
    valueBox(paste0(round(val * 100, 1), "%"), "Accuracy at Threshold", icon = icon("check"), color = "green")
  })
  
  output$roc_plot <- renderPlot({
    ggplot(roc_df, aes(x = 1 - specificity, y = sensitivity)) +
      geom_path(color = "#3c8dbc", linewidth = 1.2) +
      geom_abline(lty = 2, color = "gray60") +
      coord_equal() +
      theme_minimal(base_size = 12) +
      labs(
        x = "False Positive Rate (1 - Specificity)",
        y = "True Positive Rate (Sensitivity)",
        subtitle = paste("ROC AUC =", roc_auc_val)
      )
  }, res = 96)
  
  output$conf_mat_plot <- renderPlot({
    cm <- conf_mat(threshold_preds(), truth = loan_status, estimate = pred_class)
    autoplot(cm, type = "heatmap") +
      scale_fill_gradient(low = "#f0f4f8", high = "#3c8dbc") +
      theme_minimal(base_size = 13) +
      labs(title = paste("Threshold =", input$threshold))
  }, res = 96)
  
  output$prob_dist_plot <- renderPlot({
    ggplot(test_preds, aes(x = .pred_Default, fill = loan_status)) +
      geom_density(alpha = 0.45) +
      geom_vline(xintercept = input$threshold, linetype = "dashed", color = "red", linewidth = 1) +
      scale_fill_manual(values = c("Default" = "#dd4b39", "Paid" = "#00a65a")) +
      theme_minimal(base_size = 12) +
      labs(
        x = "Predicted Default Probability",
        y = "Density",
        fill = "Actual Status"
      )
  }, res = 96)
  
  # --- TAB 3: Batch CSV Scoring ---
  batch_scored <- reactive({
    req(input$batch_file)
    raw_df <- read_csv(input$batch_file$datapath, show_col_types = FALSE)
    
    required_cols <- c(
      "person_age", "person_income", "person_home_ownership",
      "person_emp_length", "loan_intent", "loan_grade",
      "loan_amnt", "loan_int_rate", "cb_person_default_on_file",
      "cb_person_cred_hist_length"
    )
    missing_cols <- setdiff(required_cols, names(raw_df))
    validate(
      need(length(missing_cols) == 0,
           paste("Missing required columns:", paste(missing_cols, collapse = ", ")))
    )
    
    clean_df <- prep_applicant_data(raw_df)
    probs <- predict(fitted_wf, clean_df, type = "prob")$.pred_Default
    
    raw_df %>%
      mutate(
        default_prob = round(probs, 4),
        risk_flag    = if_else(probs >= input$threshold, "High Risk", "Low/Med Risk")
      )
  })
  
  output$batch_total_box <- renderValueBox({
    valueBox(nrow(batch_scored()), "Applicants Scored", icon = icon("users"), color = "blue")
  })
  
  output$batch_flagged_box <- renderValueBox({
    flagged <- sum(batch_scored()$risk_flag == "High Risk")
    valueBox(flagged, "Flagged High Risk", icon = icon("exclamation-triangle"), color = "red")
  })
  
  output$batch_avg_prob_box <- renderValueBox({
    avg_p <- mean(batch_scored()$default_prob)
    valueBox(paste0(round(avg_p * 100, 1), "%"), "Average Default Prob.", icon = icon("percent"), color = "yellow")
  })
  
  output$batch_table <- renderDT({
    datatable(
      batch_scored(),
      options = list(pageLength = 10, scrollX = TRUE),
      rownames = FALSE
    )
  })
  
  output$download_scored <- downloadHandler(
    filename = function() {
      paste0("scored_applicants_", Sys.Date(), ".csv")
    },
    content = function(file) {
      write_csv(batch_scored(), file)
    }
  )
}

# ------------------------------------------------------------------------------
# 4. Run App
# ------------------------------------------------------------------------------
shinyApp(ui = ui, server = server)