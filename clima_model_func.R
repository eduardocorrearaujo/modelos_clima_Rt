library(readr)
library(dplyr)
library(arrow)
library(ggplot2)
library(partykit)
library(Hmisc)
library(xgboost)
library(lightgbm)
library(caret)
library(mlr3measures)

source("parameters/ctree_aux_fun.R")

# Função para agregar os dados para um determinado estado:
load_data_uf <- function(uf) {
  df_dengue <- arrow::read_parquet(
    paste0("~/Documentos/load_infodengue_data/data/cases/", uf, "_dengue.parquet")
  )
  
  df_clima <- arrow::read_parquet(
    paste0("~/Documentos/load_infodengue_data/data/climate/", uf, "_climate.parquet")
  )
  
  
  df_c_ref <- read.csv( paste0("~/Documentos/load_infodengue_data/data/climate/clima_base_", uf, ".csv.gz")) 
  
  list(
    dengue = df_dengue,
    clima = df_clima,
    clima_ref = df_c_ref 
  )
}

limiar_umid = 60
limiar_temp = 20 

build_df_model <- function(df_dengue, df_clima, geocode) {
  
  # --- dengue ---
  df_d_f <- df_dengue %>%
    dplyr::filter(municipio_geocodigo == geocode) %>%
    dplyr::select(data_iniSE, SE, p_rt1, Rt, p_inc100k) %>%
    dplyr::mutate(
      Rt1 = factor(Rt > 1, labels = c("Rt<=1", "Rt>1"))
    )
  
  # --- clima ---
  df_c_f <- df_clima %>%
    dplyr::filter(geocode == !!geocode) %>%
    dplyr::group_by(epiweek) %>%
    dplyr::summarise(
      temp_max = mean(temp_max, na.rm = TRUE),
      umid_max = mean(umid_max, na.rm = TRUE),
      temp_med = mean(temp_med, na.rm = TRUE),
      umid_med = mean(umid_med, na.rm = TRUE),
      temp_min = mean(temp_min, na.rm = TRUE),
      umid_min = mean(umid_min, na.rm = TRUE),
      precip_tot = sum(precip_tot, na.rm = TRUE),
      .groups = "drop"
    ) %>%
    dplyr::rename(SE = epiweek)
  
  # --- merge ---
  df_m <- dplyr::left_join(df_d_f, df_c_f, by = "SE")
  
  # --- features + lags ---
  df_model <- df_m %>%
    dplyr::arrange(SE) %>%   # importante pra lag!
    dplyr::mutate(
      temp_min = round(temp_min, 1),
      temp_med = round(temp_med, 1),
      temp_max = round(temp_max, 1),
      umid_min = round(umid_min, 1),
      umid_med = round(umid_med, 1),
      umid_max = round(umid_max, 1),
      
      temp_min_1 = dplyr::lag(temp_min, 1),
      temp_max_1 = dplyr::lag(temp_max, 1),
      umid_min_1 = dplyr::lag(umid_min, 1),
      umid_max_1 = dplyr::lag(umid_max, 1),
      
      temp_min_2 = dplyr::lag(temp_min, 2),
      temp_max_2 = dplyr::lag(temp_max, 2),
      umid_min_2 = dplyr::lag(umid_min, 2),
      umid_max_2 = dplyr::lag(umid_max, 2),
      
      temp_min_3 = dplyr::lag(temp_min, 3),
      temp_max_3 = dplyr::lag(temp_max, 3),
      umid_min_3 = dplyr::lag(umid_min, 3),
      umid_max_3 = dplyr::lag(umid_max, 3),
      
      inc_3 = dplyr::lag(p_inc100k, 3), 
      
      #temp_min_4 = dplyr::lag(temp_min, 4),
      #temp_max_4 = dplyr::lag(temp_max, 4),
      #umid_min_4 = dplyr::lag(umid_min, 4),
      #umid_max_4 = dplyr::lag(umid_max, 4)
    )
  
  df_model <- df_model %>%
    tidyr::drop_na()
  
  return(df_model)
}

build_df_model_up <- function(df_dengue, df_clima, df_c_ref, geocode) {
  
  # ---------------- dengue ----------------
  df_d_f <- df_dengue %>%
    dplyr::filter(municipio_geocodigo == geocode) %>%
    dplyr::select(data_iniSE, SE, p_rt1, Rt, p_inc100k) %>%
    dplyr::mutate(
      Rt1 = factor(Rt > 1, labels = c("Rt<=1", "Rt>1"))
    )
  
  # ---------------- clima ----------------
  vars_mean <- c(
    "temp_max", "umid_max",
    "temp_med", "umid_med",
    "temp_min", "umid_min"
  )
  
  
  
  df_c_f <- df_clima %>%
    dplyr::filter(geocode == !!geocode) %>%
    dplyr::group_by(epiweek) %>%
    dplyr::summarise(
      
      # contagem de dias acima do limiar (dados diários)
      thr_umid_min = sum(.data$umid_min > limiar_umid, na.rm = TRUE),
      thr_temp_min = sum(.data$temp_min > limiar_temp, na.rm = TRUE),
      
      # médias semanais
      dplyr::across(
        dplyr::all_of(vars_mean),
        ~ mean(.x, na.rm = TRUE)
      ),
      
      precip_tot = sum(precip_tot, na.rm = TRUE),
      
      .groups = "drop"
    ) %>%
    dplyr::rename(SE = epiweek) %>%
    dplyr::mutate(
      temp_amp = temp_max - temp_min,
      umid_amp = umid_max - umid_min
    )
  
  # -------------- clima ref -------------
  
  df_c_ref <- df_c_ref %>% filter(geocode == !!geocode)
  
  
  df_c_ref <- df_c_ref %>%
    dplyr::mutate(
      epiweek = as.integer(
        paste0(year, sprintf("%02d", SE))
      )
    ) 
  
  df_c_ref <- df_c_ref %>% 
    select(epiweek, temp_min_median, umid_min_median)
  
  df_c_ref <- df_c_ref %>% 
    dplyr::rename(
      SE = epiweek,
      temp_min_ref = temp_min_median,
      umid_min_ref = umid_min_median, 
    )
  
  
  df_c_f <- dplyr::left_join(df_c_f, df_c_ref, by = "SE") %>%
    tidyr::drop_na()
  
  
  df_c_f <- df_c_f %>%
    mutate(diff_temp_min = temp_min - temp_min_ref,
           diff_umid_min = umid_min - umid_min_ref)
  
  # ---------------- merge ----------------
  df_model <- dplyr::left_join(df_d_f, df_c_f, by = "SE") %>%
    dplyr::arrange(SE)
  
  # ---------------- arredondamento ----------------
  vars_round <- c(
    "p_inc100k", "p_rt1", "Rt", "temp_min", "temp_med", "temp_max", "temp_amp",
    "umid_min", "umid_med", "umid_max", "umid_amp", "thr_umid_min", "thr_temp_min",
    "diff_temp_min", "diff_umid_min"
  )
  
  df_model <- df_model %>%
    dplyr::mutate(
      dplyr::across(
        dplyr::all_of(vars_round),
        ~ round(.x, 2)
      )
    )
  
  # ---------------- lags ----------------
  
  for (v in vars_round) {
    for (k in 1:4) {
      df_model[[paste0(v, "_", k)]] <-
        dplyr::lag(df_model[[v]], k)
    }
  }
  
  # ---------------- médias móveis ----------------
  vars_mean <- c(
    "temp_min",
    "temp_max",
    "temp_amp",
    "umid_min",
    "umid_max",
    "umid_amp"
  )
  
  df_model <- df_model %>%
    dplyr::mutate(
      dplyr::across(
        dplyr::all_of(vars_mean),
        ~ rowMeans(
          dplyr::pick(
            dplyr::starts_with(paste0(dplyr::cur_column(), "_"))
          ),
          na.rm = TRUE
        ),
        .names = "mean_{.col}"
      )
    ) %>%
    tidyr::drop_na()
  
  
  df_model <- df_model %>% 
    mutate(
      thr_temp = thr_temp_min_1 + thr_temp_min_2 + thr_temp_min_3,
      thr_umid = thr_umid_min_1 + thr_umid_min_2 + thr_umid_min_3 
    )
  
  df_model$week <- as.numeric(substr(df_model$SE, 5, 6))
  
  df_model$dummy_epidemic <- as.integer(
    df_model$week >= 41 | df_model$week <= 20
  )
  
  return(df_model)
} 


# Dividir os dados em dados de treinamento e de teste:

split_df_time <- function(df,
                          prop = NULL,
                          date_col = "SE",
                          start_date = NULL,
                          end_date = NULL) {
  
  # ordenar pelo tempo
  df <- df %>% dplyr::arrange(.data[[date_col]])
  
  # --- 1. Split por proporção ---
  if (!is.null(prop)) {
    
    if (prop <= 0 || prop >= 1) {
      stop("`prop` deve estar entre 0 e 1")
    }
    
    n <- nrow(df)
    cut <- floor(prop * n)
    
    df_train <- df[1:cut, ]
    df_test  <- df[(cut + 1):n, ]
    
    return(list(train = df_train, test = df_test))
  }
  
  # --- 2. Split por intervalo temporal ---
  if (!is.null(start_date) || !is.null(end_date)) {
    
    if (is.null(end_date)) {
      stop("Para split por data, forneça pelo menos `end_date`")
    }
    
    df_train <- df %>%
      dplyr::filter(.data[[date_col]] <= end_date)
    
    df_test <- df %>%
      dplyr::filter(.data[[date_col]] > end_date)
    
    return(list(train = df_train, test = df_test))
  }
  
  # --- erro se nada for informado ---
  stop("Forneça `prop` OU `end_date`")
}

# aplicar múltiplos modelos para múltiplos geocodes 

default_features <- c("temp_min_1", "temp_min_2", "temp_min_3", "temp_min_4", 
                      "temp_med_1", "temp_med_2", "temp_med_3", "temp_med_4", "temp_max_1",
                      "temp_max_2","temp_max_3", "temp_max_4", "temp_amp_1", "temp_amp_2", "temp_amp_3",
                      "temp_amp_4", "umid_min_1", "umid_min_2","umid_min_3","umid_min_4", "umid_med_1",
                      "umid_med_2","umid_med_3", "umid_med_4","umid_max_1","umid_max_2", "umid_max_3",
                      "umid_max_4", "umid_amp_1","umid_amp_2", "umid_amp_3", "umid_amp_4", "diff_temp_min_1", 
                      "diff_temp_min_2", "diff_temp_min_3", "diff_temp_min_4", "diff_umid_min_1", "diff_umid_min_2",
                      "diff_umid_min_3", "diff_umid_min_4", "mean_temp_min",   "mean_temp_max", "mean_temp_amp",
                      "mean_umid_min","mean_umid_max","mean_umid_amp","thr_temp", "thr_umid",
                      "p_inc100k_1", "p_rt1_1", "Rt_1","p_inc100k_2", "p_rt1_2", "Rt_2",
                      "p_inc100k_3", "p_rt1_3", "Rt_3", "dummy_epidemic")


run_models_by_geocode <- function(df_dengue, df_clima, df_clima_ref, geocodes, prop, features = default_features, cut_corr = F) {
  
  
  results <- list()
  
  for (g in geocodes) {
    
    cat("Rodando geocode:", g, "\n")
    
    # --- build dataset ---
    df_model <- build_df_model_up(df_dengue, df_clima, df_clima_ref,  g) %>%
      arrange(SE) %>%
      tidyr::drop_na()
    
    if (nrow(df_model) < 50) next  # evita casos pequenos
    
    # --- target ---
    df_model$y <- ifelse(df_model$Rt1 == "Rt>1", 1, 0)
    
    # --- desbalanceamento ---
    prop_total <- mean(df_model$y)
    
    # --- split ---
    cut <- floor(prop * nrow(df_model))
    
    df_train <- df_model[1:cut, ]
    df_test  <- df_model[(cut + 1):nrow(df_model), ]
    
    # --- features ---
    #print(features)
    #print(df_train[, features])
    #print(sum(!complete.cases(df_train[, features])))
    #sds <- sapply(df_train[, features], sd, na.rm = TRUE)
    #print(sds[sds == 0])
    # removendo features com desvio padrão zero
    sds <- sapply(df_train[, features], sd, na.rm = TRUE)
    # remover sd zero ou NA
    features <- names(sds[!is.na(sds) & sds > 0])
    
    # --- features ---
    
    if (cut_corr==TRUE) {
      # 1. Calcular a matriz de correlação (apenas para as colunas numéricas)
      matriz_cor <- cor(df_train[, features], use = "complete.obs")
      
      # 2. Identificar variáveis com correlação > 0.8
      # O argumento 'cutoff = 0.8' define o limite
      # 'verbose = TRUE' ajuda a entender quais decisões o R está tomando
      colunas_para_remover <- findCorrelation(matriz_cor, cutoff = 0.85, verbose = FALSE)
      
      # 3. Criar o novo vetor de features filtrado
      features <- features[-colunas_para_remover]
      
    }
    
    
    # ===========================
    # Baseline. modelo de árvore 
    # ===========================
    
    formula_tree <- as.formula(
      paste("y ~", paste(features, collapse = " + "))
    )
    
    df_train_tree <- df_train
    df_train_tree$y <- factor(df_train_tree$y)
    
    tree.c <- ctree(
      formula_tree, 
      control = ctree_control(maxdepth = 3),
      data = df_train_tree)
    
    
    
    #plot(tree.c)
    prob_base <- predict(tree.c, newdata = df_test, type = "prob")
    
    if (is.matrix(prob_base)) {
      prob_base <- prob_base[, "1"]
    } else {
      prob_base <- sapply(prob_base, function(x) x["1"])
    }
    
    pred_base <- predict(tree.c, newdata = df_test)
    
    pred_base <- as.numeric(as.character(pred_base))
    
    # =========================
    # 📊 1. GLM
    # =========================
    model_glm <- glm(
      y ~ .,
      data = df_train[, c("y", features)],
      family = binomial()
    )
    
    prob_glm <- predict(model_glm, df_test, type = "response")
    pred_glm <- ifelse(prob_glm > 0.5, 1, 0)
    
    # =========================
    # 🌲 2. XGBoost
    # =========================
    dtrain <- xgb.DMatrix(
      data = as.matrix(df_train[, features]),
      label = df_train$y
    )
    
    dtest <- xgb.DMatrix(
      data = as.matrix(df_test[, features]),
      label = df_test$y
    )
    
    model_xgb <- xgb.train(
      params = list(objective = "binary:logistic", max_depth = 3, eta = 0.1),
      data = dtrain,
      nrounds = 100,
      verbose = 0
    )
    
    prob_xgb <- predict(model_xgb, dtest)
    pred_xgb <- ifelse(prob_xgb > 0.5, 1, 0)
    
    # =========================
    # ⚡ 3. LightGBM
    # =========================
    dtrain_lgb <- lgb.Dataset(
      data = as.matrix(df_train[, features]),
      label = df_train$y
    )
    
    model_lgb <- lgb.train(
      params = list(objective = "binary", learning_rate = 0.1, num_leaves = 15),
      data = dtrain_lgb,
      nrounds = 100,
      verbose = -1
    )
    
    prob_lgb <- predict(model_lgb, as.matrix(df_test[, features]))
    pred_lgb <- ifelse(prob_lgb > 0.5, 1, 0)
    
    # =========================
    # ⚡ 4. Ensemble
    # =========================
    prob_ens <- (prob_base + prob_glm) / 2
    pred_ens <- ifelse(prob_ens > 0.5, 1, 0)

    
    # =========================
    # 🎯 Recall
    # =========================
    
    week_test <- as.integer(substr(as.character(df_test$SE),
                                   nchar(as.character(df_test$SE)) - 1,
                                   nchar(as.character(df_test$SE))))
    
    epidemic_idx <- week_test >= 41 | week_test <= 20
    
    # evita erro caso não haja semanas epidêmicas no teste
    if (sum(epidemic_idx) == 0) next
    
    recall_base <- eval_model(
      df_test$y[epidemic_idx],
      pred_base[epidemic_idx]
    )
    
    recall_glm <- eval_model(
      df_test$y[epidemic_idx],
      pred_glm[epidemic_idx]
    )
    
    recall_xgb <- eval_model(
      df_test$y[epidemic_idx],
      pred_xgb[epidemic_idx]
    )
    
    recall_lgb <- eval_model(
      df_test$y[epidemic_idx],
      pred_lgb[epidemic_idx]
    )
    
    recall_ens <- eval_model(
      df_test$y[epidemic_idx],
      pred_ens[epidemic_idx]
    )
    
    
    # =========================
    # 💾 salvar resultados
    # =========================
    results[[as.character(g)]] <- data.frame(
      geocode = g,
      
      recall_base = recall_base["recall"],
      recall_glm = recall_glm["recall"],
      recall_xgb = recall_xgb["recall"],
      recall_lgb = recall_lgb["recall"],
      recall_ens = recall_ens["recall"],
      mcc_base = recall_base["mcc"],
      mcc_glm = recall_glm["mcc"],
      mcc_xgb = recall_xgb["mcc"],
      mcc_lgb = recall_lgb["mcc"],
      mcc_ens = recall_ens["mcc"]
    )
  }
    
    # juntar tudo
    dplyr::bind_rows(results)
 
}
  
run_models_by_geocode_base <- function(df_dengue, df_clima, geocodes, prop) {
    
    results <- list()
    
    for (g in geocodes) {
      
      cat("Rodando geocode:", g, "\n")
      
      # --- build dataset ---
      df_model <- build_df_model(df_dengue, df_clima, g) %>%
        arrange(SE) %>%
        tidyr::drop_na()
      
      if (nrow(df_model) < 50) next  # evita casos pequenos
      
      # --- target ---
      df_model$y <- ifelse(df_model$Rt1 == "Rt>1", 1, 0)
      
      # --- desbalanceamento ---
      prop_total <- mean(df_model$y)
      
      # --- split ---
      cut <- floor(prop * nrow(df_model))
      
      df_train <- df_model[1:cut, ]
      df_test  <- df_model[(cut + 1):nrow(df_model), ]
      

      # --- features ---
      features <- c(
        "temp_min_1","temp_min_2","temp_min_3",
        "temp_max_1","temp_max_2","temp_max_3",
        "umid_min_1","umid_min_2","umid_min_3",
        "umid_max_1","umid_max_2","umid_max_3", "inc_3"
      )
      
      # ===========================
      # Baseline. modelo de árvore 
      # ===========================
      
      df_train_tree <- df_train
      df_train_tree$y <- factor(df_train_tree$y)
      
      tree.c <- ctree(
        y ~ temp_min_1 + temp_min_2 + temp_min_3 + 
          temp_max_1 + temp_max_2 + temp_max_3 +
          umid_min_1 + umid_min_2 + umid_min_3 +
          umid_max_1 + umid_max_2 + umid_max_3 + inc_3, 
        control = ctree_control(maxdepth = 3),
        data = df_train_tree)
      
      
      
      #plot(tree.c)
      prob_base <- predict(tree.c, newdata = df_test, type = "prob")
      
      if (is.matrix(prob_base)) {
        prob_base <- prob_base[, "1"]
      } else {
        prob_base <- sapply(prob_base, function(x) x["1"])
      }
      
      pred_base <- predict(tree.c, newdata = df_test)
       
      pred_base <- as.numeric(as.character(pred_base))
      
      # =========================
      # 📊 1. GLM
      # =========================
      model_glm <- glm(
        y ~ .,
        data = df_train[, c("y", features)],
        family = binomial()
      )
      
      prob_glm <- predict(model_glm, df_test, type = "response")
      pred_glm <- ifelse(prob_glm > 0.5, 1, 0)
      
      # =========================
      # 🌲 2. XGBoost
      # =========================
      dtrain <- xgb.DMatrix(
        data = as.matrix(df_train[, features]),
        label = df_train$y
      )
      
      dtest <- xgb.DMatrix(
        data = as.matrix(df_test[, features]),
        label = df_test$y
      )
      
      model_xgb <- xgb.train(
        params = list(objective = "binary:logistic", max_depth = 3, eta = 0.1),
        data = dtrain,
        nrounds = 100,
        verbose = 0
      )
      
      prob_xgb <- predict(model_xgb, dtest)
      pred_xgb <- ifelse(prob_xgb > 0.5, 1, 0)
      
      # =========================
      # ⚡ 3. LightGBM
      # =========================
      dtrain_lgb <- lgb.Dataset(
        data = as.matrix(df_train[, features]),
        label = df_train$y
      )
      
      model_lgb <- lgb.train(
        params = list(objective = "binary", learning_rate = 0.1, num_leaves = 15),
        data = dtrain_lgb,
        nrounds = 100,
        verbose = -1
      )
      
      prob_lgb <- predict(model_lgb, as.matrix(df_test[, features]))
      pred_lgb <- ifelse(prob_lgb > 0.5, 1, 0)
      
      
      #======================================
      # 4. Ensemble 
      #=======================================
      
      prob_ens <- (prob_base + prob_glm) / 2
      pred_ens <- ifelse(prob_ens > 0.5, 1, 0)
      
      
      #recall_base <- eval_model(df_test$y, pred_base)
      #recall_glm <- eval_model(df_test$y, pred_glm)
      #recall_xgb <- eval_model(df_test$y, pred_xgb)
      #recall_lgb <- eval_model(df_test$y, pred_lgb)
      #recall_ens <- eval_model(df_test$y, pred_ens)
      
      week_test <- as.integer(substr(as.character(df_test$SE),
                                     nchar(as.character(df_test$SE)) - 1,
                                     nchar(as.character(df_test$SE))))
      
      epidemic_idx <- week_test >= 41 | week_test <= 20
      
      # evita erro caso não haja semanas epidêmicas no teste
      if (sum(epidemic_idx) == 0) next
      
      recall_base <- eval_model(
        df_test$y[epidemic_idx],
        pred_base[epidemic_idx]
      )
      
      recall_glm <- eval_model(
        df_test$y[epidemic_idx],
        pred_glm[epidemic_idx]
      )
      
      recall_xgb <- eval_model(
        df_test$y[epidemic_idx],
        pred_xgb[epidemic_idx]
      )
      
      recall_lgb <- eval_model(
        df_test$y[epidemic_idx],
        pred_lgb[epidemic_idx]
      )
      
      recall_ens <- eval_model(
        df_test$y[epidemic_idx],
        pred_ens[epidemic_idx]
      )
      
      
      # =========================
      # 💾 salvar resultados
      # =========================
      results[[as.character(g)]] <- data.frame(
        geocode = g,
        
        recall_base = recall_base["recall"],
        recall_glm = recall_glm["recall"],
        recall_xgb = recall_xgb["recall"],
        recall_lgb = recall_lgb["recall"],
        recall_ens = recall_ens["recall"],
        mcc_base = recall_base["mcc"],
        mcc_glm = recall_glm["mcc"],
        mcc_xgb = recall_xgb["mcc"],
        mcc_lgb = recall_lgb["mcc"],
        mcc_ens = recall_ens["mcc"]
      )
    }
    
    # juntar tudo
    dplyr::bind_rows(results)
  }
  
  eval_model <- function(y_true, y_pred) {
    TP <- sum(y_true == 1 & y_pred == 1)
    FN <- sum(y_true == 1 & y_pred == 0)
    TN <- sum(y_true == 0 & y_pred == 0)
    FP <- sum(y_true == 0 & y_pred == 1)
    
    recall <- TP / (TP + FN)
    acc <- (TP + TN) / length(y_true)
    
    c(recall = recall, accuracy = acc, mcc = mlr3measures::mcc( factor(y_true, levels = c(0, 1)), 
                                                                factor(y_pred, levels = c(0, 1)))
    ) 
  }
  

