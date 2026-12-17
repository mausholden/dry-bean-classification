# 4. Multinomial Logistic Regression

#load required package
library(nnet)

#load prepared datasets
source("scripts/02 data_preparation.R")

#calculate classification performance
performance <- function(actual, predicted) {
  
  #create confusion matrix
  cm <- table(
    Actual = factor(actual, levels = levels(train$Class)),
    Predicted = factor(predicted, levels = levels(train$Class))
  )
  
  #calculate accuracy
  accuracy <- sum(diag(cm)) / sum(cm)
  
  #calculate class-specific F1-scores
  f1 <- 2 * diag(cm) / (rowSums(cm) + colSums(cm))
  
  #calculate macro F1-score
  macro_f1 <- mean(f1)
  
  return(c(Accuracy = accuracy, Macro_F1 = macro_f1))
}

#ensure reproducibility
set.seed(123)

#define number of folds
k <- 5

#initialise fold assignments
folds <- integer(nrow(train))

#assign observations to stratified folds
for (bean_class in levels(train$Class)) {
  
  class_rows <- which(train$Class == bean_class)
  
  folds[class_rows] <- sample(
    rep(1:k, length.out = length(class_rows))
  )
}

#verify distribution of classes across folds
table(train$Class, folds)

#define candidate regularisation parameters
decay_values <- c(0, 0.01, 0.1, 1, 10)

#identify numerical predictors
predictor_names <- names(train)[names(train) != "Class"]

#initialise cross-validation results
cv_results <- data.frame()

#perform cross-validation
for (d in decay_values) {
  
  for (i in 1:k) {
    
    #create fold training and validation datasets
    fold_train <- train[folds != i, ]
    fold_valid <- train[folds == i, ]
    
    #calculate scaling statistics from fold training data
    fold_mean <- colMeans(fold_train[, predictor_names])
    fold_sd <- sapply(fold_train[, predictor_names], sd)
    
    #standardise fold training predictors
    x_train <- as.data.frame(
      scale(fold_train[, predictor_names],
            center = fold_mean,
            scale = fold_sd)
    )
    
    #standardise validation predictors using training statistics
    x_valid <- as.data.frame(
      scale(fold_valid[, predictor_names],
            center = fold_mean,
            scale = fold_sd)
    )
    
    #add response variables
    x_train$Class <- fold_train$Class
    x_valid$Class <- fold_valid$Class
    
    #fit multinomial logistic regression
    model <- multinom(
      Class ~ .,
      data = x_train,
      decay = d,
      maxit = 1000,
      trace = FALSE
    )
    
    #predict validation classes
    predictions <- predict(model, newdata = x_valid)
    
    #calculate validation performance
    scores <- performance(fold_valid$Class, predictions)
    
    #store fold results
    cv_results <- rbind(
      cv_results,
      data.frame(
        Decay = d,
        Fold = i,
        Accuracy = unname(scores["Accuracy"]),
        Macro_F1 = unname(scores["Macro_F1"]),
        Convergence = model$convergence
      )
    )
  }
  
  #display progress
  cat("Completed decay =", d, "\n")
}

#calculate mean cross-validation performance
cv_summary <- aggregate(
  cbind(Accuracy, Macro_F1) ~ Decay,
  data = cv_results,
  FUN = mean
)

#display results
print(cv_summary)

#check model convergence
table(cv_results$Decay, cv_results$Convergence)

#save cross-validation results
write.csv(cv_results,
          "results/logistic_regression_cv.csv",
          row.names = FALSE)

#select optimal regularisation parameter
best_decay <- 0.01

#calculate scaling statistics from full training dataset
train_mean <- colMeans(train[, predictor_names])
train_sd <- sapply(train[, predictor_names], sd)

#standardise training predictors
train_scaled <- as.data.frame(
  scale(train[, predictor_names],
        center = train_mean,
        scale = train_sd)
)

#standardise testing predictors using training statistics
test_scaled <- as.data.frame(
  scale(test[, predictor_names],
        center = train_mean,
        scale = train_sd)
)

#add response variables
train_scaled$Class <- train$Class
test_scaled$Class <- test$Class

#fit final regularised multinomial logistic regression
final_glm <- multinom(
  Class ~ .,
  data = train_scaled,
  decay = best_decay,
  maxit = 1000,
  trace = FALSE
)

#verify model convergence
final_glm$convergence

#stop evaluation if model has not converged
if (final_glm$convergence != 0) {
  stop("Final model has not converged")
}

#display estimated model coefficients
summary(final_glm)

#predict training classes
glm_train_pred <- predict(final_glm,
                          newdata = train_scaled)

#predict testing classes
glm_test_pred <- predict(final_glm,
                         newdata = test_scaled)

#calculate training performance
performance(train$Class, glm_train_pred)

#calculate testing performance
glm_results <- performance(test$Class, glm_test_pred)

#print testing performance
print(glm_results)

#create testing confusion matrix
glm_cm <- table(
  Actual = test$Class,
  Predicted = glm_test_pred
)

#print confusion matrix
print(glm_cm)

#calculate class-specific precision
glm_precision <- diag(glm_cm) / colSums(glm_cm)

#calculate class-specific recall
glm_recall <- diag(glm_cm) / rowSums(glm_cm)

#calculate class-specific F1-scores
glm_f1 <- 2 * diag(glm_cm) /
  (rowSums(glm_cm) + colSums(glm_cm))

#create class-specific results table
glm_class_results <- data.frame(
  Class = rownames(glm_cm),
  Precision = glm_precision,
  Recall = glm_recall,
  F1 = glm_f1
)

#display class-specific results
print(glm_class_results)

#save overall testing performance
write.csv(
  data.frame(Model = "Multinomial Logistic Regression",
             Accuracy = glm_results["Accuracy"],
             Macro_F1 = glm_results["Macro_F1"]),
  "results/logistic_regression_results.csv",
  row.names = FALSE
)

#save class-specific performance
write.csv(glm_class_results,
          "results/logistic_regression_class_results.csv",
          row.names = FALSE)

#save confusion matrix
write.csv(glm_cm,
          "results/logistic_regression_confusion_matrix.csv")