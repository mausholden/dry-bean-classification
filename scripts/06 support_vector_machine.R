# 6. Support Vector Machine

#load required package
library(e1071)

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

# 6.1 Cross-Validation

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

# 6.2 Hyperparameter Tuning

#define candidate hyperparameter values
cost_values <- c(1, 10, 100)
gamma_values <- c(0.01, 1/16, 0.1)

#initialise cross-validation results
svm_cv_results <- data.frame()

#perform cross-validation
for (c_value in cost_values) {
  
  for (g_value in gamma_values) {
    
    for (i in 1:k) {
      
      #create fold training and validation datasets
      fold_train <- train[folds != i, ]
      fold_valid <- train[folds == i, ]
      
      #fit support vector machine
      svm_model <- svm(
        Class ~ .,
        data = fold_train,
        kernel = "radial",
        cost = c_value,
        gamma = g_value,
        scale = TRUE
      )
      
      #predict validation classes
      predictions <- predict(svm_model,
                             newdata = fold_valid)
      
      #calculate validation performance
      scores <- performance(fold_valid$Class, predictions)
      
      #store fold results
      svm_cv_results <- rbind(
        svm_cv_results,
        data.frame(
          Cost = c_value,
          Gamma = g_value,
          Fold = i,
          Accuracy = unname(scores["Accuracy"]),
          Macro_F1 = unname(scores["Macro_F1"])
        )
      )
    }
    
    #display progress
    cat("Completed cost =", c_value,
        "and gamma =", g_value, "\n")
  }
}

#calculate mean cross-validation performance
svm_cv_summary <- aggregate(
  cbind(Accuracy, Macro_F1) ~ Cost + Gamma,
  data = svm_cv_results,
  FUN = mean
)

#display cross-validation results
print(svm_cv_summary)

#save cross-validation results
write.csv(svm_cv_results,
          "results/svm_cv.csv",
          row.names = FALSE)

#save mean cross-validation performance
write.csv(svm_cv_summary,
          "results/svm_cv_summary.csv",
          row.names = FALSE)


# 6.3 Final Support Vector Machine Model

#identify best hyperparameter combination
best_svm <- svm_cv_summary[
  which.max(svm_cv_summary$Macro_F1), ]

#display selected hyperparameters
print(best_svm)

#ensure reproducibility
set.seed(123)

#fit final support vector machine
final_svm <- svm(
  Class ~ .,
  data = train,
  kernel = "radial",
  cost = best_svm$Cost,
  gamma = best_svm$Gamma,
  scale = TRUE
)

#display final model
summary(final_svm)

#display total number of support vectors
final_svm$tot.nSV

#predict training classes
svm_train_pred <- predict(final_svm,
                          newdata = train)

#predict testing classes
svm_test_pred <- predict(final_svm,
                         newdata = test)

#calculate training performance
performance(train$Class, svm_train_pred)

#calculate testing performance
svm_results <- performance(test$Class, svm_test_pred)

#display testing performance
print(svm_results)

#create testing confusion matrix
svm_cm <- table(
  Actual = test$Class,
  Predicted = svm_test_pred
)

#display confusion matrix
print(svm_cm)


# 6.4 Class-Specific Performance

#calculate class-specific precision
svm_precision <- diag(svm_cm) / colSums(svm_cm)

#calculate class-specific recall
svm_recall <- diag(svm_cm) / rowSums(svm_cm)

#calculate class-specific F1-scores
svm_f1 <- 2 * diag(svm_cm) /
  (rowSums(svm_cm) + colSums(svm_cm))

#create class-specific results table
svm_class_results <- data.frame(
  Class = rownames(svm_cm),
  Precision = svm_precision,
  Recall = svm_recall,
  F1 = svm_f1
)

#display class-specific results
print(svm_class_results)


# 6.5 Saving Results

#save overall testing performance
write.csv(
  data.frame(
    Model = "Support Vector Machine",
    Accuracy = svm_results["Accuracy"],
    Macro_F1 = svm_results["Macro_F1"]
  ),
  "results/svm_results.csv",
  row.names = FALSE
)

#save class-specific performance
write.csv(svm_class_results,
          "results/svm_class_results.csv",
          row.names = FALSE)

#save confusion matrix
write.csv(svm_cm,
          "results/svm_confusion_matrix.csv")