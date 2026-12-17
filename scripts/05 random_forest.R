# 5. Random Forest

#load required package
library(randomForest)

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


# 5.1 Hyperparameter Tuning

#identify candidate mtry values
mtry_values <- c(2, 4, 8, 16)

#initialise tuning results
rf_tuning <- data.frame()

#evaluate candidate mtry values
for (m in mtry_values) {
  
  #ensure reproducibility
  set.seed(123)
  
  #fit random forest
  rf_model <- randomForest(
    Class ~ .,
    data = train,
    ntree = 300,
    mtry = m
  )
  
  #calculate out-of-bag performance
  scores <- performance(train$Class, rf_model$predicted)
  
  #store tuning results
  rf_tuning <- rbind(
    rf_tuning,
    data.frame(
      Mtry = m,
      Accuracy = unname(scores["Accuracy"]),
      Macro_F1 = unname(scores["Macro_F1"])
    )
  )
  
  #display progress
  cat("Completed mtry =", m, "\n")
}

#display tuning results
print(rf_tuning)

#save tuning results
write.csv(rf_tuning,
          "results/random_forest_tuning.csv",
          row.names = FALSE)


# 5.2 Final Random Forest Model

#select optimal mtry value
best_mtry <- rf_tuning$Mtry[which.max(rf_tuning$Macro_F1)]

#ensure reproducibility
set.seed(123)

#fit final random forest model
final_rf <- randomForest(
  Class ~ .,
  data = train,
  ntree = 300,
  mtry = best_mtry,
  importance = TRUE
)

#display final model
print(final_rf)

#calculate out-of-bag performance
performance(train$Class, final_rf$predicted)

#predict training classes
rf_train_pred <- predict(final_rf, newdata = train)

#predict testing classes
rf_test_pred <- predict(final_rf, newdata = test)

#calculate training performance
performance(train$Class, rf_train_pred)

#calculate testing performance
rf_results <- performance(test$Class, rf_test_pred)

#display testing performance
print(rf_results)

#create testing confusion matrix
rf_cm <- table(
  Actual = test$Class,
  Predicted = rf_test_pred
)

#display confusion matrix
print(rf_cm)


# 5.3 Class-Specific Performance

#calculate class-specific precision
rf_precision <- diag(rf_cm) / colSums(rf_cm)

#calculate class-specific recall
rf_recall <- diag(rf_cm) / rowSums(rf_cm)

#calculate class-specific F1-scores
rf_f1 <- 2 * diag(rf_cm) /
  (rowSums(rf_cm) + colSums(rf_cm))

#create class-specific results table
rf_class_results <- data.frame(
  Class = rownames(rf_cm),
  Precision = rf_precision,
  Recall = rf_recall,
  F1 = rf_f1
)

#display class-specific results
print(rf_class_results)


# 5.4 Variable Importance

#calculate variable importance
rf_importance <- importance(final_rf, type = 1)

#display variable importance
print(rf_importance)

#sort predictors by importance
importance_sorted <- sort(rf_importance[, 1])

#create pdf file for variable importance plot
pdf("plots/random_forest_importance.pdf",
    width = 11, height = 7)

#adjust plotting margins
par(mar = c(5, 11, 4, 2))

#create horizontal variable importance plot
barplot(importance_sorted,
        main = "Random Forest Variable Importance",
        xlab = "Mean Decrease in Accuracy",
        col = "deeppink",
        horiz = TRUE,
        las = 1)

#close pdf graphics device
dev.off()


# 5.5 Saving Results

#save overall testing performance
write.csv(
  data.frame(
    Model = "Random Forest",
    Accuracy = rf_results["Accuracy"],
    Macro_F1 = rf_results["Macro_F1"]
  ),
  "results/random_forest_results.csv",
  row.names = FALSE
)

#save class-specific performance
write.csv(rf_class_results,
          "results/random_forest_class_results.csv",
          row.names = FALSE)

#save confusion matrix
write.csv(rf_cm,
          "results/random_forest_confusion_matrix.csv")

#save variable importance
write.csv(rf_importance,
          "results/random_forest_importance.csv")