# 8. Model Comparison

#load prepared datasets
source("scripts/02 data_preparation.R")


# 8.1 Overall Model Performance

#import model testing results
glm_results <- read.csv(
  "results/logistic_regression_results.csv")

rf_results <- read.csv(
  "results/random_forest_results.csv")

svm_results <- read.csv(
  "results/svm_results.csv")

dnn_results <- read.csv(
  "results/dnn_results.csv")

#combine model results
model_comparison <- rbind(
  glm_results,
  rf_results,
  svm_results,
  dnn_results
)

#calculate testing error rate
model_comparison$Error_Rate <- 1 - model_comparison$Accuracy

#calculate number of correctly classified observations
model_comparison$Correct <- round(
  model_comparison$Accuracy * nrow(test)
)

#calculate number of incorrectly classified observations
model_comparison$Incorrect <- nrow(test) -
  model_comparison$Correct

#display overall model comparison
print(model_comparison)

#rank models by testing accuracy
model_comparison[
  order(model_comparison$Accuracy, decreasing = TRUE), ]

#rank models by macro F1-score
model_comparison[
  order(model_comparison$Macro_F1, decreasing = TRUE), ]

#identify highest accuracy model
best_accuracy <- model_comparison[
  which.max(model_comparison$Accuracy), ]

#identify highest macro F1 model
best_f1 <- model_comparison[
  which.max(model_comparison$Macro_F1), ]

#display best performing models
print(best_accuracy)
print(best_f1)

#save overall model comparison
write.csv(
  model_comparison,
  "results/model_comparison.csv",
  row.names = FALSE
)


# 8.2 Baseline Classification

#identify majority class in training dataset
majority_class <- names(which.max(table(train$Class)))

#display majority class
print(majority_class)

#calculate majority-class baseline accuracy
baseline_accuracy <- mean(test$Class == majority_class)

#display baseline accuracy
print(baseline_accuracy)


# 8.3 Class-Specific Performance Comparison

#import class-specific results
glm_class <- read.csv(
  "results/logistic_regression_class_results.csv")

rf_class <- read.csv(
  "results/random_forest_class_results.csv")

svm_class <- read.csv(
  "results/svm_class_results.csv")

dnn_class <- read.csv(
  "results/dnn_class_results.csv")

#identify model names
glm_class$Model <- "Logistic Regression"
rf_class$Model <- "Random Forest"
svm_class$Model <- "SVM"
dnn_class$Model <- "DNN"

#combine class-specific results
class_comparison <- rbind(
  glm_class,
  rf_class,
  svm_class,
  dnn_class
)

#display class-specific comparison
print(class_comparison)

#identify bean varieties
class_levels <- levels(train$Class)

#create class-specific F1 comparison matrix
f1_comparison <- rbind(
  glm_class$F1[match(class_levels, glm_class$Class)],
  rf_class$F1[match(class_levels, rf_class$Class)],
  svm_class$F1[match(class_levels, svm_class$Class)],
  dnn_class$F1[match(class_levels, dnn_class$Class)]
)

#assign matrix row and column names
rownames(f1_comparison) <- c(
  "Logistic Regression",
  "Random Forest",
  "SVM",
  "DNN"
)

colnames(f1_comparison) <- class_levels

#display class-specific F1 comparison
round(f1_comparison, 4)

#calculate mean F1-score for each bean variety
round(colMeans(f1_comparison), 4)

#save class-specific comparison
write.csv(
  class_comparison,
  "results/class_performance_comparison.csv",
  row.names = FALSE
)

#save F1 comparison matrix
write.csv(
  f1_comparison,
  "results/class_f1_comparison.csv"
)

# 8.4 Model Comparison Visualisations

#define shortened model names for plots
model_names <- c(
  "Logistic Regression",
  "Random Forest",
  "SVM",
  "DNN"
)

#define model colour palette
model_colours <- c(
  "deeppink",
  "gold",
  "limegreen",
  "dodgerblue"
)

#create pdf file for comparison plots
pdf("plots/model_comparison.pdf",
    width = 12, height = 7)


#plot overall accuracy and macro F1-score

par(mar = c(5, 5, 4, 2))

#convert performance metrics into percentages
overall_metrics <- rbind(
  model_comparison$Accuracy * 100,
  model_comparison$Macro_F1 * 100
)

#create grouped barplot
bar_positions <- barplot(
  overall_metrics,
  beside = TRUE,
  names.arg = model_names,
  main = "Overall Model Performance",
  ylab = "Performance (%)",
  col = c("deeppink", "gold"),
  ylim = c(0, 125),
  yaxt = "n"
)

#add percentage axis
axis(2, at = seq(0, 100, 20), las = 1)

#display performance values above bars
text(
  x = bar_positions,
  y = overall_metrics + 2,
  labels = sprintf("%.2f", overall_metrics),
  cex = 0.8
)

#add majority-class accuracy reference
abline(
  h = baseline_accuracy * 100,
  col = "limegreen",
  lty = 2,
  lwd = 2
)

#add plot legend
legend(
  "top",
  legend = c("Accuracy", "Macro F1",
             "Baseline Accuracy"),
  col = c("deeppink", "gold", "limegreen"),
  lty = c(1, 1, 2),
  lwd = c(8, 8, 2),
  horiz = TRUE,
  bty = "n"
)


#plot class-specific F1-scores

par(mar = c(5, 5, 4, 2))

barplot(
  f1_comparison * 100,
  beside = TRUE,
  main = "Class-Specific F1-Score by Model",
  ylab = "F1-Score (%)",
  col = model_colours,
  ylim = c(0, 125),
  yaxt = "n",
  las = 1
)

#add percentage axis
axis(2, at = seq(0, 100, 20), las = 1)

#add model legend
legend(
  "top",
  legend = model_names,
  fill = model_colours,
  horiz = TRUE,
  bty = "n"
)


#plot number of incorrect classifications

par(mar = c(5, 5, 4, 2))

error_positions <- barplot(
  model_comparison$Incorrect,
  names.arg = model_names,
  main = "Incorrect Classifications by Model",
  ylab = "Number of Incorrect Predictions",
  col = model_colours,
  ylim = c(0, max(model_comparison$Incorrect) * 1.15),
  las = 1
)

#display number of incorrect predictions above bars
text(
  x = error_positions,
  y = model_comparison$Incorrect + 5,
  labels = model_comparison$Incorrect
)

#close pdf graphics device
dev.off()


# 8.5 Reproducibility Information

#display r session information
sessionInfo()

#save r session information
capture.output(
  sessionInfo(),
  file = "results/session_information.txt"
)
