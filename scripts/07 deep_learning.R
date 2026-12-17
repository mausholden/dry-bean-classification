# 7. Deep Learning

#configure compatible python environment
Sys.setenv(RETICULATE_PYTHON = "managed")

reticulate::py_require(
  c("tensorflow==2.17.1",
    "numpy==1.26.4",
    "keras==3.8.0"),
  python_version = ">=3.10,<3.12"
)

#load required package
library(keras3)

#configure tensorflow backend
use_backend("tensorflow")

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


# 7.1 Training and Validation Split

#ensure reproducibility
set.seed(123)

#initialise training indices
dnn_train_index <- integer(0)

#create stratified training sample
for (bean_class in levels(train$Class)) {
  
  class_index <- which(train$Class == bean_class)
  
  selected <- sample(
    class_index,
    size = ceiling(0.8 * length(class_index))
  )
  
  dnn_train_index <- c(dnn_train_index, selected)
}

#identify validation indices
dnn_valid_index <- setdiff(
  seq_len(nrow(train)),
  dnn_train_index
)

#create neural network training dataset
dnn_train <- train[dnn_train_index, ]

#create neural network validation dataset
dnn_valid <- train[dnn_valid_index, ]

#check dataset dimensions
dim(dnn_train)
dim(dnn_valid)
dim(test)

#check class distributions
table(dnn_train$Class)
table(dnn_valid$Class)

#confirm no overlap
length(intersect(dnn_train_index, dnn_valid_index))


# 7.2 Predictor Standardisation

#identify numerical predictors
predictor_names <- names(train)[names(train) != "Class"]

#calculate training subset scaling statistics
dnn_mean <- colMeans(dnn_train[, predictor_names])
dnn_sd <- sapply(dnn_train[, predictor_names], sd)

#standardise training predictors
x_dnn_train <- scale(
  dnn_train[, predictor_names],
  center = dnn_mean,
  scale = dnn_sd
)

#standardise validation predictors
x_dnn_valid <- scale(
  dnn_valid[, predictor_names],
  center = dnn_mean,
  scale = dnn_sd
)

#identify response variable levels
class_levels <- levels(train$Class)

#encode response variables as integers
y_dnn_train <- as.integer(dnn_train$Class) - 1L
y_dnn_valid <- as.integer(dnn_valid$Class) - 1L

#check predictor matrix dimensions
dim(x_dnn_train)
dim(x_dnn_valid)

#check encoded response values
table(y_dnn_train)
table(y_dnn_valid)


# 7.3 Neural Network Architecture

#define neural network construction function
build_dnn <- function(units1, units2) {
  
  #create sequential neural network
  model <- keras_model_sequential(
    input_shape = c(length(predictor_names))
  ) |>
    layer_dense(units = units1, activation = "relu") |>
    layer_dropout(rate = 0.2) |>
    layer_dense(units = units2, activation = "relu") |>
    layer_dropout(rate = 0.2) |>
    layer_dense(units = length(class_levels),
                activation = "softmax")
  
  #compile neural network
  model |> compile(
    optimizer = optimizer_adam(learning_rate = 0.001),
    loss = "sparse_categorical_crossentropy",
    metrics = "accuracy"
  )
  
  return(model)
}

#ensure reproducibility
set_random_seed(123)

#create first neural network architecture
dnn_model1 <- build_dnn(32, 16)

#display neural network structure
summary(dnn_model1)


# 7.4 Neural Network Training

#define neural network training function
train_dnn <- function(model) {
  
  #train model using early stopping
  history <- model |> fit(
    x = x_dnn_train,
    y = y_dnn_train,
    validation_data = list(x_dnn_valid, y_dnn_valid),
    epochs = 150,
    batch_size = 64,
    shuffle = TRUE,
    callbacks = list(
      callback_early_stopping(
        monitor = "val_loss",
        patience = 15,
        restore_best_weights = TRUE
      )
    ),
    verbose = 2
  )
  
  return(history)
}

#ensure reproducibility
set_random_seed(123)

#train first neural network architecture
history1 <- train_dnn(dnn_model1)

#ensure reproducibility
set_random_seed(123)

#create second neural network architecture
dnn_model2 <- build_dnn(64, 32)

#display second neural network structure
summary(dnn_model2)

#train second neural network architecture
history2 <- train_dnn(dnn_model2)


# 7.5 Architecture Comparison

#define function to predict bean classes
predict_dnn_classes <- function(model, predictors) {
  
  #calculate predicted class probabilities
  probabilities <- predict(model,
                           predictors,
                           verbose = 0)
  
  #identify class with highest probability
  predicted_index <- max.col(probabilities,
                             ties.method = "first")
  
  #convert predictions to original class labels
  predicted_class <- factor(
    class_levels[predicted_index],
    levels = class_levels
  )
  
  return(predicted_class)
}

#predict validation classes for architecture 1
dnn_valid_pred1 <- predict_dnn_classes(
  dnn_model1,
  x_dnn_valid
)

#predict validation classes for architecture 2
dnn_valid_pred2 <- predict_dnn_classes(
  dnn_model2,
  x_dnn_valid
)

#calculate validation performance
dnn_scores1 <- performance(
  dnn_valid$Class,
  dnn_valid_pred1
)

dnn_scores2 <- performance(
  dnn_valid$Class,
  dnn_valid_pred2
)

#identify optimal training epochs
best_epoch1 <- which.min(history1$metrics$val_loss)
best_epoch2 <- which.min(history2$metrics$val_loss)

#create architecture comparison table
dnn_tuning <- data.frame(
  Architecture = c("32-16", "64-32"),
  Parameters = c(1191, 3399),
  Best_Epoch = c(best_epoch1, best_epoch2),
  Accuracy = c(
    unname(dnn_scores1["Accuracy"]),
    unname(dnn_scores2["Accuracy"])
  ),
  Macro_F1 = c(
    unname(dnn_scores1["Macro_F1"]),
    unname(dnn_scores2["Macro_F1"])
  )
)

#display architecture comparison
print(dnn_tuning)

#save architecture comparison
write.csv(
  dnn_tuning,
  "results/dnn_tuning.csv",
  row.names = FALSE
)


# 7.6 Learning Curves

#define learning curve plotting function
plot_learning_curves <- function(history, architecture) {
  
  #identify epochs
  epochs <- seq_along(history$metrics$loss)
  
  #identify best epoch
  best_epoch <- which.min(history$metrics$val_loss)
  
  #plot training and validation accuracy
  plot(epochs,
       history$metrics$accuracy,
       type = "l",
       col = "deeppink",
       lwd = 2,
       ylim = range(c(history$metrics$accuracy,
                      history$metrics$val_accuracy)),
       main = paste("Accuracy:", architecture),
       xlab = "Epoch",
       ylab = "Accuracy")
  
  lines(epochs,
        history$metrics$val_accuracy,
        col = "gold",
        lwd = 2)
  
  abline(v = best_epoch,
         lty = 2,
         col = "limegreen",
         lwd = 2)
  
  #plot training and validation loss
  plot(epochs,
       history$metrics$loss,
       type = "l",
       col = "deeppink",
       lwd = 2,
       ylim = range(c(history$metrics$loss,
                      history$metrics$val_loss)),
       main = paste("Loss:", architecture),
       xlab = "Epoch",
       ylab = "Cross-Entropy Loss")
  
  lines(epochs,
        history$metrics$val_loss,
        col = "gold",
        lwd = 2)
  
  abline(v = best_epoch,
         lty = 2,
         col = "limegreen",
         lwd = 2)
}

#create pdf for learning curves
pdf("plots/dnn_learning_curves.pdf",
    width = 11, height = 8)

#create 2x2 plot layout with shared legend
layout(
  matrix(c(1, 2,
           3, 4,
           5, 5),
         nrow = 3,
         byrow = TRUE),
  heights = c(1, 1, 0.16)
)

#adjust plotting margins
par(mar = c(4, 4, 3, 1))

#plot learning curves for both architectures
plot_learning_curves(history1, "32-16")
plot_learning_curves(history2, "64-32")

#create shared legend below plots
par(mar = c(0, 0, 0, 0))
plot.new()

legend("center",
       legend = c("Training", "Validation", "Best Epoch"),
       col = c("deeppink", "gold", "limegreen"),
       lty = c(1, 1, 2),
       lwd = 2,
       horiz = TRUE,
       cex = 1,
       bty = "n")

#close pdf graphics device
dev.off()


# 7.7 Final Deep Neural Network Model

#select optimal architecture
best_dnn <- dnn_tuning[
  which.max(dnn_tuning$Macro_F1), ]

#display selected architecture
print(best_dnn)

#identify selected hidden layer sizes
best_units <- as.integer(
  strsplit(best_dnn$Architecture, "-")[[1]]
)

#identify selected number of epochs
best_epochs <- best_dnn$Best_Epoch

#calculate full training dataset scaling statistics
final_dnn_mean <- colMeans(train[, predictor_names])
final_dnn_sd <- sapply(train[, predictor_names], sd)

#standardise full training predictors
x_dnn_full_train <- scale(
  train[, predictor_names],
  center = final_dnn_mean,
  scale = final_dnn_sd
)

#standardise testing predictors
x_dnn_test <- scale(
  test[, predictor_names],
  center = final_dnn_mean,
  scale = final_dnn_sd
)

#encode training response variable
y_dnn_full_train <- as.integer(train$Class) - 1L

#ensure reproducibility
set_random_seed(123)

#construct final neural network
final_dnn <- build_dnn(
  best_units[1],
  best_units[2]
)

#display final model structure
summary(final_dnn)

#train final neural network
final_history <- final_dnn |> fit(
  x = x_dnn_full_train,
  y = y_dnn_full_train,
  epochs = best_epochs,
  batch_size = 64,
  shuffle = TRUE,
  verbose = 2
)

#predict training classes
dnn_train_pred <- predict_dnn_classes(
  final_dnn,
  x_dnn_full_train
)

#predict testing classes
dnn_test_pred <- predict_dnn_classes(
  final_dnn,
  x_dnn_test
)

#calculate training performance
performance(train$Class, dnn_train_pred)

#calculate testing performance
dnn_results <- performance(
  test$Class,
  dnn_test_pred
)

#display testing performance
print(dnn_results)

#create testing confusion matrix
dnn_cm <- table(
  Actual = test$Class,
  Predicted = dnn_test_pred
)

#display confusion matrix
print(dnn_cm)


# 7.8 Class-Specific Performance

#calculate class-specific precision
dnn_precision <- diag(dnn_cm) / colSums(dnn_cm)

#calculate class-specific recall
dnn_recall <- diag(dnn_cm) / rowSums(dnn_cm)

#calculate class-specific F1-scores
dnn_f1 <- 2 * diag(dnn_cm) /
  (rowSums(dnn_cm) + colSums(dnn_cm))

#create class-specific results table
dnn_class_results <- data.frame(
  Class = rownames(dnn_cm),
  Precision = dnn_precision,
  Recall = dnn_recall,
  F1 = dnn_f1
)

#display class-specific results
print(dnn_class_results)


# 7.9 Saving Results

#save overall testing performance
write.csv(
  data.frame(
    Model = "Deep Neural Network",
    Accuracy = dnn_results["Accuracy"],
    Macro_F1 = dnn_results["Macro_F1"]
  ),
  "results/dnn_results.csv",
  row.names = FALSE
)

#save class-specific performance
write.csv(dnn_class_results,
          "results/dnn_class_results.csv",
          row.names = FALSE)

#save confusion matrix
write.csv(dnn_cm,
          "results/dnn_confusion_matrix.csv")