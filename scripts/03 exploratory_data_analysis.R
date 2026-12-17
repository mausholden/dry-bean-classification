# 3. Exploratory Data Analysis

#load prepared datasets
source("scripts/02 data_preparation.R")

#create pdf file for exploratory visualisations
pdf("plots/EDA_plots.pdf", width = 11, height = 7)

# 3.1 Class Distribution

#calculate training class frequencies
class_counts <- table(train$Class)

#create horizontal barplot of class distribution
par(mar = c(5, 7, 4, 2))

barplot(class_counts,
        main = "Distribution of Dry Bean Varieties",
        xlab = "Frequency",
        col = "deeppink",
        horiz = TRUE,
        las = 1,
        xlim = c(0, max(class_counts) * 1.1))

#reset plot margins
par(mar = c(5.1, 4.1, 4.1, 2.1))


# 3.2 Predictor Distributions

#create four plots in a 2x2 layout
par(mfrow = c(2, 2), mar = c(4, 4, 3, 1))

#examine distribution of area
hist(train$Area,
     main = "Distribution of Area",
     xlab = "Area",
     col = "deeppink")

#examine distribution of perimeter
hist(train$Perimeter,
     main = "Distribution of Perimeter",
     xlab = "Perimeter",
     col = "deeppink")

#examine distribution of aspect ratio
hist(train$AspectRation,
     main = "Distribution of Aspect Ratio",
     xlab = "Aspect Ratio",
     col = "deeppink")

#examine distribution of compactness
hist(train$Compactness,
     main = "Distribution of Compactness",
     xlab = "Compactness",
     col = "deeppink")

#reset plotting layout and margins
par(mfrow = c(1, 1), mar = c(5.1, 4.1, 4.1, 2.1))


# 3.3 Predictor Distributions by Class

#create two plots in a 1x2 layout
par(mfrow = c(1, 2), mar = c(7, 4, 3, 1))

#compare area across bean varieties
boxplot(Area ~ Class,
        data = train,
        main = "Area by Bean Variety",
        ylab = "Area",
        xlab = "",
        col = "deeppink",
        las = 2,
        cex.axis = 0.8)

#compare aspect ratio across bean varieties
boxplot(AspectRation ~ Class,
        data = train,
        main = "Aspect Ratio by Bean Variety",
        ylab = "Aspect Ratio",
        xlab = "",
        col = "deeppink",
        las = 2,
        cex.axis = 0.8)

#reset plotting layout and margins
par(mfrow = c(1, 1), mar = c(5.1, 4.1, 4.1, 2.1))

#close pdf graphics device
dev.off()


# 3.4 Correlation Analysis

#select numerical predictors
predictors <- train[, names(train) != "Class"]

#calculate Pearson correlation matrix
cor_matrix <- cor(predictors)

#display correlation matrix
round(cor_matrix, 2)

#identify highly correlated predictor pairs
high_cor <- which(abs(cor_matrix) > 0.95 &
                    upper.tri(cor_matrix),
                  arr.ind = TRUE)

#display highly correlated predictors
data.frame(
  Predictor1 = rownames(cor_matrix)[high_cor[, 1]],
  Predictor2 = colnames(cor_matrix)[high_cor[, 2]],
  Correlation = round(cor_matrix[high_cor], 4)
)

#save correlation matrix
write.csv(cor_matrix, "results/correlation_matrix.csv")