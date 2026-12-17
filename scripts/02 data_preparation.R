# 2. Data Preparation

#load required package
library(readxl)

#import original dataset
beans <- read_excel("data/Dry_Bean_Dataset.xlsx", sheet = 1)

#check distribution of duplicates by class
table(beans$Class[duplicated(beans)])

#remove exact duplicate observations
beans_clean <- unique(beans)

#check dimensions of cleaned dataset
dim(beans_clean)

#confirm no duplicate observations remain
sum(duplicated(beans_clean))

#convert response variable to factor
beans_clean$Class <- as.factor(beans_clean$Class)

#verify response variable type
class(beans_clean$Class)

#display response variable levels
levels(beans_clean$Class)

#check class distribution after cleaning
table(beans_clean$Class)


# 2.1 Training and Testing Split

#ensure reproducibility
set.seed(123)

#initialise empty vector for training indices
train_index <- integer(0)

#create stratified training sample for each bean variety
for (bean_class in levels(beans_clean$Class)) {
  
  #identify observations belonging to current class
  class_index <- which(beans_clean$Class == bean_class)
  
  #randomly select approximately 80% of each class
  selected <- sample(class_index,
                     size = ceiling(0.8 * length(class_index)))
  
  #combine selected training indices
  train_index <- c(train_index, selected)
}

#identify remaining testing indices
test_index <- setdiff(seq_len(nrow(beans_clean)), train_index)

#create training dataset
train <- beans_clean[train_index, ]

#create testing dataset
test <- beans_clean[test_index, ]


# 2.2 Verification of Data Partition

#check dimensions of training and testing datasets
dim(train)
dim(test)

#check percentage of observations in each dataset
nrow(train) / nrow(beans_clean) * 100
nrow(test) / nrow(beans_clean) * 100

#check training class distribution
table(train$Class)
round(prop.table(table(train$Class)) * 100, 2)

#check testing class distribution
table(test$Class)
round(prop.table(table(test$Class)) * 100, 2)

#confirm no overlap between training and testing indices
length(intersect(train_index, test_index))

#confirm all observations have been allocated
nrow(train) + nrow(test) == nrow(beans_clean)