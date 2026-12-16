# 1. Data Inspection

#load required package
library(readxl)

#import dry bean dataset
beans <- read_excel("data/Dry_Bean_Dataset.xlsx", sheet = 1)

#display first six observations
head(beans)

#check dimensions of dataset
dim(beans)

#inspect structure and variable types
str(beans)

#display variable names
names(beans)

#calculate summary statistics
summary(beans)#check dimensions of dataset
dim(beans)

#inspect structure and variable types
str(beans)

#display variable names
names(beans)

#calculate summary statistics
summary(beans)

#check total number of missing values
sum(is.na(beans))

#check missing values for each variable
colSums(is.na(beans))

#check number of duplicate observations
sum(duplicated(beans))

#calculate percentage of duplicate observations
mean(duplicated(beans)) * 100

#identify unique bean varieties
unique(beans$Class)

#calculate frequency of each class
table(beans$Class)

#calculate percentage of each class
round(prop.table(table(beans$Class)) * 100, 2)

#check distribution of duplicate observations by class
table(beans$Class[duplicated(beans)])