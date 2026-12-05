#Read data into R and preprocess data
#Necessary libraries
library(tidyverse)
data <- read_csv( "WA_Fn-UseC_-Telco-Customer-Churn.csv")
data
#preprocess: Get rid of missing data that could be harmful to our data analysis and machine learning
print(colSums(is.na(data)))
clean_data <- data %>%
  select(-customerID) %>%
  drop_na()

#Verify 0 missing values remain = true
print(colSums(is.na(clean_data)))
#convertung the 0 and 1 values to yes and no for easier interpretability and clarity
clean_data$SeniorCitizen <- factor(ifelse(clean_data$SeniorCitizen == 1, "Yes", "No"), levels = c("No", "Yes"))
clean_data
#I want to establish my factors so when I convert them, it doessnt accidentally convert covariates into factors
#So I check that R recognises co variates as numeric which they are
#Now I canvert the rest to factors
sapply(clean_data, is.numeric)
clean_data <- clean_data %>% 
  mutate(
    across(where(is.character), as.factor),
    Churn = factor(Churn, levels = c("No", "Yes"))
  )
clean_data


#Now to split data into test and train NOW to prevent data leakage
#install.packages("caret", dependencies = TRUE)
library(caret)
#install.packages(c("ModelMetrics", "recipes", "pROC"), dependencies = TRUE)



set.seed(1)
trainIndex <- createDataPartition(clean_data$Churn,
                                  p = 0.7,
                                  list = FALSE,
                                  times = 1)

train_data <- clean_data[trainIndex, ]
test_data  <- clean_data[-trainIndex, ]

