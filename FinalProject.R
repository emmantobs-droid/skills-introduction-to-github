#"What characteristics are associated with customers who are likely to retain their telecommunications subscription?"





#Read data into R and preprocess data
#Necessary libraries
library(tidyverse)
data <- read_csv( "WA_Fn-UseC_-Telco-Customer-Churn.csv")
data
#preprocess: Get rid of missing data that could be harmful to our data analysis and machine learning
#getting rid of customer id as it is an identifier not predictor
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

# Merge redundant "No internet service" and "No phone service" into "No"
#This was causing aliased co effecient error, no service is ssentially a no
clean_data <- clean_data %>%
  mutate(across(
    c(OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies),
    ~ factor(ifelse(. == "No internet service", "No", as.character(.)))
  )) %>%
  mutate(
    MultipleLines = factor(ifelse(MultipleLines == "No phone service", "No", as.character(MultipleLines)))
  )





set.seed(1)
trainIndex <- createDataPartition(clean_data$Churn,
                                  p = 0.7,
                                  list = FALSE,
                                  times = 1)

train_data <- clean_data[trainIndex, ]
test_data  <- clean_data[-trainIndex, ]


###################################################################################################

#part 2 GLM/LOGISTICS
#pairs plot with co variates to see if there is multicolinearlty. Numeric = covariates
pairs(train_data[sapply(train_data, is.numeric)])
#High multicolinearilty
# Compute exact Pearson correlation matrix on the training set's continuous covariates
cor_matrix <- cor(train_data[, c("tenure", "MonthlyCharges", "TotalCharges")])
print(round(cor_matrix, 3))

#tenure and total charges have a high correlation of 0.828
#monthly charges and total charges have a somewhat high correlation of 0.655


# 1. Fit full GLM
glm_full <- glm(Churn ~ ., data = train_data, family = binomial)

# 2.  pick the best model by AIC 
glm_best <- step(glm_full, direction = "backward", trace = FALSE)

# 3. Check summary & VIF of the winning GLM 
summary(glm_best)
vif(glm_best)
#inflation between tenure and charges
#total charges = tenure x monthly charges

#remove total charges
glm_no_total <- update(glm_best, . ~ . - TotalCharges)

# 2. Compare AIC and check VIFs 
cat("AIC with TotalCharges:   ", AIC(glm_best), "\n")
cat("AIC without TotalCharges:", AIC(glm_no_total), "\n")
print(vif(glm_no_total))

# 3. View clean coefficients & Odds Ratios for your report
summary(glm_no_total)
round(exp(coef(glm_no_total)), 3)




anova(glm_no_total, glm_best, test = "Chisq")
#H0 Including TotalCharges does not significantly improve model fit.
#(H1: Including TotalCharges significantly improves model fit.
#High correlation but nshould not remove total charges
#Since: p=0.0004553 < 0.05
#also aic goes higher without total charges
  
  
  
#Predictions with TotalCharges
prob_with <- predict(glm_best, newdata = test_data, type = "response")

# Predictions without TotalCharges
prob_without <- predict(glm_no_total, newdata = test_data, type = "response")

comparison <- data.frame(
  With_TotalCharges = prob_with,
  Without_TotalCharges = prob_without
)

plot(
  comparison$With_TotalCharges,
  comparison$Without_TotalCharges,
  main = "Predicted Probabilities: With vs Without TotalCharges",
  xlab = "With TotalCharges",
  ylab = "Without TotalCharges",
  pch = 19,
  col = "blue"
)

abline(0, 1, col = "red", lwd = 2)
library(pROC)

roc_with <- roc(test_data$Churn, prob_with,
                levels = c("No", "Yes"))

roc_without <- roc(test_data$Churn, prob_without,
                   levels = c("No", "Yes"))

auc(roc_with)
auc(roc_without)

plot(roc_with, col = "blue",
     main = "ROC Curve Comparison")

plot(roc_without, col = "red", add = TRUE)

legend("bottomright",
       legend = c("With TotalCharges", "Without TotalCharges"),
       col = c("blue", "red"),
       lwd = 2)
#Since aic is favouring keeping total charges and ROC curve is very similar, then i am choosing to keep it

predicted_churn <- factor(
  ifelse(prob_with >= 0.5, "Yes", "No"),
  levels = c("No", "Yes")
)
actual_churn <- test_data$Churn

confusionMatrix(
  predicted_churn,
  actual_churn,
  positive = "Yes"
)
#accuracy = 0.8112
#1,385 customers were correctly predicted to stay.
#325 customers were correctly predicted to churn.
#235 customers actually churned, but the model predicted they would stay.
#163 customers actually stayed, but the model predicted they would churn.
#####################################################################################




#install.packages("tree")
library(tree)

# Fit a classification tree to predict customer churn
tree_model <- tree(Churn ~ ., data = train_data)

# Display model summary
summary(tree_model)

What my tree model
## The decision tree selected Contract, MonthlyCharges,
# InternetService and tenure as useful variables for predicting churn.
# It created 6 final groups of customers, with a training
# misclassification rate of 21.14%. but not on the test data!!
#Misclassification error rate: 0.2114 = 1041 / 4924 

#now plot
# Display the decision tree
plot(tree_model)
text(tree_model, pretty = 0)

#test accuracy on testing data
# Predict customer churn using the test data
tree_predictions <- predict(
  tree_model,
  newdata = test_data,
  type = "class"
)

# Compare predictions with the actual results
tree_results <- confusionMatrix(
  tree_predictions,
  test_data$Churn,
  positive = "Yes"
)

tree_results
#accuracy of 0.7932
#compare results in report at the end
######################################################################################################






















