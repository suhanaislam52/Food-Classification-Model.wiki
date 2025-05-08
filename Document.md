# CSE 445: Machine Learning - Phase # 1 

## Project Overview
- **Course**: CSE 445: Machine Learning  
- **Section**: 4  
- **Semester**: Spring 2025  
- **Project Phase**: #1  
- **Deadline**: April 8, 2025  
- **Focus**: Data Processing, Exploratory Data Analysis (EDA), and Model Evaluation

---

## Contents

1. [Problem Definition and Dataset Description](#problem-definition-and-dataset-description) 
2. [Data Preprocessing and Exploratory Data Analysis (EDA)](#data-preprocessing-and-exploratory-data-analysis-eda)
3. [Model Training and Evaluation](#model-training-and-evaluation)
4. [Hyperparameter Tuning](#hyperparameter-tuning) 
5. [Final Comparison and Conclusion](#final-comparison-and-conclusion)

---

## Problem Definition and Dataset Description 
### 1.1 Problem Statement

This dataset is designed to train a model that classifies various types of food as either healthy or unhealthy. The model will analyze multiple columns of data, each containing nutrient information for the respective food items. By evaluating factors such as protein, vitamins, carbohydrates, and more, the model will determine whether a food item meets the criteria for being classified as healthy or unhealthy. The goal is to build a reliable classifier that can predict the health status of food items based on the nutrient content provided in the dataset.

### 1.2 Dataset Description

This dataset combined national open databases to analyze various aspects of food production, consumption, environmental impact and public health in Brazil. It offers an interconnected view of the food system, connecting agriculture, nutrition and sustainability. Key factors analyzed include water usage, pesticide monitoring and dietary trends with the intention of understanding the broader implications of food choices on both human health and the environment. The data has been harmonized from multiple government sources to ensure consistency over time. Important data include food name, nutrient contentand sustainability indicators, making this dataset a valuavle resourse for agrifood system research. It also provide support for future food policies and climate models.


- **Source**: https://data.mendeley.com/datasets/mt4mj23j73/9
- **Size**: 439299 
- **Features**: 51 (e.g., food name, energy content, protein content,etc.).
- **Target Variable**: Healthy food 
- **Missing Values**: Our dataset includes some missing values in certain columns. These missing values will be handled through imputation techniques or by removing the rows or columns with excessive missing data, depending on the extent of the missing values (such as 50% of the data). Imputation methods such as replacing missing values with the mean, median, or mode for numerical columns, or using the most frequent category for categorical columns will be applied. If the missing data is minimal, affected rows or columns may be dropped to avoid skewing the analysis.
### 1.3 Type of Task

This project involves a classification problem where our goal is to categorize various food items into categories of "healthy" and "unhealthy" based on their nutrient composition. In this case, categories are binary( healthy= 1, unhealthy= 0).  The model will differentiate between these two categories using features such as protein content, vitamins, fats, and minerals.

Significance: Classifying food items into categories of healthy and unhealthy has significant implications for public health, nutrition and sustainable food systems. Furthermore, classifying food items based on their nutrient data, this model can help researchers, policymakers and consumers make informed decisions about food choices. Additionally, it supports efforts to promote healthier diets and sustainable food production practices.

---

## Data Preprocessing and Exploratory Data Analysis (EDA)
### 2.1 Handling Missing Values

In our dataset, the presence of missing values was initially checked using the `isnull()` and `sum()` functions, which helped us identify the features with missing data. We first printed the missing values for each column and then dropped the columns where more than 50% of the data was missing.

For the remaining missing values, we used imputation as a technique to fill in the gaps. In numerical columns, missing values were imputed with the mean of each respective column, a common approach where missing values are replaced with the average value of the feature.

For categorical columns, we imputed missing values with the mode, i.e., the most frequent value in the column, as this is a reasonable assumption that the majority class would likely be the most appropriate replacement.

Imputation was chosen to avoid data loss, ensuring that valuable data is retained for modeling without introducing significant bias.

### 2.2 Feature Engineering

In the feature engineering step, several transformations were applied to the dataset to prepare it for model training:

<b>i) Feature Creation (Target Variable Creation):</b>

A new target variable, healthy, was created based on the health_score feature. The healthy column was defined as a binary classification target, where foods with a health score greater than or equal to the median health score were labeled as healthy (1), and those below the median were labeled as unhealthy (0).

<b>ii) Feature Scaling:</b>

Normalization of numerical features was performed using StandardScaler to scale the features to have a mean of 0 and a standard deviation of 1. This step ensures that all numerical features are on the same scale, which is important for machine learning algorithms that are sensitive to the scale of the data (such as Logistic Regression and Decision Trees).

The data was split into training and testing sets before scaling.The scaling was applied only to the numerical columns

<b>iii) Feature Encoding:</b>

The healthy column, which is the target variable, was encoded into a binary format (0 for unhealthy, 1 for healthy). Since this is already a numeric feature, no further encoding was necessary.

These transformations ensure that the data is in an appropriate format and scale for the models, improving the performance and accuracy of the classification algorithms.


### 2.3 Outlier Detection and Handling

Outlier detection is an important step in data preprocessing as outliers can significantly affect model performance. In our project, we used the Interquartile Range (IQR) method to detect and handle outliers in the dataset. This method is effective in identifying values that fall outside the expected range, which can distort the analysis and model results.

<b>i) Outlier Detection Using IQR</b>

The IQR method calculates the range between the 25th percentile (Q1) and 75th percentile (Q3) of the data. Any data point that falls
below <b> Q1-1.5X IQR</b> or above <b>Q3+1.5XIQR</b> is considered as an outlier.

<b>Step 1:</b> Calculate the <b>Q1</b> (25th percentile) and <b>Q3</b> (75th percentile) values for each numerical feature.

<b>Step 2:</b> Calculate the IQR for each feature: <b>IQR=Q3−Q1</b>

<b>Step 3</b>: Identify outliers based on the threshold defined by 1.5 times the IQR:

Lower bound: <b> Q1 - 1.5 X IQR </b>

Upper bound: <b> Q3 + 1.5 X IQR </b>

<b>ii) Handling Outliers:</b>
In our approach, we handled outliers by removing the rows that had extreme values identified by the IQR method. This ensures that the model training process is not skewed by data points that do not represent the general trend.

By removing outliers, we reduce the risk of overfitting and ensure that the models generalize better. The IQR method is chosen because it is a non-parametric approach, which doesn't make assumptions about the distribution of the data, making it robust for this type of task.

This method is simple, yet effective in improving model performance by ensuring that the data used for training is clean and representative of the underlying patterns in the dataset.

### 2.4 Data Distribution and Summary Statistics

Understanding the data distribution is essential for analyzing patterns, identifying skewness, and determining the appropriate preprocessing steps. In our project, we computed key statistical measures, including mean, median, standard deviation, and quartiles, to summarize the dataset.

Summary Statistics Calculation
To obtain an overview of the dataset, we used the `describe()` function from pandas, which provides essential statistics for each numerical column, such as:

- Mean: The average value of the feature.

- Median: The middle value that separates the lower half from the upper half.

- Standard Deviation: Measures how spread out the data points are.

- Minimum & Maximum: The smallest and largest values in the dataset.

- Percentiles (25%, 50%, 75%): These represent quartiles that help in understanding data distribution.

From the summary statistics, we observed:

- Some features had a high standard deviation, indicating significant variability.

- The mean and median were close for most features, suggesting a roughly symmetrical distribution.

- The minimum and maximum values helped identify potential outliers or data entry errors.

Summary statistics and visualizations help us:

- Understand the data spread and identify features with large variations.

- Detect skewed distributions, which may require transformations like log scaling.

- Confirm the presence of outliers, reinforcing the need for appropriate handling.

By analyzing these statistics, we ensured that our dataset was well-prepared for model training, reducing the chances of biases and errors in predictions.


### 2.5 Visualization
- **Visualizations**: Include histograms, box plots, correlation heatmaps, and scatter plots.
- **Justification**: Provide an explanation of the visualization methods used and the insights derived from them.

Visualizations are crucial for understanding data before modeling. They help in:

- Identifying data distribution to apply appropriate transformations.

- Detecting outliers that can skew model predictions.

- Recognizing feature relationships to reduce multicollinearity.

- Understanding patterns in the dataset to choose the right algorithms.

We used histograms, box plots, correlation heatmaps and scatter plots to visualize our obtained data after preprocessing it.

<b> i) Histograms</b>

Histograms provide a graphical representation of the distribution of numerical features. By plotting histograms, we can determine whether a feature follows a normal distribution, is skewed, or has multiple peaks.

Insight:

<b> ii) Box Plot</b>

Box plots help visualize the spread of numerical features and detect outliers using the interquartile range (IQR).

Insight:Before Outlier Removal:
The dataset contains extreme values, especially in "Energy (kcal)", "Potassium (mg)", and "Iron (mg)".
Many features have values that are significantly higher than others, indicating the presence of outliers.
After Outlier Removal (IQR Method):
The extreme values have been significantly reduced.
The distribution of the data looks more controlled, suggesting better generalization for machine learning models.
Features such as "Potassium (mg)" and "Vitamin A (mcg)" still have some high values, but overall, the data looks more normalized.

<b>Interpretation:</b>

Removing outliers helps in improving model performance by preventing extreme values from skewing predictions.
If important data points were removed, we need to ensure that these outliers were truly anomalies and not valuable information.

<b> iii) Correlation Heatmap:</b>

A correlation heatmap helps us understand the relationships between numerical features. High correlation between two features may indicate redundancy.

Insight:The heatmap shows the correlation between various features in the dataset.
<b>Key Observations:</b>
Highly correlated features (Red color, close to 1.0):
"Protein (g)" is highly correlated with "Lipids (g)" and "Phosphorus (mg)".
"Carbohydrates (g)" and "Fiber (g)" have a moderate positive correlation.
"Energy (kcal)" has strong correlations with "Lipids (g)" and "Protein (g)", which makes sense as macronutrients contribute to energy intake.
Negative correlation (Blue color, closer to -1.0):
"Vitamin C (mg)" shows negative correlations with multiple features, suggesting it behaves differently from macronutrient-based features.

<b>Interpretation</b>:

Highly correlated features may indicate redundancy, meaning we might need to drop some of them to avoid multicollinearity in machine learning models.
A low correlation between certain features and the target variable could mean they might not be important predictors.

<b> iv) Scatter Plot:</b>

Scatter plots help visualize relationships between two numerical features and identify patterns, clusters, or linear relationships.

Insight:The scatter plot compares "Protein (g)" and "Fiber (g)".
<b>Key Observations:</b>
A distinct pattern suggests that higher protein values correspond with a range of fiber values.
Some extreme outliers exist where fiber is unusually high or protein values are extreme.
The presence of linear patterns indicates a potential relationship between the two variables.

<b>Interpretation:</b>

There might be specific food types that have both high protein and fiber, such as plant-based foods.
If the trend is too sharp, it could indicate a data issue or incorrect unit conversions.
If outliers exist, they should be investigated to determine whether they are true outliers or important variations.
Final Takeaways
Outlier Removal: The IQR method successfully reduced extreme values, improving data distribution.
Correlation Analysis: Certain features are highly correlated, meaning we may need dimensionality reduction techniques like PCA or feature selection.
Scatter Plot Insights: Protein and Fiber show a relationship, but outliers need further examination.
﻿


By leveraging these visualizations, we ensured that our preprocessing decisions were data-driven and enhanced model performance.

---

## Model Training and Evaluation
### 3.1 Models to be Used
### Classification Models:

1.<b>Logistic Regression:</b>

Logistic Regression is a linear classifier that models the probability of a binary outcome, making it well-suited for classification tasks like determining if a food item is healthy or unhealthy based on various features.

We used the preprocessed dataset with scaled numerical features to train the Logistic Regression model. The target variable indicates whether a food item is healthy (1) or unhealthy (0). The model computes the relationship between the features and the target, and then predicts the probability of each food being healthy.

This model was chosen due to its simplicity, interpretability, and efficiency. It works well for linear relationships and provides insight into how different features influence the prediction.

2.<b>Decision Tree Classifier</b>

The Decision Tree Classifier builds a tree-like model of decisions and their possible consequences. It splits the data at each node based on feature values, making it easier to visualize and interpret.

This model was trained on the same preprocessed and scaled dataset, learning to classify food items into healthy or unhealthy categories by recursively splitting the dataset at each node based on the best feature.

We chose this model for its ability to handle both linear and non-linear relationships in the data. It also has the advantage of being more interpretable compared to other complex models. Moreover, it can capture interactions between features, which might be valuable for classifying foods based on their characteristics.


### 3.2 Evaluation Metrics
#### Classification Metrics:
After training the Logistic Regression and Decision Tree Classifier models, we evaluated their performance using several classification metrics to assess their effectiveness in predicting whether a food item is healthy or unhealthy.

- **Confusion Matrix:**  A confusion matrix was generated to visualize the performance of both models in classifying the food items. It shows the true positives, false positives, true negatives, and false negatives. This matrix allows us to assess how well the models correctly predicted the healthy and unhealthy categories.
- **Accuracy:** Accuracy is the proportion of correct predictions (both healthy and unhealthy) to the total number of predictions. It provides a general overview of how well the model performed. Higher accuracy indicates that the model made more correct predictions overall.

Formula:
Accuracy= (True Positive + True Negative)/ (True Positive + True Negative + False Positive + False Negative)
- **Precision:** Precision measures the proportion of true positives (correctly predicted healthy items) out of all the predicted positives. It answers the question, "Of all the items predicted as healthy, how many were actually healthy?" Precision is important when the cost of false positives (predicting unhealthy items as healthy) is high.

Formula:
Precision= True Positive/ (True Positive + False Positive)
- **Recall:** Recall: Recall, also known as sensitivity or true positive rate, measures the proportion of actual positives (healthy items) that were correctly predicted. It answers the question, "Of all the actual healthy items, how many were correctly identified as healthy?" Recall is critical when false negatives (predicting healthy items as unhealthy) are costly.

Formula:
Recall= True Positive / (True Positive + False Negative) 
- **F1 Score:**  The F1 score is the harmonic mean of precision and recall. It provides a balance between precision and recall and is useful when you need a single metric to compare models, especially when there is an imbalance between the classes. A higher F1 score indicates a better balance between precision and recall.

Formula:
F1 Score= 2 x (Precision x Recall) / (Precision + Recall)


In our project, the classification models (Logistic Regression and Decision Tree Classifier) were evaluated using these metrics to determine their effectiveness in classifying food items as healthy or unhealthy. The confusion matrix was visualized to understand the number of correct and incorrect predictions, and the other metrics provided a detailed view of each model’s performance, helping us compare their strengths and weaknesses.

---

## Hyperparameter Tuning
### 4.1 Tuning Methods
- Hyperparameter tuning is the process of finding the optimal set of hyperparameters for a machine learning model to maximize its performance. These hyperparameters control the learning process and directly impact the model’s ability to generalize well to unseen data.
Without proper hyperparameter tuning, models might underfit or overfit the dataset.
To improve model performance, Grid Search Cross-Validation (GridSearchCV) was used for hyperparameter tuning of both the Logistic Regression and Decision Tree Classifier models. Grid Search systematically tests different combinations of hyperparameters and selects the best configuration based on cross-validation performance.

i)	Logistic Regression:

-	Tuned Parameters:
-	C: [0.01, 0.1, 1, 10, 100]
-	penalty: ['l2']
-	solver: ['liblinear']
-	max_iter: [100]
-	Other Settings: class_weight='balanced'
-	Tuning Method: GridSearchCV with 3-fold cross-validation and accuracy as the scoring metric

ii)	Decision Tree Classifier:

-	Tuned Parameters:
-	criterion: ['gini', 'entropy']
-	max_depth: [None, 10, 20, 30]
-	min_samples_split: [2, 5, 10]
-	Tuning Method: GridSearchCV with 3-fold cross-validation and accuracy as the scoring metric
-	Preprocessing: All categorical features were encoded using Label Encoding


  
### 4.2 Model Performance Comparison
- **Before and After Tuning**: Compare the model performance before and after tuning.
- **Best Parameters**: Present the best parameters obtained from the tuning process.

---

## Final Comparison and Conclusion
### 5.1 Model Comparison 
- **Which Model Performs Best?**: Compare the performance of the models and justify which one is the best for the dataset.
  
### 5.2 Key Insights
- **Summary**: Provide insights gained from the entire workflow, including preprocessing, EDA, model training, and hyperparameter tuning.

### 5.3 Final Recommendation
- **Model Selection**: Provide a final recommendation on which model should be selected based on the performance metrics.

---
### Contribution:
1. Suhana Islam:
2. Nafis Anzum:
3. Tasfia: I worked on cleaning and preparing the data, including fixing missing values and making sure everything was ready for analysis. I also created scatter plots to help show how different variables were related. I also tried to fix overfitting, but didn’t get the results I was hoping for. Even though I faced some challenges, I kept working on it and trying to solve the problem, asked for feedback from my team, and made sure everything was done on time.