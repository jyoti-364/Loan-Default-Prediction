# 💰 Loan Default Prediction using XGBoost

A Machine Learning web application that predicts whether a customer is likely to default on a loan based on their financial information. The application is built using **XGBoost** for prediction and **Streamlit** for an interactive user interface.


#Project Overview

Loan default prediction is an important problem in the banking and financial sector. This project uses customer financial information to predict the probability of loan default, helping financial institutions identify high-risk customers before approving loans.

The project includes:

- Data preprocessing and cleaning
- Exploratory Data Analysis (EDA)
- Handling missing values
- Model training and evaluation
- Feature importance analysis
- SHAP model interpretation
- Interactive Streamlit web application



## 🚀 Features

- Predicts loan default risk
- Displays probability of default
- Interactive user-friendly interface
- Real-time prediction using XGBoost
- Confidence indicator
- Feature importance analysis
- SHAP Explainability



# Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Streamlit
- Matplotlib
- Seaborn
- SHAP
- Joblib



## Dataset

Dataset: Give Me Some Credit

The dataset contains customer financial information such as:

- Age
- Monthly Income
- Debt Ratio
- Credit Utilization
- Number of Credit Lines
- Number of Dependents
- Late Payment History
- Real Estate Loans

Target Variable:

- 0 → No Default
- 1 → Default


#Machine Learning Models

Two models were trained and compared:

| Model | Accuracy | ROC-AUC |
|--------|---------:|--------:|
| Random Forest | 89.29% | 82.25% |
| XGBoost | 87.43% | 83.09% |

Selected Model: XGBoost

Although Random Forest achieved slightly higher accuracy, XGBoost produced a better ROC-AUC score, making it more effective at distinguishing between defaulters and non-defaulters.


# Model Evaluation

Evaluation metrics used:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC

Additional analysis:

- Confusion Matrix
- Feature Importance
- SHAP Explainability


# Streamlit Application

The web application allows users to:

- Enter customer information
- Predict loan default risk
- View probability of default
- Display confidence level




#Author

Jyoti Mili
