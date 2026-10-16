# Customer Churn Prediction

## Overview
A machine learning project that predicts whether a telecommunications customer is likely to churn using customer account and service information.

## Objectives
- Prepare customer data for machine learning.
- Build reusable preprocessing pipelines using scikit-learn.
- Train and compare Logistic Regression and Random Forest classifiers.
- Evaluate performance using accuracy, precision, recall, F1-score, and confusion matrices.

## Models
**Logistic Regression:** A classification baseline that uses scaled numerical features and encoded categorical features.

**Random Forest:** An ensemble classifier that combines multiple decision trees.

## Workflow
1. Load and clean the dataset.
2. Separate input features and the churn target.
3. Split the data into training and testing sets.
4. Impute missing values, scale numerical features where appropriate, and encode categorical features inside pipelines.
5. Train both classifiers.
6. Compare their evaluation metrics.

## Technologies
- Python
- Pandas
- scikit-learn
- Matplotlib

## How to Run
1. Install Python.
2. Install dependencies with `pip install -r requirements.txt`.
3. Place the dataset in the project folder and update the filename in `model.py` if needed.
4. Run `python model.py`.

## Results
Model performance will be documented here after running the current pipeline. Results may differ from earlier experiments because preprocessing is now fitted within each training pipeline.

## Future Improvements
- Cross-validation and hyperparameter tuning.
- Improve churn recall while monitoring false positives.
- Save and reload the trained model.
- Develop a simple interface for predictions.

## Dataset
Add the original dataset source and its license or usage terms here.
