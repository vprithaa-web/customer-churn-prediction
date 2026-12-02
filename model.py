
# Customer Churn Prediction
# Logistic Regression vs Random Forest

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay


# 1. Load dataset
DATA_PATH = "Telco_customer_churn (Autosaved).csv.csv"

df = pd.read_csv(DATA_PATH)

print("Original dataset shape:", df.shape)


# 2. Clean Total Charges
df["Total Charges"] = pd.to_numeric(
    df["Total Charges"],
    errors="coerce"
)

# Remove the 11 rows with missing Total Charges
df = df.dropna(subset=["Total Charges"]).copy()

print("Dataset shape after cleaning:", df.shape)


# 3. Separate target and features
target = "Churn Value"

drop_columns = [
    "CustomerID",
    "Count",
    "Country",
    "State",
    "Latitude",
    "Longitude",
    "City",
    "Zip Code",
    "Lat Long",
    "Churn Label",
    "Churn Value",
    "Churn Score",
    "CLTV",
    "Churn Reason"
]

X = df.drop(columns=drop_columns)
y = df[target].astype(int)

print("Number of input features:", X.shape[1])
print("Target distribution:")
print(y.value_counts())


# 4. Split data BEFORE fitting preprocessing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining rows:", X_train.shape[0])
print("Testing rows:", X_test.shape[0])


# 5. Identify numerical and categorical columns
numeric_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "category", "string", "bool"]
).columns.tolist()

print("\nNumerical features:", numeric_features)
print("Categorical feature count:", len(categorical_features))


# 6. Create numerical preprocessing
# Logistic Regression: impute missing values and scale
numeric_transformer_lr = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Random Forest: impute missing values; scaling is not required
numeric_transformer_rf = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])


# 7. Create categorical preprocessing
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])


# 8. Create separate preprocessors
lr_preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer_lr, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

rf_preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer_rf, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])


# 9. Create model pipelines
lr_model = Pipeline(steps=[
    ("preprocessor", lr_preprocessor),
    ("classifier", LogisticRegression(max_iter=2000))
])

rf_model = Pipeline(steps=[
    ("preprocessor", rf_preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ))
])


# 10. Train both models
print("\nTraining Logistic Regression...")
lr_model.fit(X_train, y_train)
print("Logistic Regression training completed!")

print("\nTraining Random Forest...")
rf_model.fit(X_train, y_train)
print("Random Forest training completed!")


# 11. Make predictions
lr_pred = lr_model.predict(X_test)
rf_pred = rf_model.predict(X_test)


# 12. Compare both models
models = {
    "Logistic Regression": lr_pred,
    "Random Forest": rf_pred
}

results = []

for name, predictions in models.items():
    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Churn Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Churn Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "Churn F1-score": f1_score(
            y_test, predictions, zero_division=0
        )
    })

results_df = pd.DataFrame(results)

print("\n========== MODEL COMPARISON ==========")
print(results_df.round(3).to_string(index=False))


# 13. Detailed evaluation
for name, predictions in models.items():
    print(f"\n{'=' * 50}")
    print(f"MODEL: {name}")
    print("=" * 50)

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        target_names=["No Churn", "Churn"],
        zero_division=0
    ))


# 14. Plot confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    lr_pred,
    display_labels=["No Churn", "Churn"],
    ax=axes[0],
    colorbar=False
)
axes[0].set_title("Logistic Regression")

ConfusionMatrixDisplay.from_predictions(
    y_test,
    rf_pred,
    display_labels=["No Churn", "Churn"],
    ax=axes[1],
    colorbar=False
)
axes[1].set_title("Random Forest")

plt.tight_layout()
plt.show()

print("\nCustomer Churn project completed successfully!")

# Save the trained model for the website
joblib.dump(rf_model, "churn_model.pkl")

print("Trained model saved successfully!")


