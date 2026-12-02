
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# --------------------------------------------------
# 1. LOAD DATASET
# --------------------------------------------------

DATA_PATH = "Telco_customer_churn (Autosaved).csv.csv"

df = pd.read_csv(DATA_PATH)

print("Original dataset shape:", df.shape)

# Convert Total Charges into numeric format
df["Total Charges"] = pd.to_numeric(
    df["Total Charges"],
    errors="coerce"
)

# Remove rows with missing target or Total Charges
df = df.dropna(subset=["Total Charges", "Churn Value"])

# Convert target into integer
df["Churn Value"] = df["Churn Value"].astype(int)

print("Cleaned dataset shape:", df.shape)


# --------------------------------------------------
# 2. SELECT ORIGINAL 19 FEATURES
# --------------------------------------------------

features = [
    "Gender",
    "Senior Citizen",
    "Partner",
    "Dependents",
    "Tenure Months",
    "Phone Service",
    "Multiple Lines",
    "Internet Service",
    "Online Security",
    "Online Backup",
    "Device Protection",
    "Tech Support",
    "Streaming TV",
    "Streaming Movies",
    "Contract",
    "Paperless Billing",
    "Payment Method",
    "Monthly Charges",
    "Total Charges"
]

target = "Churn Value"

X = df[features].copy()
y = df[target].copy()

print("\nNumber of original features:", len(features))
print("X shape:", X.shape)
print("y shape:", y.shape)


# --------------------------------------------------
# 3. IDENTIFY NUMERICAL AND CATEGORICAL FEATURES
# --------------------------------------------------
numeric_features = [
    "Tenure Months",
    "Monthly Charges",
    "Total Charges"
]

categorical_features = [
    "Gender",
    "Senior Citizen",
    "Partner",
    "Dependents"
    # Remaining categorical columns
]


# --------------------------------------------------
# 4. CREATE PREPROCESSING PIPELINE
# --------------------------------------------------

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])


# --------------------------------------------------
# 5. SPLIT DATA
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Keep the final test set untouched.
# Create a separate validation split for feature ranking.

X_fit, X_val, y_fit, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.25,
    random_state=42,
    stratify=y_train
)

print("\nTraining shape:", X_train.shape)
print("Testing shape:", X_test.shape)


# --------------------------------------------------
# 6. TRAIN BASELINE MODEL FOR FEATURE RANKING
# --------------------------------------------------

ranking_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ))
])

ranking_model.fit(X_fit, y_fit)

print("\nBaseline model trained for feature ranking.")


# --------------------------------------------------
# 7. CALCULATE PERMUTATION FEATURE IMPORTANCE
# --------------------------------------------------

importance_result = permutation_importance(
    ranking_model,
    X_val,
    y_val,
    scoring="recall",
    n_repeats=10,
    random_state=42,
    n_jobs=-1
)

importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": importance_result.importances_mean
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
).reset_index(drop=True)

print("\nFEATURE IMPORTANCE RANKING")
print(importance_df.to_string(index=False))

# Save feature importance report
importance_df.to_csv(
    "feature_importance.csv",
    index=False
)


# --------------------------------------------------
# 8. DEFINE FOUR FEATURE SUBSETS
# --------------------------------------------------

feature_counts = [19, 15, 12, 10]

selected_feature_sets = {}

for count in feature_counts:

    selected_features = importance_df["Feature"].head(count).tolist()

    selected_feature_sets[count] = selected_features

    print(f"\nTop {count} features:")
    print(selected_features)


# --------------------------------------------------
# 9. TRAIN AND EVALUATE FOUR MODELS
# --------------------------------------------------

results = []

trained_models = {}

for count, selected_features in selected_feature_sets.items():

    print("\n" + "=" * 55)
    print(f"MODEL WITH {count} FEATURES")
    print("=" * 55)

    # Select the required columns
    X_train_selected = X_train[selected_features]
    X_test_selected = X_test[selected_features]

    # Identify numeric and categorical columns
    selected_numeric = [
        col for col in selected_features
        if col in numeric_features
    ]

    selected_categorical = [
        col for col in selected_features
        if col in categorical_features
    ]

    # Create preprocessing for this feature subset
    model_preprocessor = ColumnTransformer(transformers=[
        (
            "num",
            numeric_transformer,
            selected_numeric
        ),
        (
            "cat",
            categorical_transformer,
            selected_categorical
        )
    ])

    # Create Random Forest pipeline
    model = Pipeline(steps=[
        ("preprocessor", model_preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        ))
    ])

    # Train model
    model.fit(X_train_selected, y_train)

    # Predict classes
    predictions = model.predict(X_test_selected)

    # Predict probabilities
    probabilities = model.predict_proba(X_test_selected)

    churn_index = list(model.classes_).index(1)
    churn_probabilities = probabilities[:, churn_index]

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    auc = roc_auc_score(
        y_test,
        churn_probabilities
    )

    # Store results
    results.append({
        "Features": count,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": auc
    })

    trained_models[count] = model

    # Display results
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"ROC-AUC:   {auc:.4f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions, labels=[0, 1]))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))


# --------------------------------------------------
# 10. COMPARE ALL FOUR MODELS
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\n" + "=" * 65)
print("FINAL MODEL COMPARISON")
print("=" * 65)

print(results_df.to_string(index=False))

# Save comparison report
results_df.to_csv(
    "model_comparison.csv",
    index=False
)


# --------------------------------------------------
# 11. DISPLAY THE BEST RECALL MODEL
# --------------------------------------------------

best_model_row = results_df.loc[
    results_df["Recall"].idxmax()
]

best_feature_count = int(best_model_row["Features"])

print("\nBEST MODEL BASED ON RECALL")
print(best_model_row.to_string())

print("\nSelected features:")
print(selected_feature_sets[best_feature_count])

print("\nExperiment completed successfully!")

print("\nGenerated files:")
print("1. feature_importance.csv")
print("2. model_comparison.csv")
