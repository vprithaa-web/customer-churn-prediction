import pandas as pd

df = pd.read_csv("Telco_customer_churn (Autosaved).csv.csv")

drop_columns = [
    "CustomerID",
    "Churn Label",
    "Churn Value",
    "Churn Score",
    "CLTV",
    "Churn Reason"
]

X = df.drop(columns=drop_columns)
y = df["Churn Value"]

print("X shape:", X.shape)
print("y shape:", y.shape)
print(X.columns.tolist())
unnecessary_columns = [
    "Count",
    "Country",
    "State",
    "Lat Long"
]

X = X.drop(columns=unnecessary_columns)

print("New X shape:", X.shape)
print(X.columns.tolist())
numerical_columns = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_columns = X.select_dtypes(include=["object"]).columns.tolist()

print("Numerical Columns:")
print(numerical_columns)

print("\nCategorical Columns:")
print(categorical_columns)

print(X[numerical_columns].dtypes)

print("\nCategorical Columns:")
for column in categorical_columns:
    print(f"\n{column}:")
    print(X[column].unique())

for column in categorical_columns:
    print(column, ":", X[column].nunique())

# Remove high-cardinality identifier/location columns
X = X.drop(columns=["City", "Zip Code"])

# Convert Total Charges from text to numerical
X["Total Charges"] = pd.to_numeric(X["Total Charges"], errors="coerce")

# Check the data type and missing values
print(X["Total Charges"].dtype)
print("Missing values in Total Charges:", X["Total Charges"].isnull().sum())

print("New X shape:", X.shape)

df = df.dropna(subset=["Total Charges"])

print("New shape:", df.shape)
print("Missing values in Total Charges:", df["Total Charges"].isnull().sum())

print("X shape:", X.shape)
print("y shape:", y.shape)