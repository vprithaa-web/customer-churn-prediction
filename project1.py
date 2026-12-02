import pandas as pd

df = pd.read_csv("Telco_customer_churn (Autosaved).csv.csv")

df.head()
# 1. Unique values
df.nunique()
# 2. Constant columns
for col in df.columns:
    if df[col].nunique() == 1:
        print(col, df[col].unique())
# 3. Data types
df.dtypes
# 4. Missing values
df.isnull().sum()[df.isnull().sum() > 0]
# 5. Duplicate rows
df.duplicated().sum()
print(df.head())
print(df.shape)
print(df.dtypes)
print(df.isnull().sum()[df.isnull().sum() > 0])
print(df.duplicated().sum())
print(df["Churn Label"].value_counts())
print(df["Contract"].value_counts())
print(df["Internet Service"].value_counts())
print(df["Payment Method"].value_counts())
pd.set_option('display.max_columns', None)
print(df.describe())
print(df.columns.tolist())
print(df["Churn Label"].value_counts())
print(df["Churn Value"].value_counts())
