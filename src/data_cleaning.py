
from pathlib import Path
import pandas as pd

# Project folders
PROJECT_DIR = Path(__file__).resolve().parents[1]
RAW_FILE = PROJECT_DIR / "data" / "raw" / "telco_customer_churn.csv"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
REPORT_DIR = PROJECT_DIR / "reports"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Load raw data
df = pd.read_csv(RAW_FILE)

print("Original shape:", df.shape)

# Remove duplicate customers
df = df.drop_duplicates(subset="customerID")

# Clean TotalCharges
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# Check missing values
print("\nMissing values before cleaning:")
print(df.isnull().sum())

# Fill missing TotalCharges using MonthlyCharges * tenure
missing_total = df["TotalCharges"].isnull()

df.loc[missing_total, "TotalCharges"] = (
    df.loc[missing_total, "MonthlyCharges"]
    * df.loc[missing_total, "tenure"]
)

# Remove extra spaces from text columns
text_columns = df.select_dtypes(include="object").columns

for col in text_columns:
    df[col] = df[col].str.strip()

# Save cleaned dataset
output_file = PROCESSED_DIR / "telco_customer_churn_cleaned.csv"
df.to_csv(output_file, index=False)

# Create data quality report
report = pd.DataFrame({
    "Column": df.columns,
    "Data_Type": df.dtypes.astype(str).values,
    "Missing_Values": df.isnull().sum().values
})

report.to_csv(
    REPORT_DIR / "data_quality_report.csv",
    index=False
)

print("\nCleaned shape:", df.shape)
print("\nMissing values after cleaning:")
print(df.isnull().sum())
print("\nCleaned dataset saved at:", output_file)
print("Data quality report saved!")
