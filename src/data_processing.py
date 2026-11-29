
from pathlib import Path
import pandas as pd
import urllib.request

# Project directories
PROJECT_DIR = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_DIR / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

# IBM dataset
DATA_URL = (
    "https://raw.githubusercontent.com/IBM/"
    "telco-customer-churn-on-icp4d/master/"
    "data/Telco-Customer-Churn.csv"
)

FILE_PATH = RAW_DIR / "telco_customer_churn.csv"

# Download dataset
if not FILE_PATH.exists():
    print("Downloading IBM customer churn dataset...")

    urllib.request.urlretrieve(
        DATA_URL,
        FILE_PATH
    )

    print("Download completed!")

else:
    print("Dataset already exists.")

# Load dataset
df = pd.read_csv(FILE_PATH)

# Basic inspection
print("\nDataset Shape:")
print(df.shape)

print("\nFirst 5 Records:")
print(df.head())

print("\nColumn Names:")
print(df.columns.tolist())

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nChurn Distribution:")
print(df["Churn"].value_counts())

