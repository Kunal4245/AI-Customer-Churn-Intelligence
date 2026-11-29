
from pathlib import Path
import pandas as pd
from sqlalchemy import create_engine
from urllib.parse import quote_plus

PROJECT_DIR = Path(__file__).resolve().parents[1]

CSV_FILE = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "telco_customer_churn_cleaned.csv"
)

# Apne MySQL credentials yahan enter karo
DB_USER = "root"
DB_PASSWORD = quote_plus("password")
DB_HOST = "localhost"
DB_PORT = "3306"
DB_NAME = "churn_intelligence"

# MySQL connection
connection_string = (
    f"mysql+pymysql://{DB_USER}:{DB_PASSWORD}"
    f"@{DB_HOST}:{DB_PORT}/{DB_NAME}"
)

engine = create_engine(connection_string)

# Read cleaned CSV
df = pd.read_csv(CSV_FILE)

# Import data into existing customers table
df.to_sql(
    name="customers",
    con=engine,
    if_exists="append",
    index=False,
    chunksize=500
)

print("Customer data imported successfully!")

# Verify imported records
with engine.connect() as connection:
    result = connection.exec_driver_sql(
        "SELECT COUNT(*) FROM customers"
    )
    print("Total customers in MySQL:", result.scalar())

engine.dispose()
