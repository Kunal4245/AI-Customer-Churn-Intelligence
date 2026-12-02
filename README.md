
# AI-Powered Customer Churn Intelligence System

An end-to-end Machine Learning project that predicts customer churn and generates AI-powered customer retention recommendations.

## Project Overview

This project analyzes telecom customer data, predicts customer churn using Machine Learning, and provides personalized retention strategies using a Large Language Model (Ollama).

## Dashboard Screenshots

### Dashboard View 1
![Dashboard 1](screenshots/dashboard_01.png)

### Dashboard View 2
![Dashboard 2](screenshots/dashboard_02.png)

### Dashboard View 3
![Dashboard 3](screenshots/dashboard_03.png)

### Dashboard View 4
![Dashboard 4](screenshots/dashboard_04.png)

### Dashboard View 5
![Dashboard 5](screenshots/dashboard_05.png)

### Dashboard View 6
![Dashboard 6](screenshots/dashboard_06.png)

## Technologies Used

- Python
- Pandas, NumPy
- Scikit-learn
- MySQL
- FastAPI
- Streamlit
- Ollama (Llama 3.2)
- SHAP
- Matplotlib, Seaborn

## Project Features

- Customer data cleaning and preprocessing
- Exploratory Data Analysis (EDA)
- SQL-based business analysis
- Customer churn prediction using Machine Learning
- Model explainability using SHAP
- REST API using FastAPI
- Interactive Streamlit dashboard
- AI-powered customer retention recommendations using Ollama

## Dataset

IBM Telco Customer Churn Dataset

- Total Customers: 7,043
- Churned Customers: 1,869
- Retained Customers: 5,174
- Churn Rate: 26.54%

Note: Missing TotalCharges values were estimated using MonthlyCharges multiplied by tenure.

## How to Run the Project

### 1. Clone Repository

```bash
git clone https://github.com/Kunal4245/AI-Customer-Churn-Intelligence.git
cd AI-Customer-Churn-Intelligence
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Start FastAPI

```bash
python -m uvicorn api.main:app --reload
```

### 4. Start Streamlit

Open another terminal:

```bash
python -m streamlit run app/streamlit_app.py
```

### 5. Open Dashboard

http://localhost:8501

Note: Ollama must be installed and running locally for AI recommendations.

## Author

Kunal

GitHub: https://github.com/Kunal4245/AI-Customer-Churn-Intelligence
