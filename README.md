
# AI-Powered Customer Churn Intelligence System

An end-to-end machine learning project that predicts customer churn, identifies high-risk customers, explains model predictions, and generates AI-powered customer retention recommendations.

## Project Overview

Customer churn is a major challenge for subscription-based businesses. This project uses machine learning and AI to help businesses identify customers who may leave and understand possible retention strategies.

## Key Features

- Customer churn prediction using Machine Learning
- Exploratory Data Analysis (EDA)
- Customer segmentation and feature engineering
- Model evaluation and comparison
- SHAP-based model explainability
- FastAPI prediction backend
- Interactive Streamlit dashboard
- Local AI retention recommendations using Ollama
- SQL-based customer churn analysis

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn |
| Explainable AI | SHAP |
| Database | MySQL |
| Backend | FastAPI |
| Frontend | Streamlit |
| Local LLM | Ollama (Llama 3.2 3B) |
| BI | Power BI |
| Version Control | Git, GitHub |

## Project Architecture

1. IBM Telco Customer Churn dataset
2. Data cleaning and preprocessing
3. Exploratory Data Analysis
4. Feature engineering
5. Machine learning model training
6. Model explainability using SHAP
7. FastAPI prediction service
8. Streamlit interactive dashboard
9. Ollama-powered retention recommendations

## Project Structure

```text
AI-Customer-Churn-Intelligence/
├── api/
├── app/
├── data/
│   ├── raw/
│   ├── processed/
│   └── synthetic/
├── models/
├── notebooks/
├── powerbi/
├── reports/
├── sql/
├── src/
├── .gitignore
├── requirements.txt
└── README.md
```

## Dataset

Source: IBM Telco Customer Churn Dataset

The dataset contains customer demographics, subscribed services, contract details, billing information, and churn status.

Original dataset:
https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv

Note: Missing TotalCharges values were filled using MonthlyCharges multiplied by tenure as a project-level estimate, not verified historical billing data.

## Installation and Setup

### 1. Clone Repository

```bash
git clone https://github.com/Kunal4245/AI-Customer-Churn-Intelligence.git
cd AI-Customer-Churn-Intelligence
```

### 2. Create Virtual Environment

```bash
python -m venv .venv
```

Activate on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Start Ollama

Install Ollama and download the model:

```bash
ollama pull llama3.2:3b
```

Make sure the Ollama service is running.

### 5. Start FastAPI Backend

```bash
python -m uvicorn api.main:app --reload
```

API documentation:

http://127.0.0.1:8000/docs

### 6. Start Streamlit Application

Open another terminal and run:

```bash
python -m streamlit run app/streamlit_app.py
```

## Machine Learning

The project compares classification models and evaluates them using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

SHAP is used to explain feature contributions to model predictions.

## AI-Powered Retention Recommendations

Ollama with Llama 3.2 3B generates customer retention suggestions locally.

No OpenAI API key or paid LLM API is required for this local recommendation workflow.

## Important Notes

- Model risk categories use demonstration thresholds and should not be treated as calibrated business risk levels.
- Predictions are estimates, not guarantees of customer behavior.
- AI-generated retention recommendations should be reviewed before business use.
- Power BI dashboard development is planned; the `.pbix` file will be added when completed.

## Author

**Kunal Danawale**

GitHub: https://github.com/Kunal4245

## License

This project is intended for educational and portfolio purposes.
