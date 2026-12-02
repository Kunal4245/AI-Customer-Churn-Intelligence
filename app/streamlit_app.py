import streamlit as st
import requests
import pandas as pd
import plotly.express as px
from pathlib import Path

# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="AI Customer Churn Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================================
# 2. PATHS AND DATA
# =========================================================
PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = PROJECT_DIR / "data" / "processed" / "telco_customer_churn_cleaned.csv"
REPORT_DIR = PROJECT_DIR / "reports"
SHAP_IMPORTANCE_FILE = REPORT_DIR / "shap_feature_importance.csv"
SHAP_INDIVIDUAL_FILE = REPORT_DIR / "individual_customer_explanation.csv"

if not DATA_FILE.exists():
    st.error(f"Dataset file not found: {DATA_FILE}")
    st.stop()

df = pd.read_csv(DATA_FILE)

required_columns = {
    "customerID", "Churn", "Contract", "PaymentMethod", "tenure",
    "MonthlyCharges", "TotalCharges", "gender", "SeniorCitizen",
    "InternetService",
}
missing_columns = required_columns.difference(df.columns)
if missing_columns:
    st.error(f"Dataset is missing required columns: {', '.join(sorted(missing_columns))}")
    st.stop()

df["Churn"] = df["Churn"].astype(str).str.strip()
df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce")
df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

# =========================================================
# 3. LOCAL AI CONFIGURATION
# =========================================================
OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "llama3.2:3b"


def generate_ai_recommendations(customer_data, churn_status, churn_score, risk_category):
    prompt = f"""
You are an expert telecom customer retention analyst.

Customer information:
- Gender: {customer_data['gender']}
- Senior Citizen: {customer_data['SeniorCitizen']}
- Tenure: {customer_data['tenure']} months
- Contract: {customer_data['Contract']}
- Internet Service: {customer_data['InternetService']}
- Monthly Charges: ${customer_data['MonthlyCharges']}
- Total Charges: ${customer_data['TotalCharges']}
- Number of Services: {customer_data['ServicesCount']}
- Tech Support: {customer_data['TechSupport']}
- Online Security: {customer_data['OnlineSecurity']}
- Payment Method: {customer_data['PaymentMethod']}

Model output:
- Predicted Status: {churn_status}
- Estimated Churn Score: {churn_score}%
- Demonstration Risk Category: {risk_category}

Provide exactly four specific, actionable retention recommendations.
Personalize them using only the information above. Do not invent complaints,
do not claim churn is certain, and briefly explain why each action may help.
Use clear professional business English. Return a heading and numbered list.
"""
    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {
                "role": "system",
                "content": "You are a professional telecom customer retention analyst.",
            },
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "options": {"temperature": 0.3},
    }
    response = requests.post(OLLAMA_URL, json=payload, timeout=120)
    response.raise_for_status()
    result = response.json()
    return result["message"]["content"]


# =========================================================
# 4. DARK THEME STYLING
# =========================================================
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #08111f 0%, #101d32 55%, #0b1525 100%);
        color: #edf4ff;
    }
    [data-testid="stHeader"] { background: rgba(8, 17, 31, 0.85); }
    [data-testid="stSidebar"] {
        background-color: #0b1728;
        border-right: 1px solid #243650;
    }
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 2.5rem;
        max-width: 1500px;
    }
    h1, h2, h3 { color: #f4f8ff !important; }
    p, label, .stMarkdown, [data-testid="stCaptionContainer"] {
        color: #c6d4e7;
    }
    div[data-testid="stMetric"] {
        background: #14243a;
        border: 1px solid #2a4261;
        padding: 18px 20px;
        border-radius: 14px;
        box-shadow: 0 5px 18px rgba(0,0,0,0.18);
    }
    div[data-testid="stMetricLabel"] { color: #a9bfd9; }
    div[data-testid="stMetricValue"] { color: #ffffff; }
    div.stButton > button, div.stFormSubmitButton > button {
        background: #2563eb;
        color: white;
        border: 0;
        border-radius: 9px;
        font-weight: 650;
        min-height: 2.7rem;
    }
    div.stButton > button:hover, div.stFormSubmitButton > button:hover {
        background: #1d4ed8;
        color: white;
        border: 0;
    }
    [data-testid="stDataFrame"] {
        border: 1px solid #2a4261;
        border-radius: 10px;
    }
    hr { border-color: #2a4261; }
    </style>
    """,
    unsafe_allow_html=True,
)

PLOT_LAYOUT = {
    "paper_bgcolor": "rgba(0,0,0,0)",
    "plot_bgcolor": "rgba(0,0,0,0)",
    "font": {"color": "#e7eef9"},
    "title": {"font": {"color": "#f4f8ff", "size": 17}},
    "legend": {"font": {"color": "#dbe7f5"}},
    "margin": {"l": 25, "r": 25, "t": 65, "b": 35},
}

# =========================================================
# 5. HEADER
# =========================================================
st.title("📊 AI Customer Churn Intelligence")
st.markdown("**Predict. Understand. Retain.**")
st.caption("An AI-powered customer analytics and churn prediction platform.")
st.divider()

# =========================================================
# 6. SIDEBAR FILTERS
# =========================================================
st.sidebar.title("🎛️ Dashboard Filters")
st.sidebar.caption("Filters apply to the business analytics below.")

contract_options = sorted(df["Contract"].dropna().unique().tolist())
payment_options = sorted(df["PaymentMethod"].dropna().unique().tolist())
internet_options = sorted(df["InternetService"].dropna().unique().tolist())

selected_contracts = st.sidebar.multiselect(
    "Contract Type", contract_options, default=contract_options
)
selected_payments = st.sidebar.multiselect(
    "Payment Method", payment_options, default=payment_options
)
selected_internet = st.sidebar.multiselect(
    "Internet Service", internet_options, default=internet_options
)
selected_churn = st.sidebar.multiselect(
    "Customer Status", ["No", "Yes"], default=["No", "Yes"]
)

filtered_df = df[
    df["Contract"].isin(selected_contracts)
    & df["PaymentMethod"].isin(selected_payments)
    & df["InternetService"].isin(selected_internet)
    & df["Churn"].isin(selected_churn)
].copy()

if filtered_df.empty:
    st.warning("No customers match the selected filters. Please change the filters.")
    st.stop()

# =========================================================
# 7. BUSINESS OVERVIEW
# =========================================================
total_customers = len(filtered_df)
churned_customers = int(filtered_df["Churn"].eq("Yes").sum())
retained_customers = int(filtered_df["Churn"].eq("No").sum())
churn_rate = (churned_customers / total_customers * 100) if total_customers else 0

st.subheader("📌 Business Overview")
kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric("Total Customers", f"{total_customers:,}")
kpi2.metric("Churned Customers", f"{churned_customers:,}")
kpi3.metric("Retained Customers", f"{retained_customers:,}")
kpi4.metric("Churn Rate", f"{churn_rate:.2f}%")
st.caption("KPI values update when you change the sidebar filters.")

# =========================================================
# 8. CUSTOMER CHURN ANALYTICS
# =========================================================
st.divider()
st.subheader("📈 Customer Churn Analytics")

churn_data = pd.DataFrame(
    {
        "Customer Status": ["Retained", "Churned"],
        "Customers": [retained_customers, churned_customers],
    }
)

contract_churn_counts = (
    filtered_df.groupby(["Contract", "Churn"], observed=False)
    .size()
    .reset_index(name="Customers")
)
payment_churn_counts = (
    filtered_df.groupby(["PaymentMethod", "Churn"], observed=False)
    .size()
    .reset_index(name="Customers")
)

chart1, chart2 = st.columns(2)
with chart1:
    fig = px.pie(
        churn_data,
        names="Customer Status",
        values="Customers",
        title="Customer Churn Distribution",
        hole=0.55,
        color="Customer Status",
        color_discrete_map={"Retained": "#22c55e", "Churned": "#ef4444"},
    )
    fig.update_traces(textposition="inside", textinfo="label+percent")
    fig.update_layout(**PLOT_LAYOUT)
    st.plotly_chart(fig, use_container_width=True)

with chart2:
    fig = px.bar(
        contract_churn_counts,
        x="Contract",
        y="Customers",
        color="Churn",
        barmode="group",
        text="Customers",
        title="Customer Churn by Contract Type",
        color_discrete_map={"No": "#22c55e", "Yes": "#ef4444"},
        labels={"Contract": "Contract Type", "Customers": "Number of Customers", "Churn": "Churn"},
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(**PLOT_LAYOUT)
    st.plotly_chart(fig, use_container_width=True)

chart3, chart4 = st.columns(2)
with chart3:
    fig = px.bar(
        payment_churn_counts,
        x="Customers",
        y="PaymentMethod",
        color="Churn",
        barmode="group",
        orientation="h",
        title="Churn by Payment Method",
        color_discrete_map={"No": "#22c55e", "Yes": "#ef4444"},
        labels={"PaymentMethod": "Payment Method", "Customers": "Number of Customers", "Churn": "Churn"},
    )
    fig.update_layout(**PLOT_LAYOUT, yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig, use_container_width=True)

# Tenure group analysis
tenure_bins = [-1, 12, 24, 48, 72]
tenure_labels = ["0–12 months", "13–24 months", "25–48 months", "49–72 months"]
filtered_df["TenureGroup"] = pd.cut(
    filtered_df["tenure"], bins=tenure_bins, labels=tenure_labels
)
tenure_counts = (
    filtered_df.groupby(["TenureGroup", "Churn"], observed=False)
    .size()
    .reset_index(name="Customers")
)
with chart4:
    fig = px.bar(
        tenure_counts,
        x="TenureGroup",
        y="Customers",
        color="Churn",
        barmode="group",
        title="Customer Count by Tenure Group",
        color_discrete_map={"No": "#22c55e", "Yes": "#ef4444"},
        labels={"TenureGroup": "Customer Tenure", "Customers": "Number of Customers", "Churn": "Churn"},
    )
    fig.update_layout(**PLOT_LAYOUT)
    st.plotly_chart(fig, use_container_width=True)

# =========================================================
# 9. CHURN RATE ANALYSIS
# =========================================================
st.divider()
st.subheader("📉 Churn Rate Analysis")

contract_rate = (
    filtered_df.groupby("Contract", observed=False)
    .agg(
        Total_Customers=("Churn", "size"),
        Churned_Customers=("Churn", lambda x: x.eq("Yes").sum()),
    )
    .reset_index()
)
contract_rate["Churn_Rate"] = (
    contract_rate["Churned_Customers"]
    / contract_rate["Total_Customers"].replace(0, 1)
    * 100
)

fig = px.bar(
    contract_rate,
    x="Contract",
    y="Churn_Rate",
    text=contract_rate["Churn_Rate"].round(1),
    title="Churn Rate by Contract Type",
    labels={"Contract": "Contract Type", "Churn_Rate": "Churn Rate (%)"},
    color="Churn_Rate",
    color_continuous_scale=["#22c55e", "#f59e0b", "#ef4444"],
)
fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
fig.update_layout(**PLOT_LAYOUT, coloraxis_showscale=False, yaxis_title="Churn Rate (%)")
st.plotly_chart(fig, use_container_width=True)

# =========================================================
# 10. HISTORICAL CHURN SEGMENT
# =========================================================
st.divider()
st.subheader("🚨 Historical Churn Segment")

historical_segment = filtered_df[
    (filtered_df["Contract"] == "Month-to-month")
    & (filtered_df["tenure"] <= 12)
    & (filtered_df["Churn"] == "Yes")
].copy()

st.metric("Churned Customers: Month-to-month & Tenure ≤ 12 Months", f"{len(historical_segment):,}")
st.caption(
    "This is a historical customer segment based on the selected characteristics. "
    "These customers have already churned; this table is not a prediction of future churn."
)
if not historical_segment.empty:
    display_columns = [
        col for col in ["customerID", "Contract", "tenure", "MonthlyCharges", "Churn"]
        if col in historical_segment.columns
    ]
    st.dataframe(historical_segment[display_columns], use_container_width=True, hide_index=True)
else:
    st.info("No customers in this historical segment match the current filters.")

# =========================================================
# 11. SHAP MODEL EXPLAINABILITY
# =========================================================
st.divider()
st.header("🧠 Model Explainability (SHAP)")
st.caption("Explore which features influenced the saved model explanations.")

if SHAP_IMPORTANCE_FILE.exists():
    try:
        shap_importance = pd.read_csv(SHAP_IMPORTANCE_FILE)
        if {"Feature", "Importance"}.issubset(shap_importance.columns):
            shap_importance["Importance"] = pd.to_numeric(
                shap_importance["Importance"], errors="coerce"
            )
            shap_importance = (
                shap_importance.dropna(subset=["Importance"])
                .nlargest(10, "Importance")
                .sort_values("Importance", ascending=True)
            )
            if not shap_importance.empty:
                fig = px.bar(
                    shap_importance,
                    x="Importance",
                    y="Feature",
                    orientation="h",
                    title="Top 10 Global SHAP Features",
                    color="Importance",
                    color_continuous_scale="Blues",
                    labels={"Importance": "Mean Absolute SHAP Importance", "Feature": "Model Feature"},
                )
                fig.update_layout(**PLOT_LAYOUT, coloraxis_showscale=False)
                st.plotly_chart(fig, use_container_width=True)
                st.caption(
                    "Higher mean absolute SHAP importance indicates greater overall influence. "
                    "It does not indicate whether the feature increases or decreases churn."
                )
            else:
                st.warning("The global SHAP report contains no valid importance values.")
        else:
            st.warning("Global SHAP CSV must contain Feature and Importance columns.")
    except Exception as error:
        st.error(f"Could not load global SHAP report: {error}")
else:
    st.info("Global SHAP report not found. Check reports/shap_feature_importance.csv.")

if SHAP_INDIVIDUAL_FILE.exists():
    try:
        shap_individual = pd.read_csv(SHAP_INDIVIDUAL_FILE)
        if {"Feature", "SHAP_Value", "Impact"}.issubset(shap_individual.columns):
            shap_individual["SHAP_Value"] = pd.to_numeric(
                shap_individual["SHAP_Value"], errors="coerce"
            )
            shap_individual = shap_individual.dropna(subset=["SHAP_Value"])
            shap_individual["Absolute_SHAP"] = shap_individual["SHAP_Value"].abs()
            shap_individual = shap_individual.nlargest(10, "Absolute_SHAP")
            if not shap_individual.empty:
                st.info(
                    "This is a saved explanation for a previously analyzed example customer. "
                    "It is not recalculated for the current prediction form."
                )
                plot_data = shap_individual.sort_values("SHAP_Value", ascending=True)
                fig = px.bar(
                    plot_data,
                    x="SHAP_Value",
                    y="Feature",
                    orientation="h",
                    color="Impact",
                    title="Top 10 Individual SHAP Contributions",
                    color_discrete_map={
                        "Increases Churn Risk": "#ef4444",
                        "Decreases Churn Risk": "#22c55e",
                    },
                    labels={"SHAP_Value": "SHAP Value", "Feature": "Customer Feature"},
                )
                fig.add_vline(x=0, line_dash="dash", line_color="#94a3b8")
                fig.update_layout(**PLOT_LAYOUT)
                st.plotly_chart(fig, use_container_width=True)
                st.caption(
                    "Positive/negative direction depends on the saved explanation's "
                    "model output convention. Interpret alongside the model documentation."
                )
                with st.expander("View individual SHAP data"):
                    st.dataframe(
                        shap_individual[["Feature", "SHAP_Value", "Impact"]],
                        use_container_width=True,
                        hide_index=True,
                    )
            else:
                st.warning("The individual SHAP report contains no valid values.")
        else:
            st.warning("Individual SHAP CSV must contain Feature, SHAP_Value and Impact columns.")
    except Exception as error:
        st.error(f"Could not load individual SHAP report: {error}")
else:
    st.info("Individual SHAP report not found. Check reports/individual_customer_explanation.csv.")

# =========================================================
# 12. CUSTOMER CHURN PREDICTION FORM
# =========================================================
st.divider()
st.header("🤖 Individual Customer Churn Prediction")
st.caption("Enter a customer's details to request a prediction from the local FastAPI model.")

with st.form("customer_prediction_form"):
    left, right = st.columns(2)

    with left:
        st.subheader("Personal & Service Details")
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])
        tenure = st.number_input("Tenure (Months)", min_value=0, max_value=72, value=5)
        phone = st.selectbox("Phone Service", ["Yes", "No"])
        multiple = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
        internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
        backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
        protection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
        support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])

    with right:
        st.subheader("Subscription & Billing Details")
        tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
        movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )
        monthly = st.number_input("Monthly Charges ($)", min_value=0.0, value=55.5, step=0.5)
        total = st.number_input("Total Charges ($)", min_value=0.0, value=277.5, step=1.0)
        st.info("Engineered features are calculated automatically.")

    submitted = st.form_submit_button("🔍 Predict Customer Churn", use_container_width=True)

if submitted:
    tenure_group = (
        "0-12 Months" if tenure <= 12 else
        "13-24 Months" if tenure <= 24 else
        "25-48 Months" if tenure <= 48 else
        "49-72 Months"
    )
    service_values = [phone, multiple, security, backup, protection, support, tv, movies]
    services_count = sum(value == "Yes" for value in service_values)
    is_long_term = 1 if contract in ["One year", "Two year"] else 0
    average_spend = total / tenure if tenure > 0 else monthly

    payload = {
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": int(tenure),
        "PhoneService": phone,
        "MultipleLines": multiple,
        "InternetService": internet,
        "OnlineSecurity": security,
        "OnlineBackup": backup,
        "DeviceProtection": protection,
        "TechSupport": support,
        "StreamingTV": tv,
        "StreamingMovies": movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total,
        "TenureGroup": tenure_group,
        "ServicesCount": services_count,
        "IsLongTermContract": is_long_term,
        "AverageMonthlySpend": average_spend,
    }

    try:
        with st.spinner("Sending customer details to the churn prediction model..."):
            api_response = requests.post(
                "http://127.0.0.1:8000/predict",
                json=payload,
                timeout=30,
            )
        api_response.raise_for_status()
        result = api_response.json()

        churn_status = result["churn_status"]
        churn_score = float(result["churn_probability"])

        # These are illustrative score bands, not validated business cutoffs.
        if churn_score >= 70:
            risk_category = "High Risk"
        elif churn_score >= 40:
            risk_category = "Medium Risk"
        else:
            risk_category = "Low Risk"

        st.divider()
        st.subheader("📋 Prediction Results")
        result1, result2, result3 = st.columns(3)
        result1.metric("Model Prediction", churn_status)
        result2.metric("Estimated Churn Score", f"{churn_score:.2f}%")
        result3.metric("Illustrative Risk Band", risk_category)

        st.caption(
            "The score is the model's estimated output, not a guarantee of future behavior. "
            "Risk bands are demonstration thresholds and have not been established as validated business cutoffs."
        )

        st.subheader("🧠 AI-Powered Retention Recommendations")
        st.caption("Generated locally using Ollama and Llama 3.2; no paid OpenAI API is used.")
        try:
            with st.spinner("Ollama is preparing personalized recommendations..."):
                recommendations = generate_ai_recommendations(
                    customer_data=payload,
                    churn_status=churn_status,
                    churn_score=round(churn_score, 2),
                    risk_category=risk_category,
                )
            st.markdown(recommendations)
        except requests.exceptions.ConnectionError:
            st.warning("Could not connect to Ollama. Start the Ollama application and try again.")
            st.markdown(
                "1. Review the customer's current contract and service needs.\n"
                "2. Consider a loyalty benefit that fits the customer's tenure.\n"
                "3. Review monthly charges and available plan options.\n"
                "4. Maintain proactive communication with the customer."
            )
            st.caption("These fallback actions are general suggestions, not AI-generated.")
        except requests.exceptions.Timeout:
            st.warning("Ollama took too long to respond. Please try again.")
        except (requests.exceptions.RequestException, KeyError, ValueError, TypeError) as error:
            st.warning(f"AI recommendation error: {error}")
            st.info("Check that Ollama is running and that llama3.2:3b is installed.")

        with st.expander("View calculated customer features"):
            st.write("Tenure Group:", tenure_group)
            st.write("Services Count:", services_count)
            st.write("Long-Term Contract:", is_long_term)
            st.write("Average Monthly Spend:", round(average_spend, 2))

    except requests.exceptions.ConnectionError:
        st.error("Could not connect to FastAPI. Start the API in another terminal and try again.")
    except requests.exceptions.Timeout:
        st.error("FastAPI request timed out. Please try again.")
    except requests.exceptions.HTTPError as error:
        st.error(f"FastAPI returned an error: {error}")
        st.code(api_response.text if "api_response" in locals() else "")
    except (KeyError, ValueError, TypeError) as error:
        st.error(f"Unexpected prediction response: {error}")

# =========================================================
# 13. FOOTER
# =========================================================
st.divider()
st.caption(
    "AI Customer Churn Intelligence System | "
    "Python • Machine Learning • SHAP • FastAPI • Streamlit • Ollama"
)
