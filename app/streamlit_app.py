
import streamlit as st
import requests
import pandas as pd
import plotly.express as px

from pathlib import Path


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Customer Churn Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 2. PROJECT PATHS AND DATASET
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

DATA_FILE = (
    PROJECT_DIR / "data" / "processed"
    / "telco_customer_churn_cleaned.csv"
)

REPORT_DIR = PROJECT_DIR / "reports"

SHAP_IMPORTANCE_FILE = REPORT_DIR / "shap_feature_importance.csv"
SHAP_INDIVIDUAL_FILE = REPORT_DIR / "individual_customer_explanation.csv"

if not DATA_FILE.exists():
    st.error(f"Dataset file not found: {DATA_FILE}")
    st.stop()

df = pd.read_csv(DATA_FILE)


# ==========================================
# 3. LOCAL AI CONFIGURATION
# ==========================================

OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "llama3.2:3b"


def generate_ai_recommendations(customer_data, churn_status,
                                churn_probability, risk_category):

    prompt = f"""
You are an expert telecom customer retention analyst.

Analyze the following customer information and generate
personalized customer retention recommendations.

Customer Information:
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

Machine Learning Results:
- Predicted Status: {churn_status}
- Estimated Churn Score: {churn_probability}%
- Demonstration Risk Category: {risk_category}

Instructions:
1. Provide 4 specific and actionable retention recommendations.
2. Personalize recommendations using the customer's information.
3. Consider contract type, tenure, service usage and charges.
4. Avoid generic recommendations.
5. Do not invent customer complaints or facts.
6. Do not claim the customer will definitely churn.
7. Use simple professional business English.
8. Explain briefly why each recommendation is useful.

Return a heading followed by a numbered list.
"""

    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a professional telecom customer "
                    "retention and business analytics assistant."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        "stream": False,
        "options": {
            "temperature": 0.3
        }
    }

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=120
    )

    response.raise_for_status()

    result = response.json()

    return result["message"]["content"]


# ==========================================
# 4. BUSINESS METRICS
# ==========================================

total_customers = len(df)

churned_customers = (
    df["Churn"].astype(str).str.strip().eq("Yes").sum()
)

retained_customers = total_customers - churned_customers

churn_rate = (
    churned_customers / total_customers * 100
    if total_customers > 0 else 0
)


# ==========================================
# 5. CUSTOM DASHBOARD STYLING
# ==========================================

st.markdown("""
<style>
    .stApp {
        background-color: #f5f7fb;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    h1 {
        color: #172554;
        font-weight: 800;
    }

    h2, h3 {
        color: #1e3a8a;
    }

    div[data-testid="stMetric"] {
        background-color: white;
        padding: 18px;
        border-radius: 12px;
        border: 1px solid #e5e7eb;
        box-shadow: 0 2px 5px rgba(0,0,0,0.05);
    }

    div.stButton > button {
        background-color: #1d4ed8;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 10px 24px;
        font-weight: 600;
        width: 100%;
    }

    div.stButton > button:hover {
        background-color: #1e40af;
        color: white;
    }
</style>
""", unsafe_allow_html=True)


# ==========================================
# 6. DASHBOARD HEADER
# ==========================================

st.title("📊 AI Customer Churn Intelligence")

st.markdown("#### Predict. Understand. Retain.")

st.caption(
    "An AI-powered customer analytics and churn prediction platform."
)

st.divider()


# ==========================================
# 7. BUSINESS OVERVIEW
# ==========================================

st.subheader("📊 Business Overview")

kpi1, kpi2, kpi3, kpi4 = st.columns(4)

kpi1.metric("Total Customers", f"{total_customers:,}")
kpi2.metric("Churned Customers", f"{churned_customers:,}")
kpi3.metric("Retained Customers", f"{retained_customers:,}")
kpi4.metric("Overall Churn Rate", f"{churn_rate:.2f}%")


# ==========================================
# 8. CUSTOMER CHURN ANALYTICS
# ==========================================

st.divider()

st.subheader("📈 Customer Churn Analytics")

churn_data = pd.DataFrame({
    "Customer Status": ["Not Churn", "Churn"],
    "Customers": [retained_customers, churned_customers]
})

contract_data = (
    df.groupby("Contract")
    .size()
    .reset_index(name="Customers")
)

chart1, chart2 = st.columns(2)

with chart1:
    fig1 = px.pie(
        churn_data,
        names="Customer Status",
        values="Customers",
        title="Customer Churn Distribution",
        hole=0.45,
        color="Customer Status",
        color_discrete_map={
            "Not Churn": "#16A34A",
            "Churn": "#EF4444"
        }
    )

    st.plotly_chart(fig1, use_container_width=True)

with chart2:
    fig2 = px.bar(
        contract_data,
        x="Contract",
        y="Customers",
        title="Customers by Contract Type",
        color="Contract",
        text="Customers"
    )

    st.plotly_chart(fig2, use_container_width=True)


# ==========================================
# 9. CHURN RATE BY CONTRACT TYPE
# ==========================================

st.divider()

st.subheader("📉 Churn Rate by Contract Type")

contract_churn = (
    df.groupby("Contract")
    .agg(
        Total_Customers=("Churn", "count"),
        Churned_Customers=(
            "Churn",
            lambda x: (
                x.astype(str).str.strip() == "Yes"
            ).sum()
        )
    )
    .reset_index()
)

contract_churn["Churn_Rate"] = (
    contract_churn["Churned_Customers"]
    / contract_churn["Total_Customers"].replace(0, 1)
    * 100
)

fig3 = px.bar(
    contract_churn,
    x="Contract",
    y="Churn_Rate",
    title="Churn Rate by Contract Type",
    text=contract_churn["Churn_Rate"].round(2),
    labels={
        "Contract": "Contract Type",
        "Churn_Rate": "Churn Rate (%)"
    }
)

fig3.update_traces(
    texttemplate="%{text}%",
    textposition="outside"
)

fig3.update_layout(yaxis_title="Churn Rate (%)")

st.plotly_chart(fig3, use_container_width=True)

st.dataframe(contract_churn, use_container_width=True)


# ==========================================
# 10. CHURN ANALYSIS BY TENURE
# ==========================================

st.divider()

st.subheader("📊 Churn Analysis by Customer Tenure")

df["TenureGroup"] = pd.cut(
    df["tenure"],
    bins=[-1, 12, 24, 48, 72],
    labels=[
        "0-12 Months",
        "13-24 Months",
        "25-48 Months",
        "49-72 Months"
    ]
)

tenure_churn = (
    df.groupby("TenureGroup", observed=False)
    .agg(
        Total_Customers=("Churn", "count"),
        Churned_Customers=(
            "Churn",
            lambda x: (
                x.astype(str).str.strip() == "Yes"
            ).sum()
        )
    )
    .reset_index()
)

tenure_churn["Churn_Rate"] = (
    tenure_churn["Churned_Customers"]
    / tenure_churn["Total_Customers"].replace(0, 1)
    * 100
)

fig4 = px.bar(
    tenure_churn,
    x="TenureGroup",
    y="Churn_Rate",
    text=tenure_churn["Churn_Rate"].round(2),
    title="Churn Rate by Customer Tenure",
    labels={
        "TenureGroup": "Customer Tenure",
        "Churn_Rate": "Churn Rate (%)"
    }
)

fig4.update_traces(
    texttemplate="%{text}%",
    textposition="outside"
)

st.plotly_chart(fig4, use_container_width=True)


# ==========================================
# 11. HIGH-RISK CUSTOMER IDENTIFICATION
# ==========================================

st.divider()

st.subheader("🚨 High-Risk Customer Identification")

high_risk_customers = df[
    (df["Contract"] == "Month-to-month") &
    (df["tenure"] <= 12) &
    (df["Churn"].astype(str).str.strip() == "Yes")
].copy()

st.metric(
    "High-Risk Churned Customers",
    f"{len(high_risk_customers):,}"
)

st.caption(
    "These customers have already churned and match "
    "the selected high-risk characteristics. "
    "This is historical analysis, not future prediction."
)

st.dataframe(
    high_risk_customers[
        [
            "customerID",
            "Contract",
            "tenure",
            "MonthlyCharges",
            "Churn"
        ]
    ],
    use_container_width=True
)


# ==========================================
# 12. SHAP EXPLAINABILITY DASHBOARD
# ==========================================

st.divider()

st.header("🧠 SHAP Model Explainability")

st.caption(
    "Understand which features influence the machine learning "
    "model's churn predictions."
)


# ------------------------------------------
# 12A. GLOBAL FEATURE IMPORTANCE
# ------------------------------------------

st.subheader("📊 Global SHAP Feature Importance")

if SHAP_IMPORTANCE_FILE.exists():

    try:
        shap_importance = pd.read_csv(SHAP_IMPORTANCE_FILE)

        required_columns = {"Feature", "Importance"}

        if required_columns.issubset(shap_importance.columns):

            shap_importance["Importance"] = pd.to_numeric(
                shap_importance["Importance"],
                errors="coerce"
            )

            shap_importance = (
                shap_importance.dropna(subset=["Importance"])
                .sort_values("Importance", ascending=False)
                .head(10)
                .sort_values("Importance", ascending=True)
            )

            if not shap_importance.empty:

                fig_shap_global = px.bar(
                    shap_importance,
                    x="Importance",
                    y="Feature",
                    orientation="h",
                    title="Top 10 Features Influencing Model Predictions",
                    labels={
                        "Importance": "Mean Absolute SHAP Importance",
                        "Feature": "Model Feature"
                    },
                    color="Importance",
                    color_continuous_scale="Blues"
                )

                st.plotly_chart(
                    fig_shap_global,
                    use_container_width=True
                )

                st.caption(
                    "Higher importance means the feature has a "
                    "larger overall influence on model predictions. "
                    "This chart does not show whether churn risk increases or decreases."
                )

                with st.expander("View Global SHAP Importance Data"):
                    st.dataframe(
                        shap_importance.sort_values(
                            "Importance",
                            ascending=False
                        ),
                        use_container_width=True
                    )

            else:
                st.warning("No valid SHAP importance values found.")

        else:
            st.warning(
                "The global SHAP CSV must contain Feature and Importance columns."
            )

    except Exception as error:
        st.error(f"Could not load global SHAP report: {error}")

else:
    st.warning(
        "Global SHAP report not found. "
        "Please check reports/shap_feature_importance.csv."
    )


# ------------------------------------------
# 12B. INDIVIDUAL CUSTOMER SHAP EXPLANATION
# ------------------------------------------

st.divider()

st.subheader("🔍 Individual Customer SHAP Explanation")

if SHAP_INDIVIDUAL_FILE.exists():

    try:
        shap_individual = pd.read_csv(SHAP_INDIVIDUAL_FILE)

        required_columns = {"Feature", "SHAP_Value", "Impact"}

        if required_columns.issubset(shap_individual.columns):

            shap_individual["SHAP_Value"] = pd.to_numeric(
                shap_individual["SHAP_Value"],
                errors="coerce"
            )

            shap_individual = shap_individual.dropna(
                subset=["SHAP_Value"]
            )

            shap_individual["Absolute_SHAP"] = (
                shap_individual["SHAP_Value"].abs()
            )

            shap_individual = (
                shap_individual.sort_values(
                    "Absolute_SHAP",
                    ascending=False
                )
                .head(10)
            )

            if not shap_individual.empty:

                st.info(
                    "This is a saved SHAP explanation for a previously "
                    "analyzed example customer. It is not recalculated "
                    "for the customer currently entered in the prediction form."
                )

                fig_shap_individual = px.bar(
                    shap_individual.sort_values(
                        "SHAP_Value",
                        ascending=True
                    ),
                    x="SHAP_Value",
                    y="Feature",
                    orientation="h",
                    color="Impact",
                    color_discrete_map={
                        "Increases Churn Risk": "#EF4444",
                        "Decreases Churn Risk": "#16A34A"
                    },
                    title="Top 10 Individual SHAP Contributions",
                    labels={
                        "SHAP_Value": "SHAP Value",
                        "Feature": "Customer Feature"
                    }
                )

                fig_shap_individual.add_vline(
                    x=0,
                    line_dash="dash",
                    line_color="black"
                )

                st.plotly_chart(
                    fig_shap_individual,
                    use_container_width=True
                )

                st.markdown("**How to interpret this chart:**")

                st.markdown("""
                - Positive SHAP values generally push the model output toward churn.
                - Negative SHAP values generally push the model output away from churn.
                - Larger absolute values indicate stronger contributions.
                """)

                with st.expander("View Individual SHAP Explanation Data"):
                    st.dataframe(
                        shap_individual[
                            ["Feature", "SHAP_Value", "Impact"]
                        ],
                        use_container_width=True
                    )

            else:
                st.warning("No valid individual SHAP values found.")

        else:
            st.warning(
                "The individual SHAP CSV must contain "
                "Feature, SHAP_Value and Impact columns."
            )

    except Exception as error:
        st.error(f"Could not load individual SHAP report: {error}")

else:
    st.warning(
        "Individual SHAP report not found. "
        "Please check reports/individual_customer_explanation.csv."
    )


# ==========================================
# 13. CUSTOMER INFORMATION FORM
# ==========================================

st.divider()

st.header("👤 Customer Information")

col1, col2 = st.columns(2)

with col1:

    st.subheader("Personal & Service Details")

    gender = st.selectbox("Gender", ["Female", "Male"])

    senior = st.selectbox("Senior Citizen", [0, 1])

    partner = st.selectbox("Partner", ["Yes", "No"])

    dependents = st.selectbox("Dependents", ["Yes", "No"])

    tenure = st.number_input(
        "Tenure (Months)",
        min_value=0,
        max_value=72,
        value=5
    )

    phone = st.selectbox("Phone Service", ["Yes", "No"])

    multiple = st.selectbox(
        "Multiple Lines",
        ["Yes", "No", "No phone service"]
    )

    internet = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"]
    )

    security = st.selectbox(
        "Online Security",
        ["Yes", "No", "No internet service"]
    )

    backup = st.selectbox(
        "Online Backup",
        ["Yes", "No", "No internet service"]
    )

    protection = st.selectbox(
        "Device Protection",
        ["Yes", "No", "No internet service"]
    )

    support = st.selectbox(
        "Tech Support",
        ["Yes", "No", "No internet service"]
    )


with col2:

    st.subheader("Subscription & Billing Details")

    tv = st.selectbox(
        "Streaming TV",
        ["Yes", "No", "No internet service"]
    )

    movies = st.selectbox(
        "Streaming Movies",
        ["Yes", "No", "No internet service"]
    )

    contract = st.selectbox(
        "Contract",
        ["Month-to-month", "One year", "Two year"]
    )

    paperless = st.selectbox(
        "Paperless Billing",
        ["Yes", "No"]
    )

    payment = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

    monthly = st.number_input(
        "Monthly Charges ($)",
        min_value=0.0,
        value=55.5
    )

    total = st.number_input(
        "Total Charges ($)",
        min_value=0.0,
        value=277.5
    )

    st.info(
        "Additional machine learning features "
        "will be calculated automatically."
    )


# ==========================================
# 14. MACHINE LEARNING PREDICTION
# ==========================================

st.divider()

st.subheader("🤖 Customer Churn Analysis")

predict_button = st.button(
    "🔍 Predict Customer Churn",
    type="primary"
)

if predict_button:

    # Calculate engineered features

    tenure_group = (
        "0-12 Months" if tenure <= 12 else
        "13-24 Months" if tenure <= 24 else
        "25-48 Months" if tenure <= 48 else
        "49-72 Months"
    )

    service_values = [
        phone,
        multiple,
        security,
        backup,
        protection,
        support,
        tv,
        movies
    ]

    services_count = sum(
        value == "Yes"
        for value in service_values
    )

    is_long_term = (
        1 if contract in ["One year", "Two year"] else 0
    )

    average_spend = (
        total / tenure
        if tenure > 0
        else monthly
    )

    # Prepare FastAPI payload

    payload = {
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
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
        "AverageMonthlySpend": average_spend
    }

    # Connect to FastAPI

    try:

        with st.spinner("Analyzing customer data..."):

            response = requests.post(
                "http://127.0.0.1:8000/predict",
                json=payload,
                timeout=30
            )

        if response.status_code == 200:

            result = response.json()

            churn_status = result["churn_status"]

            churn_probability = float(
                result["churn_probability"]
            )

            # Demonstration risk categories

            if churn_probability >= 70:
                risk_category = "High Risk"

            elif churn_probability >= 40:
                risk_category = "Medium Risk"

            else:
                risk_category = "Low Risk"

            # Prediction results

            st.divider()

            st.header("📈 Churn Prediction Results")

            result_col1, result_col2 = st.columns(2)

            with result_col1:
                st.metric(
                    "Customer Prediction",
                    churn_status
                )

            with result_col2:
                st.metric(
                    "Estimated Churn Probability",
                    f"{churn_probability:.2f}%"
                )

            # Risk assessment

            st.subheader("🎯 Customer Risk Assessment")

            if risk_category == "High Risk":
                st.error(f"🚨 Risk Category: {risk_category}")

            elif risk_category == "Medium Risk":
                st.warning(f"⚠️ Risk Category: {risk_category}")

            else:
                st.success(f"✅ Risk Category: {risk_category}")

            # ======================================
            # AI-POWERED RETENTION RECOMMENDATIONS
            # ======================================

            st.divider()

            st.subheader(
                "🧠 AI-Powered Customer Retention Recommendations"
            )

            st.caption(
                "Generated locally using Ollama and Llama 3.2. "
                "No OpenAI API or paid API credits are used."
            )

            try:

                with st.spinner(
                    "Local AI is analyzing this customer and generating recommendations..."
                ):

                    ai_recommendations = generate_ai_recommendations(
                        customer_data=payload,
                        churn_status=churn_status,
                        churn_probability=round(churn_probability, 2),
                        risk_category=risk_category
                    )

                st.success("AI Recommendations Generated Successfully!")

                st.markdown(ai_recommendations)

            except requests.exceptions.ConnectionError:

                st.warning(
                    "Could not connect to Ollama. "
                    "Showing fallback recommendations instead."
                )

                st.markdown("""
                **Recommended Retention Actions**

                1. Review the customer's current subscription and service needs.
                2. Offer a suitable loyalty benefit based on customer tenure.
                3. Check whether the current monthly charges match the customer's needs.
                4. Improve customer engagement through personalized communication.
                """)

                st.caption(
                    "Fallback recommendations are rule-based, not generated by AI."
                )

            except requests.exceptions.Timeout:

                st.warning(
                    "Local AI response took too long. "
                    "Please try again. Showing fallback recommendations."
                )

                st.markdown("""
                - Review customer satisfaction and service requirements.
                - Consider a suitable loyalty benefit.
                - Review monthly billing and contract options.
                - Maintain proactive customer engagement.
                """)

            except (requests.exceptions.RequestException,
                    KeyError, ValueError, TypeError) as error:

                st.warning(
                    f"AI recommendation error: {error}"
                )

                st.info(
                    "Please check that Ollama is running and "
                    "the llama3.2:3b model is available."
                )

            # Prediction message

            if churn_status == "Churn":

                st.error(
                    "⚠️ This customer is predicted to churn. "
                    "Consider reviewing suitable retention actions."
                )

            else:

                st.success(
                    "✅ This customer is predicted as Not Churn."
                )

            # Calculated features

            with st.expander("View Calculated Customer Features"):

                st.write("Tenure Group:", tenure_group)

                st.write("Services Count:", services_count)

                st.write("Long Term Contract:", is_long_term)

                st.write(
                    "Average Monthly Spend:",
                    round(average_spend, 2)
                )

            st.caption(
                "Prediction is based on the trained machine learning model. "
                "The estimated score is not a guarantee of future behavior. "
                "Risk categories use demonstration thresholds, "
                "not validated cutoffs. AI recommendations are suggestions "
                "and should be reviewed before taking business action."
            )

        else:

            st.error(
                f"API Error: {response.status_code} - {response.text}"
            )

    except requests.exceptions.RequestException as error:

        st.error(f"Could not connect to FastAPI: {error}")

    except (KeyError, ValueError, TypeError) as error:

        st.error(f"Invalid prediction response: {error}")


# ==========================================
# 15. FOOTER
# ==========================================

st.divider()

st.caption(
    "AI Customer Churn Intelligence System | "
    "Built with Python, Machine Learning, SHAP, "
    "FastAPI, Streamlit and Ollama"
)
