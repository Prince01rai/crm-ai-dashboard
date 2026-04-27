import streamlit as st
import joblib
import numpy as np
import pandas as pd
import plotly.express as px

# Load models
lead_model = joblib.load("models/lead_scoring_model.pkl")
renewal_model = joblib.load("models/renewal_model.pkl")
recommendation_model = joblib.load("models/recommendation_model.pkl")
df = pd.read_csv("data/crm_dataset.csv")
menu = st.sidebar.selectbox(
    "Navigation",
    ["Dashboard", "Leads", "Customers", "Predictions"]
)

st.markdown("""
<style>
.main {
    background-color: #0E1117;
}

h1, h2, h3 {
    color: white;
}
</style>
""", unsafe_allow_html=True)

# Load encoders
industry_encoder = joblib.load("models/industry_encoder.pkl")
lead_source_encoder = joblib.load("models/lead_source_encoder.pkl")
plan_encoder = joblib.load("models/plan_encoder.pkl")

st.title("AI Powered CRM Optima Dashboard")
st.subheader("Lead Scoring | Renewal Prediction | Plan Recommendation")
total_revenue = df["contract_value"].sum()
retention_rate = (df["renewed"].sum() / df["converted"].sum()) * 100
churn_rate = 100 - retention_rate

col1, col2, col3, col4, col5 = st.columns(5)

col1.metric("Total Leads", len(df))
col2.metric("Converted Leads", df["converted"].sum())
col3.metric("Renewed Customers", df["renewed"].sum())
col4.metric("Revenue", f"${total_revenue}")
col5.metric("Retention Rate", f"{retention_rate:.1f}%")

fig1 = px.pie(
    df,
    names="industry",
    title="Industry Distribution"
)
st.plotly_chart(fig1)

plan_counts = df["plan_type"].value_counts().reset_index()
plan_counts.columns = ["Plan", "Count"]

fig2 = px.bar(
    plan_counts,
    x="Plan",
    y="Count",
    title="Plan Distribution"
)

st.plotly_chart(fig2)

st.subheader("Revenue Forecast")

# Create monthly revenue from actual contracts
df["monthly_revenue"] = df["contract_value"] / 12

# Simulate month-wise aggregation
monthly_data = df.groupby("customer_tenure")["monthly_revenue"].sum().reset_index()

monthly_data = monthly_data.sort_values("customer_tenure")

# Take first 12 months for visualization
monthly_data = monthly_data.head(12)

monthly_data.columns = ["Month", "Revenue"]

fig3 = px.line(
    monthly_data,
    x="Month",
    y="Revenue",
    title="Revenue Forecast Based on Historical Contracts",
    markers=True
)

st.plotly_chart(fig3, use_container_width=True)
st.subheader("Customer Records")
st.dataframe(df.head(20))

# # User Inputs
# industry = st.selectbox(
#     "Select Industry",
#     ["club", "casino", "travel", "service"]
# )

# annual_spend = st.number_input(
#     "Annual Spend",
#     min_value=1000,
#     max_value=100000
# )

# interactions = st.number_input(
#     "Number of Interactions",
#     min_value=1,
#     max_value=50
# )

# lead_source = st.selectbox(
#     "Lead Source",
#     ["email", "campaign", "website", "referral"]
# )

# contract_value = st.number_input(
#     "Contract Value",
#     min_value=1000,
#     max_value=100000
# )

# complaints = st.number_input(
#     "Complaints",
#     min_value=0,
#     max_value=20
# )

# customer_tenure = st.number_input(
#     "Customer Tenure (months)",
#     min_value=1,
#     max_value=120
# )

# # Encode input values
# industry_encoded = industry_encoder.transform([industry])[0]
# lead_source_encoded = lead_source_encoder.transform([lead_source])[0]

# # Lead Prediction
# if st.button("Predict Lead Conversion"):
#     lead_features = np.array([[
#         industry_encoded,
#         annual_spend,
#         interactions,
#         lead_source_encoded,
#         contract_value,
#         complaints,
#         customer_tenure,
#         1
#     ]])

#     lead_prediction = lead_model.predict(lead_features)[0]

#     if lead_prediction == 1:
#         st.success("High probability of lead conversion")
#     else:
#         st.error("Low probability of lead conversion")

# # Renewal Prediction
# if st.button("Predict Renewal"):
#     renewal_features = np.array([[
#         industry_encoded,
#         annual_spend,
#         interactions,
#         lead_source_encoded,
#         contract_value,
#         complaints,
#         customer_tenure,
#         1,
#         1
#     ]])

#     renewal_prediction = renewal_model.predict(renewal_features)[0]

#     if renewal_prediction == 1:
#         st.success("Customer likely to renew contract")
#     else:
#         st.error("Customer may not renew")

# # Recommendation Prediction
# if st.button("Recommend Plan"):
#     recommendation_features = np.array([[
#         industry_encoded,
#         annual_spend,
#         interactions,
#         contract_value,
#         customer_tenure,
#         1
#     ]])

#     recommendation_prediction = recommendation_model.predict(
#         recommendation_features
#     )[0]

#     recommended_plan = plan_encoder.inverse_transform(
#         [recommendation_prediction]
#     )[0]

#     st.success(f"Recommended Plan: {recommended_plan}")


tab1, tab2, tab3 = st.tabs([
    "Lead Prediction",
    "Renewal Prediction",
    "Plan Recommendation"
])

# Common Inputs
industry = st.selectbox(
    "Select Industry",
    ["club", "casino", "travel", "service"]
)

annual_spend = st.number_input(
    "Annual Spend",
    min_value=1000,
    max_value=100000
)

interactions = st.number_input(
    "Number of Interactions",
    min_value=1,
    max_value=50
)

lead_source = st.selectbox(
    "Lead Source",
    ["email", "campaign", "website", "referral"]
)

contract_value = st.number_input(
    "Contract Value",
    min_value=1000,
    max_value=100000
)

complaints = st.number_input(
    "Complaints",
    min_value=0,
    max_value=20
)

customer_tenure = st.number_input(
    "Customer Tenure (months)",
    min_value=1,
    max_value=120
)

# Encode input values
industry_encoded = industry_encoder.transform([industry])[0]
lead_source_encoded = lead_source_encoder.transform([lead_source])[0]

with tab1:
    st.subheader("Lead Conversion Prediction")

    if st.button("Predict Lead Conversion"):
        lead_features = np.array([[
            industry_encoded,
            annual_spend,
            interactions,
            lead_source_encoded,
            contract_value,
            complaints,
            customer_tenure,
            1
        ]])

        lead_prediction = lead_model.predict(lead_features)[0]

        if lead_prediction == 1:
            st.success("High probability of lead conversion")
        else:
            st.error("Low probability of lead conversion")

with tab2:
    st.subheader("Renewal Prediction")

    if st.button("Predict Renewal"):
        renewal_features = np.array([[
            industry_encoded,
            annual_spend,
            interactions,
            lead_source_encoded,
            contract_value,
            complaints,
            customer_tenure,
            1,
            1
        ]])

        renewal_prediction = renewal_model.predict(renewal_features)[0]

        if renewal_prediction == 1:
            st.success("Customer likely to renew contract")
        else:
            st.error("Customer may not renew")


with tab3:
    st.subheader("Plan Recommendation")

    if st.button("Recommend Plan"):
        recommendation_features = np.array([[
            industry_encoded,
            annual_spend,
            interactions,
            contract_value,
            customer_tenure,
            1
        ]])

        recommendation_prediction = recommendation_model.predict(
            recommendation_features
        )[0]

        recommended_plan = plan_encoder.inverse_transform(
            [recommendation_prediction]
        )[0]

        st.success(f"Recommended Plan: {recommended_plan}")