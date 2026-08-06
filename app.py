import streamlit as st
import joblib
import numpy as np

# -----------------------------
# PAGE CONFIGURATION
# -----------------------------
st.set_page_config(
    page_title="Customer Lifetime Value Analysis",
    page_icon="📊",
    layout="wide"
)

# -----------------------------
# LOAD MODEL
# -----------------------------
try:
    model = joblib.load("rf_model.pkl")
    encoder = joblib.load("label_encoder.pkl")
except Exception as e:
    st.error(f"Error loading model files: {e}")
    st.stop()

# -----------------------------
# SIDEBAR
# -----------------------------
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Go To",
    [
        "🏠 Home",
        "🎯 Prediction",
        "📈 Model Information",
        "ℹ️ About"
    ]
)

# -----------------------------
# HOME PAGE
# -----------------------------
if page == "🏠 Home":

    st.title("📊 Customer Lifetime Value Analysis")

    st.markdown("---")

    st.header("Project Objective")

    st.write("""
This project predicts customer segments using
Recency, Frequency and Monetary (RFM) values.

A Random Forest Classifier has been trained
to classify customers into different business
segments.
""")

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Dataset")

        st.write("""
- Online Retail Dataset

- Customer Purchase History

- RFM Analysis

- Customer Segmentation
""")

    with col2:

        st.subheader("Machine Learning")

        st.write("""
Algorithm : Random Forest

Accuracy : 100%

Precision : 100%

Recall : 100%

F1 Score : 100%
""")

    st.markdown("---")

    st.subheader("Customer Segments")

    st.success("🏆 Champions")

    st.info("💙 Loyal Customers")

    st.warning("⭐ Potential Loyalists")

    st.error("⚠️ At Risk")

    # -----------------------------
# PREDICTION PAGE
# -----------------------------

elif page == "🎯 Prediction":

    st.title("🎯 Customer Segment Prediction")

    st.markdown("---")

    st.write(
        """
Enter the customer's **Recency, Frequency and Monetary**
values to predict the customer segment.
"""
    )

    st.markdown("## Customer Details")

    recency = st.number_input(
        "Recency (Days)",
        min_value=0,
        value=10
    )

    frequency = st.number_input(
        "Frequency",
        min_value=1,
        value=5
    )

    monetary = st.number_input(
        "Monetary Value",
        min_value=0.0,
        value=1000.0
    )

    st.markdown("")

    if st.button("Predict Customer Segment"):

        input_data = np.array([[recency,
                                frequency,
                                monetary]])

        prediction = model.predict(input_data)

        predicted_segment = encoder.inverse_transform(prediction)[0]

        st.markdown("---")

        st.subheader("Prediction")

        st.success(
            f"Predicted Customer Segment : **{predicted_segment}**"
        )

        st.markdown("---")

        st.subheader("Business Recommendation")

        if predicted_segment == "Champions":

            st.success("""
### 🏆 Champions

Recommended Actions

✅ Reward with VIP membership

✅ Offer premium products

✅ Give exclusive discounts

✅ Encourage referrals

✅ Maintain customer loyalty
""")

        elif predicted_segment == "Loyal Customers":

            st.info("""
### 💙 Loyal Customers

Recommended Actions

✅ Offer loyalty rewards

✅ Send personalized offers

✅ Recommend new arrivals

✅ Maintain regular communication
""")

        elif predicted_segment == "Potential Loyalists":

            st.warning("""
### ⭐ Potential Loyalists

Recommended Actions

✅ Offer limited-time discounts

✅ Encourage repeat purchases

✅ Recommend related products

✅ Convert them into loyal customers
""")

        elif predicted_segment == "At Risk":

            st.error("""
### ⚠️ At Risk

Recommended Actions

✅ Send win-back campaigns

✅ Offer special discounts

✅ Email personalized coupons

✅ Re-engage the customer
""")

# -----------------------------
# MODEL INFORMATION PAGE
# -----------------------------

elif page == "📈 Model Information":

    st.title("📈 Model Information")

    st.markdown("---")

    st.subheader("Machine Learning Algorithm")

    st.success("Random Forest Classifier")

    st.markdown("---")

    st.subheader("Model Performance")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Accuracy", "100%")
        st.metric("Precision", "100%")

    with col2:
        st.metric("Recall", "100%")
        st.metric("F1 Score", "100%")

    st.markdown("---")

    st.subheader("Features Used")

    st.write("""
The model was trained using three RFM features:

• Recency

• Frequency

• Monetary
""")

    st.markdown("---")

    st.subheader("How Prediction Works")

    st.info("""
1. User enters RFM values.

2. Streamlit sends values to the Random Forest model.

3. Random Forest predicts the encoded class.

4. Label Encoder converts the numeric prediction into the actual customer segment.

5. Business recommendations are displayed.
""")

# -----------------------------
# ABOUT PAGE
# -----------------------------

elif page == "ℹ️ About":

    st.title("ℹ️ About Project")

    st.markdown("---")

    st.subheader("Project Title")

    st.write("Customer Lifetime Value Analysis using Machine Learning")

    st.markdown("---")

    st.subheader("Developed By")

    st.write("Satyam Yadav")

    st.markdown("---")

    st.subheader("Technologies Used")

    st.write("""
• Python

• Pandas

• NumPy

• Matplotlib

• Scikit-Learn

• Streamlit

• Joblib
""")

    st.markdown("---")

    st.subheader("Dataset")

    st.write("Online Retail Dataset")

    st.markdown("---")

    st.subheader("Machine Learning Algorithm")

    st.write("Random Forest Classifier")

    st.markdown("---")

    st.success("Project Completed Successfully ✅")

    st.markdown("---")

st.caption(
    "Customer Lifetime Value Analysis | "
    "Developed using Streamlit & Scikit-Learn"
)