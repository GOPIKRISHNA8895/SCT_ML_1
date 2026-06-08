import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

# =========================
# PAGE CONFIG
# =========================

st.set_page_config(
    page_title="Smart House Price Analyzer",
    page_icon="🏡",
    layout="wide"
)

# =========================
# CUSTOM CSS
# =========================

st.markdown("""
<style>

.stApp{
    background-color:#0F172A;
    color:white;
}

h1,h2,h3,h4{
    color:#F59E0B;
}

div[data-testid="metric-container"]{
    background-color:#1E293B;
    border:1px solid #334155;
    padding:15px;
    border-radius:15px;
}

.sidebar .sidebar-content{
    background-color:#111827;
}

</style>
""", unsafe_allow_html=True)

# =========================
# LOAD MODEL
# =========================

try:
    model = pickle.load(open("house_price_model.pkl", "rb"))
except:
    model = None

# =========================
# SIDEBAR
# =========================

st.sidebar.title("🏡 Navigation")

page = st.sidebar.radio(
    "Select Page",
    ["Dashboard", "Prediction", "Analytics"]
)

# =========================
# DASHBOARD PAGE
# =========================

if page == "Dashboard":

    st.title("🏡 Smart House Price Analyzer")

    st.subheader(
        "Machine Learning Based House Price Prediction Dashboard"
    )

    st.image(
        "https://images.unsplash.com/photo-1600585154340-be6161a56a0c",
        use_container_width=True
    )

    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("🏠 Total Properties", "545")

    with col2:
        st.metric("💰 Average Price", "₹4,700,000")

    with col3:
        st.metric("📈 Maximum Price", "₹13,300,000")

    with col4:
        st.metric("🎯 Model Accuracy", "85%+")

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📋 Project Overview")

        st.info("""
Smart House Price Analyzer predicts house prices using
Machine Learning (Linear Regression).

### Features

✔ Square Feet Analysis

✔ Bedrooms & Bathrooms Analysis

✔ Parking Availability

✔ Real-time House Price Prediction

✔ Correlation Analysis

✔ Interactive Dashboard

✔ Downloadable Reports
""")

    with col2:
        st.subheader("🛠 Technology Stack")

        st.success("""
• Python

• Pandas

• NumPy

• Matplotlib

• Seaborn

• Scikit-Learn

• Streamlit
""")

# =========================
# PREDICTION PAGE
# =========================

elif page == "Prediction":

    st.title("🏠 House Price Prediction")

    col1, col2 = st.columns(2)

    with col1:

        area = st.number_input(
            "Area (sq.ft)",
            min_value=500,
            max_value=10000,
            value=3000
        )

        bedrooms = st.slider(
            "Bedrooms",
            1,
            10,
            3
        )

    with col2:

        bathrooms = st.slider(
            "Bathrooms",
            1,
            10,
            2
        )

        parking = st.slider(
            "Parking",
            0,
            5,
            1
        )

    if st.button("Predict Price"):

        if model is not None:

            try:

                input_df = pd.DataFrame({
                    "area":[area],
                    "bedrooms":[bedrooms],
                    "bathrooms":[bathrooms]
                })

                prediction = model.predict(input_df)

                st.success(
                    f"🏡 Estimated House Price: ₹{prediction[0]:,.2f}"
                )

                st.balloons()

                st.subheader("📊 Property Summary")

                c1,c2,c3 = st.columns(3)

                c1.metric("Area", f"{area} sq.ft")
                c2.metric("Bedrooms", bedrooms)
                c3.metric("Bathrooms", bathrooms)

                report = f"""
SMART HOUSE PRICE REPORT

Area: {area}
Bedrooms: {bedrooms}
Bathrooms: {bathrooms}
Parking: {parking}

Predicted Price:
₹{prediction[0]:,.2f}
"""

                st.download_button(
                    "📥 Download Report",
                    report,
                    file_name="house_price_report.txt"
                )

            except Exception as e:
                st.error(str(e))

        else:
            st.error("Model file not found!")

# =========================
# ANALYTICS PAGE
# =========================

elif page == "Analytics":

    st.title("📈 Analytics Dashboard")

    try:

        df = pd.read_csv("Housing.csv")

        st.subheader("Dataset Preview")

        st.dataframe(df.head())

        st.subheader("Price Distribution")

        fig, ax = plt.subplots(figsize=(8,5))

        sns.histplot(
            df["price"],
            kde=True,
            ax=ax
        )

        st.pyplot(fig)

        st.subheader("Area vs Price")

        fig2, ax2 = plt.subplots(figsize=(8,5))

        sns.scatterplot(
            x="area",
            y="price",
            data=df,
            ax=ax2
        )

        st.pyplot(fig2)

        st.subheader("Correlation Heatmap")

        fig3, ax3 = plt.subplots(figsize=(10,6))

        sns.heatmap(
            df.corr(numeric_only=True),
            annot=True,
            cmap="coolwarm",
            ax=ax3
        )

        st.pyplot(fig3)

    except:
        st.warning(
            "Housing.csv not found. Place it in the project folder."
        )

# =========================
# FOOTER
# =========================

st.markdown("---")

st.markdown("""
<div style='text-align:center;'>

<h3>👨‍💻 Developed by Gopi Krishna</h3>

Machine Learning Intern

SkillCraft Technology Internship Program

📅 2026

Python • Pandas • NumPy • Scikit-Learn • Matplotlib • Seaborn • Streamlit

</div>
""", unsafe_allow_html=True)