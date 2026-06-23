# Import required libraries
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import joblib


# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Shopper Spectrum",
    page_icon="🛒",
    layout="wide"
)


# -----------------------------
# Custom CSS
# -----------------------------
st.markdown(
    """
    <style>
    .main-title {
        font-size: 42px;
        font-weight: bold;
        color: #FF4B4B;
        text-align: center;
    }

    .sub-title {
        font-size: 20px;
        text-align: center;
        color: #BBBBBB;
    }

    .info-card {
        background-color: #f7f7f7;
        color: #111111 !important;
        padding: 18px;
        border-radius: 12px;
        border-left: 6px solid #FF4B4B;
        margin-bottom: 15px;
        box-shadow: 0px 2px 8px rgba(0,0,0,0.12);
    }

    .info-card * {
        color: #111111 !important;
    }

    .recommend-card {
        background-color: #fff3f3;
        color: #111111 !important;
        padding: 18px;
        border-radius: 10px;
        margin-bottom: 14px;
        border-left: 6px solid #FF4B4B;
        font-size: 18px;
        box-shadow: 0px 2px 8px rgba(0,0,0,0.15);
    }

    .recommend-card b {
        color: #111111 !important;
        font-size: 19px;
    }

    .recommend-card span {
        color: #333333 !important;
        font-size: 16px;
    }

    .segment-box {
        background-color: #f0f8ff;
        color: #111111 !important;
        padding: 20px;
        border-radius: 12px;
        border-left: 6px solid #1f77b4;
        font-size: 22px;
        font-weight: bold;
        box-shadow: 0px 2px 8px rgba(0,0,0,0.15);
    }

    .segment-box * {
        color: #111111 !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# -----------------------------
# Load Saved Files
# -----------------------------
@st.cache_resource
def load_pickle_files():
    """Load saved model and pickle files."""

    kmeans_model = joblib.load("kmeans_model.pkl")
    scaler = joblib.load("scaler.pkl")

    with open("cluster_label_mapping.pkl", "rb") as file:
        cluster_label_mapping = pickle.load(file)

    with open("product_similarity.pkl", "rb") as file:
        product_similarity_df = pickle.load(file)

    with open("product_names.pkl", "rb") as file:
        product_names = pickle.load(file)

    return kmeans_model, scaler, cluster_label_mapping, product_similarity_df, product_names


@st.cache_data
def load_csv_files():
    """Load saved CSV files."""

    rfm_data = pd.read_csv("rfm_data.csv")
    cleaned_data = pd.read_csv("cleaned_data.csv")

    return rfm_data, cleaned_data


try:
    kmeans_model, scaler, cluster_label_mapping, product_similarity_df, product_names = load_pickle_files()
    rfm_data, cleaned_data = load_csv_files()
except Exception as error:
    st.error("Error loading saved files. Please make sure all required files are in the same folder as app.py.")
    st.exception(error)
    st.stop()


# -----------------------------
# Recommendation Function
# -----------------------------
def recommend_products(product_name, similarity_df, top_n=5):
    """Recommend top similar products using item-based collaborative filtering."""

    product_name = product_name.strip().lower()

    if product_name == "":
        return None, "Please enter a product name."

    matching_products = [
        product for product in similarity_df.index
        if product_name in product.lower()
    ]

    if len(matching_products) == 0:
        return None, "No matching product found. Please try another product name."

    matched_product = matching_products[0]

    similar_products = (
        similarity_df[matched_product]
        .sort_values(ascending=False)
        .drop(matched_product)
        .head(top_n)
    )

    recommendations = pd.DataFrame({
        "Recommended Product": similar_products.index,
        "Similarity Score": similar_products.values
    })

    return matched_product, recommendations


# -----------------------------
# Customer Segmentation Function
# -----------------------------
def predict_customer_segment(recency, frequency, monetary):
    """Predict customer segment using saved KMeans model."""

    input_data = pd.DataFrame({
        "Recency": [recency],
        "Frequency": [frequency],
        "Monetary": [monetary]
    })

    input_log = np.log1p(input_data)

    input_scaled = scaler.transform(input_log)

    predicted_cluster = kmeans_model.predict(input_scaled)[0]

    predicted_cluster = int(predicted_cluster)

    predicted_segment = cluster_label_mapping.get(predicted_cluster, "Unknown Segment")

    return predicted_cluster, predicted_segment


# -----------------------------
# Sidebar Navigation
# -----------------------------
st.sidebar.title("🛒 Shopper Spectrum")

page = st.sidebar.radio(
    "Navigation",
    ["Home", "Customer Segmentation", "Product Recommendation"]
)


# -----------------------------
# Home Page
# -----------------------------
if page == "Home":
    st.markdown('<div class="main-title">🛒 Shopper Spectrum</div>', unsafe_allow_html=True)

    st.markdown(
        '<div class="sub-title">Customer Segmentation and Product Recommendation in E-Commerce</div>',
        unsafe_allow_html=True
    )

    st.write("")
    st.write("")

    st.markdown(
        """
        <div class="info-card">
            <h3>📌 Project Overview</h3>
            <p>
            This Streamlit application is built for analyzing e-commerce customer behavior.
            It provides customer segmentation using RFM Analysis and KMeans Clustering,
            along with product recommendation using item-based collaborative filtering.
            </p>
            <p>
            The goal is to help an e-commerce business understand customer purchase behavior,
            identify customer segments, and recommend similar products.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.write("")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Customers", rfm_data["CustomerID"].nunique())

    with col2:
        st.metric("Total Products", cleaned_data["Description"].nunique())

    with col3:
        st.metric("Total Transactions", cleaned_data["InvoiceNo"].nunique())

    with col4:
        st.metric("Total Countries", cleaned_data["Country"].nunique())

    st.write("")
    st.markdown("### 📊 Customer Segment Distribution")

    if "Segment" in rfm_data.columns:
        segment_counts = rfm_data["Segment"].value_counts()
        st.bar_chart(segment_counts)
    else:
        st.info("Segment column not found in rfm_data.csv.")

    st.write("")
    st.markdown("### 🧠 Project Modules")

    st.markdown(
        """
        <div class="info-card">
            <b>1. Customer Segmentation:</b> Predicts customer category using Recency, Frequency, and Monetary values.<br><br>
            <b>2. Product Recommendation:</b> Recommends similar products using cosine similarity.
        </div>
        """,
        unsafe_allow_html=True
    )


# -----------------------------
# Customer Segmentation Page
# -----------------------------
elif page == "Customer Segmentation":
    st.title("👥 Customer Segmentation")

    st.markdown(
        """
        Enter customer RFM values to predict the customer segment.

        - **Recency:** Number of days since last purchase  
        - **Frequency:** Number of purchases  
        - **Monetary:** Total amount spent by the customer  
        """
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        recency = st.number_input(
            "Recency (days since last purchase)",
            min_value=0,
            value=30,
            step=1
        )

    with col2:
        frequency = st.number_input(
            "Frequency (number of purchases)",
            min_value=1,
            value=5,
            step=1
        )

    with col3:
        monetary = st.number_input(
            "Monetary (total spend)",
            min_value=1.0,
            value=500.0,
            step=10.0
        )

    if st.button("Predict Segment"):
        predicted_cluster, predicted_segment = predict_customer_segment(
            recency,
            frequency,
            monetary
        )

        st.write("")

        st.markdown(
            f"""
            <div class="segment-box">
                Predicted Cluster: {predicted_cluster}<br>
                Customer Segment: {predicted_segment}
            </div>
            """,
            unsafe_allow_html=True
        )

        st.write("")

        if predicted_segment == "High-Value":
            st.success("This customer is highly valuable. Loyalty rewards and premium offers can be used.")
        elif predicted_segment == "Regular":
            st.info("This customer purchases steadily. Personalized offers can increase engagement.")
        elif predicted_segment == "Occasional":
            st.warning("This customer purchases occasionally. Discounts and campaigns can encourage repeat purchases.")
        elif predicted_segment == "At-Risk":
            st.error("This customer may be inactive or at-risk. Retention campaigns should be used.")
        else:
            st.info("Segment interpretation is not available.")


# -----------------------------
# Product Recommendation Page
# -----------------------------
elif page == "Product Recommendation":
    st.title("🛍️ Product Recommendation System")

    st.markdown(
        """
        Enter a product name to get top 5 similar product recommendations.

        The recommendation system uses item-based collaborative filtering and cosine similarity.
        """
    )

    product_name = st.text_input(
        "Enter Product Name",
        placeholder="Example: WHITE HANGING HEART T-LIGHT HOLDER"
    )

    st.write("")

    with st.expander("Show sample product names"):
        sample_products = product_names[:30]
        for product in sample_products:
            st.write("-", product)

    if st.button("Get Recommendations"):
        matched_product, recommendations = recommend_products(
            product_name,
            product_similarity_df,
            top_n=5
        )

        st.write("")

        if isinstance(recommendations, str):
            st.error(recommendations)
        else:
            st.success(f"Matched Product: {matched_product}")

            st.markdown("### Recommended Products")

            for index, row in recommendations.iterrows():
                st.markdown(
                    f"""
                    <div class="recommend-card">
                        <b>{row['Recommended Product']}</b><br>
                        <span>Similarity Score: {row['Similarity Score']:.4f}</span>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            st.write("")
            st.dataframe(recommendations, use_container_width=True)