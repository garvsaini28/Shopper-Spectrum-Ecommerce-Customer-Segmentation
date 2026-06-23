# 🛒 Shopper Spectrum: E-Commerce Customer Segmentation and Product Recommendation

## 📌 Project Type

**EDA, Clustering and Recommendation System**

## 📖 Project Summary

Shopper Spectrum is an e-commerce analytics project that analyzes online retail transaction data to understand customer purchasing behavior, segment customers, and recommend similar products.

The project includes data cleaning, exploratory data analysis, RFM analysis, customer segmentation using KMeans clustering, and an item-based collaborative filtering recommendation system. A Streamlit web application is also built to provide real-time customer segmentation and product recommendations.

## 🚀 Live Links

- **Streamlit App:** Add your Streamlit link here
- **GitHub Repository:** Add your GitHub repo link here
- **Notebook:** Add notebook link here

## 🎯 Problem Statement

E-commerce businesses generate a large amount of transaction data every day. This data can be used to understand customer behavior, identify important customer groups, and recommend relevant products.

The objective of this project is to:

- Analyze customer purchase behavior
- Segment customers using RFM analysis
- Build customer groups using clustering
- Recommend similar products using collaborative filtering
- Deploy the solution using Streamlit

## 📂 Dataset Description

The dataset contains online retail transaction records with the following columns:

| Column | Description |
|---|---|
| InvoiceNo | Unique transaction number |
| StockCode | Unique product/item code |
| Description | Product name |
| Quantity | Number of products purchased |
| InvoiceDate | Date and time of transaction |
| UnitPrice | Price per product |
| CustomerID | Unique customer identifier |
| Country | Customer country |

## 🧹 Data Cleaning Steps

The following cleaning steps were performed:

- Removed rows with missing CustomerID
- Removed cancelled invoices
- Removed negative or zero quantity values
- Removed negative or zero unit price values
- Converted InvoiceDate into datetime format
- Created TotalAmount column
- Removed duplicate records

## 📊 Exploratory Data Analysis

EDA was performed to understand:

- Transaction volume by country
- Revenue by country
- Top-selling products
- Top products by revenue
- Monthly sales trend
- Monthly transaction trend
- Transaction amount distribution
- Customer spending distribution
- RFM distributions

## 🧮 RFM Analysis

RFM analysis was used to understand customer purchasing behavior.

RFM stands for:

- **Recency:** How recently a customer made a purchase
- **Frequency:** How many times a customer purchased
- **Monetary:** How much money a customer spent

These three features were used for customer segmentation.

## 🧪 Hypothesis Testing

Three hypothesis tests were performed:

1. **Frequency vs Monetary**  
   To check whether purchase frequency affects customer spending.

2. **Country vs Monetary**  
   To check whether customer spending differs across top countries.

3. **Recency vs Monetary**  
   To check whether recency is related to customer spending.

## 🤖 Customer Segmentation

KMeans clustering was used to segment customers based on RFM values.

Before clustering:

- Log transformation was applied
- StandardScaler was used for feature scaling
- Elbow Method was used to select the number of clusters
- Silhouette Score was used to evaluate clustering quality

The final customer segments are:

- High-Value
- Regular
- Occasional
- At-Risk

## 🛍️ Product Recommendation System

An item-based collaborative filtering recommendation system was built.

The recommendation system works by:

1. Creating a customer-product purchase matrix
2. Calculating product similarity using cosine similarity
3. Returning the top 5 similar products for a given product name

## 📱 Streamlit Web Application

The Streamlit app contains three main pages:

### 1. Home Page

Shows project overview and key dataset metrics.

### 2. Customer Segmentation

Takes user input:

- Recency
- Frequency
- Monetary

And predicts the customer segment.

### 3. Product Recommendation

Takes product name as input and recommends 5 similar products.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- SciPy
- Streamlit
- Joblib
- Pickle

## 📁 Project Structure

```text
Shopper-Spectrum-EDA-Clustering-Recommendation/
│
├── app.py
├── requirements.txt
├── README.md
├── Shopper_Spectrum.ipynb
│
├── kmeans_model.pkl
├── scaler.pkl
├── cluster_label_mapping.pkl
├── product_similarity.pkl
├── product_names.pkl
├── rfm_data.csv
└── cleaned_data.csv
```

## ⚙️ How to Run the Project Locally

### 1. Clone the repository

```bash
git clone Add-your-github-repo-link-here
```

### 2. Go to the project folder

```bash
cd Shopper-Spectrum-EDA-Clustering-Recommendation
```

### 3. Create virtual environment

```bash
python -m venv venv
```

### 4. Activate virtual environment

```bash
venv\Scripts\activate
```

### 5. Install required libraries

```bash
pip install -r requirements.txt
```

### 6. Run Streamlit app

```bash
streamlit run app.py
```

## 📌 Requirements

```text
streamlit
pandas
numpy
scikit-learn
joblib
```

## 📈 Model Evaluation

The clustering model was evaluated using:

- Inertia
- Silhouette Score

The Elbow Method and Silhouette Score helped in selecting the final number of clusters.

## ✅ Final Conclusion

This project successfully analyzes e-commerce transaction data and provides two major business solutions:

1. **Customer Segmentation:**  
   Customers are segmented into meaningful groups using RFM analysis and KMeans clustering.

2. **Product Recommendation:**  
   Similar products are recommended using item-based collaborative filtering and cosine similarity.

The final Streamlit app allows users to predict customer segments and get product recommendations in real time.

## 🚀 Future Scope

This project can be improved further by:

- Adding more advanced clustering algorithms
- Building a hybrid recommendation system
- Adding customer lifetime value prediction
- Adding product categories and product images
- Improving the Streamlit UI
- Deploying with real-time transaction data

## 👨‍💻 Author

**Garv Saini**