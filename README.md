# 👥 Customer Segmentation Project

## 📌 Project Overview

This project performs customer segmentation using machine learning techniques.

The objective is to group customers based on their purchasing behaviour, income, spending patterns, purchase frequency, and average order value.

The project uses K-Means clustering and provides an interactive Streamlit dashboard for analysing customer segments.

---

## 🎯 Objectives

- Analyse customer demographics and purchasing behaviour
- Clean and preprocess customer data
- Apply K-Means clustering
- Identify meaningful customer segments
- Analyse purchase frequency and spending patterns
- Visualize customer segments
- Generate business-oriented customer insights
- Build an interactive Streamlit dashboard

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Plotly
- Streamlit

---

## 🤖 Machine Learning

### Algorithm

K-Means Clustering

### Features Used

The clustering model uses the following numerical features:

- Annual Income
- Spending Score
- Purchase Frequency
- Average Order Value

The numerical features are standardized using `StandardScaler` before applying K-Means.

### Number of Clusters

The project uses 4 customer segments.

### Model Evaluation

The clustering quality is evaluated using the Silhouette Score.

---

## 👥 Customer Segments

The dashboard identifies four customer groups:

### 1. High-Value Customers

Customers with strong spending behaviour and high purchase activity.

### 2. Loyal Customers

Customers who show consistent purchasing behaviour and good engagement.

### 3. Potential Customers

Customers with moderate engagement who may have opportunities for increased purchases.

### 4. Low-Engagement Customers

Customers with comparatively lower spending and purchasing activity.

---

## 📊 Dashboard Features

The Streamlit dashboard provides:

- Total customer count
- Average annual income
- Average spending score
- Average order value
- Customer segment distribution
- Income vs spending analysis
- Purchase frequency analysis
- Average order value analysis
- Category preference analysis
- Gender distribution
- Age distribution
- Segment summary table
- Customer-level segmentation data
- Automatically generated customer insights
- Interactive filters

---

## 📂 Project Structure

```text
Task_2_Customer_Segmentation/
│
├── app.py
├── customer_data.csv
├── requirements.txt
├── README.md
└── .gitignore