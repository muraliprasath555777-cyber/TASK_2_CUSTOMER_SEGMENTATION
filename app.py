import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import plotly.express as px


# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    page_icon="👥",
    layout="wide"
)


# ---------------------------------------------------------
# CUSTOM CSS
# ---------------------------------------------------------
st.markdown(
    """
    <style>
        .main-title {
            font-size: 38px;
            font-weight: 700;
            margin-bottom: 5px;
        }

        .subtitle {
            font-size: 17px;
            color: #6b7280;
            margin-bottom: 25px;
        }

        .metric-card {
            padding: 18px;
            border-radius: 12px;
            border: 1px solid #e5e7eb;
            background-color: #ffffff;
        }

        .section-title {
            font-size: 25px;
            font-weight: 650;
            margin-top: 25px;
            margin-bottom: 15px;
        }
    </style>
    """,
    unsafe_allow_html=True
)


# ---------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------
DATA_FILE = Path(__file__).parent / "customer_data.csv"

try:
    df = pd.read_csv(DATA_FILE)
except FileNotFoundError:
    st.error("customer_data.csv file was not found.")
    st.stop()


# ---------------------------------------------------------
# DATA VALIDATION
# ---------------------------------------------------------
required_columns = [
    "customer_id",
    "age",
    "gender",
    "annual_income",
    "spending_score",
    "purchase_frequency",
    "avg_order_value",
    "preferred_category"
]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    st.error(
        "The following required columns are missing: "
        + ", ".join(missing_columns)
    )
    st.stop()


# ---------------------------------------------------------
# DATA CLEANING
# ---------------------------------------------------------
numeric_columns = [
    "age",
    "annual_income",
    "spending_score",
    "purchase_frequency",
    "avg_order_value"
]

for column in numeric_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")

df = df.dropna(subset=required_columns).copy()

df["gender"] = df["gender"].astype(str)
df["preferred_category"] = df["preferred_category"].astype(str)


# ---------------------------------------------------------
# K-MEANS CLUSTERING
# ---------------------------------------------------------
features = [
    "annual_income",
    "spending_score",
    "purchase_frequency",
    "avg_order_value"
]

X = df[features].copy()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

N_CLUSTERS = 4

kmeans = KMeans(
    n_clusters=N_CLUSTERS,
    random_state=42,
    n_init=10
)

df["cluster"] = kmeans.fit_predict(X_scaled)


# ---------------------------------------------------------
# CREATE MEAN VALUES FOR CLUSTER INTERPRETATION
# ---------------------------------------------------------
cluster_summary = (
    df.groupby("cluster")[features]
    .mean()
    .reset_index()
)


# ---------------------------------------------------------
# AUTOMATIC SEGMENT NAMING
# ---------------------------------------------------------
# Ranking is based mainly on spending score and purchase
# frequency, with income and order value supporting the
# interpretation.

cluster_summary["spending_rank"] = (
    cluster_summary["spending_score"].rank(
        ascending=False,
        method="first"
    )
)

cluster_summary["frequency_rank"] = (
    cluster_summary["purchase_frequency"].rank(
        ascending=False,
        method="first"
    )
)

cluster_summary["combined_rank"] = (
    cluster_summary["spending_rank"]
    + cluster_summary["frequency_rank"]
)


sorted_clusters = (
    cluster_summary
    .sort_values("combined_rank")
    ["cluster"]
    .tolist()
)


segment_names = [
    "High-Value Customers",
    "Loyal Customers",
    "Potential Customers",
    "Low-Engagement Customers"
]

cluster_to_segment = {
    cluster: segment_names[index]
    for index, cluster in enumerate(sorted_clusters)
}

df["segment"] = df["cluster"].map(cluster_to_segment)


# ---------------------------------------------------------
# SILHOUETTE SCORE
# ---------------------------------------------------------
if len(df) > N_CLUSTERS:
    silhouette = silhouette_score(X_scaled, df["cluster"])
else:
    silhouette = 0


# ---------------------------------------------------------
# SIDEBAR FILTERS
# ---------------------------------------------------------
st.sidebar.title("🔎 Dashboard Filters")

st.sidebar.markdown("### Customer Segment")

segment_options = sorted(df["segment"].unique())

selected_segments = st.sidebar.multiselect(
    "Select segment(s)",
    segment_options,
    default=segment_options
)


st.sidebar.markdown("### Gender")

gender_options = sorted(df["gender"].unique())

selected_genders = st.sidebar.multiselect(
    "Select gender(s)",
    gender_options,
    default=gender_options
)


st.sidebar.markdown("### Category")

category_options = sorted(df["preferred_category"].unique())

selected_categories = st.sidebar.multiselect(
    "Select category(s)",
    category_options,
    default=category_options
)


# ---------------------------------------------------------
# APPLY FILTERS
# ---------------------------------------------------------
filtered_df = df[
    df["segment"].isin(selected_segments)
    & df["gender"].isin(selected_genders)
    & df["preferred_category"].isin(selected_categories)
].copy()


# ---------------------------------------------------------
# HEADER
# ---------------------------------------------------------
st.markdown(
    '<div class="main-title">👥 Customer Segmentation Dashboard</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    "Analyze customer behaviour, purchasing patterns, "
    "demographics and customer segments."
    "</div>",
    unsafe_allow_html=True
)


# ---------------------------------------------------------
# KPI CALCULATIONS
# ---------------------------------------------------------
total_customers = len(filtered_df)

avg_income = (
    filtered_df["annual_income"].mean()
    if total_customers > 0
    else 0
)

avg_spending = (
    filtered_df["spending_score"].mean()
    if total_customers > 0
    else 0
)

avg_order_value = (
    filtered_df["avg_order_value"].mean()
    if total_customers > 0
    else 0
)


# ---------------------------------------------------------
# KPI CARDS
# ---------------------------------------------------------
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "👥 Total Customers",
        f"{total_customers:,}"
    )

with col2:
    st.metric(
        "💰 Avg. Annual Income",
        f"₹{avg_income:,.0f}"
    )

with col3:
    st.metric(
        "⭐ Avg. Spending Score",
        f"{avg_spending:.1f}"
    )

with col4:
    st.metric(
        "🛒 Avg. Order Value",
        f"₹{avg_order_value:,.0f}"
    )


# ---------------------------------------------------------
# MODEL INFORMATION
# ---------------------------------------------------------
st.markdown(
    '<div class="section-title">🤖 Clustering Model</div>',
    unsafe_allow_html=True
)

model_col1, model_col2, model_col3 = st.columns(3)

with model_col1:
    st.info("Algorithm: K-Means Clustering")

with model_col2:
    st.info(f"Number of Segments: {N_CLUSTERS}")

with model_col3:
    st.info(f"Silhouette Score: {silhouette:.3f}")


# ---------------------------------------------------------
# CHECK FOR EMPTY FILTER RESULT
# ---------------------------------------------------------
if filtered_df.empty:
    st.warning(
        "No customers match the selected filters. "
        "Please select at least one option from each filter."
    )
    st.stop()


# ---------------------------------------------------------
# CUSTOMER SEGMENT DISTRIBUTION
# ---------------------------------------------------------
st.markdown(
    '<div class="section-title">📊 Customer Segment Distribution</div>',
    unsafe_allow_html=True
)

segment_counts = (
    filtered_df["segment"]
    .value_counts()
    .reset_index()
)

segment_counts.columns = ["segment", "customers"]

fig_segment = px.bar(
    segment_counts,
    x="segment",
    y="customers",
    text="customers",
    title="Customers by Segment"
)

fig_segment.update_traces(
    textposition="outside"
)

fig_segment.update_layout(
    xaxis_title="Customer Segment",
    yaxis_title="Number of Customers",
    showlegend=False
)

st.plotly_chart(
    fig_segment,
    width="stretch"
)


# ---------------------------------------------------------
# CUSTOMER VALUE SCATTER
# ---------------------------------------------------------
st.markdown(
    '<div class="section-title">💎 Customer Value Analysis</div>',
    unsafe_allow_html=True
)

fig_scatter = px.scatter(
    filtered_df,
    x="annual_income",
    y="spending_score",
    size="purchase_frequency",
    color="segment",
    hover_name="customer_id",
    hover_data=[
        "age",
        "gender",
        "purchase_frequency",
        "avg_order_value",
        "preferred_category"
    ],
    title="Income vs Spending Score",
    labels={
        "annual_income": "Annual Income (₹)",
        "spending_score": "Spending Score"
    }
)

st.plotly_chart(
    fig_scatter,
    width="stretch"
)


# ---------------------------------------------------------
# PURCHASE BEHAVIOUR
# ---------------------------------------------------------
st.markdown(
    '<div class="section-title">🛒 Purchase Behaviour</div>',
    unsafe_allow_html=True
)

behaviour_col1, behaviour_col2 = st.columns(2)


with behaviour_col1:

    fig_frequency = px.box(
        filtered_df,
        x="segment",
        y="purchase_frequency",
        color="segment",
        title="Purchase Frequency by Segment",
        labels={
            "purchase_frequency": "Purchases per Year",
            "segment": "Customer Segment"
        }
    )

    st.plotly_chart(
        fig_frequency,
        width="stretch"
    )


with behaviour_col2:

    fig_order = px.box(
        filtered_df,
        x="segment",
        y="avg_order_value",
        color="segment",
        title="Average Order Value by Segment",
        labels={
            "avg_order_value": "Average Order Value (₹)",
            "segment": "Customer Segment"
        }
    )

    st.plotly_chart(
        fig_order,
        width="stretch"
    )


# ---------------------------------------------------------
# CATEGORY PREFERENCES
# ---------------------------------------------------------
st.markdown(
    '<div class="section-title">🛍️ Category Preferences</div>',
    unsafe_allow_html=True
)

category_data = (
    filtered_df.groupby(
        ["segment", "preferred_category"]
    )
    .size()
    .reset_index(name="customers")
)

fig_category = px.bar(
    category_data,
    x="preferred_category",
    y="customers",
    color="segment",
    barmode="group",
    title="Preferred Categories by Customer Segment",
    labels={
        "preferred_category": "Preferred Category",
        "customers": "Number of Customers"
    }
)

st.plotly_chart(
    fig_category,
    width="stretch"
)


# ---------------------------------------------------------
# DEMOGRAPHIC ANALYSIS
# ---------------------------------------------------------
st.markdown(
    '<div class="section-title">👤 Demographic Analysis</div>',
    unsafe_allow_html=True
)

demo_col1, demo_col2 = st.columns(2)


with demo_col1:

    gender_data = (
        filtered_df.groupby(
            ["segment", "gender"]
        )
        .size()
        .reset_index(name="customers")
    )

    fig_gender = px.bar(
        gender_data,
        x="segment",
        y="customers",
        color="gender",
        barmode="group",
        title="Gender Distribution by Segment"
    )

    st.plotly_chart(
        fig_gender,
        width="stretch"
    )


with demo_col2:

    fig_age = px.box(
        filtered_df,
        x="segment",
        y="age",
        color="segment",
        title="Age Distribution by Segment",
        labels={
            "age": "Age",
            "segment": "Customer Segment"
        }
    )

    st.plotly_chart(
        fig_age,
        width="stretch"
    )


# ---------------------------------------------------------
# SEGMENT SUMMARY TABLE
# ---------------------------------------------------------
st.markdown(
    '<div class="section-title">📋 Segment Summary</div>',
    unsafe_allow_html=True
)

summary = (
    filtered_df
    .groupby("segment")
    .agg(
        Customers=("customer_id", "count"),
        Avg_Age=("age", "mean"),
        Avg_Income=("annual_income", "mean"),
        Avg_Spending_Score=("spending_score", "mean"),
        Avg_Purchase_Frequency=("purchase_frequency", "mean"),
        Avg_Order_Value=("avg_order_value", "mean")
    )
    .reset_index()
)

summary["Avg_Age"] = summary["Avg_Age"].round(1)
summary["Avg_Income"] = summary["Avg_Income"].round(0)
summary["Avg_Spending_Score"] = (
    summary["Avg_Spending_Score"].round(1)
)
summary["Avg_Purchase_Frequency"] = (
    summary["Avg_Purchase_Frequency"].round(1)
)
summary["Avg_Order_Value"] = (
    summary["Avg_Order_Value"].round(0)
)

st.dataframe(
    summary,
    width="stretch",
    hide_index=True
)


# ---------------------------------------------------------
# CUSTOMER DATA
# ---------------------------------------------------------
with st.expander("🔍 View Customer-Level Segmentation Data"):

    display_columns = [
        "customer_id",
        "age",
        "gender",
        "annual_income",
        "spending_score",
        "purchase_frequency",
        "avg_order_value",
        "preferred_category",
        "segment"
    ]

    st.dataframe(
        filtered_df[display_columns],
        width="stretch",
        hide_index=True
    )


# ---------------------------------------------------------
# KEY INSIGHTS
# ---------------------------------------------------------
st.markdown(
    '<div class="section-title">💡 Key Insights</div>',
    unsafe_allow_html=True
)

best_spending_segment = (
    filtered_df.groupby("segment")["spending_score"]
    .mean()
    .idxmax()
)

best_frequency_segment = (
    filtered_df.groupby("segment")["purchase_frequency"]
    .mean()
    .idxmax()
)

highest_income_segment = (
    filtered_df.groupby("segment")["annual_income"]
    .mean()
    .idxmax()
)

insight1, insight2, insight3 = st.columns(3)

with insight1:
    st.success(
        f"⭐ Highest average spending: "
        f"**{best_spending_segment}**"
    )

with insight2:
    st.success(
        f"🛒 Highest purchase frequency: "
        f"**{best_frequency_segment}**"
    )

with insight3:
    st.success(
        f"💰 Highest average income: "
        f"**{highest_income_segment}**"
    )


# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------
st.markdown("---")

st.caption(
    "Customer Segmentation Project | "
    "Python • Pandas • Scikit-learn • Plotly • Streamlit"
)