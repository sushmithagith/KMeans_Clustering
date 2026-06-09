import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="KMeans Clustering Dashboard",
    page_icon="📊",
    layout="wide"
)

# -----------------------------
# Custom CSS
# -----------------------------
st.markdown("""
<style>

.main{
background-color:#0E1117;
}

.big-font{
font-size:40px !important;
font-weight:bold;
color:#00F5FF;
text-align:center;
}

.sub-font{
font-size:18px;
text-align:center;
color:white;
}

.metric-box{
background:linear-gradient(
135deg,
#6A11CB,
#2575FC
);
padding:20px;
border-radius:15px;
color:white;
text-align:center;
}

.stButton>button{
background:linear-gradient(
90deg,
#ff416c,
#ff4b2b
);
color:white;
border:none;
border-radius:10px;
height:50px;
font-size:18px;
font-weight:bold;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------
# Load Model
# -----------------------------
kmeans = joblib.load("models/kmeans.pkl")
scaler = joblib.load("models/scaler.pkl")

# -----------------------------
# Load Data
# -----------------------------
df = pd.read_csv("data/Mall_Customers.csv")

# -----------------------------
# Header
# -----------------------------
st.markdown(
    "<p class='big-font'>🧠 Customer Segmentation Using KMeans</p>",
    unsafe_allow_html=True
)

st.markdown(
    "<p class='sub-font'>Machine Learning Based Customer Clustering Dashboard</p>",
    unsafe_allow_html=True
)

st.divider()

# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.image(
    "https://cdn-icons-png.flaticon.com/512/2103/2103633.png",
    width=150
)

st.sidebar.title("Customer Input")

income = st.sidebar.slider(
    "Annual Income (k$)",
    10,
    150,
    60
)

score = st.sidebar.slider(
    "Spending Score",
    1,
    100,
    50
)

# -----------------------------
# Prediction
# -----------------------------
if st.sidebar.button("Predict Cluster"):

    sample = np.array([[income, score]])

    sample_scaled = scaler.transform(sample)

    cluster = kmeans.predict(sample_scaled)[0]

    st.success(
        f"Customer belongs to Cluster {cluster}"
    )

# -----------------------------
# Cluster Visualization
# -----------------------------
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

scaled_X = scaler.transform(X)

df['Cluster'] = kmeans.predict(scaled_X)

fig = px.scatter(
    df,
    x='Annual Income (k$)',
    y='Spending Score (1-100)',
    color='Cluster',
    size_max=12,
    title="Customer Segments",
    template="plotly_dark"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# -----------------------------
# Statistics
# -----------------------------
col1,col2,col3 = st.columns(3)

with col1:
    st.metric(
        "Customers",
        len(df)
    )

with col2:
    st.metric(
        "Clusters",
        len(df["Cluster"].unique())
    )

with col3:
    st.metric(
        "Average Income",
        round(df["Annual Income (k$)"].mean(),2)
    )

# -----------------------------
# Dataset View
# -----------------------------
st.subheader("Dataset Preview")

st.dataframe(
    df.head(20),
    use_container_width=True
)

# -----------------------------
# Cluster Centers
# -----------------------------
st.subheader("Cluster Centers")

centers = scaler.inverse_transform(
    kmeans.cluster_centers_
)

center_df = pd.DataFrame(
    centers,
    columns=[
        "Annual Income",
        "Spending Score"
    ]
)

st.dataframe(
    center_df,
    use_container_width=True
)

# -----------------------------
# Footer
# -----------------------------
st.markdown("---")

st.markdown(
f"""
<div style="
background: linear-gradient(90deg,#6A11CB,#2575FC);
padding:15px;
border-radius:12px;
text-align:center;
">
<h3 style="color:white;">
📊 Silhouette Score: {score:.4f}
</h3>
</div>
""",
unsafe_allow_html=True
)

with st.expander("ℹ️ What does Silhouette Score mean?"):
    st.write("""
    **Silhouette Score** measures how well the clustering algorithm has grouped the data.

    - **Closer to +1** → Clusters are well separated.
    - **Around 0** → Clusters overlap.
    - **Less than 0** → Many points may be in the wrong cluster.

    **Your Score:** {:.4f}

    This indicates that the customer groups are reasonably well separated and the K-Means model has formed meaningful clusters.
    """.format(score))