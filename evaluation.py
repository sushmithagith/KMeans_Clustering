import pandas as pd
import joblib

from sklearn.metrics import silhouette_score

# Load Data
df = pd.read_csv("data/Mall_Customers.csv")

X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

# Load scaler
scaler = joblib.load("models/scaler.pkl")
X_scaled = scaler.transform(X)

# Load model
kmeans = joblib.load("models/kmeans.pkl")

labels = kmeans.predict(X_scaled)

score = silhouette_score(X_scaled, labels)

print(f"Silhouette Score: {score:.4f}")