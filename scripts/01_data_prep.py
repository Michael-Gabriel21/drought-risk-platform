import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os

# Create directories if they don't exist
os.makedirs('../data', exist_ok=True)
os.makedirs('../models', exist_ok=True)

print("1. Generating/Loading Data...")
# Generating synthetic data for pipeline testing
np.random.seed(42)
num_records = 2000
df = pd.DataFrame({
    'precipitation': np.random.normal(50, 20, num_records),
    'temperature': np.random.normal(30, 3, num_records),
    'ndvi': np.random.uniform(0.1, 0.8, num_records),
    'soil_moisture': np.random.uniform(10, 40, num_records)
})

# 0 = No Drought, 1 = Moderate, 2 = Severe
conditions = [
    (df['precipitation'] < 30) & (df['temperature'] > 32) & (df['ndvi'] < 0.3),
    (df['precipitation'] < 45) & (df['temperature'] > 30)
]
df['drought_risk_label'] = np.select(conditions, [2, 1], default=0)

print("2. Preprocessing Data...")
X = df[['precipitation', 'temperature', 'ndvi', 'soil_moisture']]
y = df['drought_risk_label']

# Split 80% train, 20% test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale the data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("3. Saving Processed Data and Scaler...")
joblib.dump((X_train_scaled, X_test_scaled, y_train, y_test), '../data/processed_data.pkl')
joblib.dump(scaler, '../models/scaler.pkl')

print("Data Preparation Complete. Ready for Training.")