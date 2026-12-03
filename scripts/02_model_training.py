import joblib
from sklearn.ensemble import RandomForestClassifier

print("1. Loading Processed Data...")
X_train_scaled, X_test_scaled, y_train, y_test = joblib.load('../data/processed_data.pkl')

print("2. Training Random Forest Model...")
rf_model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
rf_model.fit(X_train_scaled, y_train)

print("4. Saving Trained Models...")
joblib.dump(rf_model, '../models/rf_model.pkl')

print("Model Training Complete. Ready for Testing.")