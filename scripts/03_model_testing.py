import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

print("1. Loading Test Data and Models...")
_, X_test_scaled, _, y_test = joblib.load('../data/processed_data.pkl')
rf_model = joblib.load('../models/rf_model.pkl')

def evaluate_model(model, X_test, y_test, model_name):
    print(f"\n{'='*40}")
    print(f" EVALUATION REPORT: {model_name}")
    print(f"{'='*40}")
    
    predictions = model.predict(X_test)
    acc = accuracy_score(y_test, predictions)
    
    print(f"Accuracy: {acc * 100:.2f}%\n")
    print("Classification Report:")
    print(classification_report(y_test, predictions, target_names=['No Drought', 'Moderate', 'Severe']))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

print("2. Running Tests...")
evaluate_model(rf_model, X_test_scaled, y_test, "Random Forest")