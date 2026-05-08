# create_model.py
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import joblib
import os

# Create artifacts folder if it doesn't exist
os.makedirs('artifacts', exist_ok=True)

print("Creating simple fraud detection model...")

# Create dummy training data
np.random.seed(42)
n_samples = 10000

# Features: amount, device_risk, ip_risk
X_train = np.random.randn(n_samples, 3)
y_train = (X_train[:, 0] * 0.5 + X_train[:, 1] * -0.3 + np.random.randn(n_samples) > 0).astype(int)

# Train model
model = RandomForestClassifier(n_estimators=50, random_state=42)
model.fit(X_train, y_train)

# Create and fit scaler
scaler = StandardScaler()
scaler.fit(X_train)

# Save model and scaler
joblib.dump(model, 'artifacts/xgb_model.pkl')
joblib.dump(scaler, 'artifacts/scaler.pkl')

# Save dummy encoders
joblib.dump({}, 'artifacts/label_encoders.pkl')
joblib.dump(['amount', 'device_risk_score', 'ip_risk_score'], 'artifacts/feature_columns.pkl')
joblib.dump(0.5, 'artifacts/optimal_threshold.pkl')

print("✅ Model created successfully!")
print("Files saved in 'artifacts' folder:")
print("  - xgb_model.pkl")
print("  - scaler.pkl")
print("  - label_encoders.pkl")
print("  - feature_columns.pkl")
print("  - optimal_threshold.pkl")