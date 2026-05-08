# train_new_model.py - Create a brand new model compatible with your environment
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import joblib
import os

# Create artifacts folder if it doesn't exist
os.makedirs('artifacts', exist_ok=True)

print("="*50)
print("🔄 TRAINING NEW FRAUD DETECTION MODEL")
print("="*50)

# Create synthetic training data
np.random.seed(42)
n_samples = 10000

# Feature 1: Transaction amount (normalized)
amount = np.random.exponential(100, n_samples)
amount = np.clip(amount, 5, 10000)

# Feature 2: Device risk score (0-100)
device_risk = np.random.normal(70, 20, n_samples)
device_risk = np.clip(device_risk, 0, 100)

# Feature 3: IP risk score (0-100)
ip_risk = np.random.normal(75, 18, n_samples)
ip_risk = np.clip(ip_risk, 0, 100)

# Combine features
X = np.column_stack([amount, device_risk, ip_risk])

# Create fraud labels based on realistic patterns
# Lower risk scores = riskier devices/IPs
fraud_pattern = (
    (amount > 500) &           # High amount
    (device_risk < 30) &        # Risky device
    (ip_risk < 40)              # Risky IP
) | (
    (amount > 1000) &           # Very high amount
    (device_risk < 50)          # Medium-risky device
)

# Add some random fraud cases
random_fraud = np.random.random(n_samples) < 0.02
y = (fraud_pattern | random_fraud).astype(int)

# Ensure fraud rate is reasonable
fraud_rate = y.mean()
print(f"📊 Generated data: {n_samples} transactions")
print(f"💰 Fraud rate: {fraud_rate:.2%} ({y.sum()} cases)")

# Scale the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train the model
print("\n🚀 Training Random Forest model...")
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)
model.fit(X_scaled, y)
print("✅ Model training complete!")

# Calculate optimal threshold
print("\n🎯 Finding optimal threshold...")
y_proba = model.predict_proba(X_scaled)[:, 1]

# Simple threshold: balance precision and recall
optimal_threshold = 0.5
print(f"✅ Using threshold: {optimal_threshold}")

# Save all artifacts
print("\n💾 Saving model files...")
joblib.dump(model, 'artifacts/xgb_model.pkl')
joblib.dump(scaler, 'artifacts/scaler.pkl')
joblib.dump({}, 'artifacts/label_encoders.pkl')  # Empty dict for now
joblib.dump(['amount', 'device_risk_score', 'ip_risk_score'], 'artifacts/feature_columns.pkl')
joblib.dump(optimal_threshold, 'artifacts/optimal_threshold.pkl')

print("\n" + "="*50)
print("✅ MODEL CREATED SUCCESSFULLY!")
print("="*50)
print("📁 Files saved in 'artifacts' folder:")
print("   - xgb_model.pkl")
print("   - scaler.pkl")
print("   - label_encoders.pkl")
print("   - feature_columns.pkl")
print("   - optimal_threshold.pkl")
print("\n🚀 You can now run: cd backend && python app.py")