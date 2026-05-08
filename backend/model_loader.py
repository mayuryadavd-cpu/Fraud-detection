# model_loader.py - Updated version
import joblib
import numpy as np
from pathlib import Path

class FraudDetector:
    def __init__(self, artifacts_path="../artifacts"):
        """Initialize the fraud detector"""
        self.artifacts_path = Path(artifacts_path)
        self.load_artifacts()
    
    def load_artifacts(self):
        """Load all the saved model files"""
        print("📂 Loading model files...")
        
        # Load the model
        self.model = joblib.load(self.artifacts_path / "xgb_model.pkl")
        
        # Load the scaler
        self.scaler = joblib.load(self.artifacts_path / "scaler.pkl")
        
        # Load the threshold
        try:
            self.threshold = joblib.load(self.artifacts_path / "optimal_threshold.pkl")
        except:
            self.threshold = 0.5
            print("⚠️ Using default threshold: 0.5")
        
        print("✅ Model loaded successfully!")
        print(f"📊 Model type: {type(self.model).__name__}")
        print(f"🎯 Decision threshold: {self.threshold}")
    
    def predict(self, transaction):
        """
        Predict if a transaction is fraudulent
        """
        # Extract features in the correct order
        features = np.array([
            transaction['amount'],
            transaction['device_risk_score'],
            transaction['ip_risk_score']
        ]).reshape(1, -1)
        
        # Scale features
        features_scaled = self.scaler.transform(features)
        
        # Get fraud probability
        fraud_prob = self.model.predict_proba(features_scaled)[0][1]
        
        # Apply threshold
        is_fraud = int(fraud_prob >= self.threshold)
        
        # Determine risk level
        if fraud_prob > 0.7:
            risk = "🔴 HIGH"
        elif fraud_prob > 0.3:
            risk = "🟡 MEDIUM"
        else:
            risk = "🟢 LOW"
        
        return {
            "fraud_probability": float(fraud_prob),
            "fraud_prediction": is_fraud,
            "risk_level": risk,
            "threshold_used": float(self.threshold)
        }