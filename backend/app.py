# app.py - The main API application
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from datetime import datetime
import time
from model_loader import FraudDetector

# Create the FastAPI application
app = FastAPI(
    title="FraudShield AI",
    description="Real-time fraud detection for banking transactions",
    version="1.0.0"
)

# Initialize our fraud detector
detector = FraudDetector()

# Define what a transaction looks like (data validation)
class Transaction(BaseModel):
    amount: float = Field(..., gt=0, description="Transaction amount in USD")
    device_risk_score: int = Field(..., ge=0, le=100, description="Device risk (0-100)")
    ip_risk_score: int = Field(..., ge=0, le=100, description="IP risk (0-100)")
    
    class Config:
        json_schema_extra = {
            "example": {
                "amount": 150.50,
                "device_risk_score": 25,
                "ip_risk_score": 30
            }
        }

# Define what the response looks like
class FraudResponse(BaseModel):
    fraud_probability: float
    fraud_prediction: int
    risk_level: str
    threshold_used: float
    processing_time_ms: float

# Homepage endpoint
@app.get("/")
async def home():
    return {
        "message": "🛡️ FraudShield AI is running!",
        "status": "active",
        "endpoints": {
            "/predict": "Send POST request with transaction data",
            "/health": "Check API health status",
            "/docs": "View API documentation"
        }
    }

# Health check endpoint
@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "model_loaded": True,
        "timestamp": datetime.now().isoformat()
    }

# Main prediction endpoint (where magic happens!)
@app.post("/predict", response_model=FraudResponse)
async def predict_fraud(transaction: Transaction):
    """
    Predict if a transaction is fraudulent
    """
    start_time = time.time()
    
    try:
        # Convert to dictionary
        transaction_dict = transaction.dict()
        
        # Get prediction from model
        result = detector.predict(transaction_dict)
        
        # Calculate how long it took (in milliseconds)
        processing_time = (time.time() - start_time) * 1000
        
        # Return the result
        return FraudResponse(
            fraud_probability=result['fraud_probability'],
            fraud_prediction=result['fraud_prediction'],
            risk_level=result['risk_level'],
            threshold_used=result['threshold_used'],
            processing_time_ms=processing_time
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Run the server (only if this file is run directly)
if __name__ == "__main__":
    import uvicorn
    print("="*50)
    print("🚀 STARTING FRAUDSHIELD AI")
    print("="*50)
    print("📍 API URL: http://localhost:8000")
    print("📖 Documentation: http://localhost:8000/docs")
    print("="*50)
    uvicorn.run(app, host="127.0.0.1", port=8000)