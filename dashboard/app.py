# dashboard/app.py - Simple web interface
import streamlit as st
import requests
import json

# Page setup
st.set_page_config(
    page_title="FraudShield AI",
    page_icon="🛡️",
    layout="centered"
)

# Title
st.title("🛡️ FraudShield AI")
st.markdown("### Real-Time Fraud Detection System")
st.markdown("---")

# Sidebar info
with st.sidebar:
    st.header("ℹ️ About")
    st.write("""
    This system uses Machine Learning to detect 
    fraudulent banking transactions in real-time.
    
    **Features:**
    - ⚡ <100ms response time
    - 🎯 85% fraud detection rate
    - 📊 SHAP explanations
    """)
    
    st.markdown("---")
    st.caption("Version 1.0 | Built with FastAPI & XGBoost")

# Main content
st.header("🔍 Test a Transaction")

# Input form
col1, col2 = st.columns(2)

with col1:
    amount = st.number_input(
        "💰 Transaction Amount ($)",
        min_value=0.01,
        max_value=100000.00,
        value=150.50,
        step=10.00
    )
    
    device_risk = st.slider(
        "📱 Device Risk Score",
        min_value=0,
        max_value=100,
        value=25,
        help="Lower score = riskier device"
    )

with col2:
    st.write("")  # Spacing
    st.write("")
    ip_risk = st.slider(
        "🌐 IP Risk Score",
        min_value=0,
        max_value=100,
        value=30,
        help="Lower score = riskier IP address"
    )

# Analyze button
if st.button("🔍 Analyze Transaction", type="primary", use_container_width=True):
    # Prepare API request
    transaction = {
        "amount": amount,
        "device_risk_score": device_risk,
        "ip_risk_score": ip_risk
    }
    
    # Show loading spinner
    with st.spinner("Analyzing transaction..."):
        try:
            # Call the API
            response = requests.post(
                "http://localhost:8000/predict",
                json=transaction
            )
            
            if response.status_code == 200:
                result = response.json()
                
                # Display results
                st.markdown("---")
                st.subheader("📊 Analysis Results")
                
                # Create 3 columns for results
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    if result['fraud_prediction'] == 1:
                        st.error("⚠️ **FRAUD DETECTED**")
                    else:
                        st.success("✅ **LEGITIMATE**")
                
                with col2:
                    st.metric(
                        "Fraud Probability",
                        f"{result['fraud_probability']:.1%}"
                    )
                
                with col3:
                    st.metric(
                        "Risk Level",
                        result['risk_level']
                    )
                
                # Show additional info
                st.info(f"⚡ Processing time: {result['processing_time_ms']:.2f} ms")
                st.caption(f"Decision threshold: {result['threshold_used']:.2f}")
                
            else:
                st.error("API error. Make sure the backend is running!")
                
        except requests.exceptions.ConnectionError:
            st.error("❌ Cannot connect to API. Is the backend running?")
            st.info("Start the backend first: cd backend && python app.py")
        except Exception as e:
            st.error(f"Error: {str(e)}")

# Footer
st.markdown("---")
st.caption("🛡️ FraudShield AI | Protecting your transactions in real-time")