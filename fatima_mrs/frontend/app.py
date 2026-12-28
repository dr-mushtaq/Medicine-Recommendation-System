"""
Modern Medicine Recommendation System - Streamlit Frontend
"""
import streamlit as st
import requests
import pandas as pd
from datetime import datetime
import json
import os

# Page configuration
st.set_page_config(
    page_title="MRS - Medicine Recommendation",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# API configuration - use backend hostname for Docker
API_URL = "http://backend:8000"

# Retry configuration
def make_request(method, endpoint, json_data=None, timeout=15, retries=3):
    """Make HTTP request with retry logic"""
    import time
    url = f"{API_URL}{endpoint}"

    for attempt in range(retries):
        try:
            if method == "POST":
                response = requests.post(url, json=json_data, timeout=timeout)
            else:
                response = requests.get(url, timeout=timeout)
            return response
        except requests.exceptions.ConnectionError as e:
            if attempt < retries - 1:
                wait_time = 2 ** attempt  # Exponential backoff
                st.warning(f"Connecting to server (attempt {attempt + 1}/{retries})...")
                time.sleep(wait_time)
            else:
                raise
        except requests.exceptions.Timeout:
            if attempt < retries - 1:
                st.warning(f"Connection timeout, retrying...")
                time.sleep(2)
            else:
                raise

    return None

# Modern CSS styling
st.markdown("""
<style>
:root {
    --primary: #667eea;
    --secondary: #764ba2;
    --success: #4CAF50;
    --warning: #ff9800;
    --danger: #f44336;
    --light: #f5f7fa;
    --dark: #2c3e50;
}

* {
    margin: 0;
    padding: 0;
}

body {
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    min-height: 100vh;
}

.main-header {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    padding: 40px 20px;
    border-radius: 15px;
    color: white;
    text-align: center;
    margin-bottom: 30px;
    box-shadow: 0 10px 30px rgba(0,0,0,0.2);
}

.main-header h1 {
    font-size: 2.5rem;
    margin-bottom: 10px;
    font-weight: 700;
}

.main-header p {
    font-size: 1.1rem;
    opacity: 0.9;
}

.disclaimer-box {
    background: linear-gradient(135deg, #fff3cd 0%, #ffe69c 100%);
    border-left: 5px solid #ff9800;
    padding: 20px;
    border-radius: 10px;
    margin: 20px 0;
    color: #856404;
    font-weight: 500;
}

.prediction-card {
    background: white;
    padding: 25px;
    border-radius: 12px;
    border-left: 5px solid #667eea;
    margin: 15px 0;
    box-shadow: 0 5px 15px rgba(0,0,0,0.1);
    transition: all 0.3s ease;
}

.prediction-card:hover {
    box-shadow: 0 10px 25px rgba(0,0,0,0.15);
    transform: translateY(-2px);
}

.condition-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 15px;
    padding-bottom: 15px;
    border-bottom: 2px solid #f0f0f0;
}

.condition-name {
    font-size: 1.5rem;
    font-weight: 700;
    color: #2c3e50;
}

.confidence-badge {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    padding: 8px 16px;
    border-radius: 20px;
    font-weight: 600;
    font-size: 0.95rem;
}

.medicine-item {
    background: #f8f9fa;
    padding: 15px;
    border-radius: 8px;
    margin: 10px 0;
    border-left: 4px solid #4CAF50;
}

.medicine-name {
    font-size: 1.1rem;
    font-weight: 600;
    color: #2c3e50;
    margin-bottom: 5px;
}

.medicine-dosage {
    color: #666;
    font-size: 0.95rem;
    margin: 5px 0;
}

.fda-badge {
    display: inline-block;
    background: #4CAF50;
    color: white;
    padding: 4px 12px;
    border-radius: 15px;
    font-size: 0.85rem;
    font-weight: 600;
    margin-top: 8px;
}

.history-item {
    background: white;
    padding: 15px;
    border-radius: 10px;
    margin: 10px 0;
    border-left: 4px solid #667eea;
    cursor: pointer;
    transition: all 0.3s ease;
}

.history-item:hover {
    background: #f5f7fa;
    box-shadow: 0 5px 15px rgba(0,0,0,0.1);
}

.chat-input-container {
    position: sticky;
    bottom: 0;
    background: white;
    padding: 20px;
    border-radius: 12px;
    box-shadow: 0 -5px 15px rgba(0,0,0,0.1);
    margin-top: 20px;
}

.input-row {
    display: flex;
    gap: 10px;
    margin-bottom: 10px;
}

.metric-card {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    padding: 20px;
    border-radius: 10px;
    text-align: center;
    box-shadow: 0 5px 15px rgba(0,0,0,0.1);
}

.metric-value {
    font-size: 2rem;
    font-weight: 700;
    margin: 10px 0;
}

.metric-label {
    font-size: 0.9rem;
    opacity: 0.9;
}

.tab-content {
    background: white;
    padding: 25px;
    border-radius: 12px;
    box-shadow: 0 5px 15px rgba(0,0,0,0.1);
}

.empty-state {
    text-align: center;
    padding: 60px 20px;
    color: #999;
}

.empty-state-icon {
    font-size: 4rem;
    margin-bottom: 20px;
}

.success-message {
    background: #d4edda;
    border: 1px solid #c3e6cb;
    color: #155724;
    padding: 15px;
    border-radius: 8px;
    margin: 10px 0;
}

.error-message {
    background: #f8d7da;
    border: 1px solid #f5c6cb;
    color: #721c24;
    padding: 15px;
    border-radius: 8px;
    margin: 10px 0;
}
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'history' not in st.session_state:
    st.session_state.history = []

if 'current_predictions' not in st.session_state:
    st.session_state.current_predictions = None

# Main header
st.markdown("""
<div class="main-header">
    <h1>💊 Medicine Recommendation System</h1>
    <p>AI-Powered Healthcare Assistant</p>
</div>
""", unsafe_allow_html=True)

# Disclaimer
st.markdown("""
<div class="disclaimer-box">
    <strong>⚠️ IMPORTANT DISCLAIMER</strong><br>
    This system provides educational information only and is <strong>NOT a substitute for professional medical advice</strong>.
    Always consult a licensed physician before taking any medication. In case of emergency, call 911 immediately.
</div>
""", unsafe_allow_html=True)

# Sidebar navigation
with st.sidebar:
    st.markdown("### 🧭 Navigation")
    page = st.radio(
        "Select an option:",
        ["💬 Chat Assistant", "⚡ Quick Prediction", "📜 History", "ℹ️ About"],
        label_visibility="collapsed"
    )

    st.divider()

    # Quick stats
    if st.session_state.history:
        st.markdown("### 📊 Quick Stats")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Total Queries", len(st.session_state.history))
        with col2:
            st.metric("Today", len([h for h in st.session_state.history if datetime.now().date() == datetime.fromisoformat(h['timestamp']).date()]))

    st.divider()

    if st.button("🗑️ Clear History", use_container_width=True):
        st.session_state.history = []
        st.success("History cleared!")
        st.rerun()

# Page routing
if page == "💬 Chat Assistant":
    st.markdown("### 💬 Chat with Medical Assistant")

    col1, col2 = st.columns([4, 1])
    with col1:
        user_message = st.text_input(
            "Describe your symptoms:",
            placeholder="e.g., I have fever and headache for 2 days",
            key="chat_input"
        )
    with col2:
        send_btn = st.button("Send", use_container_width=True, type="primary")

    if send_btn and user_message:
        with st.spinner("🔍 Analyzing symptoms..."):
            try:
                response = requests.post(
                    f"{API_URL}/api/v1/chat",
                    json={"message": user_message},
                    timeout=10
                )

                if response.status_code == 200:
                    data = response.json()

                    # Add to history
                    history_item = {
                        "type": "chat",
                        "message": user_message,
                        "response": data,
                        "timestamp": datetime.now().isoformat()
                    }
                    st.session_state.history.insert(0, history_item)

                    # Display response
                    st.markdown(f"**Assistant:** {data['conversational_response']}")

                    # Display predictions
                    if data.get('predictions'):
                        st.divider()
                        st.markdown("### 📋 Possible Conditions & Medicines")

                        for i, pred in enumerate(data['predictions'], 1):
                            with st.container():
                                st.markdown(f"""
                                <div class="prediction-card">
                                    <div class="condition-header">
                                        <div class="condition-name">{i}. {pred['disease_name']}</div>
                                        <div class="confidence-badge">{pred['confidence_score']:.0%}</div>
                                    </div>
                                """, unsafe_allow_html=True)

                                if pred['medicines']:
                                    st.markdown("**Recommended Medicines:**")
                                    for med in pred['medicines']:
                                        st.markdown(f"""
                                        <div class="medicine-item">
                                            <div class="medicine-name">💊 {med['medicine_name']}</div>
                                            <div class="medicine-dosage"><strong>Dosage:</strong> {med['dosage_guidelines']}</div>
                                            <div>{'<span class="fda-badge">✅ FDA Approved</span>' if med['fda_approved'] else ''}</div>
                                        </div>
                                        """, unsafe_allow_html=True)
                                else:
                                    st.info("No medicines found for this condition")

                                st.markdown("</div>", unsafe_allow_html=True)

                    st.success("✅ Analysis complete!")
                else:
                    st.error(f"❌ Error: {response.json().get('detail', 'Unknown error') if response else 'No response'}")

            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
                st.error("❌ Cannot connect to backend server. Retries exhausted. Please try again later.")
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")

elif page == "⚡ Quick Prediction":
    st.markdown("### ⚡ Quick Symptom Analysis")

    # Symptom selection
    col1, col2 = st.columns(2)

    with col1:
        symptoms = st.multiselect(
            "Select your symptoms:",
            options=[
                "fever", "cough", "headache", "body pain", "fatigue",
                "chest pain", "shortness of breath", "nausea", "vomiting",
                "diarrhea", "runny nose", "sneezing", "sore throat",
                "high blood pressure", "anxiety", "depression", "flu", "cold"
            ],
            help="Select one or more symptoms"
        )

    with col2:
        age = st.number_input("Age (optional):", min_value=0, max_value=150, value=None)

    col1, col2, col3 = st.columns(3)
    with col2:
        predict_btn = st.button("🔍 Analyze", use_container_width=True, type="primary")

    if predict_btn and symptoms:
        with st.spinner("🔍 Processing..."):
            try:
                response = requests.post(
                    f"{API_URL}/api/v1/predict",
                    json={
                        "symptoms": symptoms,
                        "age": age if age else None
                    },
                    timeout=10
                )

                if response.status_code == 200:
                    result = response.json()

                    # Add to history
                    history_item = {
                        "type": "predict",
                        "symptoms": symptoms,
                        "result": result,
                        "timestamp": datetime.now().isoformat()
                    }
                    st.session_state.history.insert(0, history_item)

                    # Display metrics
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.markdown(f"""
                        <div class="metric-card">
                            <div class="metric-label">Predicted Condition</div>
                            <div class="metric-value">{result['predicted_disease']}</div>
                        </div>
                        """, unsafe_allow_html=True)
                    with col2:
                        st.markdown(f"""
                        <div class="metric-card">
                            <div class="metric-label">Confidence</div>
                            <div class="metric-value">{result['confidence_score']:.0%}</div>
                        </div>
                        """, unsafe_allow_html=True)
                    with col3:
                        st.markdown(f"""
                        <div class="metric-card">
                            <div class="metric-label">Medicines</div>
                            <div class="metric-value">{len(result['medicines'])}</div>
                        </div>
                        """, unsafe_allow_html=True)

                    st.divider()
                    st.warning(result['disclaimer'])

                    # Medicines
                    if result['medicines']:
                        st.markdown("### 💊 Recommended Medicines")
                        for med in result['medicines']:
                            with st.expander(f"**{med['medicine_name']}** {'✅' if med['fda_approved'] else ''}"):
                                st.write(f"**Dosage:** {med['dosage_guidelines']}")
                                if med['side_effects']:
                                    st.write(f"**Side Effects:** {med['side_effects']}")
                                st.write(f"**FDA Approved:** {'✅ Yes' if med['fda_approved'] else '❌ No'}")

                    st.success("✅ Analysis complete!")
                else:
                    st.error(f"❌ {response.json().get('detail', 'Error occurred') if response else 'No response'}")

            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
                st.error("❌ Cannot connect to backend server. Retries exhausted. Please try again later.")
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")

    elif predict_btn:
        st.warning("⚠️ Please select at least one symptom")

elif page == "📜 History":
    st.markdown("### 📜 Query History")

    if not st.session_state.history:
        st.markdown("""
        <div class="empty-state">
            <div class="empty-state-icon">📭</div>
            <h3>No History Yet</h3>
            <p>Your queries will appear here</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        for i, item in enumerate(st.session_state.history):
            with st.expander(f"**{item['type'].title()}** - {datetime.fromisoformat(item['timestamp']).strftime('%Y-%m-%d %H:%M')}"):
                if item['type'] == 'chat':
                    st.write(f"**You:** {item['message']}")
                    st.write(f"**Assistant:** {item['response']['conversational_response']}")
                else:
                    st.write(f"**Symptoms:** {', '.join(item['symptoms'])}")
                    st.write(f"**Result:** {item['result']['predicted_disease']} ({item['result']['confidence_score']:.0%})")

elif page == "ℹ️ About":
    st.markdown("### ℹ️ About This System")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        #### 🎯 Purpose
        This AI-powered Medicine Recommendation System is designed to:
        - Analyze patient symptoms using NLP
        - Predict possible diseases/conditions
        - Recommend appropriate medicines
        - Provide educational health information

        #### 🔬 Technology
        - **Backend:** FastAPI (Python)
        - **ML/NLP:** Scikit-learn, XGBoost, Database Mapping
        - **Frontend:** Streamlit
        - **Database:** PostgreSQL, MongoDB
        - **Deployment:** Docker
        """)

    with col2:
        st.markdown("""
        #### ⚠️ Important Notes
        - **NOT a medical diagnosis tool**
        - **For educational purposes only**
        - Always consult healthcare professionals
        - Emergency? Call 911 immediately

        #### 📈 System Capabilities
        - **30+ Diseases:** Comprehensive medical database
        - **100+ Symptom Mappings:** Accurate symptom analysis
        - **Real-time Processing:** Fast response times
        - **Multi-condition Detection:** Identifies multiple possible conditions
        """)

    st.divider()

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Diseases", "30+")
    with col2:
        st.metric("Medicines", "25+")
    with col3:
        st.metric("Symptoms", "100+")
