import streamlit as st
import pandas as pd
import joblib

# --- 1. SETUP & CONFIGURATION ---
# Switched to "wide" layout for a true dashboard feel
st.set_page_config(page_title="Drought Warning System", layout="wide")

# --- CUSTOM CSS INJECTION ---
# This overrides the default Streamlit styling to make it look professional
st.markdown("""
    <style>
    .main-header {
        background-color: #002b5b; /* Deep Navy Blue */
        padding: 25px;
        border-radius: 10px;
        margin-bottom: 30px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .main-header h1 {
        color: white;
        text-align: center;
        font-family: 'Georgia', serif;
        font-size: 2.2rem;
        margin: 0;
        padding-bottom: 5px;
    }
    .main-header p {
        color: #cbd5e1;
        text-align: center;
        font-size: 1.1rem;
        margin: 0;
    }
    /* Make the predict button match your presentation's green accent */
    div.stButton > button:first-child {
        background-color: #008170;
        color: white;
        border: none;
        height: 50px;
        font-size: 18px;
        font-weight: bold;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.2);
        transition: all 0.3s ease;
    }
    div.stButton > button:first-child:hover {
        background-color: #006356;
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.3);
    }
    </style>
""", unsafe_allow_html=True)

# Load the saved model and scaler
@st.cache_resource
def load_assets():
    model = joblib.load('../models/rf_model.pkl')
    scaler = joblib.load('../models/scaler.pkl')
    return model, scaler

rf_model, scaler = load_assets()

# --- 2. HEADER SECTION ---
# Using the custom HTML header instead of default Streamlit title
st.markdown("""
    <div class="main-header">
        <h1>Nigeria Early Drought Warning System</h1>
        <p>Predictive Machine Learning Framework for Agricultural Resilience</p>
    </div>
""", unsafe_allow_html=True)

# --- 3. DASHBOARD LAYOUT ---
# Split the screen into two columns: Left for Inputs, Right for Results
col_inputs, col_divider, col_results = st.columns([1, 0.1, 1.2])

with col_inputs:
    st.subheader("System Parameters")
    st.write("Adjust the environmental variables below:")
    
    precipitation = st.number_input("Precipitation (90-day sum in mm)", min_value=0.0, max_value=500.0, value=120.0, step=5.0)
    temperature = st.number_input("Temperature (°C)", min_value=10.0, max_value=50.0, value=32.0, step=0.5)
    ndvi = st.number_input("Vegetation Health (NDVI)", min_value=0.0, max_value=1.0, value=0.45, step=0.05)
    soil_moisture = st.number_input("Root Zone Soil Moisture (%)", min_value=0.0, max_value=100.0, value=25.0, step=1.0)

with col_results:
    st.subheader("Real-Time Prediction Engine")
    st.write("Click below to execute the Random Forest classification:")
    
    # Add a little spacing before the button
    st.write("") 
    
    if st.button("Execute Risk Assessment", use_container_width=True):
        
        # Package the user inputs
        input_data = pd.DataFrame({
            'precipitation': [precipitation],
            'temperature': [temperature],
            'ndvi': [ndvi],
            'soil_moisture': [soil_moisture]
        })
        
        # Scale and Predict
        scaled_data = scaler.transform(input_data)
        prediction = rf_model.predict(scaled_data)[0]
        
        # Display Results inside a clean, bordered box
        st.write("---")
        st.subheader("Model Output")
        
        if prediction == 0:
            st.success("**CLASSIFICATION: NORMAL**\n\nNo significant drought risk detected. Current environmental conditions are stable and conducive for agriculture.")
        elif prediction == 1:
            st.warning("**CLASSIFICATION: MODERATE DROUGHT WARNING**\n\nPrecipitation deficit and vegetation stress detected. Proactive water management measures are advised.")
        elif prediction == 2:
            st.error("**CLASSIFICATION: SEVERE DROUGHT ALERT**\n\nCritical water deficit and high temperatures identified. Immediate agricultural intervention required to prevent total crop loss.")
    else:
        st.info("Awaiting execution... Adjust parameters on the left and run the model.")