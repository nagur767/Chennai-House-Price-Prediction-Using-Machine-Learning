import streamlit as st
import pickle
import numpy as np
import pandas as pd

# ----------------------------
# Load Model & Features
# ----------------------------
model = pickle.load(open("house_price_pkl", "rb"))
features = pickle.load(open("features_final.pkl", "rb"))

# ❗ REMOVE TARGET COLUMN (IMPORTANT FIX)
features = [f for f in features if f != "sales_price"]

# ----------------------------
# Page Config
# ----------------------------
st.set_page_config(
    page_title="🏠 House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

# ----------------------------
# Custom CSS
# ----------------------------
st.markdown("""
<style>
.big-title {
    font-size:40px !important;
    font-weight:700;
    color:#2E86C1;
}
.card {
    padding:20px;
    border-radius:15px;
    background-color:#F8F9F9;
    box-shadow:2px 2px 10px rgba(0,0,0,0.1);
}
</style>
""", unsafe_allow_html=True)

# ----------------------------
# Header
# ----------------------------
st.markdown('<p class="big-title">🏠 House Price Prediction Dashboard</p>', unsafe_allow_html=True)
st.write("Enter property details and get instant prediction")

# ----------------------------
# Sidebar Inputs (Dynamic)
# ----------------------------
st.sidebar.header("📊 Property Inputs")

input_dict = {}

for feature in features:

    if feature == "house_age":
        input_dict[feature] = st.sidebar.slider("House Age", 0, 50, 5, key=feature)

    elif feature in ["area", "int_sqft"]:
        input_dict[feature] = st.sidebar.number_input(feature, value=1000, key=feature)

    elif feature in ["n_room", "n_bedroom", "n_bathroom"]:
        input_dict[feature] = st.sidebar.slider(feature, 1, 10, 2, key=feature)

    elif feature == "mzzone":
        val = st.sidebar.selectbox("Zone", ["Residential", "Commercial"], key=feature)
        input_dict[feature] = 1 if val == "Commercial" else 0

    elif feature == "buildtype_Commercial":
        val = st.sidebar.selectbox("Building Type (Commercial)", ["House", "Commercial"], key=feature)
        input_dict[feature] = 1 if val == "Commercial" else 0

    elif feature == "buildtype_House":
        val = st.sidebar.selectbox("Building Type (House)", ["House", "Commercial"], key=feature)
        input_dict[feature] = 1 if val == "House" else 0

    elif feature == "park_facil":
        val = st.sidebar.selectbox("Parking Facility", ["Yes", "No"], key=feature)
        input_dict[feature] = 1 if val == "Yes" else 0

    elif feature == "street":
        val = st.sidebar.selectbox("Street Type", ["Paved", "Gravel"], key=feature)
        input_dict[feature] = 1 if val == "Paved" else 0

    else:
        input_dict[feature] = st.sidebar.number_input(feature, value=0.0, key=feature)

# ----------------------------
# Convert Input to Array
# ----------------------------
input_data = np.array([list(input_dict.values())])

# Debug (optional - remove later)
# st.write("Input Shape:", input_data.shape)
# st.write("Features Count:", len(features))

# ----------------------------
# Layout
# ----------------------------
col1, col2 = st.columns([2, 1])

# ----------------------------
# Prediction Section
# ----------------------------
with col1:
    st.markdown("### 🔮 Prediction")

    if st.button("💰 Predict Price"):
        prediction = model.predict(input_data)[0]

        st.markdown(f"""
        <div class="card">
            <h2 style='color:green;'>Estimated Price</h2>
            <h1>₹ {prediction:,.2f}</h1>
        </div>
        """, unsafe_allow_html=True)

# ----------------------------
# Feature Importance Chart
# ----------------------------
with col2:
    st.markdown("### 📊 Feature Importance")

    imp_data = pd.DataFrame({
        "Feature": [
            "house_age","area","n_room","n_bedroom","int_sqft",
            "mzzone","buildtype_Commercial","park_facil",
            "street","n_bathroom","buildtype_House"
        ],
        "Importance": [
            0.552527,0.214899,0.137627,0.021847,0.020178,
            0.019259,0.010049,0.009385,0.007370,0.005741,0.000080
        ]
    })

    st.bar_chart(imp_data.set_index("Feature"))

# ----------------------------
# Input Summary
# ----------------------------
st.markdown("---")
st.markdown("### 📋 Input Summary")

summary_df = pd.DataFrame(input_data, columns=features)
st.dataframe(summary_df)

# ----------------------------
# Footer
# ----------------------------
st.markdown("---")
st.write("🚀 Built with Streamlit | By Shahul")