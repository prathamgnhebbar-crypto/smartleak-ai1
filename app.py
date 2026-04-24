import pandas as pd
import numpy as np
import streamlit as st
import time
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# -----------------------------
# Page Config + Styling
# -----------------------------
st.set_page_config(page_title="SmartLeak AI", layout="wide")

st.markdown("""
    <style>
    body {
        background-color: #0E1117;
        color: white;
    }
    .stApp {
        background-color: #0E1117;
    }
    </style>
""", unsafe_allow_html=True)

# -----------------------------
# 1. Generate Dataset
# -----------------------------
np.random.seed(42)
data_size = 2000

pressure = np.random.normal(50, 10, data_size)
flow = np.random.normal(200, 50, data_size)
zones = np.random.choice(['Zone A', 'Zone B', 'Zone C'], data_size)

leak = []
for p, f in zip(pressure, flow):
    if p < 40 and f > 230:
        leak.append(1)
    else:
        leak.append(0)

df = pd.DataFrame({
    'Pressure': pressure,
    'Flow': flow,
    'Zone': zones,
    'Leak': leak
})

# -----------------------------
# 2. Train Model
# -----------------------------
X = df[['Pressure', 'Flow']]
y = df['Leak']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = RandomForestClassifier()
model.fit(X_train, y_train)

accuracy = accuracy_score(y_test, model.predict(X_test))

# -----------------------------
# Header
# -----------------------------
st.title("🚰 SmartLeak AI")
st.markdown("### AI-Powered Urban Water Leakage Detection System")

# -----------------------------
# Sidebar Controls
# -----------------------------
st.sidebar.header("🔧 Control Panel")

zone_input = st.sidebar.selectbox("Select Zone", ['Zone A', 'Zone B', 'Zone C'])
pressure_input = st.sidebar.slider("Pressure (psi)", 0, 100, 50)
flow_input = st.sidebar.slider("Flow Rate (L/min)", 0, 500, 200)

# -----------------------------
# Prediction + Metrics
# -----------------------------
col1, col2, col3 = st.columns(3)

prob = model.predict_proba([[pressure_input, flow_input]])[0][1]
prediction = model.predict([[pressure_input, flow_input]])

# Leak status
with col1:
    st.subheader("🚨 Leak Status")
    if prediction[0] == 1:
        st.error("Leak Detected")
    else:
        st.success("No Leak")

# Probability
with col2:
    st.subheader("📊 Leak Probability")
    st.metric(label="Probability", value=f"{prob*100:.2f}%")

# Accuracy
with col3:
    st.subheader("🧠 Model Accuracy")
    st.metric(label="Accuracy", value=f"{accuracy*100:.2f}%")

# -----------------------------
# Water Loss Estimation
# -----------------------------
st.subheader("💸 Estimated Water Loss")

if prediction[0] == 1:
    loss = np.random.randint(500, 2000)
    cost = loss * 0.05
    st.error(f"💧 Water Loss: {loss} liters/hour")
    st.error(f"💰 Estimated Cost: ₹{cost:.2f}/hour")
else:
    st.success("No significant water loss detected")

# -----------------------------
# Map Visualization (Simulated)
# -----------------------------
st.subheader("🗺️ Zone Monitoring")

zone_map = {
    "Zone A": (13.1, 77.5),
    "Zone B": (13.2, 77.6),
    "Zone C": (13.3, 77.7)
}

map_df = pd.DataFrame({
    'lat': [zone_map[z][0] for z in zones[:50]],
    'lon': [zone_map[z][1] for z in zones[:50]]
})

st.map(map_df)

# -----------------------------
# Graph
# -----------------------------
st.subheader("📈 Pressure vs Flow Analysis")

fig, ax = plt.subplots()
ax.scatter(df['Pressure'], df['Flow'], alpha=0.5)
ax.set_xlabel("Pressure")
ax.set_ylabel("Flow")
st.pyplot(fig)

# -----------------------------
# Smart Alert Simulation
# -----------------------------
st.subheader("📱 Smart Alerts")

if prediction[0] == 1:
    st.warning(f"⚠️ Alert: Possible leak detected in {zone_input}")
    st.info("📩 SMS Sent to Maintenance Team (Simulated)")
else:
    st.info("System running normally")

# -----------------------------
# Real-Time Simulation
# -----------------------------
st.subheader("📡 Live Monitoring")

if st.button("Start Live Monitoring"):
    chart_data = pd.DataFrame(columns=["Pressure", "Flow"])
    chart = st.line_chart(chart_data)

    for i in range(20):
        sim_pressure = np.random.normal(50, 10)
        sim_flow = np.random.normal(200, 50)

        new_data = pd.DataFrame([[sim_pressure, sim_flow]], columns=["Pressure", "Flow"])
        chart.add_rows(new_data)

        pred = model.predict([[sim_pressure, sim_flow]])

        st.write(f"Zone: {zone_input} | Pressure: {sim_pressure:.2f} | Flow: {sim_flow:.2f}")

        if pred[0] == 1:
            st.error("⚠️ Leak Detected!")
        else:
            st.success("System Normal")

        time.sleep(0.5)