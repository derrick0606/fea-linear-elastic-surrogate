import streamlit as st
import numpy as np
import torch 
import torch.nn as nn
import joblib
import pandas as pd

# load the model
model = nn.Sequential(
    nn.Linear(7, 64),
    nn.ReLU(),
    nn.Linear(64, 64),
    nn.ReLU(),
    nn.Linear(64, 2)
)
model.load_state_dict(torch.load("models/mlp_state_dict.pt"))
x_scaler = joblib.load("models/x_scaler.pkl")
y_scaler = joblib.load("models/y_scaler.pkl")

#title 
st.title("Surrogate FEA Model - compression prediction")

#build slider 
Lx = st.slider("Lx (m)", min_value = 0.01, max_value = 0.1, value = 0.05, step = 0.005)
Ly = st.slider("Ly (m)", min_value = 0.01, max_value = 0.1, value = 0.05, step = 0.005)
Lz = st.slider("Lz (m)", min_value = 0.01, max_value = 0.1, value = 0.05, step = 0.005)
Material_options = {"Steel - E = 200e9, nu = 0.3": (200e9, 0.3), 
"Aluminum - E = 70e9, nu = 0.33": (70e9, 0.33), 
"Titanium - E = 116e9, nu = 0.34": (116e9, 0.34)}
Material = st.selectbox("Material", options=list(Material_options.keys()))
E, nu = Material_options[Material]
F = st.slider("Applied_load (N)", min_value = 100, max_value = 10000, value = 5000, step = 100)

#Aspect Ratio and Nominal Stress 99 precentile warning 
ar = max(Lx, Ly, Lz) / min(Lx, Ly, Lz)
ns = F / (Lx * Ly)
if ar>= 8.517:
    st.warning(f"aspect ratio of {ar:.2f} is above the 99th percentile of the training data, predictions maybe inaccurate")
if ns >= 19678051.4:
    st.warning(f"nominal stress of {ns:.2f} Pa is above the 99th percentile of the traning data, predictions maybe inaccurate")
#build input
case = pd.DataFrame({"Lx":[Lx], "Ly":[Ly], "Lz":[Lz], "E":[E], "nu":[nu], "load":[-F]})
case["nominal_stress"] = case["load"] / (case["Lx"]*case["Ly"])

#prediction from model 
case_scaled = x_scaler.transform(case)
case_tensor = torch.tensor(case_scaled, dtype=torch.float32)
with torch.no_grad():
    pred_scaled = model(case_tensor)
pred = 10**y_scaler.inverse_transform(pred_scaled.numpy())

max_disp = pred[0,0]
max_vm = pred[0,1]

st.write(f"Predicted max displacement: {max_disp:.3e} m")
st.write(f"Predicted max von Mises stress: {max_vm:.3e} Pa")