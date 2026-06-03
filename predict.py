import pandas as pd 
import torch 
import torch.nn as nn 
import joblib
from generate_nodes import format_inp_file
from job_status import check_job_status

model = nn.Sequential(
    nn.Linear(7,64),
    nn.ReLU(),
    nn.Linear(64,64),
    nn.ReLU(),
    nn.Linear(64,2),
)
model.load_state_dict(torch.load("models/mlp_state_dict.pt"))
x_scaler = joblib.load("models/x_scaler.pkl")
y_scaler = joblib.load("models/y_scaler.pkl")

# ---- new case ----- 
new_case = pd.DataFrame([{
    "Lx" : 0.1,
    "Ly" : 0.1,
    "Lz" : 0.01,
    "E"  : 200e9,
    "nu" : 0.3,
    "load" : -8675,
}])
new_case ["nominal_stress"] = new_case["load"]/(new_case["Lx"]*new_case["Ly"])
new_case_scaled = x_scaler.transform(new_case)
new_case_tensor = torch.tensor(new_case_scaled,dtype=torch.float32)
with torch.no_grad():
    prediction_scaled = model(new_case_tensor)
prediction = 10**y_scaler.inverse_transform(prediction_scaled.numpy())
print(prediction)
#print (new_case.values[:,:6])
Lx, Ly, Lz, E, nu, load = new_case[["Lx", "Ly", "Lz", "E", "nu", "load"]].iloc[0]

format_inp_file(8,8,8,Lx,Ly,Lz,E,nu,load,"N/A","pre_try.inp")
x,y = check_job_status("pre_try")
print (x,y)
