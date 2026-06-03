import pandas as pd, numpy as np, torch, torch.nn as nn, joblib
import matplotlib.pyplot as plt 
from sklearn.model_selection import train_test_split
#rebuild dataset
df = pd.read_parquet("training_data/simulation_data.parquet")
df["nominal_stress"] = df["load"] / (df["Lx"]*df["Ly"])
X = df[["Lx","Ly","Lz","E","nu","load","nominal_stress"]]
y = np.log10(df[["max_disp","max_vm"]])
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2, random_state=42)
#load model and scalers
model = nn.Sequential(nn.Linear(7,64), nn.ReLU(), nn.Linear(64,64), nn.ReLU(), nn.Linear(64,2))
model.load_state_dict(torch.load("models/mlp_state_dict.pt"))
x_scaler = joblib.load("models/x_scaler.pkl")
y_scaler = joblib.load("models/y_scaler.pkl")
#predict test case
model.eval()
with torch.no_grad():
    pred = 10**y_scaler.inverse_transform(
        model(torch.tensor(x_scaler.transform(X_test), 
        dtype=torch.float32)).numpy())

true_disp = 10**y_test["max_disp"].values
true_vm = 10**y_test["max_vm"].values
pred_disp = pred[:,0]
pred_vm = pred[:,1]
#plot error per case
pct_err_disp = ((np.abs(pred_disp)-np.abs(true_disp))/np.abs(true_disp))*100
pct_err_vm = ((np.abs(pred_vm)-np.abs(true_vm))/np.abs(true_vm))*100

#error per case plot for max_disp and max_vm 
fig, (ax1, ax2) = plt.subplots(1,2,figsize=(12,5))
ax1.scatter(true_disp,pct_err_disp,s=10)
ax1.set_xscale("log")
ax1.set_xlabel("true max_disp (m)")
ax1.set_ylabel("% error per case")
ax1.axhline(5, color="r", ls="--")
ax1.set_title("disp error")

ax2.scatter(true_vm,pct_err_vm,s=10)
ax2.set_xscale("log")
ax2.set_xlabel("true max_vm (Pa)")
ax2.set_ylabel("% error per case")
ax2.axhline(5, color="r", ls="--")
ax2.set_title("vm error")

plt.savefig("disp_vm_error_after_log.png")
plt.show()