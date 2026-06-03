import pandas as pd
import torch
import torch.nn as nn
import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from pathlib import Path

torch.manual_seed(42)
df = pd.read_parquet("training_data/simulation_data.parquet")
df["nominal_stress"] = df["load"] / (df["Lx"] * df["Ly"])
X = df[["Lx", "Ly", "Lz", "E", "nu", "load","nominal_stress"]]
y = np.log10(df[["max_disp", "max_vm"]])

X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
    X,
    y,
    test_size=0.2, 
    random_state=42
)

X_scaler = StandardScaler()
X_train_scaled = X_scaler.fit_transform(X_train_raw)
X_test_scaled = X_scaler.transform(X_test_raw)
y_scaler = StandardScaler()
y_train_scaled = y_scaler.fit_transform(y_train_raw)
y_test_scaled = y_scaler.transform(y_test_raw)

X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train_scaled, dtype=torch.float32)
X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test_scaled, dtype=torch.float32)

model = nn.Sequential(
    nn.Linear(7,64),
    nn.ReLU(),
    nn.Linear(64,64),
    nn.ReLU(),
    nn.Linear(64,2),
)

loss_fn = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr = 0.001)

loss_history = []
epochs = 3000
for epoch in range(epochs):
    predictions = model(X_train_tensor)
    loss = loss_fn(predictions, y_train_tensor)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    loss_history.append(loss.item())
"""
    if epoch % 100 == 0:
        print (epoch, loss.item())
"""

model.eval()
with torch.no_grad():
    test_predictions_scaled = model(X_test_tensor)
test_predictions = 10**y_scaler.inverse_transform(test_predictions_scaled.numpy())
y_test_actual = 10**y_test_raw.values
with torch.no_grad():
    train_predictions_scaled = model(X_train_tensor)
train_predictions = 10**y_scaler.inverse_transform(train_predictions_scaled.numpy())
y_train_actual = 10**y_train_raw.values

plt.plot(loss_history)
plt.xlabel("epoch"); plt.ylabel("MSE loss(scaled)")
plt.yscale("log")
plt.show()


mape_tast = np.mean(np.abs(test_predictions-y_test_actual)/np.abs(y_test_actual), axis = 0)*100
mape_train = np.mean(np.abs(train_predictions-y_train_actual)/np.abs(y_train_actual), axis = 0)*100
print ("Test MAPE [disp, vm]%:", mape_tast)
print(["test R^2:", r2_score(y_test_actual, test_predictions, multioutput="raw_values")])
print  ("Train MAPE [disp, vm]%:",mape_train)
print(["Train R^2:", r2_score(y_train_actual, train_predictions, multioutput="raw_values")])




model_dir=Path("models")
model_dir.mkdir(exist_ok=True)

torch.save(model.state_dict(), model_dir/"mlp_state_dict.pt")
joblib.dump(X_scaler, model_dir/"x_scaler.pkl")
joblib.dump(y_scaler, model_dir/"y_scaler.pkl")
print("saved")
