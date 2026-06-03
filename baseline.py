import pandas as pd
df = pd.read_parquet("training_data/simulation_data.parquet")
df["nominal_stress"] = df["load"] / (df["Lx"] * df["Ly"])
X_raw = df[["Lx", "Ly", "Lz", "E", "nu", "load"]]
X_stretch = df[["Lx", "Ly", "Lz", "E", "nu", "load", "nominal_stress"]]
y = df[["max_disp", "max_vm"]]

print (df.shape)
print (df.head)
"""
from sklearn.model_selection import train_test_split
X_raw_train, X_raw_test, X_stretch_train, X_stretch_test,y_train, y_test = train_test_split(
    X_raw,
    X_stretch,
    y,
    test_size=0.2, 
    random_state=42)
from sklearn.linear_model import LinearRegression
raw_model = LinearRegression()
stretch_model = LinearRegression()
raw_model.fit(X_raw_train, y_train)
stretch_model.fit(X_stretch_train, y_train)
predictions_raw = raw_model.predict(X_raw_test)
predictions_stretch = stretch_model.predict(X_stretch_test)
from sklearn.metrics import r2_score
print(["raw R^2:", r2_score(y_test, predictions_raw, multioutput="raw_values")])
print(["stretch R^2:", r2_score(y_test, predictions_stretch, multioutput="raw_values")])
"""