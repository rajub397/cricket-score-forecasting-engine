import os, joblib, numpy as np, pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from features import RAW_COLS, build_features

df = pd.read_csv(os.path.join("data", "ipl_data.csv")).rename(columns={"non-striker": "non_striker"})
df = df.dropna(subset=RAW_COLS + ["total"])
df = df[df["overs"] >= 5.0].reset_index(drop=True)
X, y = build_features(df[RAW_COLS]), df["total"]
tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=42).split(X, y, df["mid"]))
X_tr, X_te, y_tr, y_te = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]

base = DummyRegressor().fit(X_tr, y_tr).predict(X_te)
print(f"Baseline -> MAE: {mean_absolute_error(y_te, base):.2f} runs | R2: {r2_score(y_te, base):.4f}")

pipe = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=100.0))]).fit(X_tr, y_tr)
p = pipe.predict(X_te)
print(f"Test MAE:  {mean_absolute_error(y_te, p):.2f} runs")
print(f"Test RMSE: {np.sqrt(mean_squared_error(y_te, p)):.2f} runs")
print(f"Test R2:   {r2_score(y_te, p):.4f}")
joblib.dump({"pipeline": pipe}, "ipl_score_pipeline.joblib")
