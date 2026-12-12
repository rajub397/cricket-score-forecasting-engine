import numpy as np, pandas as pd
RAW_COLS = ["venue","bat_team","bowl_team","batsman","bowler","runs","wickets","overs","runs_last_5","wickets_last_5","striker","non_striker"]
NUM_COLS = ["runs","wickets","overs","runs_last_5","wickets_last_5","striker","non_striker","balls_bowled","balls_rem","wkts_rem","crr","last5_rr","pace_proj"]

def build_features(X):
    d = X.rename(columns={"non-striker": "non_striker"}).copy()
    b = np.clip(np.floor(d["overs"])*6 + np.round((d["overs"]-np.floor(d["overs"]))*10), 1, 120)
    d["balls_bowled"], d["balls_rem"], d["wkts_rem"] = b, 120-b, 10-d["wickets"]
    d["crr"] = d["runs"] / (b / 6.0)
    d["last5_rr"] = d["runs_last_5"] / 5.0
    d["pace_proj"] = d["runs"] + d["crr"] * (d["balls_rem"] / 6.0)
    return d[NUM_COLS]
