import argparse, os, joblib, pandas as pd
from features import build_features

def predict_score(venue, bat_team, bowl_team, batsman, bowler, runs, wickets, overs, runs_last_5, wickets_last_5, striker, non_striker):
    art = joblib.load("ipl_score_pipeline.joblib")
    row = pd.DataFrame([{"venue": venue, "bat_team": bat_team, "bowl_team": bowl_team, "batsman": batsman, "bowler": bowler, "runs": runs, "wickets": wickets, "overs": overs, "runs_last_5": runs_last_5, "wickets_last_5": wickets_last_5, "striker": striker, "non_striker": non_striker}])
    total = float(art["pipeline"].predict(build_features(row))[0])
    print(f"Matchup: {bat_team} vs {bowl_team} at {venue}")
    print(f"Current State: {runs}/{wickets} in {overs} overs (Last 5: {runs_last_5}/{wickets_last_5})")
    print(f"Projected 1st Innings Total: {round(total)} runs ({total:.2f})")
    return total

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--venue", default="Eden Gardens")
    p.add_argument("--bat_team", default="Kolkata Knight Riders")
    p.add_argument("--bowl_team", default="Royal Challengers Bangalore")
    p.add_argument("--batsman", default="BB McCullum")
    p.add_argument("--bowler", default="P Kumar")
    p.add_argument("--runs", type=int, default=112)
    p.add_argument("--wickets", type=int, default=2)
    p.add_argument("--overs", type=float, default=12.4)
    p.add_argument("--runs_last_5", type=int, default=48)
    p.add_argument("--wickets_last_5", type=int, default=1)
    p.add_argument("--striker", type=int, default=54)
    p.add_argument("--non_striker", type=int, default=28)
    a = p.parse_args()
    predict_score(**vars(a))
