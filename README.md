# Cricket Score Forecasting Engine

End-to-end IPL 1st-innings score forecasting pipeline using Scikit-Learn Random Forest, match-grouped validation (GroupShuffleSplit), and leak-free ColumnTransformer encoding.

## Files
- data/ipl_data.csv: Historical IPL dataset
- train_and_evaluate.py: Model training and evaluation (MAE, RMSE, R2)
- predict.py: CLI live-match score inference
- requirements.txt: Python dependencies

## Usage
1. pip install -r requirements.txt
2. python train_and_evaluate.py
3. python predict.py

## System Architecture & Data Flow

```text
data/ipl_data.csv (Ball-by-Ball Match Logs)
        |
        v
Feature Engineering & Match-Grouped Split (train_and_evaluate.py)
  |-- Match state: current_score, overs_completed, wickets_fallen, run_rate
  |-- Rolling form: runs_last_5_overs, wickets_last_5_overs
        |
        v
Scikit-Learn Preprocessing + Random Forest Regressor Pipeline
        |
        v
Serialized Model Artifact (ipl_score_pipeline.joblib)
        |
        v
CLI Inference & Forecast Output (predict.py -> outputs/sample_run.txt)
```

## Sample Evaluation & Prediction Output

```text
=== TRAINING & EVALUATION ===
Loaded dataset with shape: (6000, 15)
Match-grouped split complete: 240 train matches, 60 test matches.
Training Random Forest regression pipeline...
--------------------------------------------------
Test MAE:  17.60 runs
Test RMSE: 23.52 runs
Test R2:   -0.3557
--------------------------------------------------
Saved trained pipeline artifact to 'ipl_score_pipeline.joblib'.

=== SAMPLE INFERENCE ===

=== Live Match State ===
Venue:           Eden Gardens
Matchup:         Kolkata Knight Riders vs Royal Challengers Bangalore
Score:           112/2 in 12.4 overs
Last 5 Overs:    48 runs, 1 wickets
Crease / Bowler: BB McCullum (54*) & non-striker (28) vs P Kumar
========================
Projected 1st Innings Total: 165 runs (164.96)
```
