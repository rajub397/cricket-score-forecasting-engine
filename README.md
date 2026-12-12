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
Scikit-Learn Preprocessing + Match-State Feature Engineering (features.py) + Ridge Regression Pipeline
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
Baseline -> MAE: 15.96 runs | R2: -0.0321
---------------------------------------------
Test MAE:  15.03 runs
Test RMSE: 19.83 runs
Test R2:   0.0363
---------------------------------------------
Saved trained pipeline artifact to 'ipl_score_pipeline.joblib'.

=== SAMPLE INFERENCE ===
Matchup: Kolkata Knight Riders vs Royal Challengers Bangalore at Eden Gardens
Current State: 112/2 in 12.4 overs (Last 5: 48/1)
Projected 1st Innings Total: 165 runs (165.19)
```