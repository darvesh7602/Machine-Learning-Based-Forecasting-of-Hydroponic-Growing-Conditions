"""
Model training for the HydroGrowNet predictive analytics dashboard.

1. Random Forest Regressor (one per target) -- forecasts the NEXT reading
   of pH, EC and water_temp from the current reading, recent history
   (lags/rolling stats) and environmental sensor data.

2. Anomaly detection -- reuses the SAME Random Forest Regressors rather
   than a separate algorithm, consistent with the report's single-model
   architecture ("a Random Forest model... to forecast... and to detect
   anomalies"). A reading is scored as anomalous when the Random Forest's
   prediction for it is far from what actually happened: a 5-fold
   GroupKFold cross-validation produces an honest, out-of-sample
   prediction for every row (grouped by (experiment, date) so a model is
   never evaluated on a day it was partly trained on), and the residual
   (actual - predicted), z-scored and combined across pH/EC/water_temp,
   becomes the anomaly score. Validated against the 2 known flagged
   anomalies from the cleaning step.

Train/test split is done at the (experiment, date) level, not by row --
all replicates measured on the same day stay together on the same side
of the split, since they are not independent observations.

Output: trained model files (.joblib), model_training_log.txt,
        test-set predictions for later evaluation/plots.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
import joblib

RANDOM_STATE = 42
log = []

df = pd.read_csv("hydrogrownet_features.csv", parse_dates=["date"])

FEATURE_COLS = [
    "experiment", "replicate", "treatment_T2", "day_index", "time_block_num",
    "pH", "EC", "water_temp",
    "pH_lag1", "EC_lag1", "water_temp_lag1",
    "pH_lag2", "EC_lag2", "water_temp_lag2",
    "pH_roll_mean3", "EC_roll_mean3", "water_temp_roll_mean3",
    "pH_roll_std3", "EC_roll_std3", "water_temp_roll_std3",
    "pH_delta", "EC_delta", "water_temp_delta",
    "rh_percent_sensor", "air_temp", "CO2_ppm",
]
TARGETS = ["target_pH", "target_EC", "target_water_temp"]

# ---------------------------------------------------------------
# 1. Day-level train/test split (prevents replicate-leakage across sets)
# ---------------------------------------------------------------
day_keys = df[["experiment", "date"]].drop_duplicates().reset_index(drop=True)
rng = np.random.RandomState(RANDOM_STATE)
shuffled = day_keys.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
n_test = int(len(shuffled) * 0.2)
test_days = shuffled.iloc[:n_test]
train_days = shuffled.iloc[n_test:]

df = df.merge(test_days.assign(is_test=True), on=["experiment", "date"], how="left")
df["is_test"] = df["is_test"].fillna(False).astype(bool)

log.append(f"Train/test split at the (experiment, date) level: {len(train_days)} days train, "
           f"{len(test_days)} days test ({n_test}/{len(shuffled)} = 20%). All replicates and "
           f"time-blocks from the same day stay on the same side of the split.")
log.append(f"Resulting row counts: {(~df['is_test']).sum()} train rows, {df['is_test'].sum()} test rows.")

# ---------------------------------------------------------------
# 2. Impute missing FEATURE values (median, fit on train only).
#    Rows with a missing TARGET are dropped per-model (can't train/score
#    on a missing label), not imputed.
# ---------------------------------------------------------------
imputer = SimpleImputer(strategy="median")
imputer.fit(df.loc[~df["is_test"], FEATURE_COLS])
df[FEATURE_COLS] = imputer.transform(df[FEATURE_COLS])
joblib.dump(imputer, "feature_imputer.joblib")
log.append("\nMissing feature values imputed with the TRAIN-set median per column "
           "(imputer fit only on training rows, to avoid leaking test-set information).")

# ---------------------------------------------------------------
# 3. Train one Random Forest Regressor per forecasting target
# ---------------------------------------------------------------
results = []
predictions = df[["experiment", "date", "time_block", "replicate", "treatment", "is_test"]].copy()

for target in TARGETS:
    var = target.replace("target_", "")
    sub = df.dropna(subset=[target])
    train = sub[~sub["is_test"]]
    test = sub[sub["is_test"]]

    model = RandomForestRegressor(
        n_estimators=300, max_depth=8, min_samples_leaf=3,
        random_state=RANDOM_STATE, n_jobs=-1
    )
    model.fit(train[FEATURE_COLS], train[target])
    joblib.dump(model, f"rf_model_{var}.joblib")

    pred = model.predict(test[FEATURE_COLS])
    mae = mean_absolute_error(test[target], pred)
    rmse = np.sqrt(mean_squared_error(test[target], pred))
    r2 = r2_score(test[target], pred)

    # Naive persistence baseline: "tomorrow = today"
    baseline_pred = test[var]
    base_mae = mean_absolute_error(test[target], baseline_pred)
    base_rmse = np.sqrt(mean_squared_error(test[target], baseline_pred))

    results.append({
        "target": var, "n_train": len(train), "n_test": len(test),
        "RF_MAE": mae, "RF_RMSE": rmse, "RF_R2": r2,
        "baseline_MAE": base_mae, "baseline_RMSE": base_rmse,
    })

    predictions.loc[test.index, f"pred_{var}"] = pred
    predictions.loc[test.index, f"actual_{var}"] = test[target].values

    importances = pd.Series(model.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
    log.append(f"\n--- Random Forest: forecast next {var} ---")
    log.append(f"Train rows: {len(train)}, Test rows: {len(test)}")
    log.append(f"RF   -> MAE: {mae:.4f}, RMSE: {rmse:.4f}, R2: {r2:.3f}")
    log.append(f"Baseline (persistence, 'next = current') -> MAE: {base_mae:.4f}, RMSE: {base_rmse:.4f}")
    log.append(f"Top 5 features: {list(importances.head(5).index)}")

results_df = pd.DataFrame(results)
results_df.to_csv("model_training_results.csv", index=False)
predictions.to_csv("model_test_predictions.csv", index=False)

# ---------------------------------------------------------------
# 4. Anomaly detection via Random Forest cross-validated residuals
#    (reuses the same algorithm as forecasting -- no second model type)
# ---------------------------------------------------------------
N_FOLDS = 5
SERIES_KEY = ["experiment", "replicate", "treatment"]
anomaly_df = df.sort_values(SERIES_KEY + ["date", "time_block_num"]).reset_index(drop=True)
groups = anomaly_df["experiment"].astype(str) + "_" + anomaly_df["date"].astype(str)

residual_z_cols = []
for target in TARGETS:
    var = target.replace("target_", "")
    sub_mask = anomaly_df[target].notna()
    sub = anomaly_df[sub_mask]
    sub_groups = groups[sub_mask]

    n_groups = sub_groups.nunique()
    gkf = GroupKFold(n_splits=min(N_FOLDS, n_groups))
    oof_pred = np.full(len(sub), np.nan)

    for train_idx, test_idx in gkf.split(sub[FEATURE_COLS], sub[target], groups=sub_groups):
        fold_model = RandomForestRegressor(
            n_estimators=300, max_depth=8, min_samples_leaf=3,
            random_state=RANDOM_STATE, n_jobs=-1
        )
        fold_model.fit(sub[FEATURE_COLS].iloc[train_idx], sub[target].iloc[train_idx])
        oof_pred[test_idx] = fold_model.predict(sub[FEATURE_COLS].iloc[test_idx])

    # IMPORTANT: target_<var> at row i is the actual <var> value at row i+1
    # (the next reading in the same series). So a large residual here means
    # row i's forecast badly missed row i+1's ACTUAL value -- the surprise
    # belongs to row i+1, not row i. Without this shift, each row would be
    # scored on how well it predicted the future (irrelevant to whether
    # THIS row's own reading was itself anomalous) rather than on how
    # surprising its own actual value was given the previous reading.
    residual = sub[target].values - oof_pred
    raw_col = f"{var}_residual_raw"
    anomaly_df.loc[sub_mask, raw_col] = residual
    shifted = anomaly_df.groupby(SERIES_KEY)[raw_col].shift(1)
    z = (shifted - shifted.mean()) / shifted.std()
    col = f"{var}_residual_z"
    anomaly_df[col] = z
    residual_z_cols.append(col)

# Combined anomaly score: largest absolute cross-validated residual
# (in standard deviations) across the three forecast targets.
anomaly_df["anomaly_score"] = anomaly_df[residual_z_cols].abs().max(axis=1)
threshold = anomaly_df["anomaly_score"].quantile(0.98)
anomaly_df["predicted_anomaly"] = anomaly_df["anomaly_score"] >= threshold

anomaly_df[["experiment", "date", "time_block", "replicate", "treatment",
            "is_flagged_outlier", "anomaly_score", "predicted_anomaly"]].to_csv(
    "anomaly_scores.csv", index=False
)

rank = anomaly_df["anomaly_score"].rank(ascending=False)
flagged_ranks = rank[anomaly_df["is_flagged_outlier"]]
log.append("\n--- Anomaly detection: Random Forest cross-validated residuals ---")
log.append(f"Reuses the same Random Forest Regressor architecture as forecasting (no separate "
           f"algorithm). For each of pH/EC/water_temp, {N_FOLDS}-fold GroupKFold cross-validation "
           f"(grouped by experiment+date, so a fold is never evaluated on a day it was partly "
           f"trained on) produces an out-of-sample prediction for every row. The residual "
           f"(actual - predicted) is z-scored per variable, and the anomaly score is the largest "
           f"absolute z-scored residual across the three variables -- i.e. how badly the Random "
           f"Forest's own forecast missed, on whichever variable missed worst.")
log.append(f"Rows flagged anomalous: top 2% by this score ({anomaly_df['predicted_anomaly'].sum()} "
           f"of {len(anomaly_df)} rows).")
log.append(f"Sanity check -- rank (1 = most anomalous) of the 2 known flagged rows out of "
           f"{len(anomaly_df)} total: {sorted(flagged_ranks.tolist())}")
n_overlap = (anomaly_df["predicted_anomaly"] & anomaly_df["is_flagged_outlier"]).sum()
log.append(f"{n_overlap} of the 2 known flagged rows were among the top-2% flagged anomalies.")

with open("model_training_log.txt", "w") as f:
    f.write("\n".join(log))

print("\n".join(log))
print("\nSaved: rf_model_pH.joblib, rf_model_EC.joblib, rf_model_water_temp.joblib, feature_imputer.joblib,")
print("       model_training_results.csv, model_test_predictions.csv, anomaly_scores.csv,")
print("       model_training_log.txt")
