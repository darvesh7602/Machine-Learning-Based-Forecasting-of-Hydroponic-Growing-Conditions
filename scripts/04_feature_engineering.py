"""
Feature engineering for the cleaned HydroGrowNet dataset, supporting two
downstream models:

1. Random Forest Regressor -- forecast the NEXT reading of pH/EC/water_temp
   (predict target_<var> = value at the next time-block) from the current
   reading, recent history and environmental sensor data.

2. Random Forest cross-validated residuals -- anomaly scoring reusing the
   deviation-style features (no labels needed; the 2 known flagged rows
   from cleaning are used only as a sanity check afterwards, not for
   training).

Each (experiment, replicate, treatment) combination is treated as its own
independent time series -- lag/rolling features never leak across series.

Note on EC vs TDS: EDA found EC and TDS are essentially the same signal
(r = 1.00), so TDS is dropped as a model FEATURE to avoid pure redundancy.
It is kept as a possible alternative forecasting TARGET.

Output: hydrogrownet_features.csv, feature_engineering_log.txt
"""

import pandas as pd
import numpy as np

df = pd.read_csv("hydrogrownet_cleaned.csv", parse_dates=["date"])
log = []

WATER_VARS = ["pH", "EC", "water_temp"]  # TDS dropped as feature (redundant with EC)
ENV_VARS = ["rh_percent_sensor", "air_temp", "CO2_ppm"]

# ---------------------------------------------------------------
# 1. Establish a strict chronological order within each independent series
# ---------------------------------------------------------------
df["time_block_num"] = df["time_block"].map({"10:00": 0, "14:00": 1})
df = df.sort_values(["experiment", "replicate", "treatment", "date", "time_block_num"])

SERIES_KEY = ["experiment", "replicate", "treatment"]

# day index within each 30-day experiment (useful as a trend/seasonality feature)
df["day_index"] = df.groupby(SERIES_KEY)["date"].rank(method="dense").astype(int)

log.append(f"Treating each of {df.groupby(SERIES_KEY).ngroups} (experiment, replicate, "
           f"treatment) combinations as an independent chronological series, "
           f"ordered by date then time_block (10:00 before 14:00), so lag/rolling "
           f"features never mix readings from different replicates or treatments.")

# ---------------------------------------------------------------
# 2. Lag, rolling and delta features (all computed WITHIN each series group)
# ---------------------------------------------------------------
g = df.groupby(SERIES_KEY)

for var in WATER_VARS:
    df[f"{var}_lag1"] = g[var].shift(1)
    df[f"{var}_lag2"] = g[var].shift(2)
    df[f"{var}_roll_mean3"] = g[var].shift(1).rolling(3).mean().reset_index(level=SERIES_KEY, drop=True) \
        if False else g[var].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    df[f"{var}_roll_std3"] = g[var].transform(lambda s: s.shift(1).rolling(3, min_periods=2).std())
    df[f"{var}_delta"] = df[var] - df[f"{var}_lag1"]

log.append("\nFor each of pH, EC, water_temp, added:")
log.append("  <var>_lag1, <var>_lag2   : previous 1 and 2 readings in the same series")
log.append("  <var>_roll_mean3/std3    : mean/std of the previous 3 readings (shifted, no leakage)")
log.append("  <var>_delta              : change from the previous reading (rate of drift)")

# ---------------------------------------------------------------
# 3. Forecasting targets: the NEXT reading in each series
# ---------------------------------------------------------------
for var in ["pH", "EC", "TDS", "water_temp"]:
    df[f"target_{var}"] = g[var].shift(-1) if var != "TDS" else df.groupby(SERIES_KEY)["TDS"].shift(-1)

log.append("\nForecasting targets added: target_pH, target_EC, target_TDS, target_water_temp "
           "(the reading at the NEXT time-block in the same series). TDS is kept as an "
           "optional target even though it's dropped as an input feature.")

# ---------------------------------------------------------------
# 4. Encode categorical variables
# ---------------------------------------------------------------
df["treatment_T2"] = (df["treatment"] == "T2").astype(int)
df["replicate"] = df["replicate"].astype(int)

log.append("\ntreatment encoded as binary treatment_T2 (1 = T2, 0 = T1); "
           "replicate kept as integer 1/2/3; experiment kept as integer 1/2/3 "
           "(useful for the model to learn experiment-level baseline differences).")

# ---------------------------------------------------------------
# 5. Anomaly-detection features (deviation from recent local pattern)
#    Reuses the rolling mean/std already computed above.
# ---------------------------------------------------------------
for var in WATER_VARS:
    df[f"{var}_zscore_local"] = (df[var] - df[f"{var}_roll_mean3"]) / df[f"{var}_roll_std3"]

anomaly_feature_cols = (
    WATER_VARS
    + [f"{v}_delta" for v in WATER_VARS]
    + [f"{v}_zscore_local" for v in WATER_VARS]
    + ENV_VARS
)
log.append("\nAnomaly-detection features (for Random Forest residual scoring): current value, delta from "
           "previous reading, and a local z-score (deviation from the rolling mean, scaled "
           "by rolling std) for pH/EC/water_temp, plus current environmental readings.")
log.append(f"  Columns: {anomaly_feature_cols}")

# ---------------------------------------------------------------
# 6. Sanity check: do the 2 known flagged rows stand out on these features?
# ---------------------------------------------------------------
flagged = df[df["is_flagged_outlier"]]
log.append("\nSanity check -- the 2 rows flagged during cleaning, on their new deviation features:")
log.append(flagged[["experiment", "date", "replicate", "treatment"] + anomaly_feature_cols].to_string(index=False))

# ---------------------------------------------------------------
# 7. Missing-value summary for the modelling-ready table
# ---------------------------------------------------------------
feature_cols = (
    ["experiment", "replicate", "treatment_T2", "day_index", "time_block_num"]
    + WATER_VARS
    + [f"{v}_lag1" for v in WATER_VARS]
    + [f"{v}_lag2" for v in WATER_VARS]
    + [f"{v}_roll_mean3" for v in WATER_VARS]
    + [f"{v}_roll_std3" for v in WATER_VARS]
    + [f"{v}_delta" for v in WATER_VARS]
    + ENV_VARS
)
target_cols = ["target_pH", "target_EC", "target_TDS", "target_water_temp"]

log.append(f"\n{len(feature_cols)} candidate input features, {len(target_cols)} possible "
           f"forecasting targets. Missing-value % per feature (NaN handling / imputation "
           f"is left to the model-training step, not resolved here):")
miss = df[feature_cols + target_cols].isna().mean().sort_values(ascending=False) * 100
log.append(miss.round(1).to_string())

df.to_csv("hydrogrownet_features.csv", index=False)
with open("feature_engineering_log.txt", "w") as f:
    f.write("\n".join(log))

print("\n".join(log))
print("\nSaved -> hydrogrownet_features.csv")
print("Saved -> feature_engineering_log.txt")
