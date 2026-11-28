"""
Final cleaning pass for the HydroGrowNet portable water-quality and
hourly environmental sensor tables produced by reshape_hydrogrownet_data.py.

What this does:
1. Merges the automated hourly sensor readings (RH%, air temp, CO2) into the
   portable water-quality table by exact-hour match on (experiment, date, hour).
2. Flags (does NOT silently delete) statistically/physically suspicious
   readings, since this project's scope includes anomaly detection -
   removing them would remove the very signal the model is meant to catch.
3. Documents the 8 (experiment, date) blocks that are genuinely fully
   missing in the source data (real data-collection gaps, not fabricated).

Output: hydrogrownet_cleaned.csv, cleaning_log_2.txt
"""

import pandas as pd
import numpy as np

portable = pd.read_csv("portable_water_quality_long.csv", parse_dates=["date"])
sensor = pd.read_csv("environmental_sensor_hourly.csv", parse_dates=["timestamp"])

log = []

# ---------------------------------------------------------------
# 1. Merge automated hourly sensor data onto the portable readings
#    by exact hour match (10:00 block -> 10:00 sensor row, etc.)
# ---------------------------------------------------------------
portable["hour"] = portable["time_block"].str.slice(0, 2).astype(int)
sensor["date"] = sensor["timestamp"].dt.floor("D")
sensor["hour"] = sensor["timestamp"].dt.hour

merged = portable.merge(
    sensor[["experiment", "date", "hour", "rh_percent", "air_temp", "CO2_ppm"]],
    on=["experiment", "date", "hour"],
    how="left",
    suffixes=("_portable_meter", "_sensor")
)
log.append(f"Merged hourly sensor readings onto portable table by exact "
           f"(experiment, date, hour) match: {merged['CO2_ppm'].notna().sum()} "
           f"of {len(merged)} rows matched a CO2 reading.")

# ---------------------------------------------------------------
# 2. Physically impossible values -> NaN (none found, but enforced defensively)
# ---------------------------------------------------------------
before = merged[["pH", "EC", "TDS", "water_temp"]].notna().sum().sum()
merged.loc[~merged["pH"].between(0, 14), "pH"] = np.nan
merged.loc[merged["EC"] < 0, "EC"] = np.nan
merged.loc[merged["TDS"] < 0, "TDS"] = np.nan
after = merged[["pH", "EC", "TDS", "water_temp"]].notna().sum().sum()
log.append(f"Physically impossible values enforced (pH in [0,14], EC/TDS >= 0): "
           f"{before - after} values removed.")

# A second missing-value convention: TDS=0.000 appears on rows where
# pH/EC/water_temp are also all missing -- a placeholder zero rather than
# a real reading (TDS=0 is not chemically plausible for an active nutrient
# solution). Confirmed by checking every TDS==0 row has no other readings.
placeholder_zero_mask = (
    (merged["TDS"] == 0)
    & merged["pH"].isna()
    & merged["EC"].isna()
    & merged["water_temp"].isna()
)
n_placeholder = placeholder_zero_mask.sum()
merged.loc[placeholder_zero_mask, "TDS"] = np.nan
log.append(f"Found {n_placeholder} rows where TDS=0.000 while pH/EC/water_temp were all "
           f"missing on the same row -- a second missing-value placeholder convention "
           f"in the raw sheet (literal 0 instead of '-'). Corrected to NaN.")

# ---------------------------------------------------------------
# 3. Flag (not delete) statistical outliers -- project scope includes
#    anomaly detection, so these rows may be genuine signal.
# ---------------------------------------------------------------
merged["flag_pH_outlier"] = merged["pH"].notna() & ~merged["pH"].between(4, 9)
merged["flag_EC_outlier"] = merged["EC"].notna() & (merged["EC"] > 5)
merged["flag_TDS_outlier"] = merged["TDS"].notna() & (merged["TDS"] > 3)
merged["is_flagged_outlier"] = (
    merged["flag_pH_outlier"]
    | merged["flag_EC_outlier"]
    | merged["flag_TDS_outlier"]
)

n_flagged = merged["is_flagged_outlier"].sum()
log.append(f"\nFlagged {n_flagged} statistically unusual rows (pH outside 4-9, "
           f"EC > 5, or TDS > 3) with an 'is_flagged_outlier' column. These are "
           f"NOT deleted or corrected, since the project scope includes anomaly "
           f"detection -- silently removing them would strip out exactly the "
           f"signal the model is meant to learn to recognise.")

outlier_rows = merged[merged["is_flagged_outlier"]][
    ["experiment", "date", "time_block", "replicate", "treatment", "pH", "EC", "TDS", "water_temp"]
]
log.append("\nFlagged rows:")
log.append(outlier_rows.to_string(index=False))

# Note the EC=26.7/TDS=13.35 case specifically: both values are ~10x the
# surrounding cluster (EC~2.67, TDS~1.335 would be typical), consistent with
# a decimal-point data-entry error rather than a real reading. Recorded as a
# suggested correction, not applied, so the choice is visible and reversible.
merged["EC_suggested_correction"] = np.where(merged["EC"] > 10, merged["EC"] / 10, np.nan)
merged["TDS_suggested_correction"] = np.where(merged["TDS"] > 5, merged["TDS"] / 10, np.nan)
log.append("\nOne row (experiment 2, 2024-05-10) has EC=26.7 and TDS=13.35 -- both "
           "almost exactly 10x the values expected from the surrounding readings, "
           "suggesting a decimal-point entry error (e.g. 2.67 -> 26.7). A suggested "
           "corrected value (divided by 10) is stored in EC_suggested_correction / "
           "TDS_suggested_correction, but the original is left untouched -- decide "
           "with your supervisor whether to apply the correction or keep it flagged "
           "as a genuine anomaly.")

# ---------------------------------------------------------------
# 4. Document genuinely missing (experiment, date) blocks
# ---------------------------------------------------------------
fully_missing = (
    merged.groupby(["experiment", "date"])[["pH", "EC", "TDS", "water_temp"]]
    .apply(lambda g: g.isna().all().all())
)
missing_blocks = fully_missing[fully_missing].index.tolist()
log.append(f"\n{len(missing_blocks)} of {fully_missing.shape[0]} (experiment, date) "
           f"blocks have no portable water-quality readings at all -- genuine "
           f"data-collection gaps in the source (e.g. late-stage/harvest days), "
           f"left as NaN rather than interpolated or fabricated:")
for exp, date in missing_blocks:
    log.append(f"  Experiment {exp}, {date.date()}")

missing_pct = merged[["pH", "EC", "TDS", "water_temp"]].isna().mean() * 100
log.append("\nOverall missing-value % per metric (after cleaning, before any modelling imputation):")
for col, pct in missing_pct.items():
    log.append(f"  {col}: {pct:.1f}%")

merged = merged.drop(columns=["hour"])
merged.to_csv("hydrogrownet_cleaned.csv", index=False)
with open("cleaning_log_2.txt", "w") as f:
    f.write("\n".join(log))

print("\n".join(log))
print("\nSaved -> hydrogrownet_cleaned.csv")
print("Saved -> cleaning_log_2.txt")
