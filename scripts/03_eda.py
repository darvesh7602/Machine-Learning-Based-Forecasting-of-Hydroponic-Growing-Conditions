"""
Exploratory Data Analysis for the cleaned HydroGrowNet dataset
(hydrogrownet_cleaned.csv).

Produces:
- summary_statistics.csv        descriptive stats per sensor variable
- correlation_heatmap.png       correlation matrix across all sensor variables
- timeseries_by_experiment.png  pH/EC/TDS/water_temp over the 30-day run, per experiment, by treatment
- treatment_comparison.png      T1 vs T2 boxplots for each water-quality variable
- replicate_variability.png     spread across the 3 replicates, to justify keeping them separate
- eda_summary.txt               narrative findings, for direct use in the FYP II report

Run: python3 eda_hydrogrownet.py
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"figure.dpi": 110, "font.size": 9})

df = pd.read_csv("hydrogrownet_cleaned.csv", parse_dates=["date"])
findings = []

WATER_VARS = ["pH", "EC", "TDS", "water_temp"]
ENV_VARS = ["rh_percent_sensor", "air_temp", "CO2_ppm"]
ALL_VARS = WATER_VARS + ENV_VARS

# ---------------------------------------------------------------
# 1. Summary statistics
# ---------------------------------------------------------------
summary = df[ALL_VARS].describe().T
summary["missing_pct"] = df[ALL_VARS].isna().mean() * 100
summary.to_csv("summary_statistics.csv")
findings.append("SUMMARY STATISTICS")
findings.append(summary.round(2).to_string())
findings.append("")

# ---------------------------------------------------------------
# 2. Correlation heatmap
# ---------------------------------------------------------------
corr = df[ALL_VARS].corr()
fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
ax.set_xticks(range(len(ALL_VARS)))
ax.set_xticklabels(ALL_VARS, rotation=45, ha="right")
ax.set_yticks(range(len(ALL_VARS)))
ax.set_yticklabels(ALL_VARS)
for i in range(len(ALL_VARS)):
    for j in range(len(ALL_VARS)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
fig.colorbar(im, ax=ax, label="Pearson r")
ax.set_title("Correlation between sensor variables")
fig.tight_layout()
fig.savefig("correlation_heatmap.png")
plt.close(fig)

strong_pairs = []
for i in range(len(ALL_VARS)):
    for j in range(i + 1, len(ALL_VARS)):
        r = corr.iloc[i, j]
        if abs(r) >= 0.3:
            strong_pairs.append((ALL_VARS[i], ALL_VARS[j], r))
findings.append("NOTABLE CORRELATIONS (|r| >= 0.3)")
if strong_pairs:
    for a, b, r in sorted(strong_pairs, key=lambda x: -abs(x[2])):
        findings.append(f"  {a} vs {b}: r = {r:.2f}")
else:
    findings.append("  None found above |r| = 0.3 -- sensor variables are largely independent of each other.")
findings.append("")

# ---------------------------------------------------------------
# 3. Time series per experiment (daily mean across replicates)
# ---------------------------------------------------------------
daily = (
    df.groupby(["experiment", "date", "treatment"])[WATER_VARS]
    .mean()
    .reset_index()
)

fig, axes = plt.subplots(len(WATER_VARS), 3, figsize=(13, 10), sharex="col")
for col_idx, exp in enumerate([1, 2, 3]):
    exp_data = daily[daily["experiment"] == exp]
    for row_idx, var in enumerate(WATER_VARS):
        ax = axes[row_idx, col_idx]
        for treat, sub in exp_data.groupby("treatment"):
            sub = sub.sort_values("date")
            ax.plot(sub["date"], sub[var], marker="o", markersize=2, label=treat, linewidth=1)
        if row_idx == 0:
            ax.set_title(f"Experiment {exp}")
        if col_idx == 0:
            ax.set_ylabel(var)
        ax.tick_params(axis="x", rotation=45)
        if row_idx == 0 and col_idx == 2:
            ax.legend(fontsize=7)
fig.suptitle("Daily mean water-quality readings over each 30-day experiment, by treatment")
fig.tight_layout()
fig.savefig("timeseries_by_experiment.png")
plt.close(fig)

# ---------------------------------------------------------------
# 4. Treatment comparison (T1 vs T2)
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, len(WATER_VARS), figsize=(12, 3.5))
for ax, var in zip(axes, WATER_VARS):
    data_by_treat = [df[df["treatment"] == t][var].dropna() for t in ["T1", "T2"]]
    ax.boxplot(data_by_treat, labels=["T1", "T2"])
    ax.set_title(var)
fig.suptitle("T1 vs T2 treatment comparison (all experiments pooled)")
fig.tight_layout()
fig.savefig("treatment_comparison.png")
plt.close(fig)

findings.append("TREATMENT COMPARISON (T1 vs T2 medians)")
for var in WATER_VARS:
    med_t1 = df[df["treatment"] == "T1"][var].median()
    med_t2 = df[df["treatment"] == "T2"][var].median()
    findings.append(f"  {var}: T1 median = {med_t1:.2f}, T2 median = {med_t2:.2f}")
findings.append("")

# ---------------------------------------------------------------
# 5. Replicate variability (justifies keeping replicates separate)
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, len(WATER_VARS), figsize=(12, 3.5))
for ax, var in zip(axes, WATER_VARS):
    data_by_rep = [df[df["replicate"] == r][var].dropna() for r in [1, 2, 3]]
    ax.boxplot(data_by_rep, labels=["Rep 1", "Rep 2", "Rep 3"])
    ax.set_title(var)
fig.suptitle("Spread across the 3 replicates (all experiments, treatments pooled)")
fig.tight_layout()
fig.savefig("replicate_variability.png")
plt.close(fig)

rep_std = df.groupby(["experiment", "date", "time_block", "treatment"])[WATER_VARS].std().mean()
findings.append("AVERAGE WITHIN-GROUP REPLICATE STANDARD DEVIATION")
findings.append(rep_std.round(3).to_string())
findings.append("(small values here indicate replicates agree closely -- averaging would lose little; "
                 "larger values indicate real replicate-to-replicate variation worth preserving as separate rows)")
findings.append("")

# ---------------------------------------------------------------
# 6. AM vs PM (diurnal) comparison
# ---------------------------------------------------------------
findings.append("MORNING (10:00) vs AFTERNOON (14:00) MEDIANS")
for var in WATER_VARS:
    med_am = df[df["time_block"] == "10:00"][var].median()
    med_pm = df[df["time_block"] == "14:00"][var].median()
    findings.append(f"  {var}: 10:00 = {med_am:.2f}, 14:00 = {med_pm:.2f}")
findings.append("")

with open("eda_summary.txt", "w") as f:
    f.write("\n".join(findings))

print("\n".join(findings))
print("\nSaved: summary_statistics.csv, correlation_heatmap.png, timeseries_by_experiment.png,")
print("       treatment_comparison.png, replicate_variability.png, eda_summary.txt")
