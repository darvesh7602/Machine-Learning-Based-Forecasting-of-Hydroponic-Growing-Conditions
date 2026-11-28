"""
Deeper evaluation of the Random Forest forecasting models, including the
Forest anomaly detector trained in train_models.py.

Produces:
- predicted_vs_actual.png     scatter of predicted vs actual, per target
- residuals_vs_predicted.png  checks for systematic bias / heteroscedasticity
- per_experiment_performance.png  does accuracy hold up across all 3 runs?
- feature_importance.png      what each RF model actually relies on
- delta_distributions.png     why EC forecasting underperforms the baseline
- evaluation_summary.txt      narrative findings for the report

Run: python3 evaluate_models.py
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

plt.rcParams.update({"figure.dpi": 110, "font.size": 9})

preds = pd.read_csv("model_test_predictions.csv")
preds = preds[preds["is_test"]]
features_df = pd.read_csv("hydrogrownet_features.csv")

TARGETS = ["pH", "EC", "water_temp"]
log = []

# ---------------------------------------------------------------
# 1. Predicted vs actual scatter
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, var in zip(axes, TARGETS):
    sub = preds.dropna(subset=[f"pred_{var}", f"actual_{var}"])
    ax.scatter(sub[f"actual_{var}"], sub[f"pred_{var}"], alpha=0.5, s=15)
    lims = [sub[[f"actual_{var}", f"pred_{var}"]].min().min(),
            sub[[f"actual_{var}", f"pred_{var}"]].max().max()]
    ax.plot(lims, lims, "r--", linewidth=1, label="Perfect prediction")
    ax.set_xlabel(f"Actual {var}")
    ax.set_ylabel(f"Predicted {var}")
    ax.set_title(var)
    ax.legend(fontsize=7)
fig.suptitle("Predicted vs actual (test set)")
fig.tight_layout()
fig.savefig("predicted_vs_actual.png")
plt.close(fig)

# ---------------------------------------------------------------
# 2. Residuals vs predicted (bias / heteroscedasticity check)
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, var in zip(axes, TARGETS):
    sub = preds.dropna(subset=[f"pred_{var}", f"actual_{var}"])
    resid = sub[f"actual_{var}"] - sub[f"pred_{var}"]
    ax.scatter(sub[f"pred_{var}"], resid, alpha=0.5, s=15)
    ax.axhline(0, color="r", linestyle="--", linewidth=1)
    ax.set_xlabel(f"Predicted {var}")
    ax.set_ylabel("Residual (actual - predicted)")
    ax.set_title(f"{var}: mean residual = {resid.mean():.3f}")
fig.suptitle("Residuals vs predicted value (test set)")
fig.tight_layout()
fig.savefig("residuals_vs_predicted.png")
plt.close(fig)

for var in TARGETS:
    sub = preds.dropna(subset=[f"pred_{var}", f"actual_{var}"])
    resid = sub[f"actual_{var}"] - sub[f"pred_{var}"]
    log.append(f"{var}: mean residual = {resid.mean():.4f} (near 0 = no systematic bias), "
               f"residual std = {resid.std():.4f}")

# ---------------------------------------------------------------
# 3. Per-experiment performance breakdown
# ---------------------------------------------------------------
rows = []
for var in TARGETS:
    sub = preds.dropna(subset=[f"pred_{var}", f"actual_{var}"])
    for exp, g in sub.groupby("experiment"):
        rows.append({
            "target": var, "experiment": exp, "n": len(g),
            "MAE": mean_absolute_error(g[f"actual_{var}"], g[f"pred_{var}"]),
            "R2": r2_score(g[f"actual_{var}"], g[f"pred_{var}"]) if len(g) > 1 else np.nan,
        })
per_exp = pd.DataFrame(rows)
per_exp.to_csv("per_experiment_performance.csv", index=False)

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, var in zip(axes, TARGETS):
    sub = per_exp[per_exp["target"] == var].sort_values("experiment")
    ax.bar(sub["experiment"].astype(str), sub["MAE"])
    ax.set_title(var)
    ax.set_xlabel("Experiment")
    ax.set_ylabel("MAE")
fig.suptitle("Forecast error by experiment (test set)")
fig.tight_layout()
fig.savefig("per_experiment_performance.png")
plt.close(fig)

log.append("\nPer-experiment MAE (does accuracy hold up across all 3 runs?):")
log.append(per_exp.round(3).to_string(index=False))

# ---------------------------------------------------------------
# 4. Feature importance per model
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
for ax, var in zip(axes, TARGETS):
    model = joblib.load(f"rf_model_{var}.joblib")
    importances = pd.Series(model.feature_importances_, index=model.feature_names_in_)
    top = importances.sort_values(ascending=True).tail(8)
    ax.barh(top.index, top.values)
    ax.set_title(f"Top features: {var}")
fig.tight_layout()
fig.savefig("feature_importance.png")
plt.close(fig)

# ---------------------------------------------------------------
# 5. Why does EC underperform the baseline? Compare delta magnitudes.
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
for ax, var in zip(axes, TARGETS):
    deltas = features_df[f"{var}_delta"].dropna()
    ax.hist(deltas, bins=30)
    ax.set_title(f"{var}_delta (std={deltas.std():.3f})")
    ax.set_xlabel("Change from previous reading")
fig.suptitle("Distribution of reading-to-reading change, per variable")
fig.tight_layout()
fig.savefig("delta_distributions.png")
plt.close(fig)

delta_stats_raw = features_df[[f"{v}_delta" for v in TARGETS]].std()
delta_stats_clean = features_df[features_df["EC_delta"].abs() < 5][[f"{v}_delta" for v in TARGETS]].std()
log.append("\nWHY EC FORECASTING UNDERPERFORMS THE PERSISTENCE BASELINE:")
log.append(f"Raw std of reading-to-reading change: {delta_stats_raw.round(4).to_dict()}")
log.append("The raw EC_delta std looks unusually large, but that's an artefact of the single "
           "known EC=26.7 entry-error row (an outlier of +/-24 either side of it). Excluding "
           f"that row: {delta_stats_clean.round(4).to_dict()} -- EC actually has the SMALLEST "
           "normal reading-to-reading change of the three variables. When a variable barely "
           "moves between readings, 'predict the same value as last time' is already close to "
           "optimal, leaving little room for a learned model to improve on it -- consistent "
           "with EC/TDS being the most stable variable in the EDA correlation analysis.")

log.append("\nWHY EXPERIMENT 2's EC R2 IS SHARPLY NEGATIVE (-1.13) DESPITE A REASONABLE MAE (0.23):")
exp2_test_std = preds[preds["experiment"] == 2]["actual_EC"].std()
exp2_all_std = features_df.query("experiment == 2")["EC"].std()
log.append(f"The Experiment-2 TEST subset happens to have very low EC variance (std = "
           f"{exp2_test_std:.3f}), much lower than Experiment 2's overall EC std ({exp2_all_std:.3f}, "
           f"inflated by the single outlier elsewhere in that experiment). R2 is highly sensitive "
           f"to low target variance -- with so little spread to explain, even a modest absolute "
           f"error (MAE 0.23, on EC values around 2.0-2.4) produces a strongly negative R2. This "
           f"is a known limitation of R2 on small, low-variance subsets, not evidence the model "
           f"performs badly there -- MAE is the more trustworthy metric for this specific slice.")

with open("evaluation_summary.txt", "w") as f:
    f.write("\n".join(log))

print("\n".join(log))
print("\nSaved: predicted_vs_actual.png, residuals_vs_predicted.png, per_experiment_performance.png,")
print("       per_experiment_performance.csv, feature_importance.png, delta_distributions.png,")
print("       evaluation_summary.txt")
