"""
Stage 8: figures and checks used in the FYP II report.

1. fig_pipeline.png         -- the end-to-end processing pipeline diagram
2. fig_gehs_components.png  -- how much each GEHS parameter contributes to
                               the score, and how often readings sit inside
                               the literature-optimal range
3. fig_gehs_vs_weight.png   -- does a group's mean GEHS track its mean
                               harvest weight? (a validity check on GEHS)
4. gehs_validation.txt      -- the numbers behind (2) and (3)

Run from the outputs folder (done automatically by run_pipeline.py).
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy import stats

plt.rcParams.update({"figure.dpi": 130, "font.size": 9})
log = []

# ---------------------------------------------------------------
# 1. Pipeline diagram
# ---------------------------------------------------------------
stages = [
    ("Raw Excel\nworkbooks\n(3 experiments)", "#efe9dc"),
    ("1. Reshape\nwide sheets to\nlong tables", "#dff0e6"),
    ("2. Clean\nplaceholders,\noutlier flags", "#dff0e6"),
    ("3. EDA\ndistributions,\ncorrelations", "#dff0e6"),
    ("4. Feature\nengineering\nlags, rolling", "#dff0e6"),
    ("5. GEHS and\nresource\nefficiency", "#e6e3f5"),
    ("6. Random Forest\nforecast and\nanomaly scores", "#e6e3f5"),
    ("7. Evaluation\nand figures", "#e6e3f5"),
    ("Streamlit\ndashboard,\nalerts, PDF", "#fbe6df"),
]
fig, ax = plt.subplots(figsize=(10.5, 3.3))
ax.set_xlim(0, 10.5)
ax.set_ylim(0, 3.3)
ax.axis("off")
positions = [(0.2 + i * 1.15, 1.7) for i in range(5)] + [(0.2 + (8 - i) * 1.15 - 4 * 1.15 + 0.0, 0.25) for i in range(4, 8)]
# first row: items 0-4, second row: items 5-8 laid out left to right
row1 = [(0.35 + i * 2.0, 1.95) for i in range(5)]
row2 = [(0.35 + i * 2.0, 0.3) for i in range(4)]
coords = row1 + row2
w, h = 1.65, 1.1
for (x, y), (label, colour) in zip(coords, stages):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03", fc=colour, ec="#555555", lw=0.8))
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=8)
for i in range(len(coords) - 1):
    (x1, y1), (x2, y2) = coords[i], coords[i + 1]
    if y1 == y2:
        ax.annotate("", xy=(x2, y2 + h / 2), xytext=(x1 + w, y1 + h / 2),
                    arrowprops=dict(arrowstyle="->", color="#555555", lw=1))
    else:  # wrap from end of row 1 to start of row 2
        ax.annotate("", xy=(x2 + w / 2, y2 + h), xytext=(x1 + w / 2, y1),
                    arrowprops=dict(arrowstyle="->", color="#555555", lw=1,
                                    connectionstyle="angle,angleA=-90,angleB=180,rad=0"))
fig.tight_layout()
fig.savefig("fig_pipeline.png")
plt.close(fig)

# ---------------------------------------------------------------
# 2. GEHS components
# ---------------------------------------------------------------
g = pd.read_csv("hydrogrownet_with_gehs.csv")
ranges = {"pH": (5.5, 6.5), "EC": (1.2, 1.8), "water_temp": (18, 22),
          "rh_percent_sensor": (60, 80), "CO2_ppm": (700, 1300)}
labels = {"pH": "pH", "EC": "EC", "water_temp": "Water temp", "rh_percent_sensor": "Humidity", "CO2_ppm": "CO2"}
in_range, mean_score = {}, {}
for k, (lo, hi) in ranges.items():
    s = g[k].dropna()
    in_range[k] = 100 * s.between(lo, hi).mean()
    mean_score[k] = g[f"{k}_score"].mean()

fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
names = [labels[k] for k in ranges]
axes[0].bar(names, [in_range[k] for k in ranges], color="#4a7c59")
axes[0].set_ylabel("% of readings inside optimal range")
axes[0].set_ylim(0, 100)
axes[0].set_title("Readings inside the literature-optimal range")
axes[1].bar(names, [mean_score[k] for k in ranges], color="#7c6a9c")
axes[1].set_ylabel("Mean parameter sub-score (0-100)")
axes[1].set_ylim(0, 100)
axes[1].set_title("Mean GEHS sub-score per parameter")
for ax in axes:
    ax.tick_params(axis="x", labelrotation=20)
fig.tight_layout()
fig.savefig("fig_gehs_components.png")
plt.close(fig)

log.append("Share of readings inside the optimal range / mean sub-score:")
for k in ranges:
    log.append(f"  {labels[k]}: {in_range[k]:.1f}% in range, mean sub-score {mean_score[k]:.1f}")
co2 = g["CO2_ppm"].dropna()
log.append(f"CO2 readings: mean {co2.mean():.1f} ppm, min {co2.min():.1f}, max {co2.max():.1f} "
           f"(optimal range used: 700-1300 ppm)")

# ---------------------------------------------------------------
# 3. GEHS vs harvest weight (18 replicate-treatment groups)
# ---------------------------------------------------------------
h = pd.read_csv("harvest_measurements_long.csv")
key = ["experiment", "replicate", "treatment"]
w_mean = h.groupby(key)["total_weight_g"].mean().rename("mean_weight").reset_index()
g_mean = g.groupby(key)["GEHS"].mean().rename("mean_gehs").reset_index()
m = w_mean.merge(g_mean, on=key)
r, p = stats.pearsonr(m["mean_gehs"], m["mean_weight"])
rho, p_s = stats.spearmanr(m["mean_gehs"], m["mean_weight"])
m["w_dm"] = m["mean_weight"] - m.groupby("experiment")["mean_weight"].transform("mean")
m["g_dm"] = m["mean_gehs"] - m.groupby("experiment")["mean_gehs"].transform("mean")
r_w, p_w = stats.pearsonr(m["g_dm"], m["w_dm"])

fig, ax = plt.subplots(figsize=(5.6, 4))
for exp, sub in m.groupby("experiment"):
    ax.scatter(sub["mean_gehs"], sub["mean_weight"], s=36, label=f"Experiment {exp}")
ax.set_xlabel("Mean GEHS of group (0-100)")
ax.set_ylabel("Mean harvest weight of group (g)")
ax.set_title(f"GEHS vs harvest weight, 18 groups (r = {r:.2f})")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("fig_gehs_vs_weight.png")
plt.close(fig)

log.append("")
log.append(f"GEHS vs mean harvest weight across {len(m)} replicate-treatment groups:")
log.append(f"  Pearson r = {r:.2f} (p = {p:.2f}); Spearman rho = {rho:.2f} (p = {p_s:.2f})")
log.append(f"  Within-experiment (experiment means removed) Pearson r = {r_w:.2f} (p = {p_w:.2f})")
log.append("  Interpretation: no detectable relationship between a group's mean GEHS and its "
           "mean harvest weight in this dataset (n = 18, so power is low).")

with open("gehs_validation.txt", "w") as f:
    f.write("\n".join(log))
print("\n".join(log))


# ---------------------------------------------------------------
# 4. Sensitivity of GEHS to the choice of optimal ranges
# ---------------------------------------------------------------
def sub_score(series, lo, hi):
    width = hi - lo
    dist = np.where(series < lo, lo - series, np.where(series > hi, series - hi, 0.0))
    out = np.maximum(0.0, 100.0 - 100.0 * dist / width)
    return pd.Series(np.where(series.isna(), np.nan, out), index=series.index)


def gehs_variant(df, spec):
    """spec: {column: (lo, hi, weight)}; weighted mean over available parameters."""
    scores = pd.DataFrame({c: sub_score(df[c], lo, hi) for c, (lo, hi, w) in spec.items()})
    wts = pd.Series({c: w for c, (lo, hi, w) in spec.items()})
    num = (scores * wts).sum(axis=1, skipna=True)
    den = scores.notna().mul(wts).sum(axis=1)
    return num / den.replace(0, np.nan)


variants = {
    "A. Primary ranges (as implemented)": {
        "pH": (5.5, 6.5, 0.25), "EC": (1.2, 1.8, 0.25), "water_temp": (18, 22, 0.20),
        "rh_percent_sensor": (60, 80, 0.15), "CO2_ppm": (700, 1300, 0.15)},
    "B. EC 1.5-2.5 and water temperature 21-24": {
        "pH": (5.5, 6.5, 0.25), "EC": (1.5, 2.5, 0.25), "water_temp": (21, 24, 0.20),
        "rh_percent_sensor": (60, 80, 0.15), "CO2_ppm": (700, 1300, 0.15)},
    "C. Water-quality parameters only (no humidity, no CO2)": {
        "pH": (5.5, 6.5, 0.25), "EC": (1.2, 1.8, 0.25), "water_temp": (18, 22, 0.20)},
}
log.append("")
log.append("Sensitivity of the GEHS to the choice of optimal ranges:")
rows = []
for name, spec in variants.items():
    gv = g.copy()
    gv["GEHS_v"] = gehs_variant(gv, spec)
    gm = gv.groupby(key)["GEHS_v"].mean().rename("mean_gehs").reset_index()
    mm = w_mean.merge(gm, on=key)
    rr, pp = stats.pearsonr(mm["mean_gehs"], mm["mean_weight"])
    mm["w_dm"] = mm["mean_weight"] - mm.groupby("experiment")["mean_weight"].transform("mean")
    mm["g_dm"] = mm["mean_gehs"] - mm.groupby("experiment")["mean_gehs"].transform("mean")
    rw, pw = stats.pearsonr(mm["g_dm"], mm["w_dm"])
    rows.append((name, gv["GEHS_v"].mean(), rr, pp, rw, pw))
    log.append(f"  {name}: mean GEHS {gv['GEHS_v'].mean():.1f}; r vs harvest weight {rr:.2f} (p={pp:.2f}); "
               f"within-experiment r {rw:.2f} (p={pw:.2f})")
pd.DataFrame(rows, columns=["variant", "mean_gehs", "r_pooled", "p_pooled", "r_within_exp", "p_within_exp"]
             ).to_csv("gehs_sensitivity.csv", index=False)

with open("gehs_validation.txt", "w") as f:
    f.write("\n".join(log))
print("\n".join(log[-5:]))
