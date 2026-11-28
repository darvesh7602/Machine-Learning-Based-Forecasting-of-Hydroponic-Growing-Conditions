"""
Builds the three "knowledge contribution" deliverables requested by the
supervisor:

1. Growing Environment Health Score (GEHS) -- a 0-100 composite score per
   reading, built from literature-cited optimal ranges for pH, EC, water
   temperature, humidity and CO2 in hydroponic lettuce production.

2. Resource consumption totals -- nutrient solution (ml) and
   acid/water (ml or L) used per (experiment, replicate, treatment) group,
   parsed from the raw "Nutrients & Water consumption" sheets.

3. Resource efficiency -- % of total nutrient solution consumed by groups
   whose harvested plants were classified "healthy" (above-median total
   weight) vs "unhealthy", parsed from the raw "Harvest measurements" sheets.

IMPORTANT ASSUMPTIONS (also written to knowledge_contribution_log.txt):
- Experiment 1's harvest sheet block labels "R{a}-T{b}" are interpreted as
  treatment={a}, replicate={b} (a best-guess correction for what looks like
  a swapped label -- see conversation record). This should be confirmed
  with the supervisor.
- "Healthy" is defined as total harvested weight at/above the pooled median
  across all measured plants, since no external marketable-weight threshold
  specific to this exact system/cultivar was available. This is a
  data-relative definition, not an absolute one, and should be stated as
  such in the report.

Run: python3 knowledge_contribution.py
"""

import re
import datetime as dt
import openpyxl
import pandas as pd
import numpy as np

FILES = {
    1: "../01_uploads/EXP_1__Environmental_Conditions_and_Plant_Measurements.xlsx",
    2: "../01_uploads/EXP_2__Environmental_Conditions_and_Plant_Measurements.xlsx",
    3: "../01_uploads/EXP_3__Environmental_Conditions_and_Plant_Measurements.xlsx",
}

NUTRIENT_SHEET_NAMES = {
    1: "Nutrients  Water consumptions",
    2: "Nutrients  Water consumptions",
    3: "Nutrients Water Consumptions",
}
HARVEST_SHEET_NAMES = {
    1: "Harvest measurements 842024",
    2: "Harvest measurements",
    3: "Harvest measurements 1862024",
}

log = []


def fix_date(v, ref_start=None, ref_end=None):
    """Same Excel DD/M/YYYY vs auto-converted MM/DD bug fix used earlier.
    When ambiguous and a valid experiment date range is given, picks the
    interpretation that actually falls inside the experiment's date range."""
    if v is None:
        return None
    if isinstance(v, str):
        s = v.strip().replace("\\", "/")
        if not s:
            return None
        try:
            return dt.datetime.strptime(s, "%d/%m/%Y").date()
        except ValueError:
            return None
    if isinstance(v, dt.datetime):
        as_is = v.date()
        swapped = dt.date(v.year, v.day, v.month) if v.day <= 12 else as_is
        if ref_start and ref_end:
            if ref_start <= swapped <= ref_end:
                return swapped
            if ref_start <= as_is <= ref_end:
                return as_is
        return swapped
    return v


EXPERIMENT_RANGES = {
    1: (dt.date(2024, 3, 10), dt.date(2024, 4, 8)),
    2: (dt.date(2024, 4, 13), dt.date(2024, 5, 13)),
    3: (dt.date(2024, 5, 19), dt.date(2024, 6, 17)),
}


# =================================================================
# PART 1: Resource consumption (Nutrients & Water/Acid consumption sheets)
# =================================================================
def parse_consumption_block(ws, start_col, exp, ref_range):
    date_col = start_col
    group_cols = list(range(start_col + 1, start_col + 7))
    row2 = {c: ws.cell(row=2, column=c).value for c in group_cols}
    records = []
    for r in range(3, ws.max_row + 1):
        raw_date = ws.cell(row=r, column=date_col).value
        vals = [ws.cell(row=r, column=c).value for c in group_cols]
        if isinstance(raw_date, str) and fix_date(raw_date) is None:
            continue  # summary/label row (e.g. "Total"), not a data row
        if raw_date is None and all(v is None for v in vals):
            continue
        date_val = fix_date(raw_date, *ref_range) if raw_date is not None else None
        for c, v in zip(group_cols, vals):
            label = row2.get(c, "")
            m = re.search(r"Replicate\s*(\d+)\s*(T\d+)", label or "", re.IGNORECASE)
            if not m or v is None:
                continue
            try:
                v = float(v)
            except (TypeError, ValueError):
                continue
            records.append({
                "experiment": exp,
                "date": date_val,
                "replicate": int(m.group(1)),
                "treatment": m.group(2).upper(),
                "amount": v,
            })
    return pd.DataFrame(records)


consumption_frames = []
for exp, path in FILES.items():
    wb = openpyxl.load_workbook(path, data_only=True)
    ws = wb[NUTRIENT_SHEET_NAMES[exp]]
    header1 = {c: ws.cell(row=1, column=c).value for c in range(1, ws.max_column + 1)}
    nutrient_start = 1
    # The second metric block (acid or water) starts at its own "Date" column,
    # NOT at the first non-empty header after column 1 (that is the nutrient
    # block's title cell, which previously caused the second block to be
    # mis-parsed as a shifted copy of the nutrient block).
    second_start = next(c for c, v in header1.items()
                        if c > 1 and isinstance(v, str) and v.strip().lower() == "date")
    metric2_name = "acid_ml" if "Acid" in str(header1[second_start + 1]) else "water_L"

    nutrient_df = parse_consumption_block(ws, nutrient_start, exp, EXPERIMENT_RANGES[exp])
    nutrient_df["metric"] = "nutrient_ml"
    second_df = parse_consumption_block(ws, second_start, exp, EXPERIMENT_RANGES[exp])
    second_df["metric"] = metric2_name

    consumption_frames.append(nutrient_df)
    consumption_frames.append(second_df)

consumption_long = pd.concat(consumption_frames, ignore_index=True)
n_missing_date = consumption_long["date"].isna().sum()
log.append(f"Parsed {len(consumption_long)} resource-consumption entries across all 3 "
           f"experiments. {n_missing_date} entries had no recorded date (likely an "
           f"initial reservoir fill logged before daily dating began) -- kept in the "
           f"totals but excluded from any date-based analysis.")

consumption_totals = (
    consumption_long.groupby(["experiment", "replicate", "treatment", "metric"])["amount"]
    .sum()
    .unstack("metric")
    .reset_index()
)
consumption_totals.to_csv("resource_consumption_by_group.csv", index=False)
log.append("\nTotal resource consumption per (experiment, replicate, treatment):")
log.append(consumption_totals.to_string(index=False))


# =================================================================
# PART 2: Harvest measurements (per-plant outcomes)
# =================================================================
HARVEST_COLS_STD = ["plant_no", "total_weight_g", "plant_height_cm", "shoot_length_cm",
                     "root_length_cm", "head_diameter_raw", "stem_diameter_cm",
                     "shoot_weight_before_g", "shoot_weight_after_g", "root_weight_g", "no_of_leaves"]


def parse_head_diameter(v):
    if v is None:
        return np.nan
    if isinstance(v, str) and "*" in v:
        try:
            a, b = v.split("*")
            return (float(a) + float(b)) / 2
        except ValueError:
            return np.nan
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def parse_harvest_exp1_exp2(ws, exp, swap_rt):
    records = []
    replicate, treatment = None, None
    for r in range(1, ws.max_row + 1):
        v1 = ws.cell(row=r, column=1).value
        if isinstance(v1, str) and re.match(r"R\d+-T\d+", v1):
            m = re.match(r"R(\d+)-T(\d+)", v1)
            a, b = int(m.group(1)), int(m.group(2))
            if swap_rt:
                treatment, replicate = f"T{a}", b   # R index is really treatment, T index is really replicate
            else:
                replicate, treatment = a, f"T{b}"
            continue
        plant_no = ws.cell(row=r, column=1).value
        if not isinstance(plant_no, (int, float)):
            continue
        row_vals = [ws.cell(row=r, column=c).value for c in range(1, 12)]
        rec = dict(zip(HARVEST_COLS_STD, row_vals))
        rec["head_diameter_cm"] = parse_head_diameter(rec.pop("head_diameter_raw"))
        rec["experiment"] = exp
        rec["replicate"] = replicate
        rec["treatment"] = treatment
        records.append(rec)
    return pd.DataFrame(records)


def parse_harvest_exp3(ws, exp):
    records = []
    replicate, treatment = None, None
    cols3 = ["system", "plant_no", "plant_height_cm", "shoot_length_cm", "root_length_cm",
             "head_diameter_raw", "total_weight_g", "stem_diameter_cm",
             "shoot_weight_before_g", "shoot_weight_after_g", "root_weight_g"]
    for r in range(1, ws.max_row + 1):
        v1 = ws.cell(row=r, column=1).value
        if isinstance(v1, str) and re.match(r"R\d+T\d+", v1):
            m = re.match(r"R(\d+)T(\d+)", v1)
            replicate, treatment = int(m.group(1)), f"T{m.group(2)}"
            continue
        plant_no = ws.cell(row=r, column=2).value
        if not isinstance(plant_no, (int, float)):
            continue
        row_vals = [ws.cell(row=r, column=c).value for c in range(1, 12)]
        rec = dict(zip(cols3, row_vals))
        rec["head_diameter_cm"] = parse_head_diameter(rec.pop("head_diameter_raw"))
        rec["no_of_leaves"] = np.nan
        rec["experiment"] = exp
        rec["replicate"] = replicate
        rec["treatment"] = treatment
        records.append(rec)
    return pd.DataFrame(records)


harvest_frames = []
for exp, path in FILES.items():
    wb = openpyxl.load_workbook(path, data_only=True)
    ws = wb[HARVEST_SHEET_NAMES[exp]]
    if exp == 3:
        harvest_frames.append(parse_harvest_exp3(ws, exp))
    else:
        harvest_frames.append(parse_harvest_exp1_exp2(ws, exp, swap_rt=(exp == 1)))

harvest = pd.concat(harvest_frames, ignore_index=True)
log.append(f"\nParsed {len(harvest)} individual plant harvest records across 3 experiments.")
log.append("Experiment 1 block labels were interpreted with treatment/replicate SWAPPED "
           "(R-index -> treatment, T-index -> replicate) -- this is a best-guess "
           "correction, confirm with supervisor.")

harvest.to_csv("harvest_measurements_long.csv", index=False)

# ---------------------------------------------------------------
# Define "healthy" as total_weight_g >= pooled median (data-relative,
# since no external marketable-weight benchmark was available)
# ---------------------------------------------------------------
median_weight_pooled = harvest["total_weight_g"].median()
median_weight_by_exp = harvest.groupby("experiment")["total_weight_g"].transform("median")
harvest["is_healthy"] = harvest["total_weight_g"] >= median_weight_by_exp
log.append(f"\n'Healthy' defined as total_weight_g >= that EXPERIMENT's own median (not a "
           f"single pooled median across all 3 experiments). This avoids penalising an "
           f"entire experiment for a seasonal/run-level yield difference unrelated to "
           f"water-quality treatment -- e.g. Experiment 1 averaged {harvest[harvest.experiment==1]['total_weight_g'].mean():.0f}g "
           f"vs Experiment 2's {harvest[harvest.experiment==2]['total_weight_g'].mean():.0f}g, "
           f"a real run-to-run difference that a single global threshold would have wrongly "
           f"attributed to treatment/replicate quality. Per-experiment medians: "
           + ", ".join(f"Exp {e}: {harvest[harvest.experiment==e]['total_weight_g'].median():.0f}g"
                        for e in sorted(harvest['experiment'].unique())))

group_health = (
    harvest.groupby(["experiment", "replicate", "treatment"])["is_healthy"]
    .mean()
    .reset_index()
    .rename(columns={"is_healthy": "pct_plants_healthy"})
)
group_health["group_classification"] = np.where(
    group_health["pct_plants_healthy"] >= 0.5, "healthy_group", "unhealthy_group"
)
log.append("\nPer-group health rate:")
log.append(group_health.to_string(index=False))


# =================================================================
# PART 3: Resource efficiency -- % of nutrient used by healthy groups
# =================================================================
merged_eff = consumption_totals.merge(group_health, on=["experiment", "replicate", "treatment"], how="inner")
merged_eff.to_csv("resource_efficiency_by_group.csv", index=False)

total_nutrient = merged_eff["nutrient_ml"].sum()
healthy_nutrient = merged_eff.loc[merged_eff["group_classification"] == "healthy_group", "nutrient_ml"].sum()
efficiency_pct = 100 * healthy_nutrient / total_nutrient if total_nutrient else np.nan

log.append(f"\nRESOURCE EFFICIENCY: {efficiency_pct:.1f}% of total nutrient solution "
           f"({total_nutrient:.0f} ml across all groups) was consumed by groups classified "
           f"'healthy' ({healthy_nutrient:.0f} ml). The remaining "
           f"{100 - efficiency_pct:.1f}% was consumed by groups whose plants ended up "
           f"below the median harvested weight.")


# =================================================================
# PART 4: Growing Environment Health Score (GEHS)
# =================================================================
OPTIMAL_RANGES = {
    "pH": (5.5, 6.5, 0.25),
    "EC": (1.2, 1.8, 0.25),
    "water_temp": (18, 22, 0.20),
    "rh_percent_sensor": (60, 80, 0.15),
    "CO2_ppm": (700, 1300, 0.15),
}

df = pd.read_csv("hydrogrownet_cleaned.csv")


def param_score(value, low, high):
    if pd.isna(value):
        return np.nan
    if low <= value <= high:
        return 100.0
    width = high - low
    dist = (low - value) if value < low else (value - high)
    return max(0.0, 100.0 - 100.0 * dist / width)


for var, (low, high, weight) in OPTIMAL_RANGES.items():
    df[f"{var}_score"] = df[var].apply(lambda v: param_score(v, low, high))

score_cols = [f"{v}_score" for v in OPTIMAL_RANGES]
weights = np.array([OPTIMAL_RANGES[v][2] for v in OPTIMAL_RANGES])


def weighted_gehs(row):
    scores = row[score_cols].values.astype(float)
    mask = ~np.isnan(scores)
    if mask.sum() == 0:
        return np.nan
    w = weights[mask]
    return float(np.dot(scores[mask], w) / w.sum())


df["GEHS"] = df.apply(weighted_gehs, axis=1)
df.to_csv("hydrogrownet_with_gehs.csv", index=False)

log.append("\nGROWING ENVIRONMENT HEALTH SCORE (GEHS)")
log.append("GEHS = weighted average of per-parameter scores (100 if within the literature-")
log.append("optimal range, decreasing linearly to 0 at one full range-width outside it):")
for var, (low, high, weight) in OPTIMAL_RANGES.items():
    log.append(f"  {var}: optimal [{low}, {high}], weight {weight}")
log.append(f"\nOverall dataset mean GEHS: {df['GEHS'].mean():.1f} / 100")

gehs_by_exp = df.groupby("experiment")["GEHS"].mean()
log.append("\nMean GEHS per experiment:")
log.append(gehs_by_exp.round(1).to_string())

gehs_by_treat = df.groupby("treatment")["GEHS"].mean()
log.append("\nMean GEHS per treatment:")
log.append(gehs_by_treat.round(1).to_string())

with open("knowledge_contribution_log.txt", "w") as f:
    f.write("\n".join(log))

print("\n".join(log))
print("\nSaved: resource_consumption_by_group.csv, harvest_measurements_long.csv,")
print("       resource_efficiency_by_group.csv, hydrogrownet_with_gehs.csv,")
print("       knowledge_contribution_log.txt")
