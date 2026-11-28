"""
Reshapes the raw HydroGrowNet of Batavia experiment workbooks
(EXP_1/2/3__Environmental_Conditions_and_Plant_Measurements.xlsx)
into two tidy, analysis-ready CSVs:

1. portable_water_quality_long.csv
   One row per (experiment, date, time_block, replicate, treatment):
   pH, EC, TDS, water_temp  (manual portable-meter readings, ~2x/day)
   plus block-level Lux, RH_percent, air_temp_portable.

2. environmental_sensor_hourly.csv
   One row per (experiment, timestamp):
   RH_percent, air_temp, CO2_ppm  (automated hourly sensor log)

Also writes reshape_log.txt documenting every decision made, including
the Excel date auto-conversion bug found in EXP_1's portable sheet.

Run: python3 reshape_hydrogrownet_data.py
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

PORTABLE_SHEET = "Water quality parametersPortabl"
SENSOR_SHEET = "Water quality measurments Senso"

MISSING_TOKENS = {"-", "", " ", "n/a", "na", "NA", "N/A"}


def clean_num(v):
    """Turn placeholder/missing markers into NaN, otherwise coerce to float."""
    if v is None:
        return np.nan
    if isinstance(v, str) and v.strip() in MISSING_TOKENS:
        return np.nan
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def fix_portable_date(v):
    """
    The portable-meter sheet mixes two date representations:
    - Plain text 'DD/M/YYYY' strings (correct, unambiguous whenever day > 12)
    - Excel-auto-converted datetime objects, which Excel parsed as MM/DD/YYYY
      whenever both day and month were <=12, silently swapping them.
    Text cells are trusted as ground truth (day>12 forced Excel to leave them
    as text rather than mis-parse them), so datetime objects are corrected by
    swapping month/day back.
    """
    if v is None:
        return None
    if isinstance(v, str):
        s = v.strip().replace("\\", "/")
        if not s:
            return None
        return dt.datetime.strptime(s, "%d/%m/%Y").date()
    if isinstance(v, dt.datetime):
        return dt.date(v.year, v.day, v.month)  # swap back
    return v


def parse_group_label(label):
    """'Replicate 2 T1' -> (2, 'T1')"""
    m = re.search(r"Replicate\s*(\d+)\s*(T\d+)", label or "", re.IGNORECASE)
    if not m:
        return None, None
    return int(m.group(1)), m.group(2).upper()


def find_aux_columns(ws, row2_vals, start_col, end_col):
    """Within an aux region (Lux/RH%/Air temp), map each label to its column."""
    mapping = {}
    for c in range(start_col, end_col + 1):
        label = (row2_vals[c] or "").strip().lower()
        if "lux" in label:
            mapping["lux"] = c
        elif "rh" in label:
            mapping["rh_percent"] = c
        elif "air" in label:
            mapping["air_temp_portable"] = c
    return mapping


def reshape_portable_sheet(ws, experiment):
    row1 = {c: ws.cell(row=1, column=c).value for c in range(1, ws.max_column + 1)}
    row2 = {c: ws.cell(row=2, column=c).value for c in range(1, ws.max_column + 1)}

    # Forward-fill row2 group labels within each 4-column metric group
    group_col = {}
    last_label = None
    for c in range(2, ws.max_column + 1):
        if row2[c]:
            last_label = row2[c]
        group_col[c] = last_label

    # Identify the two time blocks by locating the two time markers in row1
    time_marker_cols = [c for c, v in row1.items() if isinstance(v, dt.time)]
    time_marker_cols.sort()
    block_ranges = []
    for i, start in enumerate(time_marker_cols):
        end = (time_marker_cols[i + 1] - 1) if i + 1 < len(time_marker_cols) else ws.max_column
        block_ranges.append((row1[start].strftime("%H:%M"), start, end))

    records = []
    aux_records = []

    for r in range(4, ws.max_row + 1):
        raw_date = ws.cell(row=r, column=1).value
        if raw_date is None:
            continue
        date_val = fix_portable_date(raw_date)
        if date_val is None:
            continue

        for time_label, start, end in block_ranges:
            # replicate/treatment groups: 6 groups x 4 metric columns
            group_starts = sorted({c for c in range(start, end + 1)
                                    if group_col.get(c) and "Replicate" in str(group_col[c])
                                    and c == min(cc for cc in range(start, end + 1)
                                                  if group_col.get(cc) == group_col[c])})
            for gcol in group_starts:
                replicate, treatment = parse_group_label(group_col[gcol])
                if replicate is None:
                    continue
                pH = clean_num(ws.cell(row=r, column=gcol).value)
                EC = clean_num(ws.cell(row=r, column=gcol + 1).value)
                TDS = clean_num(ws.cell(row=r, column=gcol + 2).value)
                water_temp = clean_num(ws.cell(row=r, column=gcol + 3).value)
                records.append({
                    "experiment": experiment,
                    "date": date_val,
                    "time_block": time_label,
                    "replicate": replicate,
                    "treatment": treatment,
                    "pH": pH,
                    "EC": EC,
                    "TDS": TDS,
                    "water_temp": water_temp,
                })

            aux_map = find_aux_columns(ws, row2, start, end)
            if aux_map:
                aux_records.append({
                    "experiment": experiment,
                    "date": date_val,
                    "time_block": time_label,
                    "lux": clean_num(ws.cell(row=r, column=aux_map["lux"]).value) if "lux" in aux_map else np.nan,
                    "rh_percent": clean_num(ws.cell(row=r, column=aux_map["rh_percent"]).value) if "rh_percent" in aux_map else np.nan,
                    "air_temp_portable": clean_num(ws.cell(row=r, column=aux_map["air_temp_portable"]).value) if "air_temp_portable" in aux_map else np.nan,
                })

    return pd.DataFrame(records), pd.DataFrame(aux_records)


def reshape_sensor_sheet(ws, experiment):
    # Columns G-K (7-11): Date, Time, RH%, Air temp, CO2 (automated hourly log)
    records = []
    for r in range(3, ws.max_row + 1):
        date_val = ws.cell(row=r, column=7).value
        time_val = ws.cell(row=r, column=8).value
        if date_val is None or time_val is None:
            continue
        if isinstance(date_val, dt.datetime):
            date_val = date_val.date()
        timestamp = dt.datetime.combine(date_val, time_val) if isinstance(time_val, dt.time) else None
        records.append({
            "experiment": experiment,
            "timestamp": timestamp,
            "rh_percent": clean_num(ws.cell(row=r, column=9).value),
            "air_temp": clean_num(ws.cell(row=r, column=10).value),
            "CO2_ppm": clean_num(ws.cell(row=r, column=11).value),
        })
    return pd.DataFrame(records)


def main():
    log = []
    all_portable, all_aux, all_sensor = [], [], []

    for exp, path in FILES.items():
        wb = openpyxl.load_workbook(path, data_only=True)
        p_df, aux_df = reshape_portable_sheet(wb[PORTABLE_SHEET], exp)
        s_df = reshape_sensor_sheet(wb[SENSOR_SHEET], exp)
        all_portable.append(p_df)
        all_aux.append(aux_df)
        all_sensor.append(s_df)
        log.append(f"EXP {exp}: {len(p_df)} portable replicate-level rows, "
                    f"{p_df['date'].nunique()} unique days, "
                    f"{len(s_df)} hourly sensor rows")

    portable = pd.concat(all_portable, ignore_index=True)
    aux = pd.concat(all_aux, ignore_index=True).drop_duplicates()
    sensor = pd.concat(all_sensor, ignore_index=True)

    # Merge block-level Lux/RH/AirTemp into the replicate-level table
    portable = portable.merge(aux, on=["experiment", "date", "time_block"], how="left")

    log.append("")
    log.append("Date fix: EXP_1 rows where the portable sheet stored a datetime object "
                "(Excel auto-converted 'DD/M/YYYY' text into a date, misreading it as "
                "MM/DD/YYYY whenever both parts were <=12) were corrected by swapping "
                "month/day back. Plain-text date cells (day>12, which Excel could not "
                "silently misparse) were trusted as-is and parsed as DD/M/YYYY.")
    log.append("")
    log.append(f"Total portable replicate-level rows (all experiments): {len(portable)}")
    log.append(f"Total hourly sensor rows (all experiments): {len(sensor)}")
    log.append("")
    log.append("Replicates were kept as separate rows (not averaged), tagged by "
                "'replicate' and 'treatment' columns. Recommendation: stratify any "
                "train/test split by (experiment, date) rather than by row, since the "
                "3 replicates on a given day are not independent observations.")

    missing_pct = portable[["pH", "EC", "TDS", "water_temp"]].isna().mean() * 100
    log.append("")
    log.append("Missing-value % per metric in portable table (raw, before any imputation):")
    for col, pct in missing_pct.items():
        log.append(f"  {col}: {pct:.1f}%")

    portable.to_csv("portable_water_quality_long.csv", index=False)
    sensor.to_csv("environmental_sensor_hourly.csv", index=False)
    with open("reshape_log.txt", "w") as f:
        f.write("\n".join(log))

    print("\n".join(log))
    print("\nSaved -> portable_water_quality_long.csv")
    print("Saved -> environmental_sensor_hourly.csv")
    print("Saved -> reshape_log.txt")


if __name__ == "__main__":
    main()
