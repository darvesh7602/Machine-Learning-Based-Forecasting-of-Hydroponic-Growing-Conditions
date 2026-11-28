"""Safe storage and normalization for user-managed indoor-farming datasets."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import json
import re
import shutil
import uuid

import pandas as pd

DASHBOARD_DIR = Path(__file__).resolve().parent
STORE_DIR = DASHBOARD_DIR / "dataset_store"
BACKUP_DIR = STORE_DIR / "backups"
ACTIVE_CSV = STORE_DIR / "active_dataset.csv"
METADATA_JSON = STORE_DIR / "metadata.json"

# Canonical dashboard fields -> common labels found in CSV/Excel sensor exports.
ALIASES = {
    "timestamp": ["timestamp", "datetime", "date_time", "date time", "date", "time", "recorded_at", "created_at", "logged_at"],
    "pH": ["ph", "ph_value", "phvalue", "water_ph", "water ph", "ph reading", "ph sensor"],
    "EC": ["ec", "ec_ms_cm", "ecmscm", "ec (ms/cm)", "electrical_conductivity", "electrical conductivity", "conductivity", "ec_value"],
    "TDS": ["tds", "tds_ppm", "total_dissolved_solids", "total dissolved solids"],
    "water_temp": ["water_temp", "watertemp", "water temperature", "water_temperature", "watertemperature", "water temp", "water_temp_c", "temperature_water"],
    "air_temp": ["air_temp", "airtemp", "air temperature", "air_temperature", "ambient_temp", "temperature_air", "temperature"],
    "humidity": ["humidity", "rh", "rh_percent", "relative_humidity", "relativehumidity", "relative humidity", "humidity_percent"],
    "CO2_ppm": ["co2", "co2_ppm", "co2ppm", "co₂", "carbon_dioxide", "carbon dioxide"],
    "light_lux": ["light", "light_lux", "lux", "illumination", "light_intensity", "light intensity"],
    "water_level": ["water_level", "water level", "water_level_cm", "tank_level"],
    "flow_rate": ["flow_rate", "flow rate", "water_flow", "flow"],
    "plant_height_cm": ["plant_height_cm", "plant height", "height_cm", "plant_height"],
    "harvest_weight_g": ["harvest_weight_g", "harvest_weight", "harvest weight", "total_weight_g", "weight_g", "harvest weight (g)"],
}


def _slug(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename known fields while preserving unknown columns and their data."""
    if df.empty or len(df.columns) == 0:
        raise ValueError("The uploaded file has no data columns.")
    result = df.copy()
    result.columns = [str(c).strip() for c in result.columns]
    lookup = {_slug(c): c for c in result.columns}
    rename = {}
    used = set()
    for canonical, aliases in ALIASES.items():
        for alias in aliases:
            original = lookup.get(_slug(alias))
            if original is not None and original not in used:
                # Avoid overwriting a separate column that already has the canonical name.
                rename[original] = canonical
                used.add(original)
                break
    result = result.rename(columns=rename)
    if "timestamp" in result.columns:
        result["timestamp"] = pd.to_datetime(result["timestamp"], errors="coerce", dayfirst=False)
        # Preserve invalid timestamps as missing; show validation counts to the user.
    numeric_fields = [c for c in ALIASES if c != "timestamp" and c in result.columns]
    for col in numeric_fields:
        result[col] = pd.to_numeric(result[col].astype(str).str.replace(",", "", regex=False), errors="coerce")
    # Remove truly blank spreadsheet rows and rows that have metadata/time but no
    # usable measurement values. Preserve partially populated observations so one
    # missing sensor does not erase the other valid measurements from that row.
    original_rows = len(result)
    result = result.dropna(how="all").copy()
    sensor_cols = [c for c in ALIASES if c != "timestamp" and c in result.columns]
    if sensor_cols:
        has_measurement = result[sensor_cols].notna().any(axis=1)
        result = result.loc[has_measurement].copy()
    dropped_rows = original_rows - len(result)
    result.attrs["dropped_empty_measurement_rows"] = int(dropped_rows)
    result = result.reset_index(drop=True)
    if result.empty:
        raise ValueError("No usable measurement rows were found. Check that the file contains numeric sensor or plant-measurement values.")
    if not sensor_cols:
        raise ValueError(
            "No recognized sensor or plant-measurement columns were found. Include at least one of: "
            "pH, EC, water temperature, air temperature, humidity, CO2, TDS, light, water level, or harvest weight."
        )
    if "timestamp" in result.columns:
        result = result.sort_values("timestamp", na_position="last", kind="stable").reset_index(drop=True)
    return result


def read_upload(filename: str, content: bytes, sheet_name: str | int = 0) -> pd.DataFrame:
    suffix = Path(filename).suffix.lower()
    if suffix == ".csv":
        from io import BytesIO
        # Try common encodings, retaining normal pandas delimiter detection.
        last_error = None
        for encoding in ("utf-8-sig", "utf-8", "latin-1"):
            try:
                df = pd.read_csv(BytesIO(content), encoding=encoding, sep=None, engine="python")
                break
            except Exception as exc:
                last_error = exc
        else:
            raise ValueError(f"Could not read CSV file: {last_error}")
    elif suffix in (".xlsx", ".xlsm"):
        from io import BytesIO
        try:
            df = pd.read_excel(BytesIO(content), sheet_name=sheet_name)
        except Exception as exc:
            raise ValueError(f"Could not read Excel workbook/sheet: {exc}") from exc
    else:
        raise ValueError("Unsupported file type. Upload a CSV or Excel (.xlsx/.xlsm) file.")
    return normalize_columns(df)


def status() -> dict:
    if not METADATA_JSON.exists():
        return {"state": "legacy", "message": "No user-managed dataset selected; using the original FYP dataset."}
    try:
        data = json.loads(METADATA_JSON.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {"state": "empty"}
    except Exception:
        return {"state": "empty", "message": "Dataset metadata could not be read."}


def active_dataset() -> pd.DataFrame | None:
    info = status()
    if info.get("state") != "active" or not ACTIVE_CSV.exists():
        return None
    df = pd.read_csv(ACTIVE_CSV)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    return df


def _backup_current(reason: str) -> Path | None:
    paths = [ACTIVE_CSV, METADATA_JSON]
    existing = [p for p in paths if p.exists()]
    if not existing:
        return None
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    target = BACKUP_DIR / f"{stamp}_{reason}_{uuid.uuid4().hex[:6]}"
    target.mkdir(parents=True, exist_ok=False)
    for path in existing:
        shutil.copy2(path, target / path.name)
    return target


def replace_active_dataset(df: pd.DataFrame, source_filename: str) -> Path | None:
    """Backup current managed dataset, then atomically activate a validated replacement."""
    STORE_DIR.mkdir(parents=True, exist_ok=True)
    backup = _backup_current("before_replace")
    tmp = STORE_DIR / f"active_dataset.{uuid.uuid4().hex}.tmp"
    try:
        df.to_csv(tmp, index=False, encoding="utf-8")
        tmp.replace(ACTIVE_CSV)
        info = {
            "state": "active",
            "source_filename": Path(source_filename).name,
            "row_count": int(len(df)),
            "columns": list(map(str, df.columns)),
            "uploaded_at": datetime.now(timezone.utc).isoformat(),
            "backup_before_replace": str(backup.relative_to(STORE_DIR)) if backup else None,
        }
        tmp_meta = STORE_DIR / f"metadata.{uuid.uuid4().hex}.tmp"
        tmp_meta.write_text(json.dumps(info, indent=2), encoding="utf-8")
        tmp_meta.replace(METADATA_JSON)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return backup


def clear_active_dataset() -> Path | None:
    """Back up the active data and mark the dashboard as intentionally empty."""
    STORE_DIR.mkdir(parents=True, exist_ok=True)
    backup = _backup_current("before_clear")
    ACTIVE_CSV.unlink(missing_ok=True)
    info = {
        "state": "empty",
        "cleared_at": datetime.now(timezone.utc).isoformat(),
        "backup_before_clear": str(backup.relative_to(STORE_DIR)) if backup else None,
    }
    tmp_meta = STORE_DIR / f"metadata.{uuid.uuid4().hex}.tmp"
    tmp_meta.write_text(json.dumps(info, indent=2), encoding="utf-8")
    tmp_meta.replace(METADATA_JSON)
    return backup


def append_to_active_dataset(new_df: pd.DataFrame, source_filename: str) -> tuple[pd.DataFrame, Path | None]:
    current = active_dataset()
    if current is None:
        raise ValueError("There is no active dataset to append to. Choose Replace dataset first.")
    # Align union of columns; missing fields remain blank. Deduplicate exact rows only.
    combined = pd.concat([current, new_df], ignore_index=True, sort=False)
    before = len(combined)
    combined = combined.drop_duplicates().reset_index(drop=True)
    if "timestamp" in combined.columns:
        combined["timestamp"] = pd.to_datetime(combined["timestamp"], errors="coerce")
        combined = combined.sort_values("timestamp", na_position="last", kind="stable").reset_index(drop=True)
    backup = _backup_current("before_append")
    STORE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = STORE_DIR / f"active_dataset.{uuid.uuid4().hex}.tmp"
    combined.to_csv(tmp, index=False, encoding="utf-8")
    tmp.replace(ACTIVE_CSV)
    info = status()
    info.update({"state": "active", "row_count": int(len(combined)), "columns": list(map(str, combined.columns)),
                 "last_appended_filename": Path(source_filename).name,
                 "appended_at": datetime.now(timezone.utc).isoformat(),
                 "backup_before_append": str(backup.relative_to(STORE_DIR)) if backup else None,
                 "duplicate_rows_removed": int(before - len(combined))})
    tmp_meta = STORE_DIR / f"metadata.{uuid.uuid4().hex}.tmp"
    tmp_meta.write_text(json.dumps(info, indent=2), encoding="utf-8")
    tmp_meta.replace(METADATA_JSON)
    return combined, backup
