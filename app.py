"""
Predictive Analytics Dashboard for Indoor Farming Resource Management
FYP II -- Darvesh Singh (22008826)

Run locally with:
    pip install -r requirements.txt
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import joblib
from pathlib import Path
import re
import sys
import shutil
import subprocess
import tempfile
from openpyxl import load_workbook

from dataset_manager import (
    STORE_DIR, BACKUP_DIR, ACTIVE_CSV, METADATA_JSON, status as dataset_status,
    active_dataset, read_upload, replace_active_dataset, append_to_active_dataset,
    clear_active_dataset,
)

BASE = Path(__file__).resolve().parent
DATA = BASE.parent / "outputs"
MODELS = BASE.parent / "outputs"

st.set_page_config(
    page_title="Indoor Farming Resource Dashboard",
    page_icon="🥬",
    layout="wide",
)

OPTIMAL_RANGES = {
    "pH": (5.5, 6.5),
    "EC": (1.2, 1.8),
    "water_temp": (18, 22),
    "rh_percent_sensor": (60, 80),
    "CO2_ppm": (700, 1300),
}


# Visual system: deep forest green, fresh mint, warm neutral surfaces.
st.markdown("""
<style>
:root { --forest: #12372A; --leaf: #2E7D55; --mint: #DDF4E5; --cream: #F6F8F3; --ink: #203A30; }
.stApp { background: radial-gradient(ellipse at 8% 0%, #E8F5EA 0%, transparent 34%), linear-gradient(180deg, #F7FAF6 0%, #FFFFFF 42%); }
[data-testid="stHeader"] { background: rgba(247,250,246,.9); }
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1480px; }
h1, h2, h3, h4, h5, h6 { color: var(--forest) !important; letter-spacing: -0.03em; }
h1 { font-weight: 850; }
h2, h3, h4, h5, h6 { font-weight: 750; }
p, label, [data-testid="stCaptionContainer"] { color: var(--ink); }
/* Readability override: keep headings and explanatory text dark on light surfaces. */
[data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li, [data-testid="stWidgetLabel"],
[data-testid="stCaptionContainer"] {
  color: #203A30;
}
[data-testid="stMarkdownContainer"] h1,
[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3,
[data-testid="stMarkdownContainer"] h4,
[data-testid="stMarkdownContainer"] h5,
[data-testid="stMarkdownContainer"] h6,
.stSubheader, .stHeading {
  color: #12372A !important;
}
[data-testid="stMetric"] {
  background: linear-gradient(145deg, #FFFFFF 0%, #EEF8F0 100%);
  border: 1px solid #D5E8D9; padding: 17px 19px; border-radius: 17px;
  box-shadow: 0 7px 22px rgba(18,55,42,.065); min-height: 104px;
  transition: transform .18s ease, box-shadow .18s ease;
}
[data-testid="stMetric"]:hover { transform: translateY(-2px); box-shadow: 0 10px 25px rgba(18,55,42,.10); }
[data-testid="stMetricLabel"] { color: #456657 !important; }
[data-testid="stMetricValue"] { color: #12372A !important; }
[data-testid="stMetricValue"] div,
[data-testid="stMetricValue"] span,
[data-testid="stMetricDelta"] { color: #12372A !important; }
[data-testid="stMetricLabel"] div,
[data-testid="stMetricLabel"] span { color: #456657 !important; }
.stTabs [data-baseweb="tab-list"] { gap: 7px; border-bottom: 1px solid #DCE8DE; }
.stTabs [data-baseweb="tab"] { background: #EEF5EF; border-radius: 10px 10px 0 0; padding: 10px 15px; color: #456657 !important; }
.stTabs [data-baseweb="tab"] * { color: #456657 !important; }
.stTabs [aria-selected="true"] { background: #DDF4E5 !important; color: #12372A !important; }
.stTabs [aria-selected="true"] * { color: #12372A !important; }
div[data-testid="stFileUploader"] { border: 1px dashed #91B69B; border-radius: 14px; padding: 8px; background: #FBFDFB; }
div[data-testid="stAlert"] { border-radius: 12px; }
div[data-testid="stDataFrame"] { border: 1px solid #E0E9E1; border-radius: 12px; overflow: hidden; }
[data-testid="stPlotlyChart"] { background: rgba(255,255,255,.60); border: 1px solid #E4EEE5; border-radius: 16px; padding: 8px 8px 0 8px; box-shadow: 0 4px 18px rgba(18,55,42,.035); }
.stButton > button { border-radius: 10px; font-weight: 650; }
hr { border-color: #E0E9E1; }
.small-muted { color: #60776A; font-size: .9rem; }
</style>
""", unsafe_allow_html=True)

PLOT_TEMPLATE = "plotly_white"
PLOT_COLORS = ["#2E7D55", "#4A90A4", "#E3A23D", "#8067A9", "#D46A6A", "#6A9F58"]


def remove_visibly_empty_rows(frame: pd.DataFrame, value_columns=None) -> pd.DataFrame:
    """Drop rows with no usable values in the selected analytical columns."""
    if frame is None or frame.empty:
        return frame.copy() if frame is not None else pd.DataFrame()
    cols = [c for c in (value_columns or frame.columns) if c in frame.columns]
    if not cols:
        return frame.dropna(how="all").copy()
    return frame.loc[frame[cols].notna().any(axis=1)].copy()


def display_table(frame: pd.DataFrame, value_columns=None, height=360):
    """Show meaningful rows only and render missing values explicitly."""
    clean = remove_visibly_empty_rows(frame, value_columns)
    if clean.empty:
        st.info("No recorded values are available for this selection.")
        return
    # Empty strings and whitespace are missing too; don't convert true zero values.
    clean = clean.replace(r"^\s*$", np.nan, regex=True)
    st.dataframe(clean.fillna("Not recorded"), use_container_width=True, hide_index=True, height=height)


def apply_chart_style(fig, height=380, title=""):
    """Apply consistent dashboard styling and always set an explicit chart title.

    Explicit title text avoids Plotly/Streamlit rendering the literal word
    'undefined' when a layout title object has font settings but no text.
    """
    fig.update_layout(
        template=PLOT_TEMPLATE, height=height,
        margin=dict(l=24, r=22, t=72 if title else 24, b=42),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,.82)",
        font=dict(family="Arial, sans-serif", size=12, color="#29483A"),
        title=dict(text=title or " ", x=0.015, xanchor="left",
                   y=0.98, yanchor="top", font=dict(size=18, color="#12372A")),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                    bgcolor="rgba(255,255,255,0.65)", borderwidth=0,
                    font=dict(color="#29483A", size=12),
                    title_font=dict(color="#29483A", size=12)),
        hoverlabel=dict(bgcolor="#12372A", font_color="white"),
        autosize=True,
    )
    fig.update_xaxes(showgrid=False, linecolor="#DCE8DE", ticks="outside", tickcolor="#DCE8DE",
                     tickfont=dict(color="#52665B"), title_font=dict(color="#52665B"))
    fig.update_yaxes(gridcolor="#E8EFE9", zerolinecolor="#DCE8DE", ticks="outside", tickcolor="#DCE8DE",
                     tickfont=dict(color="#52665B"), title_font=dict(color="#52665B"))
    return fig

# ---------------------------------------------------------------
# Data loading (cached so the dashboard stays fast)
# ---------------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv(DATA / "hydrogrownet_with_gehs.csv", parse_dates=["date"])
    features = pd.read_csv(DATA / "hydrogrownet_features.csv", parse_dates=["date"])
    consumption = pd.read_csv(DATA / "resource_consumption_by_group.csv")
    efficiency = pd.read_csv(DATA / "resource_efficiency_by_group.csv")
    harvest = pd.read_csv(DATA / "harvest_measurements_long.csv")
    anomalies = pd.read_csv(DATA / "anomaly_scores.csv", parse_dates=["date"])
    return df, features, consumption, efficiency, harvest, anomalies


@st.cache_resource
def load_models():
    models = {
        "pH": joblib.load(MODELS / "rf_model_pH.joblib"),
        "EC": joblib.load(MODELS / "rf_model_EC.joblib"),
        "water_temp": joblib.load(MODELS / "rf_model_water_temp.joblib"),
    }
    feature_imputer = joblib.load(MODELS / "feature_imputer.joblib")
    return models, feature_imputer


df, features, consumption, efficiency, harvest, anomalies = load_data()
models, feature_imputer = load_models()


def render_dataset_manager():
    """Dataset upload/replace/append/clear UI shared by both dashboard modes."""
    info = dataset_status()
    current = active_dataset()
    st.subheader("Dataset Manager")
    st.write("Upload a sensor export, replace the active dataset, append new readings, or clear the active dataset. CSV and Excel files are supported; filenames do not need EXP_1/EXP_2/EXP_3.")
    if current is not None:
        st.success(f"Active dataset: {info.get('source_filename', info.get('last_appended_filename', 'sensor dataset'))} · {len(current):,} rows · {len(current.columns)} columns")
        if info.get("uploaded_at"):
            st.caption(f"Uploaded: {info['uploaded_at']}")
        st.dataframe(current.head(10), use_container_width=True, hide_index=True)
    elif info.get("state") == "empty":
        st.warning("No active dataset. The dashboard is intentionally empty until you upload a new dataset or switch back to the original FYP dataset.")
    else:
        st.info("The original FYP dataset is currently being used. Uploading a new dataset will switch the dashboard to your new sensor data.")

    uploaded = st.file_uploader(
        "Upload sensor data (.csv, .xlsx, .xlsm)",
        type=["csv", "xlsx", "xlsm"],
        accept_multiple_files=False,
        key="managed_dataset_upload",
        help="Include at least one recognized sensor or plant-measurement column, such as pH, EC, water temperature, humidity, air temperature, CO2, TDS, light, or harvest weight."
    )
    actions = ["Replace active dataset"] + (["Append readings to active dataset"] if current is not None else [])
    action = st.radio("When the file is ready", actions, horizontal=True, key="managed_dataset_action")
    candidate = None
    if uploaded is not None:
        try:
            candidate = read_upload(uploaded.name, uploaded.getvalue())
            dropped = int(candidate.attrs.get("dropped_empty_measurement_rows", 0))
            st.success(f"File validated: {len(candidate):,} usable measurement rows and {len(candidate.columns)} columns.")
            if dropped:
                st.info(f"Removed {dropped:,} completely blank or measurement-empty row(s) from the upload preview. Partial readings were preserved.")
            st.caption("Recognized columns are standardized automatically. Unrecognized columns are preserved. Missing readings remain missing, never replaced with zero.")
            st.dataframe(candidate.head(10), use_container_width=True, hide_index=True)
            if "timestamp" in candidate.columns:
                invalid_times = int(candidate["timestamp"].isna().sum())
                if invalid_times:
                    st.warning(f"{invalid_times} row(s) have missing or unrecognized timestamps. Sensor values are retained, but these rows cannot be ordered by time.")
        except Exception as exc:
            st.error(f"Dataset validation failed: {exc}")

    confirm_upload = st.checkbox("I have checked the preview and understand this changes the active dataset.", key="managed_dataset_confirm_upload")
    if st.button("Activate dataset", type="primary", disabled=(candidate is None or not confirm_upload), key="managed_dataset_activate"):
        try:
            if action == "Append readings to active dataset":
                combined, backup = append_to_active_dataset(candidate, uploaded.name)
                st.success(f"Added readings successfully. Active dataset now contains {len(combined):,} rows. Backup: {backup.name if backup else 'not needed'}")
            else:
                backup = replace_active_dataset(candidate, uploaded.name)
                st.success(f"Dataset replaced successfully. Backup: {backup.name if backup else 'not needed'}")
            st.cache_data.clear()
            st.cache_resource.clear()
            st.rerun()
        except Exception as exc:
            st.error(f"Could not activate the dataset: {exc}")

    st.divider()
    st.subheader("Clear active dataset")
    st.write("This removes the managed active dataset from dashboard use. A timestamped backup is created first. Your original FYP files and outputs are not deleted.")
    clear_ack = st.checkbox("I understand the active dataset will be removed from the dashboard, with a backup kept on disk.", key="managed_dataset_clear_ack")
    if st.button("Clear active dataset", type="secondary", disabled=not clear_ack, key="managed_dataset_clear"):
        try:
            backup = clear_active_dataset()
            st.cache_data.clear()
            st.cache_resource.clear()
            st.success(f"Active dataset cleared. Backup saved to: {backup if backup else 'No previous managed dataset existed.'}")
            st.rerun()
        except Exception as exc:
            st.error(f"Could not clear the active dataset: {exc}")

    st.divider()
    if info.get("state") in ("active", "empty"):
        st.subheader("Switch back to original FYP dataset")
        st.caption("This only changes the dashboard's active source. It does not delete your uploaded sensor dataset or its backups.")
        if st.button("Use original FYP dataset", key="managed_dataset_restore_legacy"):
            METADATA_JSON.unlink(missing_ok=True)
            st.cache_data.clear()
            st.cache_resource.clear()
            st.rerun()
    if BACKUP_DIR.exists():
        backups = sorted([p for p in BACKUP_DIR.iterdir() if p.is_dir()], reverse=True)
        st.caption(f"Backups retained: {len(backups)} · Folder: {BACKUP_DIR}")
        if backups:
            with st.expander("Recent backups"):
                for backup in backups[:10]:
                    st.write(f"• {backup.name}")


def render_managed_sensor_dashboard(sensor_df: pd.DataFrame):
    """Generic monitoring view that does not assume experiment workbook names."""
    st.title("🥬 Indoor Farming Resource Dashboard")
    st.caption("User-managed sensor dataset · Standardized columns where recognized")
    tab_sensor, tab_manager, tab_about_managed = st.tabs(["📡 Sensor Monitoring", "🗂️ Dataset Manager", "ℹ️ About"])
    with tab_sensor:
        st.subheader("Sensor readings")
        st.caption("Charts are generated from the active dataset. Prediction and harvest-analysis features require suitable target labels and are not automatically trained on sensor-only data.")
        numeric_cols = [c for c in sensor_df.columns if pd.api.types.is_numeric_dtype(sensor_df[c])]
        if sensor_df.empty or not numeric_cols:
            st.warning("The active dataset has no numeric sensor columns to plot yet.")
        else:
            metric_cols = [c for c in ["pH", "EC", "water_temp", "air_temp", "humidity", "CO2_ppm", "TDS"] if c in sensor_df.columns]
            if metric_cols:
                cards = st.columns(min(4, len(metric_cols)))
                for i, col in enumerate(metric_cols[:4]):
                    valid_values = sensor_df.dropna(subset=[col])
                    value = valid_values.iloc[-1][col] if not valid_values.empty else np.nan
                    cards[i].metric(f"Latest {col}", f"{value:.2f}" if pd.notna(value) else "N/A")
            chart_cols = st.multiselect("Sensor fields to chart", numeric_cols, default=numeric_cols[:min(4, len(numeric_cols))], key="managed_sensor_chart_cols")
            if chart_cols:
                x_col = "timestamp" if "timestamp" in sensor_df.columns else None
                plot_df = sensor_df.copy()
                if x_col is None:
                    plot_df["Reading #"] = np.arange(1, len(plot_df) + 1)
                    x_col = "Reading #"
                # Remove rows that have no value in any selected series; keep partial rows.
                plot_df = plot_df.loc[plot_df[chart_cols].notna().any(axis=1)].copy()
                fig = px.line(plot_df, x=x_col, y=chart_cols, markers=True, title="Sensor readings over time",
                              color_discrete_sequence=PLOT_COLORS)
                apply_chart_style(fig, 430, "Sensor readings over time")
                st.plotly_chart(fig, use_container_width=True)
            st.subheader("Active dataset preview")
            display_table(sensor_df.tail(100), [c for c in sensor_df.columns if c not in ["timestamp"]], height=380)
            st.download_button("Download active dataset as CSV", sensor_df.to_csv(index=False).encode("utf-8"), file_name="active_sensor_dataset.csv", mime="text/csv")
    with tab_manager:
        render_dataset_manager()
    with tab_about_managed:
        st.subheader("About this dashboard")
        st.write("This mode supports user-managed CSV and Excel sensor datasets. Known fields such as pH, EC, water temperature, humidity, CO2, TDS, light, and harvest weight are standardized where possible. Unknown columns are preserved.")
        st.warning("Forecasting models from the original FYP dataset are not applied automatically to a new sensor dataset. Model training requires compatible features and target values.")


# Once a user-managed dataset has been activated or intentionally cleared, do not
# render charts from the original fixed experiment outputs by accident.
managed_status = dataset_status()
if managed_status.get("state") in ("active", "empty"):
    managed_df = active_dataset()
    if managed_df is not None:
        render_managed_sensor_dashboard(managed_df)
    else:
        st.title("🥬 Indoor Farming Resource Dashboard")
        st.caption("Dataset Manager")
        tab_empty, tab_manager, tab_about_empty = st.tabs(["📡 Sensor Monitoring", "🗂️ Dataset Manager", "ℹ️ About"])
        with tab_empty:
            st.info("There is no active dataset. Upload a new CSV/Excel sensor dataset in the Dataset Manager tab, or switch back to the original FYP dataset.")
        with tab_manager:
            render_dataset_manager()
        with tab_about_empty:
            st.write("The active dataset was cleared. Existing original FYP files and outputs are preserved and can be selected again from Dataset Manager.")
    st.stop()

st.title("🥬 HydroGrowNet")
st.markdown("**Indoor Farming Resource Intelligence**  ·  Monitoring, forecasting and resource analysis")

tab_monitor, tab_forecast, tab_anomaly, tab_resource, tab_upload, tab_quality, tab_about = st.tabs(
    ["📊 Monitoring", "🔮 Predictive Alerts", "🚨 Anomalies",
     "💧 Resources", "📤 Dataset Manager", "🧹 Data Quality", "ℹ️ About"]
)

# =================================================================
# TAB 1: Live & Historical Monitoring
# =================================================================
with tab_monitor:
    st.subheader("Environmental & Water-Quality Trends")

    c1, c2, c3 = st.columns(3)
    exp_sel = c1.selectbox("Experiment", sorted(df["experiment"].unique()), key="mon_exp")
    rep_sel = c2.selectbox("Replicate", sorted(df["replicate"].unique()), key="mon_rep")
    treat_sel = c3.selectbox("Treatment", sorted(df["treatment"].unique()), key="mon_treat")

    filt = df[(df["experiment"] == exp_sel) & (df["replicate"] == rep_sel) & (df["treatment"] == treat_sel)]
    filt = filt.sort_values(["date", "time_block"])
    water_cols = [c for c in ["pH", "EC", "TDS", "water_temp"] if c in filt.columns]
    water_filt = remove_visibly_empty_rows(filt, water_cols)

    latest = filt.dropna(subset=["GEHS"]).tail(1)
    if not latest.empty:
        score = latest["GEHS"].values[0]
        g1, g2, g3, g4 = st.columns(4)
        g1.metric("Latest Growing Environment Health Score", f"{score:.0f} / 100")
        for metric_col, metric_label, metric_format, help_text, container in [
            ("pH", "Latest pH", "{:.2f}", "Optimal: 5.5-6.5", g2),
            ("EC", "Latest EC", "{:.2f} mS/cm", "Optimal: 1.2-1.8", g3),
            ("water_temp", "Latest Water Temp", "{:.1f} °C", "Optimal: 18-22°C", g4),
        ]:
            valid_metric = filt.dropna(subset=[metric_col]).tail(1)
            metric_value = metric_format.format(float(valid_metric[metric_col].iloc[0])) if not valid_metric.empty else "N/A"
            container.metric(metric_label, metric_value, help=help_text)

    for var, label in [("pH", "pH"), ("EC", "EC (mS/cm)"), ("water_temp", "Water Temperature (°C)")]:
        plot_rows = filt.dropna(subset=[var]).sort_values(["date", "time_block"])
        fig = go.Figure()
        if not plot_rows.empty:
            fig.add_trace(go.Scatter(x=plot_rows["date"], y=plot_rows[var], mode="lines+markers",
                                     name=label, line=dict(color=PLOT_COLORS[["pH","EC","water_temp"].index(var)], width=3),
                                     marker=dict(size=6), connectgaps=False))
        low, high = OPTIMAL_RANGES[var]
        fig.add_hrect(y0=low, y1=high, fillcolor="#2E7D55", opacity=0.10, line_width=0,
                       annotation_text="optimal range", annotation_position="top left")
        chart_title = {
            "pH": "pH Trend · Target 5.5–6.5",
            "EC": "Electrical Conductivity · Target 1.2–1.8 mS/cm",
            "water_temp": "Water Temperature · Target 18–22 °C",
        }[var]
        fig.update_yaxes(title_text=label)
        fig.update_traces(hovertemplate="Date: %{x|%d %b %Y}<br>" + label + ": %{y:.2f}<extra></extra>")
        apply_chart_style(fig, 330, chart_title)
        st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False, "responsive": True})

# =================================================================
# TAB 2: Predictive Alerts
# =================================================================
with tab_forecast:
    st.subheader("Next-Reading Forecast (Random Forest)")
    st.caption("Select a group and date to see the model's forecast for the NEXT reading, "
               "and whether it's predicted to drift outside the optimal range.")

    c1, c2, c3 = st.columns(3)
    f_exp = c1.selectbox("Experiment", sorted(features["experiment"].unique()), key="f_exp")
    f_rep = c2.selectbox("Replicate", sorted(features["replicate"].unique()), key="f_rep")
    f_treat = c3.selectbox("Treatment", sorted(features["treatment"].unique()), key="f_treat")

    fsub = features[(features["experiment"] == f_exp) & (features["replicate"] == f_rep)
                     & (features["treatment"] == f_treat)].sort_values(["date", "time_block"])
    fsub = fsub.dropna(subset=["pH", "EC", "water_temp"], how="all")

    if len(fsub) > 0:
        row_options = fsub.apply(lambda r: f"{r['date'].date()} {r['time_block']}", axis=1).tolist()
        idx = st.selectbox("Current reading", range(len(row_options)),
                            format_func=lambda i: row_options[i], index=len(row_options) - 1)
        row = fsub.iloc[[idx]]

        FEATURE_COLS = list(feature_imputer.feature_names_in_)
        X = row[FEATURE_COLS].copy()
        X[FEATURE_COLS] = feature_imputer.transform(X[FEATURE_COLS])

        cols = st.columns(3)
        for col, var in zip(cols, ["pH", "EC", "water_temp"]):
            current_val = row[var].values[0]
            pred = models[var].predict(X)[0]
            low, high = OPTIMAL_RANGES[var]
            out_of_range = not (low <= pred <= high)
            delta_text = f"{pred - current_val:+.2f} vs current" if pd.notna(current_val) else "Current reading unavailable"
            col.metric(f"Forecast next {var}", f"{pred:.2f}",
                       delta=delta_text,
                       delta_color="inverse" if out_of_range else "normal")
            if out_of_range:
                col.error(f"⚠️ Predicted to fall outside optimal range [{low}-{high}]")
            else:
                col.success(f"✅ Within optimal range [{low}-{high}]")
    else:
        st.info("No data available for this combination.")

# =================================================================
# TAB 3: Anomaly Detection
# =================================================================
with tab_anomaly:
    st.subheader("Random Forest Anomaly Scores")
    st.caption("Higher score = more unusual reading relative to the rest of the dataset. "
               "Known flagged rows (from manual cleaning) are marked with a star.")

    anomaly_plot = anomalies.dropna(subset=["anomaly_score", "date"]).copy()
    fig = px.scatter(
        anomaly_plot, x="date", y="anomaly_score", color="predicted_anomaly",
        symbol="is_flagged_outlier",
        hover_data=["experiment", "replicate", "treatment", "time_block"],
        color_discrete_map={True: "red", False: "steelblue"},
        title="Anomaly score over time",
    )
    apply_chart_style(fig, 440, "Anomaly score over time")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("**Top 10 most anomalous readings**")
    top10 = anomalies.sort_values("anomaly_score", ascending=False).head(10)
    display_table(top10[["experiment", "date", "time_block", "replicate", "treatment",
                         "anomaly_score", "is_flagged_outlier"]], ["anomaly_score"])

# =================================================================
# TAB 4: Resource Management
# =================================================================
with tab_resource:
    st.subheader("Resource Consumption & Efficiency")

    total_nutrient = efficiency["nutrient_ml"].sum()
    healthy_nutrient = efficiency.loc[efficiency["group_classification"] == "healthy_group", "nutrient_ml"].sum()
    eff_pct = 100 * healthy_nutrient / total_nutrient if total_nutrient else np.nan

    m1, m2, m3 = st.columns(3)
    m1.metric("Total nutrient solution used", f"{total_nutrient:,.0f} ml")
    m2.metric("Resource efficiency", f"{eff_pct:.1f}%",
              help="% of total nutrient solution consumed by groups whose plants ended up "
                   "'healthy' (above their experiment's median harvest weight)")
    m3.metric("Groups tracked", f"{len(efficiency)}")

    fig = px.bar(
        efficiency, x="treatment", y="nutrient_ml", color="group_classification",
        facet_col="experiment", barmode="group",
        title="Nutrient solution consumption by group, coloured by health outcome",
        color_discrete_map={"healthy_group": "seagreen", "unhealthy_group": "indianred"},
    )
    apply_chart_style(fig, 420, "Nutrient solution consumption by treatment")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("**Resource consumption by group**")
    display_table(consumption, ["acid_ml", "nutrient_ml", "water_L"])

    st.markdown("**Harvest outcomes**")
    harvest_values = [c for c in ["total_weight_g", "plant_height_cm", "shoot_length_cm",
                                  "root_length_cm", "stem_diameter_cm", "shoot_weight_before_g",
                                  "shoot_weight_after_g"] if c in harvest.columns]
    harvest_valid = remove_visibly_empty_rows(harvest, harvest_values)
    harvest_weights = harvest_valid.dropna(subset=["total_weight_g"]) if "total_weight_g" in harvest_valid else pd.DataFrame()
    if harvest_weights.empty:
        st.info("No total harvest-weight measurements were recorded for this dataset.")
    else:
        harvest_summary = harvest_weights.groupby(["experiment", "replicate", "treatment"], dropna=False)["total_weight_g"].agg(["mean", "std", "count"]).round(1).reset_index()
        display_table(harvest_summary, ["mean", "count"])

# =================================================================
# TAB 5: Dataset Manager
# =================================================================
with tab_upload:
    render_dataset_manager()

# TAB 6: Data Quality
# =================================================================
with tab_quality:
    st.subheader("Data completeness & validation")
    st.caption("Missing values are reported transparently. The dashboard never invents readings to fill gaps.")
    core_cols = [c for c in ["pH", "EC", "TDS", "water_temp"] if c in df.columns]
    if core_cols:
        total_rows = len(df)
        all_core_missing = int(df[core_cols].isna().all(axis=1).sum())
        partially_missing = int(df[core_cols].isna().any(axis=1).sum())
        complete_core = total_rows - partially_missing
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Processed rows", f"{total_rows:,}")
        q2.metric("All core water readings missing", f"{all_core_missing:,}", delta=f"{all_core_missing / max(total_rows,1):.1%} of rows", delta_color="inverse")
        q3.metric("Rows with all core readings", f"{complete_core:,}")
        q4.metric("Experiments", f"{df['experiment'].nunique() if 'experiment' in df else 'N/A'}")
        missingness = pd.DataFrame({
            "Field": core_cols,
            "Missing values": [int(df[c].isna().sum()) for c in core_cols],
            "Missing (%)": [round(float(df[c].isna().mean() * 100), 1) for c in core_cols],
            "Recorded values": [int(df[c].notna().sum()) for c in core_cols],
        })
        fig = px.bar(missingness, x="Field", y="Missing (%)", color="Missing (%)",
                     color_continuous_scale=["#BDE5C8", "#E3A23D", "#C65A5A"],
                     title="Missingness by core water-quality field", text="Missing (%)")
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        apply_chart_style(fig, 360, "Missing data by water-quality field")
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("**Field completeness**")
        display_table(missingness, ["Missing values", "Recorded values"])
        st.markdown("**Rows with no core water-quality readings**")
        empty_core = df.loc[df[core_cols].isna().all(axis=1)].copy()
        useful_context = [c for c in ["experiment", "date", "time_block", "replicate", "treatment",
                                     "rh_percent_sensor", "air_temp", "CO2_ppm"] if c in empty_core.columns]
        if empty_core.empty:
            st.success("No rows are missing all core water-quality measurements.")
        else:
            st.info("These rows are excluded from water-quality charts, but retained here because environmental readings or experiment metadata may still be useful.")
            display_table(empty_core[useful_context], height=320)
    st.markdown("**Data handling rules**")
    st.write("• Blank rows are removed during ingestion. • Rows with missing values in one field remain available for analyses that can use their other recorded fields. • No missing sensor values are replaced with zero. • Outliers remain flagged for review rather than silently deleted.")


# TAB 7: About
# =================================================================
with tab_about:
    st.subheader("About this dashboard")
    st.markdown("""
    **Project:** Predictive Analytics Dashboard for Indoor Farming Resource Management
    **Student:** Darvesh Singh (22008826) · Bachelor of Information Technology (Hons)
    **Supervisor:** Dr. Siti Nurlaili Bt Karim

    **Data source:** HydroGrowNet of Batavia dataset (Shalash et al., 2025), Mendeley Data,
    DOI: 10.17632/g6cm3v3wdp.5. Three 30-day NFT hydroponic lettuce experiments.

    **Model:** Random Forest Regressor (Scikit-learn), used for two purposes:
    - **Forecasting** — predicts the next pH/EC/water_temp reading from the current
      reading, recent history, and environmental sensor data.
    - **Anomaly detection** — reuses the same Random Forest architecture rather than a
      separate algorithm. Cross-validated out-of-sample predictions are compared against
      what actually happened; a reading is flagged anomalous when the model's prediction
      for it misses badly (top 2% of residuals).

    **Growing Environment Health Score (GEHS):** a weighted 0-100 composite score built from
    literature-cited optimal ranges (pH, EC, water temperature, humidity, CO2). See the
    project report for full methodology and citations.

    **Resource efficiency:** % of total nutrient solution consumed by replicate/treatment
    groups whose harvested plants ended up above their own experiment's median weight
    ("healthy") vs below it ("unhealthy").

    ⚠️ This is an FYP prototype trained on a small, public research dataset (not live sensor
    data) — treat forecasts and scores as illustrative, not as operational guidance for a
    real farm.
    """)
