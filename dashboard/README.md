# Predictive Analytics Dashboard for Indoor Farming Resource Management

FYP II prototype — Darvesh Singh (22008826)

## How to run

1. Make sure `../outputs` has already been generated — if it's empty, run the pipeline
   first: `cd ../outputs && python3 ../scripts/run_pipeline.py`
2. Install Python 3.10+ if you don't already have it.
3. Open a terminal in this folder and install dependencies:

   ```
   pip install -r requirements.txt
   ```

4. Start the dashboard:

   ```
   python -m streamlit run app.py
   ```

   (use `python -m streamlit`, not plain `streamlit`, to avoid a "not recognized"
   PATH error on some Windows setups)

5. Your browser should open automatically at `http://localhost:8501`.
   If not, open that link manually.

## Folder structure

```
app.py                      Main dashboard (Streamlit)
recommendations.py          Rule-based alert/recommendation engine
generate_report.py          PDF report generator
requirements.txt            Python dependencies
../outputs/                 All CSVs, charts and trained models (read by this dashboard)
```

## What's in the dashboard

- **Live & Historical Monitoring** — pH/EC/water_temp trends with optimal-range shading,
  plus the Growing Environment Health Score (GEHS) for the latest reading.
- **Predictive Alerts** — Random Forest forecast of the next reading, flagged if predicted
  to fall outside the optimal range.
- **Anomaly Detection** — Random Forest cross-validated residual scores over time, with the top 10 most
  unusual readings listed.
- **Resource Management** — nutrient/water consumption totals and the resource-efficiency
  metric (% of nutrient solution used by groups that ended up healthy vs unhealthy).
- **About** — data source, model, and methodology summary.

## Notes for FYP II write-up

- All data and models are pre-computed (from the cleaning/EDA/feature engineering/model
  training scripts) and loaded as static files — this dashboard does not connect to a live
  sensor feed, since the project uses the public HydroGrowNet dataset rather than a live
  hydroponic system.
- If you later connect this to real sensors, the natural extension point is the data-loading
  functions at the top of `app.py` (`load_data`) — swap the CSV reads for a live database/API
  query and the rest of the dashboard logic stays the same.


## Uploading new datasets from the dashboard

Open the **📤 Upload Dataset** tab and upload one or more `.xlsx` experiment workbooks. Each filename must contain `EXP_1`, `EXP_2`, or `EXP_3`, and the workbook must contain the two expected sheets: `Water quality parametersPortabl` and `Water quality measurments Senso`. Uploaded experiments replace their corresponding source workbook; any experiment not uploaded remains unchanged. Confirm the replacement and click **Process dataset and refresh dashboard**. The app reruns all eight pipeline stages, retrains the models, clears Streamlit's cached data/models, and reloads the dashboard.

Keep a copy of the original workbooks before replacing them. Uploaded files need to follow the same workbook layout as the current HydroGrowNet dataset; this feature is not a general-purpose importer for arbitrary Excel/CSV schemas.

## Dataset Manager (CSV/Excel sensor datasets)

The dashboard includes a Dataset Manager that accepts CSV, XLSX, and XLSM sensor exports without requiring `EXP_1`, `EXP_2`, or `EXP_3` in the filename. Common fields such as timestamp, pH, EC, water temperature, air temperature, humidity, CO2, TDS, light, water level, flow rate, plant height, and harvest weight are mapped to standard names where recognized. Unknown columns are retained.

Choose **Replace active dataset** to switch the dashboard to a new dataset, or **Append readings** to add rows to an existing managed dataset. Use **Clear active dataset** to stop using the active dataset. Before replace, append, or clear, the previous managed dataset and metadata are copied to `dashboard/dataset_store/backups/`. Clearing does not delete the original FYP files in `01_uploads/` or generated files in `outputs/`. The original FYP dashboard can be reactivated from Dataset Manager.

After activation, the dashboard shows generic sensor monitoring charts and a data preview. The original predictive models are not automatically applied to arbitrary sensor data: forecasting requires compatible feature columns and target labels. For live sensor ingestion, connect the sensor gateway through a database/API or MQTT service as a separate next step.


## Dataset Manager and data-quality handling

The **Dataset Manager** supports CSV and Excel sensor exports with common column aliases. Completely blank rows and rows with no recognized sensor/plant measurement are removed during ingestion; partial rows are retained. Uploads are validated before activation and the existing managed dataset is backed up before replace, append, or clear operations.

The dashboard includes a **Data Quality** tab showing missingness for pH, EC, TDS, and water temperature. Missing values are not treated as zero or fabricated. Water-quality charts plot only recorded values for the relevant field, while environmental data can still be used when core water-quality measurements are absent. Tables label remaining missing values as `Not recorded`.

The UI uses a forest-green/mint theme with consistent chart styling and metric cards. To launch locally:

```bash
cd dashboard
pip install -r requirements.txt
python -m streamlit run app.py
```
