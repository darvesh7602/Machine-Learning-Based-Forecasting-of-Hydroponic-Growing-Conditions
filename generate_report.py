"""
Generates a downloadable PDF summary report for a given experiment:
GEHS trend chart, resource consumption/efficiency summary, and a table of
the most anomalous readings. Used by the "Recommendations & Reports" tab.
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import letter
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle)
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from reportlab.lib.units import inch

OUT_DIR = Path(__file__).resolve().parent / "_generated_reports"
OUT_DIR.mkdir(exist_ok=True)


def _gehs_chart(df, experiment, path):
    sub = df[df["experiment"] == experiment].dropna(subset=["GEHS"]).sort_values(["date", "time_block"])
    daily = sub.groupby("date")["GEHS"].mean()
    fig, ax = plt.subplots(figsize=(6, 2.8))
    ax.plot(daily.index, daily.values, marker="o", markersize=3, color="seagreen")
    ax.axhline(75, color="green", linestyle="--", linewidth=0.8, label="Good (75+)")
    ax.axhline(50, color="orange", linestyle="--", linewidth=0.8, label="Moderate (50+)")
    ax.set_ylabel("GEHS")
    ax.set_title(f"Experiment {experiment}: Growing Environment Health Score over time")
    ax.legend(fontsize=7)
    fig.autofmt_xdate(rotation=45)
    ax.tick_params(axis="x", labelsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def build_report(experiment, df, consumption, efficiency, anomalies, harvest):
    pdf_path = OUT_DIR / f"farm_health_report_experiment_{experiment}.pdf"
    chart_path = OUT_DIR / f"gehs_chart_{experiment}.png"
    _gehs_chart(df, experiment, chart_path)

    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph("Indoor Farming Resource Management -- Health Report", styles["Title"]))
    story.append(Paragraph(f"Experiment {experiment}", styles["Heading2"]))
    story.append(Spacer(1, 12))

    sub = df[df["experiment"] == experiment]
    mean_gehs = sub["GEHS"].mean()
    story.append(Paragraph(
        f"Mean Growing Environment Health Score for this experiment: <b>{mean_gehs:.1f} / 100</b>",
        styles["Normal"]
    ))
    story.append(Spacer(1, 10))
    story.append(Image(str(chart_path), width=5.5 * inch, height=2.5 * inch))
    story.append(Spacer(1, 14))

    # Resource summary table
    story.append(Paragraph("Resource Consumption Summary", styles["Heading2"]))
    exp_cons = consumption[consumption["experiment"] == experiment]
    table_data = [["Replicate", "Treatment", "Nutrient (ml)"]]
    for _, r in exp_cons.iterrows():
        val = r.get("nutrient_ml", None)
        table_data.append([str(r["replicate"]), str(r["treatment"]),
                            f"{val:.0f}" if val == val else "N/A"])
    t = Table(table_data, colWidths=[1.3 * inch, 1.3 * inch, 1.5 * inch])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4a7c59")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
    ]))
    story.append(t)
    story.append(Spacer(1, 14))

    exp_eff = efficiency[efficiency["experiment"] == experiment]
    if len(exp_eff):
        total_n = exp_eff["nutrient_ml"].sum()
        healthy_n = exp_eff.loc[exp_eff["group_classification"] == "healthy_group", "nutrient_ml"].sum()
        eff_pct = 100 * healthy_n / total_n if total_n else float("nan")
        story.append(Paragraph(
            f"Resource efficiency for this experiment: <b>{eff_pct:.1f}%</b> of nutrient "
            f"solution was used by groups whose harvested plants ended up above this "
            f"experiment's median weight (\"healthy\").", styles["Normal"]
        ))
    story.append(Spacer(1, 14))

    # Top anomalies
    story.append(Paragraph("Most Unusual Readings", styles["Heading2"]))
    exp_anom = anomalies[anomalies["experiment"] == experiment].sort_values("anomaly_score", ascending=False).head(5)
    anom_data = [["Date", "Time", "Replicate", "Treatment", "Anomaly Score"]]
    for _, r in exp_anom.iterrows():
        anom_data.append([str(r["date"].date()) if hasattr(r["date"], "date") else str(r["date"]),
                           str(r["time_block"]), str(r["replicate"]), str(r["treatment"]),
                           f"{r['anomaly_score']:.2f}"])
    t2 = Table(anom_data, colWidths=[1.1 * inch, 0.8 * inch, 0.9 * inch, 0.9 * inch, 1.1 * inch])
    t2.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#7c4a4a")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
    ]))
    story.append(t2)
    story.append(Spacer(1, 14))

    story.append(Paragraph(
        "Note: this report is generated from the public HydroGrowNet of Batavia research "
        "dataset for FYP demonstration purposes, not from a live sensor feed.",
        styles["Italic"]
    ))

    doc = SimpleDocTemplate(str(pdf_path), pagesize=letter,
                             topMargin=0.6 * inch, bottomMargin=0.6 * inch)
    doc.build(story)
    return pdf_path
