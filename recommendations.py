"""
Decision-support / alert engine for the Predictive Analytics Dashboard.

Converts model outputs (forecasted next reading, anomaly score, GEHS) into
plain-language recommendations a farm operator could actually act on.
This is intentionally rule-based (not another ML model) -- it's the
"translate numbers into action" layer sitting on top of the Random Forest
and Random Forest anomaly-residual outputs.
"""

OPTIMAL_RANGES = {
    "pH": (5.5, 6.5),
    "EC": (1.2, 1.8),
    "water_temp": (18, 22),
}

# Practical corrective actions per variable/direction, grounded in standard
# hydroponic nutrient management practice.
ACTIONS = {
    ("pH", "low"): "Add pH-up buffer (e.g. potassium hydroxide solution) in small increments and re-check after 30 minutes.",
    ("pH", "high"): "Add pH-down buffer (e.g. phosphoric acid solution) in small increments and re-check after 30 minutes.",
    ("EC", "low"): "Top up nutrient solution (A+B) -- the solution is more dilute than the target concentration.",
    ("EC", "high"): "Dilute the reservoir with fresh water -- nutrient concentration is above target and risks root stress.",
    ("water_temp", "low"): "Check the water heater/heating element; low root-zone temperature slows nutrient uptake.",
    ("water_temp", "high"): "Increase ventilation or chiller output; high root-zone temperature reduces dissolved oxygen and risks root disease.",
}


def evaluate_reading(current_values: dict, forecast_values: dict,
                      anomaly_score: float = None, anomaly_percentile: float = None,
                      gehs_score: float = None) -> list:
    """
    Returns a list of alert dicts: {level, variable, message, action}
    level is one of "info", "warning", "critical".
    """
    alerts = []

    # 1. Forecast-based early warnings (the model predicts a future problem
    #    before it actually happens -- this is the "proactive not reactive"
    #    contribution described in the report's problem statement)
    for var, (low, high) in OPTIMAL_RANGES.items():
        if var not in forecast_values or forecast_values[var] is None:
            continue
        pred = forecast_values[var]
        current = current_values.get(var)
        if pred < low:
            alerts.append({
                "level": "warning",
                "variable": var,
                "message": f"{var} is forecast to drop to {pred:.2f} at the next reading "
                           f"(below the optimal range of {low}-{high}).",
                "action": ACTIONS[(var, "low")],
            })
        elif pred > high:
            alerts.append({
                "level": "warning",
                "variable": var,
                "message": f"{var} is forecast to rise to {pred:.2f} at the next reading "
                           f"(above the optimal range of {low}-{high}).",
                "action": ACTIONS[(var, "high")],
            })
        # Already out of range right now -- more urgent than a forecast
        if current is not None and not (low <= current <= high):
            direction = "low" if current < low else "high"
            alerts.append({
                "level": "critical",
                "variable": var,
                "message": f"{var} is CURRENTLY {current:.2f}, outside the optimal range "
                           f"of {low}-{high}.",
                "action": ACTIONS[(var, direction)],
            })

    # 2. Anomaly-based alert
    if anomaly_percentile is not None and anomaly_percentile >= 98:
        alerts.append({
            "level": "critical",
            "variable": "anomaly",
            "message": f"This reading's anomaly score is in the top {100 - anomaly_percentile:.0f}% "
                       f"of all readings -- unusual pattern relative to normal operating conditions.",
            "action": "Manually verify sensor calibration and recent dosing/refill events for this group.",
        })
    elif anomaly_percentile is not None and anomaly_percentile >= 90:
        alerts.append({
            "level": "info",
            "variable": "anomaly",
            "message": f"This reading's anomaly score is somewhat elevated (top "
                       f"{100 - anomaly_percentile:.0f}%).",
            "action": "No immediate action needed -- keep monitoring this group.",
        })

    # 3. Overall environment score
    if gehs_score is not None:
        if gehs_score < 50:
            alerts.append({
                "level": "critical",
                "variable": "GEHS",
                "message": f"Growing Environment Health Score is low ({gehs_score:.0f}/100) -- "
                           f"multiple parameters are drifting from optimal ranges.",
                "action": "Review all readings for this group and prioritise the lowest-scoring parameter first.",
            })
        elif gehs_score < 75:
            alerts.append({
                "level": "info",
                "variable": "GEHS",
                "message": f"Growing Environment Health Score is moderate ({gehs_score:.0f}/100).",
                "action": "Conditions are acceptable but not optimal -- minor adjustment may improve yield.",
            })

    if not alerts:
        alerts.append({
            "level": "info",
            "variable": "overall",
            "message": "All monitored parameters are within optimal range. No action needed.",
            "action": "Continue routine monitoring.",
        })

    return alerts
