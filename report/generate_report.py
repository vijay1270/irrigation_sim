"""Render Tables III–IX at manuscript precision from the archived measurements."""
from pathlib import Path
from decimal import Decimal, ROUND_HALF_EVEN, ROUND_HALF_UP

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
DATA = ROOT / "analysis" / "data"


def fmt(value, digits=2, rounding=ROUND_HALF_EVEN):
    # Remove binary roundoff before rounding decimal ties such as the CPU median.
    step = Decimal(1).scaleb(-digits)
    return str(Decimal(format(value, ".14g")).quantize(step, rounding=rounding))


def pair(mean, sd, digits=2):
    return f"{fmt(mean, digits)} ± {fmt(sd, digits)}"


def summarize(values, digits=2):
    return pair(values.mean(), values.std(), digits)


def table(lines, title, labels, rows):
    lines.extend([f"## {title}", "", "| " + " | ".join(labels) + " |",
                  "| " + " | ".join(["---"] * len(labels)) + " |"])
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")


def main():
    lines = [
        "# IITCEE 2027 · Paper 1917",
        "",
        "[Manuscript](../IEEE_Crop_Stress_Paper.pdf) · [Data sources by table](../report/claims_matrix.md)",
        "",
        "The controller used a simulated visual signal. The CNN was evaluated separately. "
        "Water use is in L/m²/week. Values with ± show the mean and sample standard deviation.",
        "",
    ]
    fault = pd.read_csv(OUT / "table3_fault_detection_with_ci.csv").set_index("fault_type")
    names = {"drift": "Drift", "stuck_at": "Stuck-at", "spike": "Spike",
             "elevated_noise": "Noise", "complete_failure": "Failure"}
    rows = []
    for key, label in names.items():
        r = fault.loc[key]
        rows.append([label] + [pair(r[k + "_mean"], r[k + "_std"], 3 if k == "fa_rate" else 2)
                               for k in ("precision", "recall", "f1", "latency", "fa_rate")])
    table(lines, "Table III · Fault detection",
          ["Fault", "Precision", "Recall", "F1", "Latency (h)", "False-alarm rate"], rows)

    vision = pd.read_csv(OUT / "vision_multiseed_metrics.csv")
    metrics = {"accuracy": "Accuracy", "precision_macro": "Macro precision",
               "recall_macro": "Macro recall", "f1_macro": "Macro F1",
               "ece_raw": "ECE (raw)", "ece_calibrated": "ECE (calibrated)",
               "brier_raw": "Brier score (raw)", "brier_calibrated": "Brier score (scaled)"}
    table(lines, "Table IV · Internal maize image benchmark", ["Metric", "Mean ± SD"],
          [[label, summarize(vision[key], 3)] for key, label in metrics.items()])

    cpu = pd.read_csv(OUT / "table4_inference_performance.csv")
    rows = []
    for r in cpu.itertuples():
        accuracy = "—" if pd.isna(r.test_accuracy) else fmt(r.test_accuracy, 3)
        rows.append([r.model.split(" (")[0].replace(" FX", ""), fmt(r.size_kb, 1),
                     fmt(r.mean_ms, 2, ROUND_HALF_UP), fmt(r.median_ms, 2, ROUND_HALF_UP),
                     fmt(r.p95_ms, 2, ROUND_HALF_UP), accuracy])
    table(lines, "Table V · Reference CPU", ["Mode", "KiB", "Mean (ms)", "Median (ms)",
                                             "P95 (ms)", "Accuracy"], rows)
    lines.extend(["The dash indicates unmeasured accuracy.", ""])

    runs = pd.read_csv(OUT / "closed_loop_runs.csv")
    policies = ["Fixed timer", "Single sensor", "Redundant sensors", "Fault-aware only",
                "Sensor + vision", "Proposed"]
    rows = []
    for name in policies:
        r = runs[runs.controller == name]
        rows.append([name, summarize(r.water_L_m2), summarize(r.stress_events_month, 3),
                     summarize(r.stress_hours_pct)])
    table(lines, "Table VI · Simulated closed-loop irrigation",
          ["Control strategy", "Water", "Events/month", "Stress time (%)"], rows)
    water = runs.groupby("controller").water_L_m2.mean()
    full = water["Proposed"]
    timer = 100 * (1 - full / water["Fixed timer"])
    excess = 100 * (full / water["Sensor + vision"] - 1)
    tests = pd.read_csv(OUT / "table6_paired_stats.csv")
    p = tests.loc[(tests.metric == "water_L_m2") &
                  (tests.controller == "Sensor + vision"), "p_value"].item()
    lines.extend([f"Relative to the fixed timer, the full controller saved {fmt(timer, 1)}% "
                  f"of water. Relative to sensor plus vision, it used {fmt(excess, 1)}% more "
                  f"(paired Wilcoxon p = {fmt(p, 3)}).", ""])

    ablation = pd.read_csv(OUT / "table_ablation_runs.csv")
    rows = []
    for name in ["Moisture only", "+ Reliability", "+ Vision", "Proposed: Reliability + Vision"]:
        r = ablation[ablation.variant == name]
        rows.append([name.split(":")[0], summarize(r.water_L_m2),
                     summarize(r.stress_hours_pct), summarize(r.min_moisture)])
    table(lines, "Table VII · Component ablation",
          ["Variant", "Water", "Stress time (%)", "Min. VWC (%)"], rows)

    sweep = pd.read_csv(OUT / "table_fault_severity.csv").groupby("fault_type").mean(numeric_only=True)
    labels = {"complete_failure": "Complete failure", "drift": "Gradual drift",
              "elevated_noise": "Elevated noise", "spike": "Spike / outlier",
              "stuck_at_high": "Positive bias", "stuck_at_low": "Negative bias"}
    rows = []
    for key, label in labels.items():
        r = sweep.loc[key]
        rows.append([label, fmt(r.fault_detected_pct, 1), fmt(r.stress_hours_pct, 1),
                     fmt(r.min_moisture), fmt(r.water_L_m2)])
    table(lines, "Table VIII · Fault severity sweep",
          ["Fault", "Flag (%)", "Stress (%)", "Min. VWC (%)", "Water"], rows)

    matched = pd.read_csv(DATA / "matched_runs.csv").groupby("setting").mean(numeric_only=True)
    settings = [("alpha", "Deficit α", "0.8 / 1.2"), ("beta", "Vision β", "0.30 / 0.60"),
                ("gamma", "EC γ", "0.15 / 0.45"), ("theta", "Trigger", "0.12 / 0.24"),
                ("dwell", "Dwell (h)", "1 / 3"), ("residual", "Residual (points)", "1.5 / 2.5")]
    rows = []
    for key, label, bounds in settings:
        vals = matched.loc[[key + "_low", key + "_high"]]
        rows.append([label, bounds, " / ".join(map(fmt, vals.water)),
                     " / ".join(map(fmt, vals.minimum))])
    table(lines, "Table IX · Sensitivity, low / high",
          ["Parameter", "Settings", "Water", "Min. VWC (%)"], rows)
    (OUT / "results_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
