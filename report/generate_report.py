"""Build a short report from existing study outputs."""
from pathlib import Path
import pandas as pd

out = Path(__file__).resolve().parents[1] / "outputs"

def main():
    lines = ["# Irrigation study results", "",
             "Closed-loop experiments used a simulated visual signal. The camera classifier was tested separately. No field irrigation or embedded timing was measured.", ""]
    for title, filename in [
        ("Fault detection by trial, mean and SD", "table3_fault_detection_with_ci"),
        ("Internal image metrics by seed", "vision_multiseed_metrics"),
        ("Host CPU profiling and serialized state sizes in KiB", "table4_inference_performance"),
        ("Simulated water and stress", "table5_water_stress_summary"),
        ("Exact two-sided signed-rank tests, zero differences excluded", "table6_paired_stats"),
        ("Controller variants", "table_ablation")]:
        file = out / (filename + ".csv")
        if file.exists():
            lines.extend(["## " + title, "", "```text\n"+pd.read_csv(file).to_string(index=False,na_rep="—")+"\n```", ""])
    lines.append("Missing dynamic INT8 accuracy indicates that the archived run did not measure it separately. All-zero paired differences have no p-value. Tests are exploratory.")
    (out / "results_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")

if __name__ == "__main__":
    main()
