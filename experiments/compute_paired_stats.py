"""
experiments/compute_paired_stats.py

Loads closed_loop_runs.csv (per-seed, per-controller raw results) and
performs Wilcoxon signed-rank paired tests comparing each controller strategy
against the 'Proposed' controller on two metrics:
  - water_L_m2 (weekly water use)
  - stress_hours_pct (fraction of time under physiological stress)

Since every seed uses the SAME environment/fault realization across all
controllers, observations are naturally paired. The signed-rank test is
the appropriate non-parametric paired test.

Saves: outputs/table6_paired_stats.csv
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from scipy import stats

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")

def run_paired_stats():
    csv_path = os.path.join(OUT_DIR, "closed_loop_runs.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Need {csv_path}. Run run_closed_loop_experiment.py first.")

    df = pd.read_csv(csv_path)
    proposed_label = "Proposed"

    # Pivot so each seed/fault_type is a row, controllers are columns
    # Both metrics paired per seed (same environment per seed)
    metrics = ["water_L_m2", "stress_hours_pct"]
    rows = []
    other_controllers = [c for c in df["controller"].unique() if c != proposed_label]

    for metric in metrics:
        prop = df[df["controller"] == proposed_label].set_index("seed")[metric]
        for ctrl in other_controllers:
            other = df[df["controller"] == ctrl].set_index("seed")[metric]
            # Align on shared seeds
            shared = prop.index.intersection(other.index)
            if len(shared) < 3:
                rows.append({"metric": metric, "controller": ctrl,
                             "n_pairs": len(shared), "statistic": np.nan, "p_value": np.nan,
                             "proposed_mean": np.nan, "other_mean": np.nan, "difference_mean": np.nan})
                continue
            d_prop = prop.loc[shared].values
            d_other = other.loc[shared].values
            diff = d_prop - d_other
            try:
                stat, p = stats.wilcoxon(diff, alternative="two-sided")
            except Exception:
                stat, p = np.nan, np.nan
            rows.append({
                "metric": metric,
                "controller": ctrl,
                "n_pairs": len(shared),
                "proposed_mean": float(np.mean(d_prop)),
                "other_mean": float(np.mean(d_other)),
                "difference_mean": float(np.mean(diff)),
                "statistic": float(stat) if not np.isnan(stat) else np.nan,
                "p_value": float(p) if not np.isnan(p) else np.nan,
            })

    result = pd.DataFrame(rows)
    result["significant_0.05"] = result["p_value"] < 0.05
    out_path = os.path.join(OUT_DIR, "table6_paired_stats.csv")
    result.to_csv(out_path, index=False)
    print("Saved", out_path)
    print(result.to_string(index=False))
    return result


if __name__ == "__main__":
    run_paired_stats()
