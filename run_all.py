"""Run the complete experiment suite.

Default is a quick software-validation run. Use --publication for the larger
multi-seed suite on a machine with the real dataset available.
"""
from __future__ import annotations
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def run(cmd):
    print("\n>>>", " ".join(map(str, cmd)))
    subprocess.run([sys.executable, *map(str, cmd)], cwd=ROOT, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--publication", action="store_true")
    ap.add_argument("--allow-synthetic", action="store_true")
    args = ap.parse_args()

    run([ROOT / "experiments" / "run_sensor_experiment.py"])

    if args.publication:
        vision = [ROOT / "experiments" / "run_vision_experiment.py", "--seeds", "0,1,2,3,4"]
        if args.allow_synthetic: vision += ["--allow-synthetic"]
        run(vision)
        run([ROOT / "experiments" / "run_vision_diagnostics.py"])
        run([ROOT / "experiments" / "plot_reliability_diagram.py"])
        run([ROOT / "experiments" / "run_estimator_experiment.py"])
        run([ROOT / "experiments" / "run_closed_loop_experiment.py", "--seeds", "20", "--ablation-seeds", "15", "--severity-seeds", "10"])
        run([ROOT / "experiments" / "compute_paired_stats.py"])
        run([ROOT / "experiments" / "run_sensitivity_analysis.py"])
    else:
        vision = [ROOT / "experiments" / "run_vision_experiment.py", "--seeds", "0"]
        if args.allow_synthetic: vision += ["--allow-synthetic"]
        run(vision)
        run([ROOT / "experiments" / "run_estimator_experiment.py"])
        run([ROOT / "experiments" / "run_closed_loop_experiment.py", "--seeds", "2", "--ablation-seeds", "2", "--severity-seeds", "1"])
    run([ROOT / "report" / "generate_report.py"])

if __name__ == "__main__":
    main()
