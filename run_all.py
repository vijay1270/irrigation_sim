"""Reproduce the manuscript simulations. Training is optional and separate."""
from pathlib import Path
import argparse
import sys
import subprocess

ROOT = Path(__file__).resolve().parent

def run(*args):
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)

if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--publication", action="store_true", help="Run full simulations with archived image metrics")
    cli.add_argument("--train", action="store_true", help="Also retrain with locally prepared real images and PyTorch")
    cli.add_argument("--stations", action="store_true", help="Also replay local NOAA files")
    args = cli.parse_args()
    if args.train:
        run("experiments/run_vision_experiment.py", "--seeds", "0,1,2,3,4")
    if args.publication:
        run("experiments/run_sensor_experiment.py")
        run("experiments/run_closed_loop_experiment.py")
        run("experiments/compute_paired_stats.py")
        run("experiments/run_sensitivity_analysis.py")
        run("report/generate_report.py")
    if args.stations:
        run("analysis/station_replay.py", ".", "analysis/data")
        run("analysis/site_sensitivity.py")
    run("analysis/checks.py")
