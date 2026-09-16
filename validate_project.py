"""Preflight checks before running/publishing the project."""
from __future__ import annotations
import sys
from pathlib import Path
import importlib.util

ROOT = Path(__file__).resolve().parent

REQUIRED = [
    "numpy", "pandas", "scipy", "sklearn", "PIL", "torch", "matplotlib"
]


def main():
    print("=== PROJECT PREFLIGHT ===")
    missing=[]
    for name in REQUIRED:
        if importlib.util.find_spec(name) is None:
            missing.append(name)
    if missing:
        print("Missing packages:", ", ".join(missing))
        print("Install with: pip install -r requirements.txt")
        return 1
    from vision.model import WaterStressCNN
    from vision.quantize import estimate_macs
    m=WaterStressCNN()
    print(f"CNN parameters: {m.count_params():,}")
    print(f"CNN MACs: {estimate_macs(m):,}")
    if m.count_params() != 40771:
        print("WARNING: model parameter count differs from the validated configuration.")

    data = ROOT / "data" / "processed"
    classes = ["healthy", "water_stressed", "other_stress"]
    counts = {c: len(list((data/c).glob("*"))) if (data/c).exists() else 0 for c in classes}
    print("Processed data counts:", counts)
    if all(counts.values()):
        print("Real/local image folders detected. Run: python vision/build_real_manifest.py")
    else:
        print("One or more processed classes are missing. Vision experiment cannot use real data yet.")
        print("Expected: data/processed/healthy, water_stressed, other_stress")

    print("\nClosed-loop fault accommodation benchmark (Fig. 7): python demo.py")
    print("Sensor experiment: python experiments/run_sensor_experiment.py")
    print("Vision experiment: python experiments/run_vision_experiment.py --seeds 0,1,2,3,4")
    print("Full report: python report/generate_report.py")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
