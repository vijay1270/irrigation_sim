"""Reproduce the paired sensitivity analysis and optional moisture gate."""
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    subprocess.run([sys.executable, "analysis/revision_runs.py", "."], cwd=root, check=True)
    subprocess.run([sys.executable, "analysis/gate.py"], cwd=root, check=True)
