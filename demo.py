"""Teacher demo for the fault-tolerant irrigation system."""
from pathlib import Path
import json
from experiments.run_closed_loop_experiment import run_faulted_demo

if __name__ == "__main__":
    result = run_faulted_demo(seed=42, duration_hours=140)
    print("\n=== TEACHER DEMO ===")
    print(f"Fault: {result['fault_type']}")
    print(f"Fault onset: {result['fault_onset_h']:.1f} h")
    print(f"Naive minimum soil moisture: {result['naive_min_moisture']:.2f}% VWC")
    print(f"Proposed minimum soil moisture: {result['proposed_min_moisture']:.2f}% VWC")
    print(f"Naive stress-time fraction: {result['naive_stress_hours_pct']:.1f}%")
    print(f"Proposed stress-time fraction: {result['proposed_stress_hours_pct']:.1f}%")
    print(f"Naive water use: {result['naive_water_L_m2_per_week']:.2f} L/m²/week")
    print(f"Proposed water use: {result['proposed_water_L_m2_per_week']:.2f} L/m²/week")
    print("Saved plot: outputs/fig7_faulted_scenario.png")
    print("Saved JSON: outputs/demo_fault_summary.json")
    print("\nExplain: a stuck-at-high sensor falsely says the soil is wet; the naive controller trusts it, while the reliability-aware controller detects the abnormal reading and relies on the causal state observer.")
