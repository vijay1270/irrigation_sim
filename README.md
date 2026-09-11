# Sensor-Reliability-Aware Edge Intelligence for Closed-Loop Irrigation

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![IEEE ICAPSM 2026](https://img.shields.io/badge/Paper-IEEE%20Format-brightgreen.svg)](IEEE_Crop_Stress_Paper.pdf)

A fully offline edge-intelligence framework that unifies **hardware self-diagnosis and self-calibration**, **on-device TinyML crop water-stress classification**, and **closed-loop reliability-weighted multimodal irrigation control**.

---

## 🏛 System Architecture

The node operates in three tightly coupled layers entirely on edge hardware:

```text
               ┌────────────────────────────────────────────────────────┐
               │              PHYSICAL FIELD ENVIRONMENT                │
               │  Soil Moisture (VWC)  •  Air Temp/Humidity  •  EC / pH │
               └───────────────────────────┬────────────────────────────┘
                                           │
                                           ▼
┌───────────────────────────────────────────────────────────────────────────────────────┐
│ LAYER 1: SENSOR HEALTH, FAULT DIAGNOSIS & SELF-CALIBRATION                            │
│                                                                                       │
│  [Incoming Sensor Streams]                                                            │
│         │                                                                             │
│         ├─► Hampel Filter / Temporal Residuals ──► 5 Fault Detectors (Drift, Stuck,   │
│         │                                          Spike, Complete, High-Noise)       │
│         │                                                         │                   │
│         └─► Cross-Sensor Virtual State Estimator (Causal Ridge)   │                   │
│                    │                                              ▼                   │
│                    ▼                                     Reliability Weight           │
│             Calibrated Moisture Trajectory (ŝ_t) ─────────►  w_sensor(t)             │
└──────────────────────────────────────────┬────────────────────────────────────────────┘
                                           │
                                           ▼
┌───────────────────────────────────────────────────────────────────────────────────────┐
│ LAYER 2: ON-DEVICE TinyML VISION CLASSIFIER                                           │
│                                                                                       │
│  [OV2640 Camera Patch (96×96 RGB)]                                                    │
│         │                                                                             │
│         ▼                                                                             │
│  WaterStressCNN (40.7k params, 67.0 KB static INT8, <2ms CPU)                        │
│         │                                                                             │
│         ▼                                                                             │
│  Temperature-Calibrated Probabilities: [Healthy, Water-Stressed, Other-Stress]       │
│         │                                                                             │
│         ▼                                                                             │
│  Visual Stress Evidence p_stress(t) & Visual Confidence w_vision(t)                   │
└──────────────────────────────────────────┬────────────────────────────────────────────┘
                                           │
                                           ▼
┌───────────────────────────────────────────────────────────────────────────────────────┐
│ LAYER 3: MULTIMODAL FUSION & CLOSED-LOOP IRRIGATION CONTROL                           │
│                                                                                       │
│  Dynamic Confidence Fusion:                                                           │
│    S*(t) = w_sensor(t) · ŝ_t  +  w_vision(t) · [1 - p_stress(t)]                      │
│                                                                                       │
│  Decision Engine:                                                                     │
│    IF S*(t) < θ_on AND Cooldown Elapsed ──► Actuate Solenoid Valve / Drip Irrigation │
└───────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 📊 Key Experimental Findings

All metrics are experimentally measured across **5 independent random seeds** using real photographic maize imagery and full hydraulic simulation:

| Metric | Measured Value | Scientific Significance |
|---|---|---|
| **Vision Classification Accuracy** | **82.89% $\pm$ 0.37%** | Honest 5-seed evaluation on same-chamber maize |
| **Water-Stress Detection Recall** | **100.0% (120/120)** | **Zero false negatives** (no drought-stressed crop is missed) |
| **Fungal Disease F1-Score** | **99.58%** | Disentangles biotic pathogen lesions from drought curling |
| **Sensor Drift RMSE Reduction** | **10.18% $\to$ 0.48% VWC** | **95.3% error reduction** via causal cross-sensor virtual sensing |
| **Weekly Water Savings** | **16.8% reduction** | 12.13 vs. 14.58 L/m²/wk compared to fixed-timer scheduling |
| **Crop Stress Under Stuck-at Fault**| **0.0% vs. 23.9%** | Naive baseline starved crops for 24% of time; proposed system: 0% |
| **Static INT8 CNN Model Size** | **67.0 KB** | Runs comfortably in microcontrollers with $<512$ KB RAM |
| **Host CPU Inference Latency** | **1.72 ms** (FP32) / **1.88 ms** (INT8) | Real-time edge inference without GPU acceleration |

---

## 📁 Repository Structure

```text
├── data/
│   ├── processed/              # 3,600 balanced 96×96 maize leaf images
│   │   ├── healthy/            # 1,200 images (Zenodo well-watered + PlantVillage)
│   │   ├── water_stressed/     # 1,200 images (Zenodo drought timelapse)
│   │   ├── other_stress/       # 1,200 images (PlantVillage rust + blight)
│   │   ├── groups.csv          # Source plant & temporal sequence group IDs
│   │   └── manifest.csv        # SHA-1 hashes and leakage-safe 80/10/10 splits
│   └── dataset_provenance.json # DOIs, licenses, and repository citations
├── experiments/
│   ├── run_sensor_experiment.py     # 200-trial fault detection & drift calibration
│   ├── run_vision_experiment.py     # 5-seed CNN training, calibration & INT8 export
│   ├── run_estimator_experiment.py  # Causal virtual-sensor model benchmarks
│   └── run_closed_loop_experiment.py# Multi-week closed-loop hydraulic simulations
├── fusion/
│   ├── confidence.py           # Live sensor reliability & visual confidence
│   └── controller.py           # Reliability-weighted multimodal irrigation logic
├── sensors/
│   ├── calibrate.py            # Recursive sensor calibration routines
│   ├── detect.py               # Hampel, CUSUM & residual fault detectors
│   ├── faults.py               # Injected fault models (drift, stuck, spike, noise)
│   ├── generate.py             # Diurnal agro-climatic synthetic time series
│   └── state_estimator.py      # Cross-sensor Ridge state observer
├── vision/
│   ├── dataset.py              # Leakage-safe group splitting & manifest loader
│   ├── model.py                # Lightweight WaterStressCNN architecture (40.7k params)
│   ├── quantize.py             # Dynamic & Static INT8 FX quantization
│   ├── train.py                # Training loops, LR schedules & temperature scaling
│   └── make_groups_csv.py      # Source-level sequence grouping utility
├── outputs/                    # Generated publication figures, models & tables
│   ├── model_seed0.pt          # Trained PyTorch model (seed 0)
│   ├── model_seed0_static_int8_cpu.pt # Quantized INT8 model (67.0 KB)
│   ├── fig1_system_architecture.png
│   ├── fig2_drift_calibration.png
│   ├── fig4_training_curves.png
│   ├── fig5_confusion_matrix.png
│   ├── fig6_water_comparison.png
│   ├── fig7_faulted_scenario.png
│   └── *.csv                   # Complete raw evaluation tables (Tables III–VI)
├── DATASET_LINKS.md            # Dataset access links, citations & Zenodo DOI
├── IEEE_Crop_Stress_Paper.pdf  # Formatted 8-page IEEE conference paper
├── Project_Explanation_and_Viva_Guide.pdf # 4-page technical pitch & viva Q&A guide
├── paper.typ                   # Typst source of the IEEE paper
├── paper_v2.tex                # LaTeX source of the IEEE paper
├── demo.py                     # Interactive teacher demonstration script
├── run_all.py                  # Full master pipeline runner
└── validate_project.py         # End-to-end unit test & validation suite
```

---

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
git clone https://github.com/<your-username>/irrigation_sim.git
cd irrigation_sim

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# Linux / macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run the Interactive Fault Demo

Run the 140-hour stuck-at sensor fault recovery scenario:

```bash
python demo.py
```

*Output summary:*
```text
=== SENSOR-RELIABILITY CLOSED-LOOP DEMO ===
Simulation: 140.0 hours | Stuck-at-high fault at t=40.0h
[Fault Blind]  Min Moisture: 25.9% VWC | Stress Time: 23.9% | Water: 10.37 L/m²/wk
[Proposed]     Min Moisture: 32.5% VWC | Stress Time:  0.0% | Water:  7.48 L/m²/wk
--> Saved: outputs/fig7_faulted_scenario.png
```

### 3. Validate the Entire Pipeline

Run the comprehensive test suite verifying sensor diagnostics, CNN inference, quantization, and closed-loop control:

```bash
python validate_project.py
```

### 4. Reproduce Full Research Experiments

```bash
# Run all experiments and regenerate figures/tables
python run_all.py --publication
```

---

## 🔬 Dataset Provenance & Citations

1. **Maize Drought Stress Dataset**
   * Source: NC State University Research Group
   * DOI: [10.5281/zenodo.10991581](https://doi.org/10.5281/zenodo.10991581)
   * License: CC-BY 4.0
   * Usage: Continuous timelapse frames from *Zea mays* growth chamber under progressive water withholding.

2. **PlantVillage Maize Disease Dataset**
   * Source: Hughes & Salathé (Penn State University)
   * DOI: [10.48550/arXiv.1511.08060](https://doi.org/10.48550/arXiv.1511.08060)
   * License: Open Access
   * Usage: Verified photographic maize reference controls (`Corn___healthy`, `Corn___Common_rust`, `Corn___Northern_Leaf_Blight`).

*For full citation texts and raw download instructions, see [DATASET_LINKS.md](DATASET_LINKS.md).*

---

## 📄 Publications & Documentation

* **[IEEE_Crop_Stress_Paper.pdf](IEEE_Crop_Stress_Paper.pdf)** — Full 8-page two-column IEEE conference paper including mathematical formulation, Algorithm 1, fault detection proofs, and component ablation study.
* **[Project_Explanation_and_Viva_Guide.pdf](Project_Explanation_and_Viva_Guide.pdf)** — 4-page guide summarizing the 2-minute elevator pitch, system architecture, key viva defense questions, and metric cheat-sheet.

---

## 📜 License

This project is released under the [MIT License](LICENSE).
