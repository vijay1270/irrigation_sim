# A Simulation-Based Sensor Reliability-Aware Edge-Intelligence Framework for Crop Water-Stress Detection and Closed-Loop Irrigation

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![IEEE Paper](https://img.shields.io/badge/Paper-IEEE%20Format-brightgreen.svg)](IEEE_Crop_Stress_Paper.pdf)

> **Authors:** Saranya S N, Poli Reddy Basani, K B Charan Teja, Turaga Krishna Kartheek, V Dhatrish, Vijaya Raghavan N\*  
> **Affiliation:** Department of Computer Science and Engineering (IoT, Cybersecurity incl. Blockchain), Dayananda Sagar Academy of Technology and Management, Bengaluru, India  
> **Contact:** saranya-csicb@dsatm.edu.in, basanir999@gmail.com, charantejakb@gmail.com, turagakrishnakartheek@gmail.com, dhatrishvemullapally@gmail.com, vijayraghavan2018@gmail.com  
> **\*Corresponding Author:** Vijaya Raghavan N (vijayraghavan2018@gmail.com)

---

## 📖 Overview

Precision agriculture increasingly relies on Internet of Things (IoT) sensor networks to optimize irrigation scheduling. However, low-cost field instrumentation is inherently susceptible to hardware degradation: capacitive soil-moisture probes suffer electrochemical drift, electrical conductivity (EC) sensors foul with biofilm, and analog front-ends experience intermittent spike and stuck-at faults. Conventional controllers naively trust every incoming measurement and depend on continuous cloud connectivity, exposing closed-loop hydraulic actuation to catastrophic over- or under-irrigation when transducers degrade.

This repository provides the complete, open-source implementation of a **fully offline, sensor-reliability-aware edge-intelligence framework** that integrates:
1. **Statistical Sensor Health Monitoring & Self-Calibration:** Autonomous detection of 5 physical fault modes across 6 experimental conditions, coupled with immediate pre-flag anomaly gating (`instantaneous_bad`) and a causal virtual state observer that prevents telemetry contamination.
2. **On-Device TinyML Visual Stress Classification:** An edge-targeted depthwise-separable convolutional neural network (40,771 parameters, 67.0 KB static INT8) classifying crop water stress from photographic maize (*Zea mays*) imagery, with an overconfidence-safe calibration guard ($T \ge 1.0$) and zero-shot OOD evaluation on 513 unseen *Cercospora* Gray Leaf Spot images.
3. **False-Alarm-Safe Reliability-Modulated Closed-Loop Control (Algorithm 1):** Dynamic fusion using $\beta(w_t) = \beta_0 + \beta_u(1 - w_t)$ ($\beta_0 = 0.16 < \theta_{\text{on}} = 0.20$) and crop-safety-tapered EC salinity penalties governing solenoid actuation under an explicit FAO-56 dual crop-coefficient soil-water balance model.

---

## 🏛 System Architecture

The architecture is organized into three functional layers executed entirely offline on edge hardware:

```text
               ┌────────────────────────────────────────────────────────┐
               │              LAYER 1: FIELD TRANSDUCER LAYER           │
               │  Capacitive Soil Moisture  •  Air Temp / Rel. Humidity │
               │  Bulk EC / Salinity        •  CMOS Camera (96×96 RGB)  │
               │  Hydraulic Solenoid Valve  •  Soil-Water Balance (FAO) │
               └───────────────────────────┬────────────────────────────┘
                                           │
                                           ▼
┌───────────────────────────────────────────────────────────────────────────────────────┐
│ LAYER 2: EDGE RELIABILITY & PERCEPTION LAYER (100% Offline TinyML)                   │
│                                                                                       │
│  [A. Sensor Health Monitor & Virtual Estimator] (sensors/)                            │
│    • Exponentially Weighted Moving Average (EWMA) Drift Residual Tracking             │
│    • Hampel Outlier Filter with Precipitation Plausibility Gating                     │
│    • Rolling Variance Collapse (Stuck-At) & Rolling Noise Floor Estimator             │
│    • Causal Ridge-Regression Virtual Observer (freezes healthy pre-fault buffer)       │
│    • Dynamic Reliability Weighting: w_t ∈ [0.05, 1.0]                                 │
│                                                                                       │
│  [B. TinyML Crop Stress Visual Classifier] (vision/)                                  │
│    • Depthwise-Separable CNN (40,771 params, 3.23M MACs, 67.0 KB static INT8)         │
│    • Classes: Healthy, Water-Stressed, Selected Biotic Foliar Stress                  │
│    • Validation Temperature Scaling Guard (T >= 1.0 preserves ECE 2.8%)                │
└──────────────────────────────────────────┬────────────────────────────────────────────┘
                                           │
                                           ▼
┌───────────────────────────────────────────────────────────────────────────────────────┐
│ LAYER 3: MULTIMODAL FUSION & CLOSED-LOOP ACTUATION ENGINE (fusion/)                   │
│                                                                                       │
│  [Algorithm 1: Reliability-Modulated Multimodal Irrigation Control]                   │
│    • Fused Moisture Metric: M_t = ∑(w_i · ŝ_i) / ∑(w_i)                               │
│    • Multimodal Evidence:   E_t = clip(α·ΔM_norm + β(w_t)·P(WS|x) - γ(M_t)·EC_pen,0,1)│
│    • False-Alarm Guarantee: β_0 = 0.16 < θ_on = 0.20 (immune when w_t=1 & M_t>=M_tgt) │
│    • Actuation Decision:    IF E_t > θ_on (0.20) AND Cooldown Elapsed (4.0 h)         │
│                             THEN Actuate Valve for d_t = f(E_t) [5–15 min]            │
│                             ELSE Hold Valve CLOSED                                    │
└───────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 📊 Summary of Experimental Results

All empirical results reported in the manuscript are fully reproducible from the code and data contained in this repository:

| Experimental Dimension | Evaluated Metric | Quantitative Result | Methodological Benchmark / Context |
|---|---|---|---|
| **Vision Classification** | Test Accuracy (5-seed mean) | **82.9% $\pm$ 0.4%** | Sequence-held-out temporal block split (Table IV) |
| | Unseen OOD Biotic Recall | **99.8% (512/513)** | Zero-shot Gray Leaf Spot; 0.0% water-stress FP |
| | Calibration Error (ECE) | **2.8% (raw / safe $T \ge 1.0$)** | Unconstrained $T=0.623$ shifts ECE to 6.4% |
| **Sensor Fault Diagnosis** | Gradual Drift Detection | **F1 = 0.79 $\pm$ 0.13** | Latency: 7.34 $\pm$ 3.01 h across 200 trials (Table III) |
| | Stuck-at / Complete Failure | **F1 = 0.82 / 0.97** | Latencies: 2.84 h / 0.42 h (200 trials) |
| **Virtual Self-Correction**| Tracking RMSE Reduction | **10.18% $\to$ 0.48% VWC** | **95.3% error reduction** under 0.15%/h drift (Fig. 2) |
| **Closed-Loop Actuation** | Water Consumption Savings | **20.7% reduction** | 11.56 vs. 14.58 L/m²/wk vs. fixed timer ($p < 0.001$) |
| | Stress Under Sustained Stuck-High | **0.0% vs. 25.5%** | Naive starved crops 25.5% of time; proposed: 0.0% |
| **vs. Sensor + Vision** | 50% Visual FP Rejection | **14.50 vs. 71.24 L/m²/wk** | **79.6% water waste avoided** ($p < 0.001$, Table VII) |
| | Stuck-at-Low Protection | **11.51 vs. 16.65 L/m²/wk** | **30.9% water waste avoided** ($p < 0.001$, Table VII) |
| | Camera Blackout Resilience | **0.00% vs. 5.02% stress** | Virtual observer prevents wilting ($p < 0.001$, Table VII) |
| **Multi-Soil Simulation** | Temperate & Hot/Arid Sweeps | **0.0% stress across all soils** | Fixed timer incurs 37.8%–66.6% Hot/Arid stress |
| **TinyML Edge Profiling** | Static INT8 Model Size | **67.0 KB** | 59.5% storage reduction from 165.3 KB FP32 (Table V) |
| | Peak SRAM Working Buffer | **147.5 KB** | Sized for ping-pong execution on $<512$ KB MCUs |
| | Host CPU Inference Latency | **1.88 ms** (INT8) | Estimated $<180$ ms on 240-MHz Xtensa LX7 core |

---

## 📁 Repository Structure

```text
├── data/
│   ├── processed/                   # 3,600 balanced 96×96 photographic maize images
│   │   ├── healthy/                 # 1,200 images (Zenodo control + PlantVillage)
│   │   ├── water_stressed/          # 1,200 images (Zenodo progressive drought timelapse)
│   │   ├── other_stress/            # 1,200 images (PlantVillage Common Rust & Blight)
│   │   ├── groups.csv               # Provenance and temporal sequence grouping metadata
│   │   └── manifest.csv             # SHA-1 hashes and leakage-safe 80/10/10 splits
│   └── dataset_provenance.json      # DOIs, licensing, and repository provenance
├── experiments/
│   ├── run_sensor_experiment.py     # 200-trial fault detection benchmarks (Table III)
│   ├── run_vision_experiment.py     # 5-seed CNN training, calibration & INT8 export (Tables IV, V)
│   ├── run_vision_diagnostics.py    # Per-class ECE, group breakdown & OOD Gray Leaf Spot check
│   ├── plot_reliability_diagram.py  # Calibration curves & ECE reliability diagram (Fig. 5)
│   ├── run_closed_loop_experiment.py# Multi-week closed-loop simulation, ablations & Sensor+Vision tests
│   ├── compute_paired_stats.py      # Wilcoxon signed-rank paired significance tests (Table VI)
│   ├── run_sensitivity_analysis.py  # Fusion/detector sensitivity & multi-soil/climate sweeps (Fig. 9)
│   └── run_estimator_experiment.py  # Causal virtual observer model benchmarks
├── fusion/
│   ├── algorithm1.py                # Implementation of Algorithm 1: Multimodal Fusion Controller
│   └── controller_baselines.py      # Baseline controllers (Timer, Single, Redundant, Fault-Aware)
├── sensors/
│   ├── calibrate.py                 # Recursive calibration and virtual estimation
│   ├── detect.py                    # Residual, Hampel, and variance-based fault detectors
│   ├── faults.py                    # Physical sensor fault injection models (5 categories)
│   ├── generate.py                  # Diurnal agro-climatic synthetic time series generator
│   ├── online.py                    # Online streaming sensor health monitor
│   └── state_estimator.py           # Cross-sensor Ridge regression state observer
├── vision/
│   ├── dataset.py                   # Manifest loader & temporal block splitting logic
│   ├── model.py                     # WaterStressCNN depthwise-separable architecture
│   ├── quantize.py                  # PyTorch FX post-training INT8 quantization engine
│   ├── train.py                     # Training loop, LR scheduling, and temperature scaling
│   ├── calibration.py               # Post-hoc temperature scaling calibration
│   ├── build_real_manifest.py       # Dataset manifest compiler and SHA-1 deduplication
│   ├── ingest_real_maize.py         # Raw dataset ingestion and preprocessing pipeline
│   └── make_groups_csv.py           # Group metadata generation utility
├── outputs/                         # Publication evaluation tables, models, and figures
│   ├── model_seed0.pt               # Trained PyTorch baseline model (seed 0)
│   ├── model_seed0_static_int8_cpu.pt # Quantized INT8 edge model (67.0 KB)
│   ├── fig1_system_architecture.png # System architecture diagram
│   ├── fig2_drift_calibration.png   # 96-hour gradual drift self-correction trajectory
│   ├── fig3_fault_detection_scores.png # Fault detection precision, recall, and F1
│   ├── fig4_training_curves.png     # Convergence history over 50 training epochs
│   ├── fig5_confusion_matrix.png    # 3-class test confusion matrix
│   ├── fig6_water_comparison.png    # Closed-loop water vs. stress trade-off comparison
│   ├── fig7_faulted_scenario.png    # 140-hour stuck-at fault dynamic response
│   ├── fig8_ablation.png            # Subsystem ablation water and stress comparison
│   ├── fig9_fault_severity_heatmap.png # Multi-fault severity detection sweep
│   ├── fig_reliability_diagram.png  # Pre- and post-calibration reliability diagrams
│   └── *.csv                        # Raw experimental outputs (Tables III–VIII)
├── demo.py                          # 140-hour closed-loop fault accommodation benchmark (Fig. 7)
├── generate_fig1.py                 # Vector diagram generator for system architecture
├── make_project_zips.py             # Distribution archive packaging utility
├── run_all.py                       # Master end-to-end experimental reproduction script
├── validate_project.py              # Repository verification and sanity check suite
├── requirements.txt                 # Pinned Python package dependencies
├── DATASET_LINKS.md                 # Public data repository URLs and access instructions
├── IEEE_Crop_Stress_Paper.pdf       # Compiled 8-page IEEE conference publication manuscript
├── Sensor_Reliability_Aware_Edge_Intelligence_forAutonomous_Crop_Stress_Detection_andClosed_Loop_Irrigation .pdf # Full-title distribution PDF
├── paper.typ                        # Typst manuscript source
└── paper_v2.tex                     # LaTeX manuscript source
```

---

## 🚀 Reproduction and Usage

### 1. Environment Configuration

```bash
# Clone repository
git clone https://github.com/vijay1270/irrigation_sim.git
cd irrigation_sim

# Create and activate Python virtual environment
python -m venv venv
# On Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# On Linux / macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Verification Suite

Run the unit test and validation suite to verify dataset integrity, sensor diagnostics, CNN inference, INT8 quantization, and closed-loop controller mechanics:

```bash
python validate_project.py
```

### 3. Closed-Loop Fault Accommodation Benchmark (Fig. 7)

Execute the deterministic 140-hour sustained stuck-at-high fault scenario comparing naive single-sensor threshold control against proposed reliability-aware multimodal control:

```bash
python demo.py
```

### 4. Reproducing Specific Experimental Sections

* **Sensor Fault Diagnosis & Table III:**
  ```bash
  python experiments/run_sensor_experiment.py
  ```
  Runs 200 randomized Monte Carlo trials per fault mode and generates `outputs/table3_fault_detection_with_ci.csv`, `outputs/fig2_drift_calibration.png`, and `outputs/fig3_fault_detection_scores.png`.

* **Vision Model Training, Calibration & INT8 Export (Tables IV, V):**
  ```bash
  python experiments/run_vision_experiment.py --seeds 0,1,2,3,4
  ```
  Trains across 5 random seeds, fits validation temperature scaling, executes static INT8 quantization, and outputs `outputs/table4_inference_performance.csv` and `outputs/vision_summary.json`.

* **Reliability Diagram Generation:**
  ```bash
  python experiments/plot_reliability_diagram.py
  ```
  Evaluates confidence calibration across classes and generates `outputs/fig_reliability_diagram.png`.

* **Closed-Loop Hydraulic Simulation & Ablations (Tables VI, VII, VIII):**
  ```bash
  python experiments/run_closed_loop_experiment.py --seeds 20 --ablation-seeds 15 --severity-seeds 10
  ```
  Generates multi-week closed-loop comparison runs, ablation breakdowns across 4 fault types, fault severity sweeps, and vision drift trigger attribution.

* **Paired Statistical Significance Tests (Table VI):**
  ```bash
  python experiments/compute_paired_stats.py
  ```
  Calculates Wilcoxon signed-rank test statistics and $p$-values across paired simulation seeds, outputting `outputs/table6_paired_stats.csv`.

* **Master Reproduction:**
  To run the entire pipeline end-to-end:
  ```bash
  python run_all.py --publication
  ```

---

## 🔬 Dataset Provenance and Academic Integrity

1. **Maize Drought Stress Dataset**
   * **Source:** North Carolina State University Research Group
   * **DOI:** [10.5281/zenodo.10991581](https://doi.org/10.5281/zenodo.10991581)
   * **License:** Creative Commons Attribution 4.0 International (CC-BY 4.0)
   * **Usage:** High-resolution continuous timelapse frames of maize (*Zea mays*) in controlled growth chambers under continuous water withholding (severe drought wilt).

2. **PlantVillage Maize Disease Reference Dataset**
   * **Source:** Hughes & Salathé (Pennsylvania State University)
   * **DOI:** [10.48550/arXiv.1511.08060](https://doi.org/10.48550/arXiv.1511.08060)
   * **License:** Open Access
   * **Usage:** Verified photographic maize reference controls (`Corn___healthy`, `Corn___Common_rust`, `Corn___Northern_Leaf_Blight`).

*Methodological Note on Evaluation Scope:* As explicitly articulated in Section III-C of the manuscript, the Zenodo growth chamber dataset comprises a single drought sequence. To avoid visual self-similarity leakage, an 80/10/10 non-overlapping contiguous temporal block split is enforced. All vision results are reported strictly as a **controlled benchmark performance under source-dependent evaluation**, rather than unconstrained open-field multi-site generalization.

---

## 📄 Manuscript & Documentation

* **[IEEE_Crop_Stress_Paper.pdf](IEEE_Crop_Stress_Paper.pdf)** — The complete 7-page camera-ready IEEE conference manuscript formatted in strict IEEE two-column specification.
* **[DATASET_LINKS.md](DATASET_LINKS.md)** — Detailed access links, DOI references, and download provenance for all training datasets.

---

## 📜 Citation

If you utilize this framework, codebase, or methodology in your research, please cite our paper:

```bibtex
@inproceedings{saranya2027simulation,
  title={A Simulation-Based Sensor Reliability-Aware Edge-Intelligence Framework for Crop Water-Stress Detection and Closed-Loop Irrigation},
  author={Saranya, S N and Basani, Poli Reddy and Teja, K B Charan and Kartheek, Turaga Krishna and Dhatrish, V and Raghavan N, Vijaya},
  booktitle={IEEE International Conference on Intelligent and Innovative Technologies in Computing, Electrical and Electronics (IITCEE)},
  year={2027}
}
```

---

## ⚖️ License

This project is licensed under the [MIT License](LICENSE).
