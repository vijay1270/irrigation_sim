# Sensor-Reliability-Aware Edge Intelligence — Experiment Report

This report is generated from files in `outputs/`. It deliberately distinguishes measured/simulated results from target values and does not invent missing experiments.

## Vision subsystem

- Images used: **3600**
- Class counts: `{'healthy': 1200, 'other_stress': 1200, 'water_stressed': 1200}`
- Split counts: `{'train': 2880, 'val': 360, 'test': 360}`
- Leakage diagnostics: `{'duplicate_hash_groups': 0, 'cross_split_group_leak': 5, 'cross_split_hash_leak': 0}`
- CNN parameters: **40,771**
- MACs per 96×96 inference: **3,226,368**
- accuracy: **0.8289 ± 0.0037**
- f1_macro: **0.8180 ± 0.0035**
- accuracy_calibrated: **0.8289 ± 0.0037**
- ece_calibrated: **0.0641 ± 0.0081**
- Dataset provenance: **Verified Real (Maize (Zea mays) Water-Stress and Health Dataset)**
  - Water stress source: NC State University Maize Drought Stress Dataset (DOI: 10.5281/zenodo.10991581)
  - Healthy source: Zenodo well-watered control + PlantVillage Maize
  - Other stress source: PlantVillage Maize (Common Rust + Northern Leaf Blight)

**Dataset provenance:** Images are verified genuine photographic Maize (*Zea mays*) data from peer-reviewed repositories (Zenodo DOI 10.5281/zenodo.10991581 & PlantVillage).

## Sensor fault detection

| fault_type       |   precision |   recall |    f1 |   mean_detection_latency_h |   false_alarm_rate |
|:-----------------|------------:|---------:|------:|---------------------------:|-------------------:|
| drift            |       0.912 |    0.751 | 0.824 |                      7.339 |              0.035 |
| stuck_at         |       0.986 |    0.719 | 0.832 |                      2.835 |              0.001 |
| spike            |       0.758 |    0.919 | 0.831 |                      0.117 |              0.001 |
| elevated_noise   |       0.872 |    0.760 | 0.812 |                      2.079 |              0.013 |
| complete_failure |       1.000 |    0.942 | 0.970 |                      0.417 |              0.000 |

The five evaluated fault modes are drift, stuck-at, spike/outlier, elevated noise, and complete failure. The traces are simulated, so these metrics characterize the detector under the stated fault model rather than field sensor behavior.

## Closed-loop comparison

| controller        |   n_runs |   water_L_m2_mean |   water_L_m2_std |   stress_events_month_mean |   stress_events_month_std |   stress_hours_pct_mean |   stress_hours_pct_std |   min_moisture_mean |   min_moisture_std |   mean_moisture_mean |   mean_moisture_std |   irrigation_events_week_mean |   irrigation_events_week_std |   fault_detected_pct_mean |   fault_detected_pct_std |
|:------------------|---------:|------------------:|-----------------:|---------------------------:|--------------------------:|------------------------:|-----------------------:|--------------------:|-------------------:|---------------------:|--------------------:|------------------------------:|-----------------------------:|--------------------------:|-------------------------:|
| Fault-aware only  |       20 |            11.664 |            0.271 |                      0.000 |                     0.000 |                   0.000 |                  0.000 |              34.041 |              0.362 |               37.070 |               0.119 |                         5.400 |                        0.126 |                    70.765 |                   40.371 |
| Fixed timer       |       20 |            14.580 |            0.000 |                      0.000 |                     0.000 |                   0.000 |                  0.000 |              38.486 |              0.325 |               46.669 |               0.400 |                         6.750 |                        0.000 |                    71.817 |                   38.633 |
| Proposed          |       20 |            11.556 |            0.229 |                      0.000 |                     0.000 |                   0.000 |                  0.000 |              33.560 |              0.290 |               36.122 |               0.089 |                         7.350 |                        0.150 |                    71.008 |                   39.993 |
| Redundant sensors |       20 |            11.664 |            0.271 |                      0.107 |                     0.330 |                   0.119 |                  0.370 |              33.144 |              1.486 |               36.899 |               0.393 |                         5.400 |                        0.126 |                    72.380 |                   38.141 |
| Sensor + vision   |       20 |            11.880 |            0.675 |                      0.000 |                     0.000 |                   0.000 |                  0.000 |              33.577 |              0.770 |               37.164 |               0.691 |                         6.600 |                        0.375 |                    70.663 |                   40.310 |
| Single sensor     |       20 |            12.096 |            0.865 |                      0.054 |                     0.240 |                   0.052 |                  0.233 |              33.413 |              1.155 |               37.485 |               0.723 |                         5.600 |                        0.401 |                    70.765 |                   40.371 |

## Ablation study

| variant                        |   water_mean |   water_std |   stress_hours_mean |   stress_hours_std |   min_moisture_mean |   fault_detected_mean |
|:-------------------------------|-------------:|------------:|--------------------:|-------------------:|--------------------:|----------------------:|
| + Reliability                  |       11.664 |       0.274 |               0.000 |              0.000 |              33.888 |                51.191 |
| + Vision                       |       11.550 |       0.220 |               0.000 |              0.000 |              33.620 |                51.191 |
| Moisture only                  |       11.700 |       0.263 |               0.087 |              0.273 |              33.156 |                51.191 |
| Proposed: Reliability + Vision |       11.533 |       0.236 |               0.000 |              0.000 |              33.437 |                51.209 |

## Publication-readiness checklist

| Item | Status |
|---|---|
| Leakage-safe split | ⚠️ |
| Multi-seed vision evaluation | ✅ |
| Real water-stress provenance independently verified | ✅ |
| Ablation study completed | ✅ |
| Multi-fault closed-loop study completed | ✅ |
| Physical edge latency measured | ⚠️ |

A ⚠️ is not a software failure. It means the evidence needed for a defensible IEEE claim is still missing and should not be replaced by an assumed number.

## Figures

- `fig10_estimator_comparison.png`
- `fig1_system_architecture.png`
- `fig2_drift_calibration.png`
- `fig3_fault_detection_scores.png`
- `fig4_training_curves.png`
- `fig5_confusion_matrix.png`
- `fig6_water_comparison.png`
- `fig7_faulted_scenario.png`
- `fig8_ablation.png`
- `fig9_fault_severity_heatmap.png`
- `fig_reliability_diagram.png`
- `fig_sensitivity_analysis.png`