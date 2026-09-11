# Sensor-Reliability-Aware Edge Intelligence — Experiment Report

This report is generated from files in `outputs/`. It deliberately distinguishes measured/simulated results from target values and does not invent missing experiments.

## Vision subsystem

- Images used: **3600**
- Class counts: `{'healthy': 1200, 'other_stress': 1200, 'water_stressed': 1200}`
- Split counts: `{'train': 2880, 'test': 360, 'val': 360}`
- Leakage diagnostics: `{'duplicate_hash_groups': 0, 'cross_split_group_leak': 0, 'cross_split_hash_leak': 0}`
- CNN parameters: **40,771**
- MACs per 96×96 inference: **3,226,368**
- accuracy: **0.8272 ± 0.0012**
- f1_macro: **0.8158 ± 0.0012**
- accuracy_calibrated: **0.8272 ± 0.0012**
- ece_calibrated: **0.0261 ± 0.0092**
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
| Fault-aware only  |       20 |            12.231 |            1.179 |                      1.339 |                     2.405 |                   2.822 |                  5.317 |              32.423 |              2.959 |               38.179 |               3.317 |                         5.662 |                        0.546 |                    64.790 |                   41.639 |
| Fixed timer       |       20 |            14.580 |            0.000 |                      0.000 |                     0.000 |                   0.000 |                  0.000 |              38.486 |              0.325 |               46.669 |               0.400 |                         6.750 |                        0.000 |                    67.913 |                   41.150 |
| Proposed          |       20 |            12.133 |            1.140 |                      0.000 |                     0.000 |                   0.000 |                  0.000 |              33.897 |              1.056 |               38.235 |               3.265 |                         7.875 |                        0.849 |                    62.968 |                   41.114 |
| Redundant sensors |       20 |            11.664 |            0.271 |                      0.107 |                     0.330 |                   0.112 |                  0.344 |              33.154 |              1.456 |               36.856 |               0.269 |                         5.400 |                        0.126 |                    66.684 |                   42.387 |
| Sensor + vision   |       20 |            11.565 |            0.212 |                      0.000 |                     0.000 |                   0.000 |                  0.000 |              33.611 |              0.801 |               37.068 |               0.573 |                         6.425 |                        0.118 |                    64.331 |                   41.577 |
| Single sensor     |       20 |            11.691 |            0.264 |                      0.054 |                     0.240 |                   0.052 |                  0.233 |              33.431 |              1.169 |               37.400 |               0.619 |                         5.412 |                        0.122 |                    64.790 |                   41.639 |

## Ablation study

| variant                        |   water_mean |   water_std |   stress_hours_mean |   stress_hours_std |   min_moisture_mean |   fault_detected_mean |
|:-------------------------------|-------------:|------------:|--------------------:|-------------------:|--------------------:|----------------------:|
| + Reliability                  |       11.808 |       0.535 |               3.988 |              6.397 |              31.567 |                46.764 |
| + Vision                       |       11.550 |       0.220 |               0.000 |              0.000 |              33.624 |                46.764 |
| Moisture only                  |       11.664 |       0.274 |               0.087 |              0.273 |              33.191 |                46.764 |
| Proposed: Reliability + Vision |       11.750 |       0.538 |               0.000 |              0.000 |              33.481 |                46.413 |

## Publication-readiness checklist

| Item | Status |
|---|---|
| Leakage-safe split | ✅ |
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