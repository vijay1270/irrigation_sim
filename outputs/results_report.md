# IITCEE 2027 · Paper 1917

[Manuscript](../IEEE_Crop_Stress_Paper.pdf) · [Data sources by table](../report/claims_matrix.md)

The controller used a simulated visual signal. The CNN was evaluated separately. Water use is in L/m²/week. Values with ± show the mean and sample standard deviation.

## Table III · Fault detection

| Fault | Precision | Recall | F1 | Latency (h) | False-alarm rate |
| --- | --- | --- | --- | --- | --- |
| Drift | 0.90 ± 0.12 | 0.72 ± 0.15 | 0.79 ± 0.13 | 7.34 ± 3.01 | 0.058 ± 0.058 |
| Stuck-at | 0.98 ± 0.01 | 0.70 ± 0.07 | 0.82 ± 0.05 | 2.83 ± 0.10 | 0.001 ± 0.001 |
| Spike | 0.79 ± 0.17 | 0.92 ± 0.16 | 0.84 ± 0.14 | 0.12 ± 0.58 | 0.001 ± 0.001 |
| Noise | 0.87 ± 0.09 | 0.75 ± 0.11 | 0.80 ± 0.09 | 2.08 ± 0.53 | 0.013 ± 0.009 |
| Failure | 1.00 ± 0.00 | 0.94 ± 0.02 | 0.97 ± 0.01 | 0.42 ± 0.00 | 0.000 ± 0.000 |

## Table IV · Internal maize image benchmark

| Metric | Mean ± SD |
| --- | --- |
| Accuracy | 0.829 ± 0.004 |
| Macro precision | 0.880 ± 0.007 |
| Macro recall | 0.829 ± 0.004 |
| Macro F1 | 0.818 ± 0.004 |
| ECE (raw) | 0.028 ± 0.012 |
| ECE (calibrated) | 0.064 ± 0.008 |
| Brier score (raw) | 0.232 ± 0.002 |
| Brier score (scaled) | 0.242 ± 0.004 |

## Table V · Reference CPU

| Mode | KiB | Mean (ms) | Median (ms) | P95 (ms) | Accuracy |
| --- | --- | --- | --- | --- | --- |
| FP32 | 165.3 | 1.72 | 1.62 | 2.68 | 0.831 |
| Dynamic INT8 | 163.8 | 1.73 | 1.71 | 2.41 | — |
| Static INT8 | 67.0 | 1.88 | 1.87 | 2.78 | 0.831 |

The dash indicates unmeasured accuracy.

## Table VI · Simulated closed-loop irrigation

| Control strategy | Water | Events/month | Stress time (%) |
| --- | --- | --- | --- |
| Fixed timer | 14.58 ± 0.00 | 0.000 ± 0.000 | 0.00 ± 0.00 |
| Single sensor | 11.69 ± 0.26 | 0.054 ± 0.240 | 0.05 ± 0.23 |
| Redundant sensors | 11.66 ± 0.27 | 0.107 ± 0.330 | 0.11 ± 0.34 |
| Fault-aware only | 12.23 ± 1.18 | 1.339 ± 2.405 | 2.82 ± 5.32 |
| Sensor + vision | 11.56 ± 0.21 | 0.000 ± 0.000 | 0.00 ± 0.00 |
| Proposed | 12.13 ± 1.14 | 0.000 ± 0.000 | 0.00 ± 0.00 |

Relative to the fixed timer, the full controller saved 16.8% of water. Relative to sensor plus vision, it used 4.9% more (paired Wilcoxon p = 0.231).

## Table VII · Component ablation

| Variant | Water | Stress time (%) | Min. VWC (%) |
| --- | --- | --- | --- |
| Moisture only | 11.66 ± 0.27 | 0.09 ± 0.27 | 33.19 ± 1.41 |
| + Reliability | 11.81 ± 0.53 | 3.99 ± 6.40 | 31.57 ± 3.31 |
| + Vision | 11.55 ± 0.22 | 0.00 ± 0.00 | 33.62 ± 0.83 |
| Proposed | 11.75 ± 0.54 | 0.00 ± 0.00 | 33.48 ± 1.05 |

## Table VIII · Fault severity sweep

| Fault | Flag (%) | Stress (%) | Min. VWC (%) | Water |
| --- | --- | --- | --- | --- |
| Complete failure | 100.0 | 0.0 | 34.53 | 10.89 |
| Gradual drift | 0.0 | 0.0 | 33.89 | 10.93 |
| Elevated noise | 27.1 | 0.0 | 34.61 | 10.92 |
| Spike / outlier | 95.7 | 0.0 | 34.76 | 12.52 |
| Positive bias | 93.7 | 0.0 | 32.43 | 10.84 |
| Negative bias | 74.7 | 0.0 | 35.01 | 14.55 |

## Table IX · Sensitivity, low / high

| Parameter | Settings | Water | Min. VWC (%) |
| --- | --- | --- | --- |
| Deficit α | 0.8 / 1.2 | 11.38 / 12.22 | 32.77 / 34.66 |
| Vision β | 0.30 / 0.60 | 11.95 / 12.02 | 33.87 / 33.87 |
| EC γ | 0.15 / 0.45 | 11.98 / 11.98 | 33.90 / 33.90 |
| Trigger | 0.12 / 0.24 | 12.32 / 11.36 | 35.64 / 32.39 |
| Dwell (h) | 1 / 3 | 11.62 / 11.71 | 34.10 / 34.08 |
| Residual (points) | 1.5 / 2.5 | 11.98 / 12.12 | 33.90 / 33.90 |
