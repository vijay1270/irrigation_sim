# Irrigation study results

Closed-loop experiments used a simulated visual signal. The camera classifier was tested separately. No field irrigation or embedded timing was measured.

## Fault detection by trial, mean and SD

```text
      fault_type  precision_mean  precision_std  recall_mean  recall_std  f1_mean   f1_std  latency_mean  latency_std  fa_rate_mean  fa_rate_std  n_trials
           drift        0.900313       0.119521     0.723462    0.148640 0.794464 0.131347      7.339167 3.011349e+00      0.057976     0.057670       200
        stuck_at        0.984587       0.008511     0.703062    0.073185 0.818289 0.052695      2.834583 1.014542e-01      0.001232     0.000752       200
           spike        0.792282       0.173957     0.918750    0.162304 0.835051 0.142944      0.117083 5.837279e-01      0.001024     0.000978       200
  elevated_noise        0.867240       0.089646     0.750011    0.114970 0.799571 0.094767      2.079167 5.328247e-01      0.013151     0.009095       200
complete_failure        1.000000       0.000000     0.937728    0.016968 0.967784 0.009098      0.416667 5.627165e-15      0.000000     0.000000       200
```

## Internal image metrics by seed

```text
 seed  accuracy  precision_macro  recall_macro  f1_macro  ece_raw  brier_raw  temperature  accuracy_calibrated  ece_calibrated  brier_calibrated  best_epoch
    0  0.830556         0.883424      0.830556  0.819600 0.025498   0.230249     0.622676             0.830556        0.063019          0.239918          49
    1  0.822222         0.868056      0.822222  0.811742 0.020587   0.234236     0.550983             0.822222        0.067617          0.246327          49
    2  0.830556         0.883424      0.830556  0.819600 0.048302   0.235388     0.517452             0.830556        0.075997          0.244485          50
    3  0.830556         0.883424      0.830556  0.819600 0.019891   0.231887     0.654925             0.830556        0.058509          0.239918          50
    4  0.830556         0.883424      0.830556  0.819600 0.024012   0.230238     0.604803             0.830556        0.055550          0.237965          49
```

## Host CPU profiling and serialized state sizes in KiB

```text
     platform                          model  size_kb  mean_ms  median_ms  p95_ms    macs  test_accuracy                              quantization
Reference CPU                           FP32    165.3    1.717      1.615   2.676 3226368        0.83056                                      none
Reference CPU     Dynamic INT8 (Linear only)    163.8    1.732      1.709   2.405 3226368              — Linear weights INT8; Conv2d not quantized
Reference CPU Static INT8 FX (Conv + Linear)     67.0    1.880      1.869   2.781 3226368        0.83056  Post-training static INT8; CPU reference
```

## Simulated water and stress

```text
       controller  n_runs  water_L_m2_mean  water_L_m2_std  stress_events_month_mean  stress_events_month_std  stress_hours_pct_mean  stress_hours_pct_std  min_moisture_mean  min_moisture_std  mean_moisture_mean  mean_moisture_std  irrigation_events_week_mean  irrigation_events_week_std  fault_detected_pct_mean  fault_detected_pct_std
 Fault-aware only      20        12.231000    1.178857e+00                  1.339286                 2.405226               2.821801              5.317500          32.422610          2.959188           38.178934           3.317230                       5.6625                    0.545767                64.790030               41.639103
      Fixed timer      20        14.580000    1.822504e-15                  0.000000                 0.000000               0.000000              0.000000          38.485647          0.324871           46.668645           0.400474                       6.7500                    0.000000                67.913218               41.149753
         Proposed      20        12.132636    1.139599e+00                  0.000000                 0.000000               0.000000              0.000000          33.897298          1.055636           38.234721           3.264753                       7.8750                    0.848761                62.968370               41.114236
Redundant sensors      20        11.664000    2.714173e-01                  0.107143                 0.329779               0.111607              0.344367          33.153962          1.456253           36.855679           0.269278                       5.4000                    0.125656                66.683641               42.387134
  Sensor + vision      20        11.565000    2.115731e-01                  0.000000                 0.000000               0.000000              0.000000          33.610764          0.800912           37.067854           0.572726                       6.4250                    0.117541                64.330846               41.577099
    Single sensor      20        11.691000    2.642547e-01                  0.053571                 0.239579               0.052083              0.232924          33.431203          1.168554           37.399552           0.619095                       5.4125                    0.122340                64.790030               41.639103
```

## Exact two-sided signed-rank tests, zero differences excluded

```text
          metric        controller  n_pairs  nonzero_pairs  proposed_mean  other_mean  difference_mean  statistic  p_value
      water_L_m2  Fault-aware only       20             20      12.132636   12.231000        -0.098364       45.0 0.023951
      water_L_m2       Fixed timer       20             20      12.132636   14.580000        -2.447364        1.0 0.000004
      water_L_m2 Redundant sensors       20             20      12.132636   11.664000         0.468636      104.0 0.985435
      water_L_m2   Sensor + vision       20             20      12.132636   11.565000         0.567636       72.0 0.230513
      water_L_m2     Single sensor       20             20      12.132636   11.691000         0.441636      101.0 0.898317
stress_hours_pct  Fault-aware only       20              5       0.000000    2.821801        -2.821801        0.0 0.062500
stress_hours_pct       Fixed timer       20              0       0.000000    0.000000         0.000000          —        —
stress_hours_pct Redundant sensors       20              2       0.000000    0.111607        -0.111607        0.0 0.500000
stress_hours_pct   Sensor + vision       20              0       0.000000    0.000000         0.000000          —        —
stress_hours_pct     Single sensor       20              1       0.000000    0.052083        -0.052083        0.0 1.000000
```

## Controller variants

```text
                       variant  water_mean  water_std  stress_hours_mean  stress_hours_std  min_moisture_mean  fault_detected_mean
                 + Reliability   11.808000   0.534832           3.988095          6.396958          31.567250            46.764368
                      + Vision   11.550000   0.219578           0.000000          0.000000          33.623724            46.764368
                 Moisture only   11.664000   0.273830           0.086806          0.272535          33.190572            46.764368
Proposed: Reliability + Vision   11.750418   0.538441           0.000000          0.000000          33.480630            46.413490
```

Missing dynamic INT8 accuracy indicates that the archived run did not measure it separately. All-zero paired differences have no p-value. Tests are exploratory.
