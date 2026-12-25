# Accuracy vs latency across step counts (batch 32)

Latency hardware: NVIDIA GeForce RTX 2080 Ti. Accuracy: test split, K = 20, metres, mean ± std over windows. Latency: ms per call of 32 windows × 1 future, mean [95% CI].

| model | steps | minADE | minFDE | avgADE | avgFDE | ms/call [95% CI] | p50 | p99 | ms/window |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SWI_DiT 4_256 | 1 | 479.2 ± 572.9 | 648.5 ± 1213.7 | 1153.3 ± 1331.1 | 2582.4 ± 3166.4 | 4.59 [4.59, 4.60] | 4.59 | 4.68 | 0.143 |
| SWI_DiT 4_256 | 2 | 375.1 ± 553.3 | 601.1 ± 1169.2 | 1076.3 ± 1338.3 | 2523.9 ± 3170.5 | 8.61 [8.60, 8.62] | 8.59 | 8.91 | 0.269 |
| SWI_DiT 4_256 | 4 | 331.6 ± 546.7 | 583.6 ± 1167.1 | 1041.1 ± 1341.4 | 2481.9 ± 3179.7 | 16.46 [16.45, 16.48] | 16.41 | 17.75 | 0.514 |
| SWI_DiT 4_256 | 8 | 314.4 ± 542.5 | 574.1 ± 1159.2 | 1026.0 ± 1342.7 | 2463.1 ± 3183.9 | 31.98 [31.95, 32.01] | 31.93 | 33.29 | 0.999 |
| SWI_DiT 4_256 | 16 | 306.8 ± 543.4 | 565.7 ± 1162.7 | 1020.2 ± 1355.4 | 2458.8 ± 3219.6 | 63.04 [63.00, 63.08] | 62.98 | 64.38 | 1.970 |
| SWI_DiT 4_256 | 20 | 300.4 ± 536.9 | 563.5 ± 1147.4 | 1012.8 ± 1349.9 | 2460.0 ± 3210.3 | 78.59 [78.50, 78.67] | 78.47 | 81.09 | 2.456 |
| GRU3 1L_256 | 1 | 485.6 ± 561.3 | 634.1 ± 1179.9 | 1148.5 ± 1311.3 | 2557.7 ± 3125.0 | 6.15 [6.14, 6.16] | 6.13 | 6.49 | 0.192 |
| GRU3 1L_256 | 2 | 374.2 ± 549.0 | 588.4 ± 1170.8 | 1059.1 ± 1325.0 | 2475.7 ± 3149.6 | 11.48 [11.47, 11.49] | 11.46 | 11.80 | 0.359 |
| GRU3 1L_256 | 4 | 328.7 ± 548.4 | 573.6 ± 1173.7 | 1020.7 ± 1330.7 | 2433.4 ± 3164.8 | 22.14 [22.11, 22.17] | 22.08 | 23.42 | 0.692 |
| GRU3 1L_256 | 8 | 313.7 ± 549.3 | 568.1 ± 1180.2 | 1006.9 ± 1334.8 | 2416.9 ± 3175.2 | 43.34 [43.31, 43.36] | 43.29 | 44.55 | 1.354 |
| GRU3 1L_256 | 16 | 306.7 ± 547.8 | 563.1 ± 1174.3 | 999.7 ± 1336.0 | 2408.1 ± 3176.2 | 85.95 [85.87, 86.02] | 85.82 | 88.74 | 2.686 |
| GRU3 1L_256 | 20 | 301.8 ± 548.1 | 562.7 ± 1179.8 | 986.8 ± 1338.0 | 2392.6 ± 3188.5 | 106.88 [106.79, 106.96] | 106.77 | 109.47 | 3.340 |

Sources:
- SWI_DiT 4_256 1 steps: results/eval/stage_5_stepwise/stage5_std_e20.json
- SWI_DiT 4_256 2 steps: results/eval/stage_5_stepwise/stage5_std_e20.json
- SWI_DiT 4_256 4 steps: results/eval/stage_5_stepwise/stage5_std_e20.json
- SWI_DiT 4_256 8 steps: results/eval/stage_5_stepwise/stage5_std_e20.json
- SWI_DiT 4_256 16 steps: results/eval/stage_5_stepwise/stage5_std_e20.json
- SWI_DiT 4_256 20 steps: results/eval/stage_2_architecture/full_alpha.json [distill_4_256_a0.5]
- GRU3 1L_256 1 steps: results/eval/stage_5_stepwise/stage5_std_e20.json
- GRU3 1L_256 2 steps: results/eval/stage_5_stepwise/stage5_std_e20.json
- GRU3 1L_256 4 steps: results/eval/stage_5_stepwise/stage5_std_e20.json
- GRU3 1L_256 8 steps: results/eval/stage_5_stepwise/stage5_std_e20.json
- GRU3 1L_256 16 steps: results/eval/stage_5_stepwise/stage5_std_e20.json
- GRU3 1L_256 20 steps: results/eval/k_curve/summary.json [gru3_full]
