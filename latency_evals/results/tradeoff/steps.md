# Accuracy vs latency across step counts (batch 32)

Latency hardware: NVIDIA A40. Accuracy: test split, K = 20, metres, mean ± std over windows. Latency: ms per call of 32 windows × 1 future, mean [95% CI].

| model | steps | minADE | minFDE | avgADE | avgFDE | ms/call [95% CI] | p50 | p99 | ms/window |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SWI_DiT 4_256 | 1 | 479.2 ± 572.9 | 648.5 ± 1213.7 | 1153.3 ± 1331.1 | 2582.4 ± 3166.4 | 3.91 [3.91, 3.91] | 3.91 | 3.96 | 0.122 |
| SWI_DiT 4_256 | 2 | 375.1 ± 553.3 | 601.1 ± 1169.2 | 1076.3 ± 1338.3 | 2523.9 ± 3170.5 | 7.09 [7.09, 7.09] | 7.08 | 7.19 | 0.222 |
| SWI_DiT 4_256 | 4 | 331.6 ± 546.7 | 583.6 ± 1167.1 | 1041.1 ± 1341.4 | 2481.9 ± 3179.7 | 13.40 [13.40, 13.41] | 13.39 | 13.55 | 0.419 |
| SWI_DiT 4_256 | 8 | 314.4 ± 542.5 | 574.1 ± 1159.2 | 1026.0 ± 1342.7 | 2463.1 ± 3183.9 | 26.13 [26.13, 26.13] | 26.12 | 26.32 | 0.817 |
| SWI_DiT 4_256 | 16 | 306.8 ± 543.4 | 565.7 ± 1162.7 | 1020.2 ± 1355.4 | 2458.8 ± 3219.6 | 51.53 [51.52, 51.53] | 51.51 | 51.79 | 1.610 |
| SWI_DiT 4_256 | 20 | 300.4 ± 536.9 | 563.5 ± 1147.4 | 1012.8 ± 1349.9 | 2460.0 ± 3210.3 | 64.21 [64.20, 64.21] | 64.19 | 64.50 | 2.006 |
| GRU3 1L_256 | 1 | 485.6 ± 561.3 | 634.1 ± 1179.9 | 1148.5 ± 1311.3 | 2557.7 ± 3125.0 | 5.40 [5.40, 5.40] | 5.39 | 5.49 | 0.169 |
| GRU3 1L_256 | 2 | 374.2 ± 549.0 | 588.4 ± 1170.8 | 1059.1 ± 1325.0 | 2475.7 ± 3149.6 | 9.99 [9.98, 9.99] | 9.98 | 10.12 | 0.312 |
| GRU3 1L_256 | 4 | 328.7 ± 548.4 | 573.6 ± 1173.7 | 1020.7 ± 1330.7 | 2433.4 ± 3164.8 | 19.19 [19.18, 19.20] | 19.18 | 19.43 | 0.600 |
| GRU3 1L_256 | 8 | 313.7 ± 549.3 | 568.1 ± 1180.2 | 1006.9 ± 1334.8 | 2416.9 ± 3175.2 | 37.59 [37.58, 37.60] | 37.58 | 38.00 | 1.175 |
| GRU3 1L_256 | 16 | 306.7 ± 547.8 | 563.1 ± 1174.3 | 999.7 ± 1336.0 | 2408.1 ± 3176.2 | 74.27 [74.25, 74.28] | 74.25 | 74.87 | 2.321 |
| GRU3 1L_256 | 20 | 301.8 ± 548.1 | 562.7 ± 1179.8 | 986.8 ± 1338.0 | 2392.6 ± 3188.5 | 92.41 [92.29, 92.54] | 92.55 | 93.36 | 2.888 |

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
