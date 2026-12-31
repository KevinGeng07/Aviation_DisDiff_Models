# Accuracy vs latency across step counts (batch 1, K = 20, reduce-overhead, fp32)

Latency hardware: NVIDIA A40. Accuracy: test split, K = 20, metres, mean ± std over windows. Latency: ms per call of 1 windows × 20 futures in fp32, mean [95% CI] (accuracy: fp32).

| model | steps | minADE | minFDE | avgADE | avgFDE | ms/call [95% CI] | p50 | p99 | ms/window |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SWI_DiT 4_256 | 1 | 479.2 ± 572.9 | 648.5 ± 1213.7 | 1153.3 ± 1331.1 | 2582.4 ± 3166.4 | 2.10 [2.10, 2.10] | 2.10 | 2.18 | 2.099 |
| SWI_DiT 4_256 | 2 | 375.1 ± 553.3 | 601.1 ± 1169.2 | 1076.3 ± 1338.3 | 2523.9 ± 3170.5 | 3.70 [3.70, 3.71] | 3.70 | 3.78 | 3.703 |
| SWI_DiT 4_256 | 4 | 331.6 ± 546.7 | 583.6 ± 1167.1 | 1041.1 ± 1341.4 | 2481.9 ± 3179.7 | 6.98 [6.97, 6.98] | 6.97 | 7.06 | 6.977 |
| SWI_DiT 4_256 | 8 | 314.4 ± 542.5 | 574.1 ± 1159.2 | 1026.0 ± 1342.7 | 2463.1 ± 3183.9 | 13.53 [13.53, 13.54] | 13.53 | 13.66 | 13.531 |
| SWI_DiT 4_256 | 16 | 306.8 ± 543.4 | 565.7 ± 1162.7 | 1020.2 ± 1355.4 | 2458.8 ± 3219.6 | 26.69 [26.69, 26.70] | 26.68 | 26.93 | 26.693 |
| SWI_DiT 4_256 | 20 | 300.4 ± 536.9 | 563.5 ± 1147.4 | 1012.8 ± 1349.9 | 2460.0 ± 3210.3 | 33.26 [33.25, 33.26] | 33.24 | 33.60 | 33.258 |
| GRU3 1L_256 | 1 | 485.6 ± 561.3 | 634.1 ± 1179.9 | 1148.5 ± 1311.3 | 2557.7 ± 3125.0 | 3.46 [3.46, 3.47] | 3.46 | 3.55 | 3.462 |
| GRU3 1L_256 | 2 | 374.2 ± 549.0 | 588.4 ± 1170.8 | 1059.1 ± 1325.0 | 2475.7 ± 3149.6 | 6.41 [6.41, 6.42] | 6.41 | 6.50 | 6.415 |
| GRU3 1L_256 | 4 | 328.7 ± 548.4 | 573.6 ± 1173.7 | 1020.7 ± 1330.7 | 2433.4 ± 3164.8 | 12.25 [12.25, 12.26] | 12.24 | 12.40 | 12.252 |
| GRU3 1L_256 | 8 | 313.7 ± 549.3 | 568.1 ± 1180.2 | 1006.9 ± 1334.8 | 2416.9 ± 3175.2 | 23.97 [23.96, 23.98] | 23.94 | 24.34 | 23.968 |
| GRU3 1L_256 | 16 | 306.7 ± 547.8 | 563.1 ± 1174.3 | 999.7 ± 1336.0 | 2408.1 ± 3176.2 | 47.45 [47.45, 47.46] | 47.41 | 47.83 | 47.454 |
| GRU3 1L_256 | 20 | 301.6 ± 546.8 | 561.5 ± 1168.3 | 986.0 ± 1332.0 | 2389.9 ± 3169.2 | 59.17 [59.16, 59.18] | 59.11 | 59.56 | 59.166 |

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
- GRU3 1L_256 20 steps: results/eval/seeds/gru3_s42.json [gru3_1L_256_a0.5]
