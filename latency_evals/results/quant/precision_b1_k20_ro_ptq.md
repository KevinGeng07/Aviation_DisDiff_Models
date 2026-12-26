# Accuracy vs latency across precisions (4-step students, PTQ)

Latency: NVIDIA A40, batch 1 × 20 future(s), 4 Euler steps, torch.compile mode reduce-overhead, mean ms per call [95% CI]. Accuracy: test split, K = 20, mean ± std (fp8/int8/int4 = simulated weight-only PTQ; w8a8* / w4a8* = simulated weight + activation quantization, *_qat = QAT weights, timed with the same kernel as the PTQ row). Cross-check: real quantized model − simulated, same 2,048 test windows.

| model | precision | minADE | minFDE | avgADE | avgFDE | size MB | ms/call [95% CI] | backend | quantized | cross-check Δ avgFDE |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| SWI_DiT 4_256 (4 steps) | fp32 | 331.6 ± 547 | 583.6 ± 1167 | 1041.1 ± 1341 | 2481.9 ± 3180 | 19.14 | 6.807 [6.795, 6.819] | pytorch fp32 | 0.0% | +0.0 m (+0.00%) |
| SWI_DiT 4_256 (4 steps) | fp16 | 332.4 ± 546 | 583.6 ± 1167 | 1041.6 ± 1341 | 2482.3 ± 3179 | 9.57 | 2.249 [2.249, 2.250] | fp16 weights + autocast | 100.0% | -0.1 m (-0.00%) |
| SWI_DiT 4_256 (4 steps) | bf16 | 371.3 ± 537 | 589.4 ± 1165 | 1073.6 ± 1334 | 2504.9 ± 3179 | 9.57 | 2.352 [2.352, 2.353] | bf16 weights + autocast | 100.0% | +0.2 m (+0.01%) |
| SWI_DiT 4_256 (4 steps) | fp8* | 466.1 ± 527 | 617.2 ± 1159 | 1180.6 ± 1314 | 2572.9 ± 3148 | 4.91 | no kernel | no native fp8 on this device (cuda, capability (8, 6); needs sm_89+, e.g. L40 / H100) |  | – |
| SWI_DiT 4_256 (4 steps) | w8a16* | 351.4 ± 543 | 585.8 ± 1167 | 1056.6 ± 1336 | 2481.8 ± 3177 | 4.85 | 2.718 [2.717, 2.719] | torchao 0.14.1 Int8WeightOnlyConfig() | 99.3% | +9.3 m (+0.36%) **differs** |
| SWI_DiT 4_256 (4 steps) | w4a16* | 1335.7 ± 630 | 1143.4 ± 1234 | 2088.2 ± 1230 | 3410.7 ± 2961 | 2.59 | 9.667 [9.665, 9.668] | torchao 0.14.1 Int4WeightOnlyConfig(group_size=64, version=1) | 99.3% | -486.6 m (-14.08%) **differs** |
| SWI_DiT 4_256 (4 steps) | w8a16_mixed* | 339.1 ± 545 | 584.7 ± 1167 | 1046.4 ± 1340 | 2484.4 ± 3179 | 6.34 | 2.612 [2.611, 2.612] | torchao 0.14.1 Int8WeightOnlyConfig() | 67.9% | -1.5 m (-0.06%) |
| SWI_DiT 4_256 (4 steps) | w8a8* | 599.3 ± 503 | 622.4 ± 1151 | 1258.5 ± 1282 | 2583.8 ± 3122 | 4.91 | 169.681 [169.594, 169.768] | torchao 0.14.1 Int8DynamicActivationInt8WeightConfig() | 99.3% | -23.7 m (-0.89%) **differs** |
| SWI_DiT 4_256 (4 steps) | w8a8_mixed* | 451.3 ± 522 | 588.7 ± 1163 | 1132.4 ± 1316 | 2509.8 ± 3168 | 6.34 | 2.607 [2.607, 2.608] | torchao 0.14.1 Int8DynamicActivationInt8WeightConfig() | 67.9% | -1.0 m (-0.04%) |
| SWI_DiT 4_256 (4 steps) | w4a8_mixed* | 844.6 ± 515 | 926.0 ± 1193 | 1510.9 ± 1259 | 3023.8 ± 3048 | 4.80 | no kernel | no torchao config worked |  | – |
| GRU3 1L_256 (4 steps) | fp32 | 329.0 ± 548 | 573.6 ± 1172 | 1019.6 ± 1324 | 2430.4 ± 3145 | 19.14 | 12.271 [12.270, 12.273] | pytorch fp32 | 0.0% | -0.0 m (-0.00%) |
| GRU3 1L_256 (4 steps) | fp16 | 330.3 ± 548 | 574.0 ± 1172 | 1020.5 ± 1324 | 2430.8 ± 3145 | 9.57 | 5.538 [5.537, 5.539] | fp16 weights + autocast | 100.0% | -0.3 m (-0.01%) |
| GRU3 1L_256 (4 steps) | bf16 | 364.7 ± 540 | 576.3 ± 1170 | 1046.3 ± 1317 | 2443.0 ± 3141 | 9.57 | 6.125 [6.124, 6.126] | bf16 weights + autocast | 100.0% | +27.7 m (+1.10%) **differs** |
| GRU3 1L_256 (4 steps) | fp8* | 454.0 ± 524 | 606.6 ± 1165 | 1135.6 ± 1296 | 2497.3 ± 3119 | 4.91 | no kernel | no native fp8 on this device (cuda, capability (8, 6); needs sm_89+, e.g. L40 / H100) |  | – |
| GRU3 1L_256 (4 steps) | w8a16* | 351.3 ± 544 | 576.8 ± 1172 | 1044.5 ± 1319 | 2441.7 ± 3147 | 4.85 | 6.535 [6.534, 6.535] | torchao 0.14.1 Int8WeightOnlyConfig() | 99.3% | +nan m (+nan%) **differs** |
| GRU3 1L_256 (4 steps) | w4a16* | 1423.4 ± 615 | 1218.4 ± 1353 | 2222.1 ± 1307 | 3604.4 ± 3101 | 2.59 | 91.773 [91.770, 91.776] | torchao 0.14.1 Int4WeightOnlyConfig(group_size=64, version=1) | 99.3% | -911.7 m (-24.78%) **differs** |
| GRU3 1L_256 (4 steps) | w8a16_mixed* | 337.8 ± 546 | 576.1 ± 1171 | 1028.8 ± 1322 | 2439.7 ± 3145 | 5.84 | 6.447 [6.446, 6.447] | torchao 0.14.1 Int8WeightOnlyConfig() | 78.4% | +nan m (+nan%) **differs** |
| GRU3 1L_256 (4 steps) | w8a8* | 545.7 ± 508 | 591.2 ± 1161 | 1195.5 ± 1276 | 2509.5 ± 3109 | 4.91 | 1220.323 [1216.740, 1223.906] | torchao 0.14.1 Int8DynamicActivationInt8WeightConfig() | 99.3% | -38.3 m (-1.48%) **differs** |
| GRU3 1L_256 (4 steps) | w8a8_mixed* | 444.1 ± 523 | 580.2 ± 1166 | 1109.8 ± 1300 | 2473.7 ± 3131 | 5.84 | 6.871 [6.870, 6.872] | torchao 0.14.1 Int8DynamicActivationInt8WeightConfig() | 78.4% | -6.1 m (-0.24%) |
| GRU3 1L_256 (4 steps) | w4a8_mixed* | 847.7 ± 505 | 709.2 ± 1198 | 1499.8 ± 1241 | 2708.2 ± 3069 | 4.06 | no kernel | no torchao config worked |  | – |

\* accuracy of simulated quantization (eval/precision_eval.py); latency of the real kernel.
- SWI_DiT 4_256 (4 steps): original model (nn.MultiheadAttention / cuDNN GRU, eager) fp32 11.109 ms/call; the plotted fp32 is the rewritten, compiled model.
- GRU3 1L_256 (4 steps): original model (nn.MultiheadAttention / cuDNN GRU, eager) fp32 14.546 ms/call; the plotted fp32 is the rewritten, compiled model.
