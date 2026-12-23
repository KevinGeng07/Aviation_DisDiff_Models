# Accuracy vs latency across precisions (4-step students, PTQ)

Latency: NVIDIA A40, batch 32 × 1 future, 4 Euler steps, mean ms per call [95% CI]. Accuracy: test split, K = 20, mean ± std (fp8/int8/int4 = simulated weight-only PTQ). Cross-check: real quantized model − simulated, same 2,048 test windows.

| model | precision | minADE | minFDE | avgADE | avgFDE | size MB | ms/call [95% CI] | backend | quantized | cross-check Δ avgFDE |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| SWI_DiT 4_256 (4 steps) | fp32 | 331.6 ± 547 | 583.6 ± 1167 | 1041.1 ± 1341 | 2481.9 ± 3180 | 19.14 | 10.853 [10.834, 10.871] | pytorch fp32 | 0.0% | – |
| SWI_DiT 4_256 (4 steps) | fp16 | 332.4 ± 546 | 583.6 ± 1167 | 1041.6 ± 1341 | 2482.3 ± 3179 | 9.57 | 4.589 [4.582, 4.596] | fp16 weights + autocast | 100.0% | – |
| SWI_DiT 4_256 (4 steps) | bf16 | 371.3 ± 537 | 589.4 ± 1165 | 1073.6 ± 1334 | 2504.9 ± 3179 | 9.57 | 4.269 [4.265, 4.273] | bf16 weights + autocast | 100.0% | – |
| SWI_DiT 4_256 (4 steps) | fp8* | 466.1 ± 527 | 617.2 ± 1159 | 1180.6 ± 1314 | 2572.9 ± 3148 | 4.91 | no kernel | no native fp8 on this device (cuda, capability (8, 6); needs sm_89+, e.g. L40 / H100) |  | – |
| SWI_DiT 4_256 (4 steps) | int8* | 351.1 ± 543 | 586.1 ± 1167 | 1056.4 ± 1336 | 2481.8 ± 3177 | 4.91 | 8.174 [8.173, 8.175] | torchao 0.14.1 Int8WeightOnlyConfig() | 99.3% | – |
| SWI_DiT 4_256 (4 steps) | int4* | 1335.0 ± 629 | 1143.7 ± 1234 | 2087.7 ± 1230 | 3411.0 ± 2961 | 2.65 | 12.349 [12.338, 12.361] | torchao 0.14.1 Int4WeightOnlyConfig(group_size=64, version=1) | 99.3% | – |
| GRU3 1L_256 (4 steps) | fp32 | 329.0 ± 548 | 573.6 ± 1172 | 1019.6 ± 1324 | 2430.4 ± 3145 | 19.14 | not timed | – |  | – |
| GRU3 1L_256 (4 steps) | fp16 | 330.3 ± 548 | 574.0 ± 1172 | 1020.5 ± 1324 | 2430.8 ± 3145 | 9.57 | not timed | – |  | – |
| GRU3 1L_256 (4 steps) | bf16 | 364.7 ± 540 | 576.3 ± 1170 | 1046.3 ± 1317 | 2443.0 ± 3141 | 9.57 | not timed | – |  | – |
| GRU3 1L_256 (4 steps) | fp8* | 454.0 ± 524 | 606.6 ± 1165 | 1135.6 ± 1296 | 2497.3 ± 3119 | 4.91 | not timed | – |  | – |
| GRU3 1L_256 (4 steps) | int8* | 350.4 ± 544 | 576.6 ± 1172 | 1044.0 ± 1320 | 2441.5 ± 3147 | 4.91 | not timed | – |  | – |
| GRU3 1L_256 (4 steps) | int4* | 1423.0 ± 615 | 1219.1 ± 1354 | 2222.0 ± 1307 | 3606.8 ± 3100 | 2.65 | not timed | – |  | – |

\* accuracy of simulated weight-only PTQ (eval/precision_eval.py); latency of the real kernel.
- SWI_DiT 4_256 (4 steps): original model (nn.MultiheadAttention / cuDNN GRU, eager) fp32 10.387 ms/call; the plotted fp32 is the rewritten, compiled model.
