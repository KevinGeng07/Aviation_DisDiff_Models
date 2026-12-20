# Latency evals

The sweep times inference for 4 models × 7 batch sizes × 2 devices. Each cell gets 10,000 timed calls and 95% confidence intervals.

| model | run folder | params |
|---|---|---:|
| `dit_cfm_20M` | `finished_ckpt/1_teacher/dit_cfm_20M` | 20.7M |
| `dit_cfm_7M` | `finished_ckpt/1_teacher/dit_cfm_7M` | 7.1M |
| `swi_dit_4_256` | `finished_ckpt/alpha/distill_4_256_a0.5` (4_256 base) | 5.0M |
| `gru3_1L_256` | `finished_ckpt/3_gru/gru3_1L_256_a0.5` (GRU3 base) | 5.0M |

- **Batch sizes:** 1, 2, 4, 8, 16, 32, 64 windows per call.
- **Devices:**
  - GPU: GTX 2080 Ti, `savio3_gpu`.
  - CPU: one whole `savio3` node (`--exclusive`), 32 torch threads.
- **One call:** `euler_sample` on the whole batch. It draws 1 future per window, runs 20 Euler steps in fp32, and puts the whole batch through the model in one call.

## Run it on Savio
From the repo root on a login node:
```bash
git pull
bash latency_evals/savio/submit.sh
```
This queues 8 chains, one per (device, model):
- **GPU:** 2 links × 24 h.
- **CPU:** 3 links × 72 h.

Each link resumes from the saved partial timings. Once a pair is finished, the remaining links exit in seconds. A collector job then writes the summary.

Other commands:
```bash
squeue -u $USER -o "%.10i %.26j %.8T %.10M %.20E" | grep lt_          # status
tail -f latency_evals/results/logs/lt_cpu_dit_cfm_20M_*.out             # progress
DEVICES=gpu bash latency_evals/savio/submit.sh                          # GPU only
MODELS="dit_cfm_7M" DEVICES=cpu bash latency_evals/savio/submit.sh      # one model, CPU only
CHAIN_CPU=2 bash latency_evals/savio/submit.sh                          # more links if a CPU pair isn't done
python latency_evals/eval/latency_sweep.py collect                      # re-collect any time
```

Rerunning `submit.sh` is safe. It skips pairs that have jobs queued or running, and pairs whose 7 result files all exist.

## Timing
Timing follows `eval/latency.py`:
- Test windows (split seed 42) are on the device beforehand, and each batch is gathered before its clock starts.
- On CUDA every call is synchronized.
- 50 untimed warmup calls come first.
- On CPU, torch uses 32 intra-op threads and 1 inter-op thread, with `OMP_NUM_THREADS` and `MKL_NUM_THREADS` set to match.

Each result file records the CPU model, the GPU name, the host, the torch version and the Slurm job ID.

Partial timings are resumed only when the settings and the hardware match. If they don't, that batch size restarts, so numbers from different nodes never mix inside one cell. `summary.md` also warns if cells of one device came from different CPU or GPU types.

## Confidence intervals (95%)
- **Mean ms per call: batch means.** The 10,000 calls are cut into 50 consecutive blocks of 200, and a t-interval is taken on the 50 block means. Consecutive calls are correlated (clock boost, caches, other load), so the iid interval 1.96·std/√n would be too narrow. Both `lag1_autocorr` and the iid half-width are saved so you can compare.
- **p50, p90, p99:** distribution-free order-statistic intervals.
- **ms per window and windows per second:** the mean's interval divided by B, and its inverse.

## Outputs (`latency_evals/results/`)
```
gpu/<model>_b<B>.json   summary: mean, CI, std, min/max, p50/p90/p99 with CIs, ms/window, windows/s, hardware, settings
gpu/<model>_b<B>.npy    raw per-call times (ms, float32): 10,000 values
cpu/...                 same for CPU
summary.md / .json      tables: ms/call, ms/window, windows/s for every model × batch size
latency.png             ms/call and ms/window vs batch size, CPU and GPU, with CI bars
logs/                   Slurm logs
```

## Cost
These estimates come from a laptop CPU probe and the stage-3 GPU numbers.
- **GPU:** about 2–4 h per model, about 12 GPU-h in all.
- **CPU:** batch 64 is the long cell. On a laptop the 20M DiT took about 10 s per call there, so 10,000 calls would take over a day. A 32-core savio3 node should be a few times faster. Plan for roughly 1–2 node-days for the 20M DiT and less for the others; the 72 h links resume if a model runs longer.

## Smoke test (no checkpoints or data needed)
```bash
python latency_evals/eval/latency_sweep.py run --device cpu --random_weights --synthetic \
    --n_calls 200 --batch_sizes 1 4 --threads 4
```
Latency doesn't depend on the weights' values, but the Savio runs load the real checkpoints anyway.
