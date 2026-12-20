# Extraneous sweep: FFN init × optimizer on the 4_256 base

A side study, kept apart from the 7-stage pipeline. Nothing outside `extraneous/` changes.
Each run trains the 4_256 SWI_DiT base (20-step sampling) by distilling the 20M teacher. The
settings match the reference run `finished_ckpt/alpha/distill_4_256_a0.5`:
- alpha 0.5, 100 epochs, batch 256
- lr 1e-4, weight decay 0.01
- 1000-step warmup, cosine schedule
- seed 42, split seed 42

Each run changes only two things: the FFN init and the optimizer.

| | |
|---|---|
| **Inits** (SwiGLU `gate`/`up`/`down` weights only) | `xavier` (xavier_uniform_), `kaiming` (kaiming_normal_, fan_in, linear), `orthogonal` (orthogonal_). Everything else keeps the model's own init; the reference run is `default` (PyTorch's kaiming_uniform_, a=√5) |
| **Optimizers** | `adamw`: torch AdamW, as in the reference. `muon`: `pytorch_optimizer.Muon` on 2-D hidden matrices, with the library's AdamW for pos_emb / input_proj / output_head / 1-D tensors; `use_adjusted_lr=True` scales the update by 0.2·√max(m,n) so AdamW's lr (1e-4) and weight decay carry over. `mars`: `pytorch_optimizer.MARS`, `mars_type="adamw"`, γ 0.025, AdamW betas (0.9, 0.999), the library's AdamW path for 1-D tensors with lr_1d = lr |

## Run it on Savio
Muon and MARS come from [pytorch_optimizer](https://pytorch-optimizers.readthedocs.io). Install it once into the job env:
```bash
$HOME/.conda/envs/adsb/bin/pip install pytorch_optimizer==4.1.1
```
Then, from the repo root on a login node:
```bash
git pull
bash extraneous/submit.sh
```
For each of the 9 runs, this queues:
- 3 chained 24 h training jobs (`afterany`). A link that starts after the run has finished exits at once.
- A test-eval job after the last link.

It also queues one eval job for the reference run, and a collector job (`collect.py` + `plot.py`) that waits for all the evals.

Useful commands:
```bash
squeue -u $USER -o "%.10i %.24j %.8T %.10M %.20E" | grep xt_              # status
tail -f extraneous/runs/xavier_muon/logs/xt_xavier_muon_*.out               # one run's log
INITS=orthogonal OPTIMS=mars bash extraneous/submit.sh                      # (re)submit a subset
CHAIN=2 bash extraneous/submit.sh                                           # add links if a run still isn't done
python extraneous/collect.py && python extraneous/plot.py                   # re-collect any time (no GPU)
```
Rerunning `submit.sh` is safe:
- Runs with `xt_*` jobs still queued or running are skipped.
- Runs that have `model/done` get only their eval, which is itself skipped if it's up to date.

## Per-epoch validation
After every epoch, the EMA weights are scored on **2,048 fixed validation windows**: K = 20 futures, 20 Euler steps, metres on x/y. Results go to `runs/<init>_<optim>/model/val_metrics.csv`, one row per epoch:

| column | meaning |
|---|---|
| `loss`, `loss_gt`, `loss_kd` | per-window training objective (alpha·gt/scale_gt + (1−alpha)·kd/scale_kd, with the trainer's current scales), and its raw ground-truth and teacher terms; 4 fixed (t, noise) draws per window |
| `minADE`, `minFDE` | best of K |
| `avgADE`, `avgFDE` | mean over K |
| `maxADE`, `maxFDE` | worst of K |
| `minFDE_turn`, `avgFDE_turn` | over windows turning ≥ 45° (`n_turn` of them) |
| `<metric>_std`, `<metric>_ci95` | std over windows, and 1.96·std/√n |

**How the 2,048 windows are chosen:**
- They come from the validation aircraft of the usual aircraft-level split (split seed 42), drawn uniformly without replacement with `default_rng(1234)`, then sorted.
- The indices are stored in `extraneous/val_subset_2048.json`, written by the first run that starts, along with the val-set size and a hash of the split.
- Every run and every resume reuses that file. If the data or split changes, the run stops with an error.
- All validation randomness (sampling noise, t, loss noise) is seeded the same way every epoch and in every run, inside `fork_rng`, so training randomness is unaffected.
- As a result, differences between epochs or between runs are paired: same windows, same noise.

The trainer's own `metrics.csv` (train loss, its quick val loss, KL, rough minFDE, lr) is still written alongside. `best.pt` is still chosen by the trainer's every-5-epochs minFDE check, as in every other stage.

## Test evaluation and summary
`eval_test.py` scores `best.pt` (EMA) on all test windows: 20 steps, K = 20, the same metrics plus p1/p99. Each run writes `results/<run>.json` and `.npz`; the reference run writes `results/reference.*`.

`collect.py` writes `results/summary.md` and `summary.json`, which contain:
- test metrics (mean ± CI, and std);
- paired bootstrap Δ against the reference, with 95% CIs;
- a validation summary: final-epoch loss and metrics ± std, best val minFDE and its epoch, and the epoch at which each run came within 1% of its best.

`plot.py` writes `results/val_curves.png`: per-epoch curves for every metric, with CI bands.

## Files
```
train.py        wrapper around training/train_distill.py train() (init, optimizer, per-epoch val)
inits.py        FFN init
optim.py        AdamW (torch) / Muon / MARS (pytorch_optimizer)
val_metrics.py  validation subset, per-window metrics and loss, CSV
eval_test.py    test-set evaluation of one run
collect.py      summary tables;  plot.py  curves
submit.sh       Savio submission (account fc_mixedav);  job_train.sh  one training link
runs/<init>_<optim>/{model,logs}    results/
```

## Cost
A reference epoch takes about 13 min on a 2080 Ti, and validation adds about 2 min. One 100-epoch run is therefore about 25 h, or two links. The full sweep is about 230 GPU-h, plus about 10 × 1 h of test evaluation.
