"""
Per-window accuracy and loss on a fixed set of windows, for the extraneous sweep.

Validation subset
    N windows (default 2048) drawn once, uniformly without replacement, from the validation
    split (aircraft-level split, split_seed 42) with np.random.default_rng(subset_seed), then
    sorted. Saved to extraneous/val_subset_<N>.json with the val-set size and a hash of the
    split's window indices; every run and every resume loads that file, so all runs are
    scored on the same windows. If the data or split changes, the hash check fails.

Accuracy (metres, x/y, as eval/full_eval.py and eval/k_curve.py), per window from K
sampled futures (20 Euler steps):
    minADE/minFDE  best of K     avgADE/avgFDE  mean over K     maxADE/maxFDE  worst of K
    minFDE_turn, avgFDE_turn   the same, over windows turning >= 45 degrees

Loss (needs the teacher), per window, averaged over `loss_draws` fixed (t, noise) draws:
    loss_gt   time-weighted MSE of the student velocity vs. the CFM target (fut - noise)
    loss_kd   time-weighted MSE vs. the teacher's velocity
    loss      alpha * loss_gt / scale_gt + (1 - alpha) * loss_kd / scale_kd  (training objective,
              with the trainer's current running scales)

Each metric is summarised as mean, std over windows (ddof 1) and ci95 = 1.96 * std / sqrt(n).
All randomness (sampling noise, t, loss noise) comes from a fixed seed inside fork_rng, so
the training RNG is untouched and every epoch / run sees the same draws.
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from models.cfm import euler_sample, forward_cfm, sample_flow_time
from training.loss_weighting import turn_angle

ACC = ("minADE", "minFDE", "avgADE", "avgFDE", "maxADE", "maxFDE")
TURN = ("minFDE_turn", "avgFDE_turn")
LOSS = ("loss", "loss_gt", "loss_kd")


def split_hash(indices):
    return hashlib.sha1(np.asarray(indices, dtype=np.int64).tobytes()).hexdigest()[:16]


def load_or_make_subset(val_ds, n, seed, path):
    """Indices into val_ds (sorted). Creates `path` on first use (atomic write, so runs that
    start together just write the same content)."""
    path = Path(path)
    h = split_hash(val_ds.indices)
    if path.exists():
        d = json.loads(path.read_text())
        if d["val_size"] != len(val_ds) or d["split_hash"] != h or d["n"] != n:
            raise RuntimeError(f"{path} was made for another val split or size "
                               f"(val_size {d['val_size']} vs {len(val_ds)}, hash {d['split_hash']} vs {h}, "
                               f"n {d['n']} vs {n}). Delete it only if the data change is intended.")
        return d["indices"]
    if n > len(val_ds):
        raise ValueError(f"--val_windows {n} > validation windows {len(val_ds)}")
    idx = sorted(np.random.default_rng(seed).choice(len(val_ds), n, replace=False).tolist())
    d = {"n": n, "seed": seed, "val_size": len(val_ds), "split_hash": h, "indices": idx}
    tmp = path.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(d))
    os.replace(tmp, path)
    return idx


def subset_loader(val_ds, indices, batch_size=256):
    return DataLoader(Subset(val_ds, indices), batch_size=batch_size, shuffle=False, num_workers=0)


def time_weights(fut_len, device):
    """'step' weighting of the trainer's weighted_mse: last quarter of the horizon x2."""
    w = torch.ones(fut_len, device=device)
    w[-fut_len // 4:] = 2.0
    return w


@torch.no_grad()
def per_window(student, loader, device, feat_mean, feat_std, k=20, n_steps=20, seed=0,
               teacher=None, loss_draws=4, turn_deg=45.0):
    """Per-window numpy arrays {metric: (N,)} plus 'turning' (bool). Loss arrays (raw gt / kd)
    only if a teacher is given."""
    std_t = torch.as_tensor(feat_std, device=device, dtype=torch.float32)
    mean_t = torch.as_tensor(feat_mean, device=device, dtype=torch.float32)
    out = {m: [] for m in ACC}
    out["turning"] = []
    if teacher is not None:
        out["loss_gt"], out["loss_kd"] = [], []
    was_training = student.training
    student.eval()
    devices = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        for batch in loader:
            obs, fut, t_rel = (batch[x].to(device) for x in ("obs", "fut", "t_rel"))
            preds = euler_sample(student, obs, t_rel, n_samples=k, n_steps=n_steps, device=str(device))
            err = torch.norm((preds[..., :2] - fut[None, ..., :2]) * std_t[:2], dim=-1)  # (K, B, T)
            ade, fde = err.mean(-1), err[..., -1]                                      # (K, B)
            for name, x in (("ADE", ade), ("FDE", fde)):
                out[f"min{name}"].append(x.min(0).values.cpu())
                out[f"avg{name}"].append(x.mean(0).cpu())
                out[f"max{name}"].append(x.max(0).values.cpu())
            out["turning"].append((turn_angle(obs, fut, mean_t, std_t) >= turn_deg).cpu())
            if teacher is not None:
                w = time_weights(fut.shape[1], device)[None, :, None]
                gt = torch.zeros(obs.shape[0], device=device)
                kd = torch.zeros(obs.shape[0], device=device)
                for _ in range(loss_draws):
                    t = sample_flow_time(obs.shape[0], device=str(device))
                    x_t, _, v_tgt = forward_cfm(fut, t)
                    v_s = student(obs, x_t, t, t_rel)
                    v_T = teacher(obs, x_t, t, t_rel).float()
                    gt += ((v_s - v_tgt) ** 2 * w).mean(dim=(1, 2))
                    kd += ((v_s - v_T) ** 2 * w).mean(dim=(1, 2))
                out["loss_gt"].append((gt / loss_draws).cpu())
                out["loss_kd"].append((kd / loss_draws).cpu())
    student.train(was_training)
    return {m: torch.cat(v).numpy() for m, v in out.items()}


def summarise(arrays, alpha=None, scale_gt=None, scale_kd=None, with_pct=False):
    """{metric: {mean, std, ci95[, p1, p99]}} plus n_windows / n_turn."""
    turn = arrays["turning"].astype(bool)
    series = {m: arrays[m] for m in ACC}
    series["minFDE_turn"] = arrays["minFDE"][turn]
    series["avgFDE_turn"] = arrays["avgFDE"][turn]
    if "loss_gt" in arrays:
        series["loss_gt"], series["loss_kd"] = arrays["loss_gt"], arrays["loss_kd"]
        if alpha is not None and scale_gt and scale_kd:
            series["loss"] = alpha * arrays["loss_gt"] / scale_gt + (1 - alpha) * arrays["loss_kd"] / scale_kd
    out = {"n_windows": int(turn.size), "n_turn": int(turn.sum())}
    for m, x in series.items():
        x = np.asarray(x, dtype=np.float64)
        sd = float(x.std(ddof=1)) if x.size > 1 else float("nan")
        s = {"mean": float(x.mean()) if x.size else float("nan"), "std": sd,
             "ci95": 1.96 * sd / np.sqrt(x.size) if x.size > 1 else float("nan")}
        if with_pct and x.size:
            s["p1"], s["p99"] = float(np.percentile(x, 1)), float(np.percentile(x, 99))
        out[m] = s
    return out


CSV_COLS = (["epoch", "n_windows", "n_turn", "val_time_s", "scale_gt", "scale_kd"]
            + [f"{m}{s}" for m in LOSS + ACC + TURN for s in ("", "_std", "_ci95")])


def write_row(path, row):
    """Append one epoch's row; rows of this epoch or later (from a run that was interrupted
    and resumed) are dropped first, so each epoch appears once."""
    import csv
    path = Path(path)
    rows = []
    if path.exists():
        with open(path, newline="") as f:
            rows = [r for r in csv.DictReader(f) if int(r["epoch"]) < int(row["epoch"])]
    rows.append({c: row.get(c, "") for c in CSV_COLS})
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def flat_row(summary, epoch, val_time, scale_gt, scale_kd):
    row = {"epoch": epoch, "n_windows": summary["n_windows"], "n_turn": summary["n_turn"],
           "val_time_s": f"{val_time:.1f}", "scale_gt": f"{scale_gt:.6g}", "scale_kd": f"{scale_kd:.6g}"}
    for m in LOSS + ACC + TURN:
        if m in summary:
            s = summary[m]
            fmt = "{:.6g}" if m.startswith("loss") else "{:.2f}"
            row[m], row[f"{m}_std"], row[f"{m}_ci95"] = (fmt.format(s[k]) for k in ("mean", "std", "ci95"))
    return row
