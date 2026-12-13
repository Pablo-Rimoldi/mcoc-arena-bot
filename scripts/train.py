"""Train the action predictor.

    python scripts/train.py            # 5-seed ensemble -> models/best_model.pth

Pipeline: frozen DINOv2-small + CLIP ViT-B/32 features per frame (cached), motion
features (difference with the previous frame), train-only standardisation, GRU head
over windows of 10 frames, seed ensemble, temperature scaling fitted on validation.
Frames only: the model never sees previous actions, so nothing it predicts can be fed
back into it in the game. Validation/test are therefore the same as in the game.
The test split is evaluated once, at the end.
"""
import argparse
import json
import os
import random
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from config.settings import config  # noqa: E402
from src.ml.data import (WindowDataset, ahead_labels, capture_times,  # noqa: E402
                         chrono_split, ensure_dataset, list_frames,
                         window_indices)
from src.ml.encoders import add_motion, extract_features  # noqa: E402
from src.ml.evaluate import (calibration_report, coverage_table,  # noqa: E402
                             fit_temperature, full_report, metrics)
from src.ml.model import ActionPredictor  # noqa: E402


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def class_weights(labels):
    counts = np.bincount(labels, minlength=config.NUM_CLASSES).astype(float)
    return torch.tensor((counts.sum() / (config.NUM_CLASSES * np.maximum(counts, 1))) ** 0.5,
                        dtype=torch.float)


@torch.no_grad()
def window_logits(model, x, start, end, seq_len):
    model.eval()
    idx = window_indices(start, end, seq_len)
    return torch.cat([model(x[idx[i:i + 256]]) for i in range(0, len(idx), 256)])


def train_member(seed, x, labels, tr, va, T, epochs, weights, verbose=False):
    set_seed(seed)
    ds = WindowDataset(x, labels, *tr, T)
    ds = Subset(ds, (ds.targets >= 0).nonzero().flatten().tolist())   # -1 = no target
    dl = DataLoader(ds, batch_size=config.BATCH_SIZE, shuffle=True)
    model = ActionPredictor(backbone_dim=x.shape[1])
    crit = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE,
                            weight_decay=config.WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    y_val = np.array(labels[va[0] + T - 1:va[1]])
    keep = y_val >= 0
    best, bad, state = -1.0, 0, None
    for ep in range(1, epochs + 1):
        model.train()
        for xb, _, yb in dl:
            loss = crit(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        f1 = metrics(y_val[keep], window_logits(model, x, *va, T).argmax(1).numpy()[keep])['macro_f1']
        if verbose:
            print(f"    seed {seed} epoch {ep:2d}/{epochs} loss {loss.item():.3f} "
                  f"val F1 {f1:.3f} (best {max(best, f1):.3f})", flush=True)
        sched.step(-f1)
        if f1 > best:
            best, bad = f1, 0
            state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= config.PATIENCE:
                break
    model.load_state_dict(state)
    print(f"  seed {seed}: best val macro-F1 {best:.3f} (stopped at epoch {ep})")
    return model.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=config.N_SEEDS)
    ap.add_argument('--epochs', type=int, default=config.NUM_EPOCHS)
    ap.add_argument('--out', default=os.path.join(config.MODEL_SAVE_DIR, 'best_model.pth'))
    ap.add_argument('--no-cache', action='store_true')
    ap.add_argument('--encoders', default=None,
                    help="comma list from config.ENCODERS to use, e.g. dinov2s (faster inference)")
    ap.add_argument('--ahead', type=float, default=0.0,
                    help="predict the key pressed this many seconds after the window "
                         "(latency compensation)")
    ap.add_argument('--verbose', '-v', action='store_true', help='print every epoch')
    args = ap.parse_args()

    torch.set_num_threads(int(os.environ.get('MCOC_THREADS', os.cpu_count() or 4)))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    os.makedirs(config.RESULTS_DIR, exist_ok=True)

    ensure_dataset()
    paths, labels = list_frames()
    print(f"{len(paths)} frames | class counts: "
          f"{np.bincount(labels, minlength=config.NUM_CLASSES).tolist()}")
    x = extract_features(paths, device, use_cache=not args.no_cache)
    if args.encoders:
        from src.ml.encoders import _SPECS
        names, full = args.encoders.split(','), list(config.ENCODERS)
        per = config.POOL_GRID ** 2 + 1
        cols, off = [], 0
        for n in full:                       # slice the cached features of the chosen encoders
            width = _SPECS[n][3] * per
            if n in names:
                cols.append(x[:, off:off + width])
            off += width
        x = torch.cat(cols, 1)
        cls = type(config)
        cls.ENCODERS = tuple(n for n in full if n in names)
        cls.BACKBONE_DIM = sum(_SPECS[n][3] for n in cls.ENCODERS) * per * (2 if config.USE_MOTION else 1)
        print(f"encoders {cls.ENCODERS} -> {x.shape[1]} features per frame")
    if config.USE_MOTION:
        x = add_motion(x)
    tr, va, te = chrono_split(len(paths), config.TRAIN_FRAC, config.VAL_FRAC)
    if args.ahead:
        labels = ahead_labels(labels, capture_times(paths), args.ahead, (tr, va, te))
        print(f"predicting {args.ahead}s ahead: {(labels >= 0).sum()} frames have a target")
    labels = np.asarray(labels)
    mu, sd = x[tr[0]:tr[1]].mean(0), x[tr[0]:tr[1]].std(0) + 1e-5   # train only
    x = (x - mu) / sd
    T = config.SEQUENCE_LENGTH
    y_val = labels[va[0] + T - 1:va[1]]
    y_test = labels[te[0] + T - 1:te[1]]
    kv, kt = y_val >= 0, y_test >= 0
    weights = class_weights(labels[tr[0]:tr[1]][labels[tr[0]:tr[1]] >= 0])
    print(f"feature dim {x.shape[1]} | windows: val {kv.sum()} test {kt.sum()}")

    members, seeds = [], [config.SEED + i for i in range(args.seeds)]
    for s in seeds:
        members.append(train_member(s, x, labels, tr, va, T, args.epochs, weights,
                                    verbose=args.verbose))

    val_l = torch.stack([window_logits(m, x, *va, T) for m in members])
    ens_val = val_l.mean(0)[kv]
    y_val, val_l = y_val[kv], val_l[:, kv]
    temp = fit_temperature(ens_val, torch.tensor(y_val))
    print(f"\nTemperature fitted on val: {temp:.3f}")

    # ---- single evaluation on the test split ---------------------------
    test_l = torch.stack([window_logits(m, x, *te, T) for m in members])
    y_test, test_l = y_test[kt], test_l[:, kt]
    ens_test = test_l.mean(0)
    probs = torch.softmax(ens_test / temp, 1).numpy()
    pred = probs.argmax(1)
    rep = full_report(y_test, pred)
    per_seed = [metrics(y_test, l.argmax(1).numpy()) for l in test_l]
    cal_raw = calibration_report(torch.softmax(ens_test, 1).numpy(), y_test)
    cal_t = calibration_report(probs, y_test)
    cov = coverage_table(probs, y_test)

    print(f"\nTEST ensemble of {len(members)}: acc {rep['accuracy']:.3f} | "
          f"macro-F1 {rep['macro_f1']:.3f}")
    print("  single seeds: " + ", ".join(
        f"{m['accuracy']:.3f}/{m['macro_f1']:.3f}" for m in per_seed))
    for k in config.ACTION_NAMES.values():
        r = rep['report'][k]
        print(f"  {k:15s} P {r['precision']:.2f} R {r['recall']:.2f} "
              f"F1 {r['f1-score']:.2f} (n={int(r['support'])})")
    print(f"  calibration  ECE {cal_raw['ece']:.3f} -> {cal_t['ece']:.3f} | "
          f"NLL {cal_raw['nll']:.3f} -> {cal_t['nll']:.3f}")
    print("  coverage     " + " | ".join(
        f"{c['coverage']:.2f}: acc {c['accuracy']:.3f}" for c in cov))

    ckpt_cfg = config.model_dict()
    torch.save({
        'member_states': [{k: v.half() for k, v in m.state_dict().items()} for m in members],
        'mu': mu, 'sd': sd, 'temperature': temp,
        'config': ckpt_cfg, 'seeds': seeds, 'ahead': args.ahead,
        'test': {'accuracy': rep['accuracy'], 'macro_f1': rep['macro_f1']},
    }, args.out)
    default_out = os.path.join(config.MODEL_SAVE_DIR, 'best_model.pth')
    res_path = (os.path.join(config.RESULTS_DIR, 'results.json') if args.out == default_out
                else os.path.splitext(args.out)[0] + '_results.json')
    with open(res_path, 'w') as f:
        json.dump({'test': rep, 'single_seeds': per_seed, 'temperature': temp,
                   'calibration_raw': cal_raw, 'calibration_temperature': cal_t,
                   'coverage': cov, 'val_macro_f1_single':
                   [metrics(y_val, l.argmax(1).numpy())['macro_f1'] for l in val_l]},
                  f, indent=2)
    print(f"Saved ensemble to {args.out}")


if __name__ == '__main__':
    main()
