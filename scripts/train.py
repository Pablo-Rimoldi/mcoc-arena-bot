"""Train the action predictor.

    python scripts/train.py                       # frames only (default)
    python scripts/train.py --prev-actions        # + previous-action input,
                                                  #   with action dropout
Validation/test are always "free-running" (the model never sees ground-truth
previous actions), so the numbers match what happens in the game.
"""
import argparse
import json
import os
import random
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from config.settings import config  # noqa: E402
from src.ml.data import (WindowDataset, chrono_split, ensure_dataset,  # noqa: E402
                         list_frames)
from src.ml.evaluate import full_report, metrics, predict_free_running  # noqa: E402
from src.ml.features import extract_features  # noqa: E402
from src.ml.model import ActionPredictor, corrupt_actions  # noqa: E402


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def class_weights(labels, device):
    counts = np.bincount(labels, minlength=config.NUM_CLASSES).astype(float)
    w = (counts.sum() / (config.NUM_CLASSES * np.maximum(counts, 1))) ** 0.5
    return torch.tensor(w, dtype=torch.float, device=device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prev-actions', action='store_true',
                    default=config.USE_PREV_ACTIONS)
    ap.add_argument('--action-dropout', type=float, default=config.ACTION_DROPOUT)
    ap.add_argument('--epochs', type=int, default=config.NUM_EPOCHS)
    ap.add_argument('--out', default=os.path.join(config.MODEL_SAVE_DIR, 'best_model.pth'))
    ap.add_argument('--no-cache', action='store_true')
    args = ap.parse_args()

    set_seed(config.SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device} | prev-actions: {args.prev_actions}")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    os.makedirs(config.RESULTS_DIR, exist_ok=True)

    ensure_dataset()
    paths, labels = list_frames()
    print(f"{len(paths)} frames | class counts: "
          f"{np.bincount(labels, minlength=config.NUM_CLASSES).tolist()}")
    feats = extract_features(paths, config.IMAGE_SIZE, device,
                             config.CACHE_DIR, use_cache=not args.no_cache)

    (tr, va, te) = chrono_split(len(paths), config.TRAIN_FRAC, config.VAL_FRAC)
    T = config.SEQUENCE_LENGTH
    train_ds = WindowDataset(feats, labels, *tr, T)
    train_dl = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True)
    print(f"windows: train {len(train_ds)} | val {va[1]-va[0]-T+1} | test {te[1]-te[0]-T+1}")

    model = ActionPredictor(use_prev_actions=args.prev_actions).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights(labels[tr[0]:tr[1]], device))
    opt = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE,
                            weight_decay=config.WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)

    ckpt_cfg = config.model_dict()
    ckpt_cfg['USE_PREV_ACTIONS'] = bool(args.prev_actions)
    y_val = np.array(labels[va[0] + T - 1:va[1]])
    best_f1, bad, history = -1.0, 0, []

    for epoch in range(1, args.epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for x, prev, y in train_dl:
            x, prev, y = x.to(device), prev.to(device), y.to(device)
            if args.prev_actions:
                prev = corrupt_actions(prev, args.action_dropout,
                                       config.NUM_CLASSES, config.START_TOKEN_IDX)
            loss = criterion(model(x, prev), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
            n += len(y)
        pred = predict_free_running(model, feats, va[0], va[1], T, device)
        m = metrics(y_val, pred)
        sched.step(-m['macro_f1'])
        history.append({'epoch': epoch, 'train_loss': tot / n, **m})
        print(f"epoch {epoch:02d} loss {tot/n:.4f} | val acc {m['accuracy']:.3f} "
              f"macro-F1 {m['macro_f1']:.3f}")
        if m['macro_f1'] > best_f1:
            best_f1, bad = m['macro_f1'], 0
            torch.save({'model_state_dict': model.state_dict(), 'config': ckpt_cfg,
                        'epoch': epoch, 'val_macro_f1': best_f1}, args.out)
        else:
            bad += 1
            if bad >= config.PATIENCE:
                print("Early stopping.")
                break

    # Final test with the best checkpoint
    model = ActionPredictor.from_checkpoint(
        torch.load(args.out, map_location=device)).to(device)
    y_test = np.array(labels[te[0] + T - 1:te[1]])
    rep = full_report(y_test, predict_free_running(model, feats, te[0], te[1], T, device))
    print(f"\nTEST (free-running): acc {rep['accuracy']:.3f} | macro-F1 {rep['macro_f1']:.3f}")
    for k, v in rep['report'].items():
        if isinstance(v, dict) and k in config.ACTION_NAMES.values():
            print(f"  {k:15s} P {v['precision']:.2f} R {v['recall']:.2f} "
                  f"F1 {v['f1-score']:.2f} (n={int(v['support'])})")
    tag = 'prev_actions' if args.prev_actions else 'frames_only'
    with open(os.path.join(config.RESULTS_DIR, f'results_{tag}.json'), 'w') as f:
        json.dump({'history': history, 'test': rep, 'best_val_macro_f1': best_f1}, f, indent=2)
    print(f"Saved model to {args.out}")


if __name__ == '__main__':
    main()
