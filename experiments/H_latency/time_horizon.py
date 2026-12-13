"""Latency compensation, measured in seconds (capture times: config/frame_times.csv).

For a window ending at time t, the target is the key on the frame recorded at t+delta
(+-0.125 s; windows with no such frame are dropped). Both models are scored against
that SAME future key on the SAME test windows:
  late   = model trained on the key at t (what we ship), its answer applied at t+delta
  ahead  = model trained to predict the key at t+delta
DINOv2-only, 4 rolling-origin splits, 2-seed ensembles.
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))

import train as T_  # noqa: E402
from config.settings import config  # noqa: E402
from src.ml.data import capture_times, list_frames  # noqa: E402
from src.ml.encoders import add_motion  # noqa: E402
from src.ml.evaluate import metrics  # noqa: E402
from src.ml.model import ActionPredictor  # noqa: E402

DELTAS = (0.25, 0.5, 1.0)
TOL = 0.125
SPLITS = [(0.5, 0.6, 0.7), (0.6, 0.7, 0.8), (0.7, 0.8, 0.9), (0.8, 0.9, 1.0)]
SEEDS = (42, 43)
T = config.SEQUENCE_LENGTH


def targets(mt, delta):
    """Index of the frame recorded delta seconds after each frame, -1 if none."""
    out = np.arange(len(mt))
    if delta == 0:
        return out
    for t in range(len(mt)):
        err = np.abs(mt[t + 1:t + 20] - mt[t] - delta)
        out[t] = t + 1 + err.argmin() if len(err) and err.min() <= TOL else -1
    return out


def windows(tgt, rng):
    """(end indices, target indices) of the windows with input and target inside rng."""
    ends = np.arange(rng[0] + T - 1, rng[1])
    j = tgt[ends]
    ok = (j >= 0) & (j < rng[1])
    return ends[ok], j[ok]


@torch.no_grad()
def logits_at(model, x, ends):
    model.eval()
    idx = torch.from_numpy(ends)[:, None] + torch.arange(-T + 1, 1)[None]
    return torch.cat([model(x[idx[i:i + 256]]) for i in range(0, len(idx), 256)])


def fit(seed, x, labels, tr, va, weights):
    T_.set_seed(seed)
    model = ActionPredictor(backbone_dim=x.shape[1])
    crit = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE,
                            weight_decay=config.WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    ends, y = torch.from_numpy(tr[0]), torch.from_numpy(labels[tr[1]])
    offs = torch.arange(-T + 1, 1)[None]
    best, bad, state = -1.0, 0, None
    for _ in range(40):
        model.train()
        for b in torch.randperm(len(ends)).split(config.BATCH_SIZE):
            loss = crit(model(x[ends[b][:, None] + offs]), y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        f1 = metrics(labels[va[1]], logits_at(model, x, va[0]).argmax(1).numpy())['macro_f1']
        sched.step(-f1)
        if f1 > best:
            best, bad = f1, 0
            state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= config.PATIENCE:
                break
    model.load_state_dict(state)
    return model.eval()


def main():
    torch.set_num_threads(int(os.environ.get('MCOC_THREADS', 4)))
    paths, labels = list_frames()
    labels = np.array(labels)
    mt = capture_times(paths)
    full = torch.load(os.path.join(config.CACHE_DIR, 'enc_18aeef0f3b57.pt'))
    base = add_motion(full[:, :1920].float())
    del full
    n = len(labels)
    tgt = {d: targets(mt, d) for d in (0,) + DELTAS}
    out = open(os.path.join(HERE, 'time_horizon.jsonl'), 'w')

    for si, (a, b, c) in enumerate(SPLITS):
        tr, va, te = (0, int(a * n)), (int(a * n), int(b * n)), (int(b * n), int(c * n))
        mu, sd = base[tr[0]:tr[1]].mean(0), base[tr[0]:tr[1]].std(0) + 1e-5
        x = (base - mu) / sd

        def ensemble(delta, ends):
            wtr, wva = windows(tgt[delta], tr), windows(tgt[delta], va)
            w = T_.class_weights(labels[wtr[1]])
            return sum(logits_at(fit(s, x, labels, wtr, wva, w), x, ends) for s in SEEDS)

        every = np.arange(te[0] + T - 1, te[1])
        late_all = ensemble(0, every).argmax(1).numpy()
        for d in DELTAS:
            ends, j = windows(tgt[d], te)
            late = late_all[ends - every[0]]
            ahead = ensemble(d, ends).argmax(1).numpy()
            rec = dict(split=si, delta=d, n=len(ends),
                       same_key=float((labels[ends] == labels[j]).mean()),
                       now=metrics(labels[ends], late),
                       late=metrics(labels[j], late),
                       ahead=metrics(labels[j], ahead))
            for k in ('now', 'late', 'ahead'):
                rec[k] = [round(rec[k]['accuracy'], 4), round(rec[k]['macro_f1'], 4)]
            print(json.dumps(rec), flush=True)
            out.write(json.dumps(rec) + '\n')
            out.flush()


if __name__ == '__main__':
    main()
