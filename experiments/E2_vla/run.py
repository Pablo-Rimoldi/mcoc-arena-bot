"""Train the GRU head on cached features.
python run.py --enc dinov2s --grid 2 [--cls] [--motion] --seeds 42 43 44
Results appended to results.jsonl (val macro-F1 for every run; test is stored too but only
quoted in the report for final candidates)."""
import argparse, json, os, sys, random
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, ROOT)
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
from config.settings import config
from src.ml.data import WindowDataset, chrono_split, list_frames
from src.ml.evaluate import predict_free_running, metrics, full_report
from src.ml.model import ActionPredictor
torch.set_num_threads(3)

def build(enc, grid, cls, motion):
    import glob
    d = torch.load(os.path.join(HERE, 'cache', enc + '.pt'))
    allp = sorted(glob.glob(os.path.join(config.DATA_DIR, '*.png')))   # extraction order
    pos = {os.path.normcase(p): i for i, p in enumerate(allp)}
    keep = [pos[os.path.normcase(os.path.join(config.DATA_DIR, os.path.basename(p)))] for p in list_frames()[0]]
    d = {k: (v[keep] if v is not None else None) for k, v in d.items()}
    g = d['grid'].float()
    if grid != 4: g = F.adaptive_avg_pool2d(g, grid)
    x = g.flatten(1)
    if cls and d['cls'] is not None: x = torch.cat([x, d['cls'].float()], 1)
    return x

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--enc', required=True); ap.add_argument('--grid', type=int, default=2)
    ap.add_argument('--cls', action='store_true'); ap.add_argument('--motion', action='store_true')
    ap.add_argument('--seeds', type=int, nargs='+', default=[config.SEED])
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    paths, labels = list_frames(); n = len(paths); T = config.SEQUENCE_LENGTH
    tr, va, te = chrono_split(n, config.TRAIN_FRAC, config.VAL_FRAC)
    x = build(a.enc, a.grid, a.cls, a.motion)
    if a.motion:   # difference with previous frame of the stream (first frame: zeros)
        d = torch.zeros_like(x); d[1:] = x[1:] - x[:-1]; x = torch.cat([x, d], 1)
    mu, sd = x[tr[0]:tr[1]].mean(0), x[tr[0]:tr[1]].std(0) + 1e-5   # train-only standardisation
    x = (x - mu) / sd
    dim = x.shape[1]
    y_val = np.array(labels[va[0]+T-1:va[1]]); y_test = np.array(labels[te[0]+T-1:te[1]])
    cnt = np.bincount(labels[tr[0]:tr[1]], minlength=5).astype(float)
    w = torch.tensor((cnt.sum() / (5 * np.maximum(cnt, 1))) ** .5, dtype=torch.float)
    name = f"{a.enc}_g{a.grid}{'_cls' if a.cls else ''}{'_motion' if a.motion else ''}{a.tag}"
    for seed in a.seeds:
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        dl = DataLoader(WindowDataset(x, labels, *tr, T), batch_size=config.BATCH_SIZE, shuffle=True)
        model = ActionPredictor(backbone_dim=dim)
        crit = nn.CrossEntropyLoss(weight=w)
        opt = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=.5, patience=3)
        best, bad, state = -1, 0, None
        for ep in range(config.NUM_EPOCHS):
            model.train()
            for xb, _, yb in dl:
                loss = crit(model(xb), yb); opt.zero_grad(); loss.backward(); opt.step()
            m = metrics(y_val, predict_free_running(model, x, va[0], va[1], T, 'cpu'))
            sched.step(-m['macro_f1'])
            if m['macro_f1'] > best:
                best, bad, bm = m['macro_f1'], 0, m
                state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= config.PATIENCE: break
        model.load_state_dict(state)
        rep = full_report(y_test, predict_free_running(model, x, te[0], te[1], T, 'cpu'))
        f1s = [rep['report'][k]['f1-score'] for k in config.ACTION_NAMES.values()]
        rec = dict(name=name, seed=seed, dim=dim, val_f1=best, val_acc=bm['accuracy'],
                   test_acc=rep['accuracy'], test_f1=rep['macro_f1'], test_class_f1=f1s)
        print(json.dumps(rec), flush=True)
        with open(os.path.join(HERE, 'results.jsonl'), 'a') as f: f.write(json.dumps(rec) + '\n')

if __name__ == '__main__': main()
