"""Rolling-origin comparison of DINOv2-only vs DINOv2+CLIP (head only, cached features).

Four chronological splits, each with train < val < test and no overlap:
  train 0-50% / val 50-60% / test 60-70%, ... up to train 0-80% / val 80-90% / test 90-100%.
Frames only, free-running, same head and recipe as scripts/train.py. 2 seeds per cell.
"""
import json, os, sys
import numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from config.settings import config
import train as T_
from src.ml.data import list_frames
from src.ml.encoders import add_motion
from src.ml.evaluate import metrics

torch.set_num_threads(int(os.environ.get('MCOC_THREADS', 4)))
paths, labels = list_frames()
full = torch.load(os.path.join(config.CACHE_DIR, 'enc_18aeef0f3b57.pt')).float()
N, T = len(labels), config.SEQUENCE_LENGTH
CONFIGS = {'dino_only': slice(0, 1920), 'dino_clip': slice(0, 5760)}
SPLITS = [(0.5, 0.6, 0.7), (0.6, 0.7, 0.8), (0.7, 0.8, 0.9), (0.8, 0.9, 1.0)]
SEEDS = (42, 43)
out = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rolling.jsonl'), 'a')
ONLY = [int(i) for i in sys.argv[1:]] or range(len(SPLITS))   # e.g. `rolling.py 1 2 3`
for si, (a, b, c) in enumerate(SPLITS):
    if si not in ONLY:
        continue
    tr, va, te = (0, int(a * N)), (int(a * N), int(b * N)), (int(b * N), int(c * N))
    y_test = np.array(labels[te[0] + T - 1:te[1]])
    for name, sl in CONFIGS.items():
        x = add_motion(full[:, sl])
        mu, sd = x[tr[0]:tr[1]].mean(0), x[tr[0]:tr[1]].std(0) + 1e-5
        x = (x - mu) / sd
        w = T_.class_weights(labels[tr[0]:tr[1]])
        logits, singles = 0, []
        for s in SEEDS:
            m = T_.train_member(s, x, labels, tr, va, T, 40, w)
            l = T_.window_logits(m, x, *te, T); logits = logits + l
            r = metrics(y_test, l.argmax(1).numpy()); singles.append((r['accuracy'], r['macro_f1']))
        e = metrics(y_test, logits.argmax(1).numpy())
        rec = dict(split=si, config=name, single_acc=float(np.mean([p[0] for p in singles])),
                   single_f1=float(np.mean([p[1] for p in singles])), ens_acc=e['accuracy'], ens_f1=e['macro_f1'])
        del x
        print('ROLL', json.dumps(rec), flush=True); out.write(json.dumps(rec) + '\n'); out.flush()
