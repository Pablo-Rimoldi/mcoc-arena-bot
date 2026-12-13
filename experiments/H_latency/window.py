"""Window length (frames fed to the GRU) with DINOv2-only features, same four rolling splits.

T=10 is already in rolling.jsonl (config dino_only). Here: T=5 and T=15, 2 seeds each.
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
full = torch.load(os.path.join(config.CACHE_DIR, 'enc_18aeef0f3b57.pt')).float()[:, :1920]
N = len(labels)
SPLITS = [(0.5, 0.6, 0.7), (0.6, 0.7, 0.8), (0.7, 0.8, 0.9), (0.8, 0.9, 1.0)]
out = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'window.jsonl'), 'a')
x0 = add_motion(full)
for T in (5, 15):
    for si, (a, b, c) in enumerate(SPLITS):
        tr, va, te = (0, int(a * N)), (int(a * N), int(b * N)), (int(b * N), int(c * N))
        y_test = np.array(labels[te[0] + T - 1:te[1]])
        mu, sd = x0[tr[0]:tr[1]].mean(0), x0[tr[0]:tr[1]].std(0) + 1e-5
        x = (x0 - mu) / sd
        w = T_.class_weights(labels[tr[0]:tr[1]])
        logits = 0
        for s in (42, 43):
            m = T_.train_member(s, x, labels, tr, va, T, 40, w)
            logits = logits + T_.window_logits(m, x, *te, T)
        e = metrics(y_test, logits.argmax(1).numpy())
        rec = dict(T=T, split=si, ens_acc=e['accuracy'], ens_f1=e['macro_f1'])
        print('WIN', json.dumps(rec), flush=True); out.write(json.dumps(rec) + '\n'); out.flush()
