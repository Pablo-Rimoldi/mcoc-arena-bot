"""Experiment B: exploit action history without exposure bias. Free-running eval only.
Usage: python experiments/B_history/run_B.py [quick]
"""
import copy, json, os, sys, time
import numpy as np, torch, torch.nn as nn
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, ROOT)
torch.set_num_threads(2)
from config.settings import config
from src.ml.data import list_frames, chrono_split, window_indices
from src.ml.features import extract_features, _cache_key
from src.ml.model import ActionPredictor, corrupt_actions
from src.ml.evaluate import predict_free_running, metrics, full_report

C, S, T = config.NUM_CLASSES, config.START_TOKEN_IDX, config.SEQUENCE_LENGTH
paths, labels = list_frames()
feats = extract_features(paths, config.IMAGE_SIZE, 'cpu', config.CACHE_DIR)
N = len(paths)
tr, va, te = chrono_split(N, config.TRAIN_FRAC, config.VAL_FRAC)
L = torch.tensor(labels)
y_va = np.array(labels[va[0]+T-1:va[1]]); y_te = np.array(labels[te[0]+T-1:te[1]])
EPOCHS = 12 if 'quick' in sys.argv else 30
# CPU is heavily shared: compress the frozen 5120-d features once (PCA fitted on TRAIN frames only)
_X = feats[tr[0]:tr[1]]; _mu = _X.mean(0)
_U, _S, _V = torch.pca_lowrank(_X - _mu, q=512, center=False, niter=3)
feats = ((feats - _mu) @ _V); feats = feats / feats[tr[0]:tr[1]].std()
PCA_DIM = 512
cw = torch.tensor((np.bincount(labels[tr[0]:tr[1]], minlength=C).sum() /
     (C*np.maximum(np.bincount(labels[tr[0]:tr[1]], minlength=C), 1)))**0.5, dtype=torch.float)

def prev_from(stream_pred, idx, start):
    """stream_pred: (N,) tensor of actions (S where unknown). prev action of frame f = stream_pred[f-1]."""
    p = idx - 1
    out = stream_pred[p.clamp(min=0)]
    return torch.where(p < start, torch.full_like(out, S), out)

@torch.no_grad()
def rollout(model, start, end):
    """Free-running predictions over stream, returned as (N,) tensor with S for unpredicted frames."""
    out = torch.full((N,), S, dtype=torch.long)
    if not model.use_prev_actions:
        idx = window_indices(start, end, T)
        pr = predict_free_running(model, feats, start, end, T, 'cpu')
        out[idx[:, -1]] = torch.tensor(pr); return out
    model.eval()
    idx = window_indices(start, end, T)
    for row in idx:
        prev = out[(row - 1).clamp(min=0)]
        prev = torch.where(row - 1 < start, torch.full_like(prev, S), prev)
        out[row[-1]] = int(model(feats[row][None], prev[None]).argmax(1))
    return out

def train(mode, seed, p_drop=0.5, ramp=12, rounds=3, noise=0.0):
    """mode: frames | true (true history + dropout) | ss (scheduled sampling, per-epoch rollout) | dagger"""
    torch.manual_seed(seed); np.random.seed(seed)
    use_prev = mode != 'frames'
    model = ActionPredictor(backbone_dim=PCA_DIM, use_prev_actions=use_prev)
    opt = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    crit = nn.CrossEntropyLoss(weight=cw)
    idx = window_indices(*tr, T); y = L[idx[:, -1]]; x = feats[idx]
    true_prev = prev_from(L, idx, tr[0])
    pool = []   # dagger: list of predicted-history streams
    best, best_state, curve = -1, None, []
    n_ep = EPOCHS * (rounds if mode == 'dagger' else 1)
    for ep in range(n_ep):
        q = 0.0
        if mode == 'ss':
            q = min(1.0, ep / ramp)                      # prob. to use own prediction
            own = rollout(model, *tr)
        if mode == 'dagger' and ep % EPOCHS == 0 and ep > 0:
            pool.append(rollout(model, *tr))              # new round: add rollout of current model
            q = 1.0
        model.train()
        perm = torch.randperm(len(idx))
        for i in range(0, len(idx), config.BATCH_SIZE):
            b = perm[i:i+config.BATCH_SIZE]
            if use_prev:
                prev = true_prev[b]
                if mode == 'ss':
                    # per-window choice of history source (own rollout vs truth)
                    pw = prev_from(own, idx[b], tr[0])
                    use_own = (torch.rand(len(b), 1) < q)
                    prev = torch.where(use_own, pw, prev)
                elif mode == 'dagger' and pool:
                    k = torch.randint(0, len(pool) + 1, (len(b),))   # 0 -> truth
                    prev = true_prev[b].clone()
                    for j, s in enumerate(pool):
                        m = (k == j + 1)[:, None]
                        prev = torch.where(m, prev_from(s, idx[b], tr[0]), prev)
                prev = corrupt_actions(prev, p_drop, C, S)
                loss = crit(model(x[b], prev), y[b])
            else:
                loss = crit(model(x[b]), y[b])
            opt.zero_grad(); loss.backward(); opt.step()
        pred = predict_free_running(model, feats, *va, T, 'cpu')
        m = metrics(y_va, pred); sched.step(-m['macro_f1']); curve.append(m['macro_f1'])
        # for ss only trust epochs after ramp so selection is on the final distribution
        ok = (mode != 'ss' or ep >= ramp) and (mode != 'dagger' or ep >= EPOCHS)
        if ok and m['macro_f1'] > best:
            best, best_state = m['macro_f1'], copy.deepcopy(model.state_dict())
    if best_state is None: best_state = model.state_dict()
    model.load_state_dict(best_state); model.eval()
    return model, best

def evaluate(model):
    rep = full_report(y_te, predict_free_running(model, feats, *te, T, 'cpu'))
    f1 = [round(rep['report'][n]['f1-score'], 2) for n in config.ACTION_NAMES.values()]
    return rep['accuracy'], rep['macro_f1'], f1

# ---------------- HMM / causal forward filtering on frames-only model ----------------
def probs_stream(model, start, end):
    idx = window_indices(start, end, T)
    with torch.no_grad():
        return torch.cat([torch.softmax(model(feats[idx[i:i+256]]), 1) for i in range(0, len(idx), 256)]).numpy()

def hmm_filter(P, A, prior, lam):
    a = prior.copy(); out = []
    for p in P:
        a = (a @ A) * (p / prior) ** lam
        a /= a.sum(); out.append(a.argmax())
    return np.array(out)

def hmm_variants(model):
    lab = np.array(labels[tr[0]:tr[1]])
    prior = np.bincount(lab, minlength=C) / len(lab)
    cnt = np.ones((C, C)) * 1.0
    for a, b in zip(lab[:-1], lab[1:]): cnt[a, b] += 1
    A = cnt / cnt.sum(1, keepdims=True)
    # "tap-realistic" transition: keep the combo structure but remove human holding persistence
    cnt2 = cnt.copy(); np.fill_diagonal(cnt2, 1.0); A_nohold = cnt2 / cnt2.sum(1, keepdims=True)
    Pv, Pt = probs_stream(model, *va), probs_stream(model, *te)
    res = {}
    for name, M in [('hmm_train_A', A), ('hmm_nohold_A', A_nohold)]:
        bestv = (-1, None)
        for lam in [0.25, 0.5, 1, 1.5, 2, 3]:
            f = metrics(y_va, hmm_filter(Pv, M, prior, lam))['macro_f1']
            if f > bestv[0]: bestv = (f, lam)
        pt = hmm_filter(Pt, M, prior, bestv[1]); m = metrics(y_te, pt)
        res[name] = (bestv[0], m['accuracy'], m['macro_f1'], bestv[1])
    return res

if __name__ == '__main__':
    print('cache key', _cache_key(paths, config.IMAGE_SIZE), flush=True)
    results = {}
    def run(name, seeds=(config.SEED,), **kw):
        vs, accs, f1s, pcs = [], [], [], []
        for s in seeds:
            t0 = time.time(); model, v = train(seed=s, **kw); a, f, pc = evaluate(model)
            vs.append(v); accs.append(a); f1s.append(f); pcs.append(pc)
            print(f'{name} seed{s}: val {v:.3f} test acc {a:.3f} F1 {f:.3f} perclass {pc} ({time.time()-t0:.0f}s)', flush=True)
        results[name] = dict(val=vs, acc=accs, f1=f1s, perclass=pcs)
        return model
    base = run('frames_only', mode='frames')
    for name, r in hmm_variants(base).items():
        print(name, 'val %.3f test acc %.3f F1 %.3f lam %s' % r, flush=True); results[name] = r
    run('true_hist_drop0.5', mode='true', p_drop=0.5)
    run('true_hist_drop0.9', mode='true', p_drop=0.9)
    run('sched_sampling_drop0.3', mode='ss', p_drop=0.3)
    run('sched_sampling_drop0.0', mode='ss', p_drop=0.0)
    run('dagger3_drop0.3', mode='dagger', p_drop=0.3)
    # best config by val -> 3 seeds
    cand = {k: np.mean(v['val']) for k, v in results.items() if isinstance(v, dict)}
    json.dump(results, open(os.path.join(os.path.dirname(__file__), 'results_B.json'), 'w'), indent=1, default=float)
    print('val ranking', sorted(cand.items(), key=lambda kv: -kv[1]))
