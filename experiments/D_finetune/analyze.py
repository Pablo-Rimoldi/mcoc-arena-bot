"""Calibration + decision rules + coverage on saved logits. usage: python analyze.py tag1_s42 tag1_s43 ... (ensemble = mean of probs)"""
import sys, os, json, numpy as np, torch, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, ROOT)
from config.settings import config
from src.ml.data import list_frames, chrono_split
from src.ml.evaluate import metrics
from sklearn.metrics import f1_score
T = config.SEQUENCE_LENGTH
_, labels = list_frames(); n = len(labels)
tr, va, te = chrono_split(n, config.TRAIN_FRAC, config.VAL_FRAC)
yv = np.array(labels[va[0]+T-1:va[1]]); yt = np.array(labels[te[0]+T-1:te[1]])
prior = np.bincount(labels[tr[0]:tr[1]], minlength=5) / (tr[1]-tr[0])
def ece(p, y, nb=15):
    c = p.max(1); pr = p.argmax(1); acc = (pr == y); e = 0
    for lo in np.linspace(0, 1, nb+1)[:-1]:
        m = (c > lo) & (c <= lo + 1/nb)
        if m.any(): e += m.mean() * abs(acc[m].mean() - c[m].mean())
    return e
def nll(p, y): return float(-np.log(p[np.arange(len(y)), y] + 1e-9).mean())
def brier(p, y): return float(((p - np.eye(5)[y]) ** 2).sum(1).mean())
def cal(p, y): return {'ece': round(ece(p, y), 4), 'nll': round(nll(p, y), 4), 'brier': round(brier(p, y), 4)}
def f1s(y, pr):
    return f1_score(y, pr, average='macro', labels=list(range(5)), zero_division=0), f1_score(y, pr, average='macro', labels=[0,1,2,3], zero_division=0)
def softmax_T(l, Tm): return F.softmax(torch.tensor(l) / Tm, 1).numpy()
def fit_T(l, y):
    best = (1e9, 1)
    for Tm in np.arange(0.3, 5, 0.05):
        v = nll(softmax_T(l, Tm), y)
        if v < best[0]: best = (v, Tm)
    return best[1]
def fit_vector(l, y, steps=300):  # vector scaling: per-class scale+bias, LBFGS on val NLL (L2 toward identity)
    W = torch.ones(5, requires_grad=True); b = torch.zeros(5, requires_grad=True)
    lt = torch.tensor(l); yy = torch.tensor(y)
    opt = torch.optim.LBFGS([W, b], lr=0.1, max_iter=steps)
    def cl():
        opt.zero_grad(); loss = F.cross_entropy(lt * W + b, yy) + 0.01 * ((W-1)**2).sum() + 0.01 * (b**2).sum(); loss.backward(); return loss
    opt.step(cl); return W.detach().numpy(), b.detach().numpy()
def tune_bias(lp, y, iters=3):  # per-class additive log-bias, coordinate ascent on macro-F1 (val)
    b = np.zeros(5); grid = np.linspace(-2, 2, 41)
    for _ in range(iters):
        for c in range(5):
            sc = []
            for g in grid:
                bb = b.copy(); bb[c] = g; sc.append(f1s(y, (lp + bb).argmax(1))[0])
            b[c] = grid[int(np.argmax(sc))]  # first max
    return b
def main():
    names = sys.argv[1:]
    L = [torch.load(os.path.join(HERE, f'logits_{n_}.pt')) for n_ in names]
    out = {'models': names}
    lv_all = [x['val'].numpy() for x in L]; lt_all = [x['test'].numpy() for x in L]
    # ensemble: average of per-model calibrated?? -> average log-probs (logit mean) so single T applies
    lv = np.mean([np.log(softmax_T(l, 1) + 1e-9) for l in lv_all], 0); lt = np.mean([np.log(softmax_T(l, 1) + 1e-9) for l in lt_all], 0)
    pv, pt = softmax_T(lv, 1), softmax_T(lt, 1)
    out['raw'] = {'val': cal(pv, yv), 'test': cal(pt, yt)}
    Tm = fit_T(lv, yv); out['T'] = float(Tm)
    pvT, ptT = softmax_T(lv, Tm), softmax_T(lt, Tm)
    out['temp'] = {'val': cal(pvT, yv), 'test': cal(ptT, yt)}
    W, b = fit_vector(lv, yv); pvV, ptV = softmax_T(lv * W + b, 1), softmax_T(lt * W + b, 1)
    out['vector'] = {'val': cal(pvV, yv), 'test': cal(ptV, yt)}
    # decisions (on T-scaled log probs)
    lpv, lpt = np.log(pvT + 1e-9), np.log(ptT + 1e-9); lpri = np.log(prior)
    dec = {}
    def rec(name, fv, ft):
        a = metrics(yv, fv); f = f1s(yv, fv); a2 = metrics(yt, ft); f2 = f1s(yt, ft)
        dec[name] = {'val_acc': round(a['accuracy'], 3), 'val_f1': round(f[0], 3), 'test_acc': round(a2['accuracy'], 3), 'test_f1': round(f2[0], 3), 'test_f1_4cls': round(f2[1], 3)}
    rec('argmax', lpv.argmax(1), lpt.argmax(1))
    bt, bs = 0, -1
    for tau in np.arange(0, 1.51, 0.1):
        s = f1s(yv, (lpv - tau * lpri).argmax(1))[0]
        if s > bs: bs, bt = s, tau
    rec(f'logit_adjust(tau={bt:.1f})', (lpv - bt * lpri).argmax(1), (lpt - bt * lpri).argmax(1))
    bias = tune_bias(lpv, yv)
    rec('per_class_bias(val-tuned)', (lpv + bias).argmax(1), (lpt + bias).argmax(1))
    out['decisions'] = dec; out['bias'] = bias.tolist(); out['tau'] = float(bt)
    # coverage / abstention with argmax decision on T-scaled probs
    cov = []
    cv, ct = pvT.max(1), ptT.max(1)
    for q in [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3]:
        tau = np.quantile(cv, 1 - q) if q < 1 else -1  # threshold fixed on val for coverage q
        m = ct >= tau
        if m.sum() < 5: continue
        pr = ptT.argmax(1)[m]
        cov.append({'val_coverage': q, 'tau': round(float(tau), 3), 'test_coverage': round(float(m.mean()), 3),
                    'test_acc': round(float((pr == yt[m]).mean()), 3), 'test_f1': round(float(f1s(yt[m], pr)[0]), 3),
                    'test_f1_4cls': round(float(f1s(yt[m], pr)[1]), 3)})
    out['coverage'] = cov
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(HERE, 'analysis_' + '+'.join(names)[:60] + '.json'), 'w'), indent=1)
main()
