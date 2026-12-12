"""Strategy C: temporal architectures + training recipe on cached MobileNetV2 features.
Usage: python experiments/C_recipe/run_c.py [stage]   (stage: 1 arch, 2 recipe, 3 final; default all)
Selection by val macro-F1 only; test reported for finals. Frames-only, free-running (no prev actions)."""
import copy, json, os, sys, time, random
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from config.settings import config
from src.ml.data import chrono_split, list_frames
from src.ml.evaluate import metrics
torch.set_num_threads(1)
C = config.NUM_CLASSES
OUT = os.path.join(ROOT, 'experiments', 'C_recipe')

paths, labels = list_frames()
feats = torch.load(os.path.join(config.CACHE_DIR, 'features_60aeb408fa1b.pt'))
L = torch.tensor(labels)
tr, va, te = chrono_split(len(paths), config.TRAIN_FRAC, config.VAL_FRAC)
PCA = int(os.environ.get('PCA', '128'))   # CPU is contended: compress frozen features (fit on TRAIN frames only)
if PCA:
    mu = feats[tr[0]:tr[1]].mean(0)
    _, _, V = torch.pca_lowrank(feats[tr[0]:tr[1]] - mu, q=PCA, center=False, niter=3)
    feats = (feats - mu) @ V
    feats = feats / feats[tr[0]:tr[1]].std()
    config.BACKBONE_DIM = PCA
MINT = 10  # all splits predict the same target frames (ends from start+9) for any T


def windows(split, T):
    s, e = split
    ends = torch.arange(s + MINT - 1, e)
    return (ends[:, None] + torch.arange(-T + 1, 1)[None]).clamp(min=0), ends


class Net(nn.Module):
    def __init__(s, arch='gru', T=10, fd=256, h=128, drop=0.3, indrop=0.3, aux=False, layers=2):
        super().__init__()
        s.arch = arch
        s.proj = nn.Sequential(nn.Dropout(indrop), nn.Linear(feats.shape[1], fd), nn.ReLU(), nn.Dropout(drop))
        nout = C * (3 if aux else 1)
        if arch == 'gru':
            s.rnn = nn.GRU(fd, h, num_layers=layers, batch_first=True, dropout=drop if layers > 1 else 0)
            d = h
        elif arch == 'tcn':
            cl = []
            for i in range(layers):
                cl += [nn.Conv1d(fd if i == 0 else h, h, 3, dilation=1 + i), nn.ReLU(), nn.Dropout(drop)]
            s.convs = nn.ModuleList([m for m in cl if isinstance(m, nn.Conv1d)])
            s.cdrop = nn.Dropout(drop); d = h
            s.layers = layers
        elif arch == 'tf':
            s.inp = nn.Linear(fd, h)
            s.pos = nn.Parameter(torch.zeros(1, T, h))
            lay = nn.TransformerEncoderLayer(h, 4, h * 2, drop, batch_first=True, norm_first=True)
            s.enc = nn.TransformerEncoder(lay, layers)
            s.register_buffer('mask', torch.triu(torch.ones(T, T, dtype=torch.bool), 1))
            d = h
        elif arch == 'attn':   # attention pooling over time, query = last frame
            s.inp = nn.Linear(fd, h)
            s.att = nn.Linear(h, 1)
            s.lastw = nn.Parameter(torch.tensor(1.0))
            d = h
        s.head = nn.Sequential(nn.Linear(d, h // 2), nn.ReLU(), nn.Dropout(drop), nn.Linear(h // 2, nout))

    def forward(s, x):
        x = s.proj(x)
        if s.arch == 'gru':
            z = s.rnn(x)[0][:, -1]
        elif s.arch == 'tcn':
            z = x.transpose(1, 2)
            for i, cv in enumerate(s.convs):
                dl = 1 + i
                z = F.relu(cv(F.pad(z, (2 * dl, 0)))); z = s.cdrop(z)
            z = z[:, :, -1]
        elif s.arch == 'tf':
            z = s.enc(s.inp(x) + s.pos[:, :x.shape[1]], mask=s.mask[:x.shape[1], :x.shape[1]])[:, -1]
        elif s.arch == 'attn':
            hh = torch.tanh(s.inp(x))
            sc = s.att(hh).squeeze(-1)
            sc = sc + torch.linspace(-1, 0, x.shape[1]) * 0 
            sc[:, -1] = sc[:, -1] + s.lastw
            z = (torch.softmax(sc, 1).unsqueeze(-1) * hh).sum(1)
        return s.head(z)


class EMA:
    def __init__(s, m, d):
        s.m = copy.deepcopy(m).eval(); s.d = d
    @torch.no_grad()
    def update(s, m):
        for a, b in zip(s.m.parameters(), m.parameters()):
            a.mul_(s.d).add_(b.detach(), alpha=1 - s.d)


def cw(power=0.5):
    c = np.bincount(labels[tr[0]:tr[1]], minlength=C).astype(float)
    return torch.tensor((c.sum() / (C * np.maximum(c, 1))) ** power, dtype=torch.float)


@torch.no_grad()
def logits_of(m, idx):
    m.eval()
    return torch.cat([m(feats[idx[i:i + 512]])[:, :C] for i in range(0, len(idx), 512)])


def run(cfg, seed, epochs=15, patience=4):
    c = dict(arch='gru', T=10, fd=128, h=64, drop=0.3, indrop=0.3, layers=2, wd=1e-2, lr=2e-3, ls=0.0, focal=0.0,
             mix=0.0, noise=0.0, soft=0.0, aux=0.0, ema=0.0, bal=False, la=0.0, cwp=0.5, bs=128)
    c.update(cfg)
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    T = c['T']
    wtr, etr = windows(tr, T); wva, eva = windows(va, T); wte, ete = windows(te, T)
    m = Net(c['arch'], T, c['fd'], c['h'], c['drop'], c['indrop'], c['aux'] > 0, c['layers'])
    opt = torch.optim.AdamW(m.parameters(), lr=c['lr'], weight_decay=c['wd'])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    ema = EMA(m, c['ema']) if c['ema'] > 0 else None
    w = cw(c['cwp'])
    prior = torch.bincount(L[tr[0]:tr[1]], minlength=C).float(); prior /= prior.sum()
    yva = L[eva].numpy()
    # sampler
    if c['bal']:
        lw = (1 / prior[L[etr]]) ** 0.5; lw /= lw.sum()
    best, bad, bst = -1, 0, None
    n = len(wtr)
    for ep in range(epochs):
        m.train()
        perm = torch.multinomial(lw, n, replacement=True) if c['bal'] else torch.randperm(n)
        for i in range(0, n, c['bs']):
            b = perm[i:i + c['bs']]
            x = feats[wtr[b]]; e = etr[b]
            y = F.one_hot(L[e], C).float()
            if c['soft'] > 0:
                yp = F.one_hot(L[(e - 1).clamp(min=0)], C).float(); yn = F.one_hot(L[(e + 1).clamp(max=len(L) - 1)], C).float()
                y = (1 - 2 * c['soft']) * y + c['soft'] * (yp + yn)
            if c['ls'] > 0:
                y = y * (1 - c['ls']) + c['ls'] / C
            if c['noise'] > 0:
                x = x + c['noise'] * x.std() * torch.randn_like(x)
            if c['mix'] > 0:
                lam = torch.distributions.Beta(c['mix'], c['mix']).sample((len(b),))
                p2 = torch.randperm(len(b))
                x = lam[:, None, None] * x + (1 - lam[:, None, None]) * x[p2]
                y = lam[:, None] * y + (1 - lam[:, None]) * y[p2]
            o = m(x)
            def sce(lg, yy):
                lp = F.log_softmax(lg, 1)
                l = -(yy * lp * w).sum(1)
                if c['focal'] > 0:
                    l = l * ((1 - (yy * lp.exp()).sum(1)) ** c['focal'])
                return l.mean()
            loss = sce(o[:, :C], y)
            if c['aux'] > 0:
                for k, sh in ((1, -1), (2, 1)):
                    ya = F.one_hot(L[(e + sh).clamp(0, len(L) - 1)], C).float()
                    loss = loss + c['aux'] * sce(o[:, k * C:(k + 1) * C], ya)
            opt.zero_grad(); loss.backward(); opt.step()
            if ema: ema.update(m)
        ev = ema.m if ema else m
        lg = logits_of(ev, wva)
        if c['la'] > 0: lg = lg - c['la'] * prior.log()
        f1 = metrics(yva, lg.argmax(1).numpy())['macro_f1']
        sched.step(-f1)
        if f1 > best:
            best, bad = f1, 0
            bst = copy.deepcopy(ev.state_dict())
        else:
            bad += 1
            if bad >= patience: break
    ev = copy.deepcopy(ema.m if ema else m); ev.load_state_dict(bst)
    lv, lt = logits_of(ev, wva), logits_of(ev, wte)
    return dict(val=best, lv=lv, lt=lt, la=c['la'], ep=ep + 1)


def score(lv, lt, la=0.0):
    prior = torch.bincount(L[tr[0]:tr[1]], minlength=C).float(); prior /= prior.sum()
    if la: lv, lt = lv - la * prior.log(), lt - la * prior.log()
    yv = L[torch.arange(va[0] + MINT - 1, va[1])].numpy(); yt = L[torch.arange(te[0] + MINT - 1, te[1])].numpy()
    return metrics(yv, lv.argmax(1).numpy()), metrics(yt, lt.argmax(1).numpy())


LOG = open(os.path.join(OUT, 'log_%s.txt' % (sys.argv[1] if len(sys.argv) > 1 else 'all')), 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.write(s + '\n'); LOG.flush()


def sweep(name, cfgs, seeds=(0,)):
    res = []
    for k, cfg in cfgs.items():
        t = time.time(); vs = []
        for sd in seeds:
            r = run(cfg, sd); vs.append(r['val'])
        res.append((np.mean(vs), k, cfg))
        P(f"[{name}] {k:28s} val F1 {np.mean(vs):.3f} (best-epoch val, seeds={len(seeds)}) {time.time()-t:.0f}s ep={r['ep']}")
    res.sort(key=lambda t: -t[0])
    return res


def final(name, cfg, seeds=(0, 1, 2)):
    rs = [run(cfg, s) for s in seeds]
    vf, ta, tf = [], [], []
    for r in rs:
        v, t = score(r['lv'], r['lt'], r['la']); vf.append(v['macro_f1']); ta.append(t['accuracy']); tf.append(t['macro_f1'])
    ens_v, ens_t = score(sum(F.softmax(r['lv'], 1) for r in rs).log(), sum(F.softmax(r['lt'], 1) for r in rs).log(), rs[0]['la'])
    P(f"FINAL {name:24s} val F1 {np.mean(vf):.3f}Â±{np.std(vf):.3f} | test acc {np.mean(ta):.3f}Â±{np.std(ta):.3f} "
      f"F1 {np.mean(tf):.3f}Â±{np.std(tf):.3f} || ENS{len(seeds)} val F1 {ens_v['macro_f1']:.3f} test acc {ens_t['accuracy']:.3f} F1 {ens_t['macro_f1']:.3f}")
    return rs


if __name__ == '__main__':
    stage = sys.argv[1] if len(sys.argv) > 1 else 'all'
    base = {}
    if stage in ('1', 'all'):
        a = {'gru_T10': {}, 'gru_T4': dict(T=4), 'gru_T16': dict(T=16), 'tcn_T10': dict(arch='tcn', layers=2),
             'tf_T10': dict(arch='tf', layers=1), 'attn_T10': dict(arch='attn')}
        r1 = sweep('arch', a)
        json.dump([(v, k, c) for v, k, c in r1], open(os.path.join(OUT, 'stage1.json'), 'w'))
    if stage in ('2', 'all'):
        base = {}; P('stage2 base default GRU')
        rc = {'ls0.1': dict(ls=0.1), 'focal2': dict(focal=2.0), 'mix0.4': dict(mix=0.4), 'noise1.0': dict(noise=1.0),
              'soft0.2': dict(soft=0.2), 'aux0.5': dict(aux=0.5), 'ema0.99': dict(ema=0.99), 'la0.5': dict(la=0.5)}
        r2 = sweep('recipe', {k: {**base, **v} for k, v in rc.items()})
        json.dump([(v, k, c) for v, k, c in r2], open(os.path.join(OUT, 'stage2.json'), 'w'))
    if stage in ('3', 'all'):
        r1 = json.load(open(os.path.join(OUT, 'stage1.json'))); r2 = json.load(open(os.path.join(OUT, 'stage2.json')))
        base = r1[0][2]
        P('baseline-like GRU T10 (stage1 best may differ)')
        final('gru_T10_default', {})
        final('best_arch', base)
        # greedy combine top recipe items that beat base val
        b0 = r1[0][0]
        good = [(v, k, c) for v, k, c in r2 if v > b0][:4]
        combo = dict(base)
        for v, k, c in good:
            combo.update({kk: vv for kk, vv in c.items() if base.get(kk) != vv})
        P('combo of', [k for _, k, _ in good], combo)
        final('combo', combo)
        for v, k, c in r2[:2]:
            final('single_' + k, c)

