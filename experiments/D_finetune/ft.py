"""End-to-end (partial) fine-tuning of a pretrained backbone + GRU head, with calibration.
Trunk (first layers, frozen) outputs are cached (clean + augmented copies of train frames);
the tail of the backbone + head are trained. Frames only, free-running evaluation.
usage: python ft.py --arch mnv2 --res 128 --cut 14 --seeds 42 --tag name
"""
import argparse, json, os, sys, time, random, hashlib
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from PIL import Image
from torchvision import models, transforms
import torchvision.transforms.functional as TF
from config.settings import config
from src.ml.data import list_frames, chrono_split
from src.ml.evaluate import metrics, full_report
torch.set_num_threads(int(os.environ.get("NT", 4)))
T = config.SEQUENCE_LENGTH
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

def build(arch, cut):
    if arch == 'mnv2':
        f = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT).features
        return f[:cut], f[cut:], 1280
    if arch == 'resnet18':
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        l = [m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3, m.layer4]
        return nn.Sequential(*l[:cut]), nn.Sequential(*l[cut:]), 512
    if arch == 'effb0':
        f = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT).features
        return f[:cut], f[cut:], 1280
    raise ValueError(arch)

def aug_img(img, rng, res):
    # img PIL 224; shared params per call
    s = rng.uniform(0.8, 1.0); w = int(224 * s); h = int(224 * s * rng.uniform(0.93, 1.07)); h = min(h, 224)
    x = rng.randint(0, 224 - w); y = rng.randint(0, 224 - h)
    img = TF.resized_crop(img, y, x, h, w, (res, res))
    img = TF.adjust_brightness(img, rng.uniform(0.8, 1.2))
    img = TF.adjust_contrast(img, rng.uniform(0.8, 1.2))
    img = TF.adjust_saturation(img, rng.uniform(0.8, 1.2))
    img = TF.adjust_hue(img, rng.uniform(-0.03, 0.03))
    return img

def make_cache(arch, res, cut, n_aug, ntr):
    paths, labels = list_frames()
    key = hashlib.md5(f"{arch}{res}{cut}{n_aug}{ntr}".encode()).hexdigest()[:8]
    fn = os.path.join(HERE, 'cache', f'{arch}_{res}_{cut}_{n_aug}_{key}.pt')
    if os.path.exists(fn):
        return torch.load(fn), labels
    trunk, _, _ = build(arch, cut); trunk.eval()
    norm = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    imgs = [Image.open(p).convert('RGB') for p in paths]
    def run(make):
        out = []
        with torch.no_grad():
            for i in range(0, len(imgs), 64):
                out.append(trunk(torch.stack([norm(make(j, im)) for j, im in enumerate(imgs[i:i+64], i)])).half())
        return torch.cat(out)
    clean = run(lambda j, im: im.resize((res, res), Image.BILINEAR))
    augs = []
    for a in range(n_aug):
        rngs = {}
        def mk(j, im, a=a):
            b = j // 16
            if b not in rngs:
                rngs[b] = random.Random(1000 * a + b)
            r = random.Random(rngs[b].random() * 1e9) if False else random.Random(hash((a, b, 7)))
            return aug_img(im, r, res)   # shared aug params inside a block of 16 frames
        augs.append(run(mk)[:ntr])
    d = {'clean': clean, 'augs': augs}
    torch.save(d, fn)
    return d, labels

class Net(nn.Module):
    def __init__(self, tail, dim, grid=2, hid=128, drop=0.3, indrop=0.3):
        super().__init__()
        self.tail = tail; self.pool = nn.AdaptiveAvgPool2d(grid)
        self.proj = nn.Sequential(nn.Dropout(indrop), nn.Linear(dim * grid * grid, 256), nn.ReLU(), nn.Dropout(drop))
        self.gru = nn.GRU(256, hid, 2, batch_first=True, dropout=drop)
        self.cls = nn.Sequential(nn.Linear(hid, hid // 2), nn.ReLU(), nn.Dropout(drop), nn.Linear(hid // 2, config.NUM_CLASSES))
    def frame_feats(self, x):   # (N,C,H,W)->(N,256)
        return self.proj(self.pool(self.tail(x)).flatten(1))
    def head(self, f):          # (B,T,256)->logits
        o, _ = self.gru(f); return self.cls(o[:, -1])
    def train(self, mode=True):
        super().train(mode)
        for m in self.tail.modules():
            if isinstance(m, nn.BatchNorm2d): m.eval()   # BN statistics frozen
        return self

@torch.no_grad()
def logits_range(net, clean, s, e):
    net.eval(); f = []
    for i in range(s, e, 128):
        f.append(net.frame_feats(clean[i:min(i+128, e)].float()))
    f = torch.cat(f)
    w = f.unfold(0, T, 1).permute(0, 2, 1)  # (W,T,256)
    return torch.cat([net.head(w[i:i+256]) for i in range(0, len(w), 256)])

def train_one(args, d, labels, seed, log):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    (tr, va, te) = chrono_split(len(labels), config.TRAIN_FRAC, config.VAL_FRAC)
    y = torch.tensor(labels); clean = d['clean']; vers = [clean[:tr[1]]] + d['augs']
    _, tail, dim = build(args.arch, args.cut)
    net = Net(tail, dim)
    cnt = np.bincount(labels[tr[0]:tr[1]], minlength=5).astype(float)
    cw = torch.tensor((cnt.sum() / (5 * cnt)) ** 0.5, dtype=torch.float)
    bb = [p for p in net.tail.parameters()]; hd = [p for n, p in net.named_parameters() if not n.startswith('tail.')]
    opt = torch.optim.AdamW([{'params': bb, 'lr': args.lr_bb}, {'params': hd, 'lr': 1e-3}], weight_decay=1e-2)
    if args.freeze_tail:
        for p in bb: p.requires_grad = False
    L, B = args.chunk, 4
    nwin = L - T + 1
    steps = max(1, (tr[1] - tr[0] - T + 1) // (nwin * B))
    yv = labels[va[0]+T-1:va[1]]
    best, bad, bestsd, t0 = -1, 0, None, time.time()
    for ep in range(1, args.epochs + 1):
        net.train(); tot = 0
        for _ in range(steps):
            xs, ys = [], []
            for _ in range(B):
                s = random.randint(tr[0], tr[1] - L); v = random.randrange(len(vers))
                xs.append(vers[v][s:s+L]); ys.append(y[s+T-1:s+L])
            x = torch.stack(xs).float().flatten(0, 1)
            f = net.frame_feats(x).view(B, L, -1)
            w = f.unfold(1, T, 1).permute(0, 1, 3, 2).flatten(0, 1)  # (B*nwin,T,256)
            lg = net.head(w); yt = torch.cat(ys)
            if args.loss == 'focal':
                lp = F.log_softmax(lg, 1); pt = lp.gather(1, yt[:, None])[:, 0]
                loss = (-(1 - pt.exp()) ** 2 * pt * cw[yt]).mean()
            else:
                loss = F.cross_entropy(lg, yt, weight=cw, label_smoothing=args.ls)
                if args.brier:
                    loss = loss + args.brier * ((F.softmax(lg, 1) - F.one_hot(yt, 5)) ** 2).sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
        lv = logits_range(net, clean, va[0], va[1])
        m = metrics(yv, lv.argmax(1).numpy())
        log(f"seed {seed} ep {ep:02d} loss {tot/steps:.3f} val acc {m['accuracy']:.3f} f1 {m['macro_f1']:.3f} t {time.time()-t0:.0f}s")
        if m['macro_f1'] > best:
            best, bad = m['macro_f1'], 0
            bestsd = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience or time.time() - t0 > args.budget: break
        if time.time() - t0 > args.budget: break
    net.load_state_dict(bestsd)
    lv = logits_range(net, clean, va[0], va[1]); lt = logits_range(net, clean, te[0], te[1])
    return net, lv, lt, best

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arch', default='mnv2'); ap.add_argument('--res', type=int, default=128)
    ap.add_argument('--cut', type=int, default=14); ap.add_argument('--n_aug', type=int, default=3)
    ap.add_argument('--seeds', type=int, nargs='+', default=[42]); ap.add_argument('--tag', default='run')
    ap.add_argument('--epochs', type=int, default=30); ap.add_argument('--patience', type=int, default=7)
    ap.add_argument('--lr_bb', type=float, default=2e-4); ap.add_argument('--chunk', type=int, default=40)
    ap.add_argument('--loss', default='ce'); ap.add_argument('--ls', type=float, default=0.0)
    ap.add_argument('--brier', type=float, default=0.0); ap.add_argument('--freeze_tail', action='store_true')
    ap.add_argument('--budget', type=float, default=1200)
    args = ap.parse_args()
    lf = open(os.path.join(HERE, f'log_{args.tag}.txt'), 'a')
    def log(s): print(s, flush=True); lf.write(s + '\n'); lf.flush()
    paths, labels = list_frames()
    (tr, va, te) = chrono_split(len(labels), config.TRAIN_FRAC, config.VAL_FRAC)
    d, labels = make_cache(args.arch, args.res, args.cut, args.n_aug, tr[1])
    log(str(vars(args)))
    out = {'args': vars(args), 'seeds': {}}
    for sd in args.seeds:
        net, lv, lt, best = train_one(args, d, labels, sd, log)
        torch.save({'val': lv, 'test': lt}, os.path.join(HERE, f'logits_{args.tag}_s{sd}.pt'))
        torch.save({'model_state_dict': net.state_dict(), 'args': vars(args), 'seed': sd, 'val_macro_f1': best},
                   os.path.join(HERE, f'ckpt_{args.tag}_s{sd}.pth'))
        yt = labels[te[0]+T-1:te[1]]
        rep = full_report(yt, lt.argmax(1).numpy())
        f4 = float(np.mean([rep['report'][n]['f1-score'] for n in ['light_attack', 'medium_attack', 'evade', 'parry']]))
        out['seeds'][sd] = {'val_f1': best, 'test_acc': rep['accuracy'], 'test_f1': rep['macro_f1'], 'test_f1_4cls': f4}
        log(f"RESULT {args.tag} seed {sd}: val f1 {best:.3f} | test acc {rep['accuracy']:.3f} f1 {rep['macro_f1']:.3f} f1(4cls) {f4:.3f}")
    json.dump(out, open(os.path.join(HERE, f'res_{args.tag}.json'), 'w'), indent=1)

if __name__ == '__main__':
    main()
