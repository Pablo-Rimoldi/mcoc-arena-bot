"""Frozen Kev-0.8B (Qwen3.5-0.8B-Base + Kev LoRA + pointer head) used as a per-frame feature extractor on IMAGES.
Kev itself was trained on text only; here the Qwen3.5 vision tower puts the frame in the state, the Kev token format
(<state> .. <q> instr <opt> o </opt> .. <decide>) is kept, and we read the pointer-head logits + hidden states.
Run with experiments/F_kev/venv python (transformers 5.x).
  python extract.py --res 224 --n 50 --out speed     # speed test
  python extract.py --res 224 --zeroshot 300         # zero-shot on val frames
  python extract.py --res 224 --all                  # cache everything
"""
import argparse, os, sys, time, json
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, ROOT)
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
from peft import PeftModel
from config.settings import config
from src.ml.data import list_frames, chrono_split
torch.set_num_threads(3)
BASE = os.path.join(HERE, 'models', 'base'); KEV = os.path.join(HERE, 'models', 'kev')
SPECIAL = ["<|fim_prefix|>", "<|fim_middle|>", "<|box_start|>", "<|box_end|>", "<|fim_suffix|>"]
OPTIONS = ["light attack", "medium attack", "evade", "parry", "special attack"]   # = class order w,d,a,s,space
INSTR = "Which key should be pressed next?"


class PointerHead(nn.Module):
    def __init__(self, d, dp=256):
        super().__init__(); self.q, self.k = nn.Linear(d, dp), nn.Linear(d, dp); self.scale = dp ** -.5
    def forward(self, hd, ho): return (self.k(ho) @ self.q(hd)) * self.scale


def load(dtype=torch.float32):
    tok = AutoTokenizer.from_pretrained(KEV)
    full = Qwen3_5ForConditionalGeneration.from_pretrained(BASE, dtype=dtype, attn_implementation='eager')
    lm = full.model.language_model
    PeftModel.from_pretrained(lm, KEV)          # injects LoRA in place into lm (same recipe as kev: LoRA on text backbone)
    meta = torch.load(os.path.join(KEV, 'head.pt'), map_location='cpu')
    head = PointerHead(1024, meta.get('head_dim', 256)); head.load_state_dict(meta['head'])
    full.eval(); head.eval()
    return tok, full, head, float(meta.get('temperature', 1.0))


def pix(img, res):
    im = Image.open(img).convert('RGB').resize((res, res), Image.BICUBIC)
    a = (torch.from_numpy(np.asarray(im)).float() / 255 - .5) / .5            # H,W,C
    a = a.permute(2, 0, 1)[None].repeat(2, 1, 1, 1)                             # 2(temporal),C,H,W
    g, m, p = res // 16, 2, 16
    a = a.reshape(1, 2, 3, g // m, m, p, g // m, m, p).permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
    return a.reshape(g * g, 3 * 2 * p * p), g


def build_ids(tok, g):
    ent = lambda t: tok.convert_tokens_to_ids(t)
    n_img = (g // 2) ** 2
    ids = [ent(SPECIAL[0]), ent('<|vision_start|>')] + [ent('<|image_pad|>')] * n_img + [ent('<|vision_end|>')]
    ids += [ent(SPECIAL[1])] + tok(INSTR, add_special_tokens=False).input_ids
    opt_idx = []
    for o in OPTIONS:
        ids += [ent(SPECIAL[2])] + tok(o, add_special_tokens=False).input_ids + [ent(SPECIAL[3])]
        opt_idx.append(len(ids) - 1)
    ids.append(ent(SPECIAL[4]))
    return ids, opt_idx, n_img


class Holder: vis = None
IMG = None


@torch.no_grad()
def run_frame(tok, full, head, path, res):
    global IMG
    IMG = tok.convert_tokens_to_ids('<|image_pad|>')
    x, g = pix(path, res)
    ids, opt_idx, n_img = build_ids(tok, g)
    out = full.model(input_ids=torch.tensor([ids]), pixel_values=x, image_grid_thw=torch.tensor([[1, g, g]]),
                     mm_token_type_ids=torch.tensor([[1 if t == IMG else 0 for t in ids]]))
    h = out.last_hidden_state[0].float()
    dec = h[-1]; opts = h[opt_idx]
    logits = head(dec, opts)
    img_h = h[2:2 + n_img].reshape(g // 2, g // 2, -1).permute(2, 0, 1)         # D,gh,gw (LM last hidden at image tokens)
    v = Holder.vis.float().reshape(g // 2, g // 2, -1).permute(2, 0, 1)         # vision tower merged output
    return dict(dec=dec, logits=logits, img_mean=img_h.mean((1, 2)), img_grid=F.adaptive_avg_pool2d(img_h, 2).flatten(),
                vis_mean=v.mean((1, 2)), vis_grid=F.adaptive_avg_pool2d(v, 2).flatten())


def hook(full):
    def f(m, i, o):
        t = o.pooler_output if hasattr(o, 'pooler_output') and o.pooler_output is not None else (o[0] if isinstance(o, tuple) else o)
        Holder.vis = t
    full.model.visual.register_forward_hook(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--res', type=int, default=224); ap.add_argument('--n', type=int, default=0)
    ap.add_argument('--zeroshot', type=int, default=0); ap.add_argument('--all', action='store_true')
    ap.add_argument('--start', type=int, default=0); ap.add_argument('--end', type=int, default=0)
    a = ap.parse_args()
    paths, labels = list_frames(); N = len(paths)
    tok, full, head, T = load(); hook(full)
    print('fitted temperature in head.pt:', T, flush=True)
    if a.n:
        t0 = time.time(); idx = list(range(1000, 1000 + a.n));
        for i in idx: run_frame(tok, full, head, paths[i], a.res)
        dt = (time.time() - t0) / a.n
        r = dict(res=a.res, tokens=(a.res // 32) ** 2, sec_per_frame=dt, est_min_5602=dt * N / 60)
        print(json.dumps(r)); open(os.path.join(HERE, 'speed.jsonl'), 'a').write(json.dumps(r) + '\n'); return
    if a.zeroshot:
        tr, va, te = chrono_split(N, config.TRAIN_FRAC, config.VAL_FRAC)
        idx = np.linspace(va[0], va[1] - 1, a.zeroshot).astype(int)
        P = [];
        for i in idx: P.append(run_frame(tok, full, head, paths[i], a.res)['logits'])
        P = torch.stack(P); pred = P.argmax(1).numpy(); y = np.array([labels[i] for i in idx])
        from sklearn.metrics import f1_score
        r = dict(res=a.res, n=len(idx), acc=float((pred == y).mean()), macro_f1=float(f1_score(y, pred, average='macro', labels=list(range(5)), zero_division=0)),
                 pred_counts=np.bincount(pred, minlength=5).tolist(), true_counts=np.bincount(y, minlength=5).tolist(), majority_acc=float(np.bincount(y).max() / len(y)))
        print(json.dumps(r)); open(os.path.join(HERE, 'zeroshot.jsonl'), 'a').write(json.dumps(r) + '\n'); return
    s, e = a.start, (a.end or N)
    keys = ['dec', 'logits', 'img_mean', 'img_grid', 'vis_mean', 'vis_grid']; acc = {k: [] for k in keys}
    t0 = time.time()
    for i in range(s, e):
        r = run_frame(tok, full, head, paths[i], a.res)
        for k in keys: acc[k].append(r[k].half() if k != 'logits' else r[k])
        if (i - s) % 200 == 0: print(i, f'{time.time()-t0:.0f}s', flush=True)
    os.makedirs(os.path.join(HERE, 'cache'), exist_ok=True)
    torch.save({k: torch.stack(v) for k, v in acc.items()} | {'res': a.res, 'start': s, 'end': e},
               os.path.join(HERE, 'cache', f'kev_r{a.res}_{s}_{e}.pt'))


if __name__ == '__main__': main()
