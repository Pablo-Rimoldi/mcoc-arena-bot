"""Extract frozen GameScaling-0.8B-S3 vision-tower features per frame (run with venv python).
python extract.py [--n 50] [--size 224] [--llm]"""
import argparse, os, sys, time, glob
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
import torch, numpy as np
from PIL import Image
torch.set_num_threads(3)
from transformers import AutoModelForImageTextToText, AutoProcessor
ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=0); ap.add_argument('--size', type=int, default=224)
ap.add_argument('--bs', type=int, default=16); a = ap.parse_args()
paths = sorted(glob.glob(os.path.join(ROOT, 'assets/data/raw/*.png')))
if a.n: paths = paths[:a.n]
M = os.path.join(HERE, 'model')
proc = AutoProcessor.from_pretrained(M)
model = AutoModelForImageTextToText.from_pretrained(M, dtype=torch.float32).eval()
vis = model.model.visual
mid = {}
vis.blocks[len(vis.blocks)//2 - 1].register_forward_hook(lambda m, i, o: mid.__setitem__('h', o[0] if isinstance(o, tuple) else o))
S = a.size; g = S // 16
ip = proc.image_processor
def prep(ims):
    out = ip(images=ims, size={'shortest_edge': S*S, 'longest_edge': S*S}, return_tensors='pt')
    return out['pixel_values'], out['image_grid_thw']
CLS, GR, MID, MIDG = [], [], [], []
t0 = time.time()
with torch.no_grad():
    for i in range(0, len(paths), a.bs):
        ims = [Image.open(p).convert('RGB').resize((S, S), Image.BICUBIC) for p in paths[i:i+a.bs]]
        pv, thw = prep(ims); B = len(ims)
        o = vis(pv, grid_thw=thw)
        feats = getattr(o, 'pooler_output', None)
        if feats is None: feats = o[1] if isinstance(o, tuple) else o
        feats = feats.reshape(B, g//2, g//2, -1)           # merged tokens (B,7,7,1024)
        h = mid['h'].reshape(B, g, g, -1)                   # pre-merge mid layer (B,14,14,768)
        GR.append(torch.nn.functional.adaptive_avg_pool2d(feats.permute(0,3,1,2), 4).half())
        CLS.append(feats.mean((1,2)).half())
        MIDG.append(torch.nn.functional.adaptive_avg_pool2d(h.permute(0,3,1,2), 4).half())
        MID.append(h.mean((1,2)).half())
        if (i//a.bs) % 10 == 0: print(i, len(paths), f'{(time.time()-t0)/(i+B):.3f}s/frame', flush=True)
dt = (time.time()-t0)/len(paths); print('sec/frame', dt, 'est full 5602 min', dt*5602/60)
if not a.n:
    os.makedirs(os.path.join(HERE, 'cache'), exist_ok=True)
    torch.save(dict(grid=torch.cat(GR), cls=torch.cat(CLS)), os.path.join(HERE, 'cache', f'gs_final_{S}.pt'))
    torch.save(dict(grid=torch.cat(MIDG), cls=torch.cat(MID)), os.path.join(HERE, 'cache', f'gs_mid_{S}.pt'))
