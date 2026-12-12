"""Extract NitroGen's (fine-tuned SigLIP2-large) vision-encoder features for all frames.
int8 dynamic quantisation + 128px input (pos-emb interpolated) so it fits CPU budget."""
import os, sys, time
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
torch.set_num_threads(2)
from PIL import Image
from transformers import SiglipVisionConfig, SiglipVisionModel
from src.ml.data import list_frames
RES = int(sys.argv[1]) if len(sys.argv) > 1 else 128
paths, labels = list_frames()
ck = torch.load(os.path.join(HERE, 'weights', 'ng.pt'), map_location='cpu', weights_only=True, mmap=True)
sd = {k[len('vision_encoder.'):]: v for k, v in ck['model'].items() if k.startswith('vision_encoder.')}
cfg = SiglipVisionConfig.from_pretrained('google/siglip2-large-patch16-256')
vm = SiglipVisionModel(cfg).vision_model
print(vm.load_state_dict(sd, strict=True))
vm.eval()
vm = torch.ao.quantization.quantize_dynamic(vm, {torch.nn.Linear}, dtype=torch.qint8)
g = RES // 16
mid = {}
vm.encoder.layers[11].register_forward_hook(lambda m, i, o: mid.__setitem__('h', o[0] if isinstance(o, tuple) else o))
out = {'final4': [], 'final2': [], 'mid2': []}
def load(p):
    im = Image.open(p).convert('RGB').resize((RES, RES), Image.BICUBIC)
    return (torch.from_numpy(np.asarray(im)).permute(2, 0, 1).float() / 255 - 0.5) / 0.5
t0 = time.time(); B = 16
for i in range(0, len(paths), B):
    x = torch.stack([load(p) for p in paths[i:i + B]])
    with torch.no_grad():
        o = vm(x, interpolate_pos_encoding=True)
    def grid(h, n):
        h = h.reshape(len(x), g, g, -1).permute(0, 3, 1, 2)
        return torch.nn.functional.adaptive_avg_pool2d(h, n).flatten(1)
    out['final4'].append(grid(o.last_hidden_state, 4).half())
    out['final2'].append(grid(o.last_hidden_state, 2).half())
    out['mid2'].append(grid(mid['h'], 2).half())
    if (i // B) % 20 == 0:
        print(i, f'{time.time()-t0:.0f}s', flush=True)
out = {k: torch.cat(v) for k, v in out.items()}
torch.save(out, os.path.join(HERE, 'cache', f'siglip2_ng_{RES}.pt'))
print('done', {k: tuple(v.shape) for k, v in out.items()}, time.time() - t0)
