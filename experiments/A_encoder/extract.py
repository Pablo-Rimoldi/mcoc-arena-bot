"""Cache frozen-encoder features. Usage: python extract.py <name> [...]
Saves cache/<name>.pt = {'grid': (N,C,4,4) fp16 avg-pooled map, 'cls': (N,C) or None}."""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, ROOT)
import torch, torch.nn.functional as F
from PIL import Image
from torchvision import transforms, models
from src.ml.data import list_frames
torch.set_num_threads(2)

def mk(name):
    if name.startswith('mnv2'):
        net = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT).features.eval()
        res = int(name.split('_')[1]); mean, std = [0.485,0.456,0.406],[0.229,0.224,0.225]
        return (lambda x: (F.adaptive_avg_pool2d(net(x), 4), None)), res, mean, std
    if name.startswith('convnext'):
        net = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT).features.eval()
        return (lambda x: (F.adaptive_avg_pool2d(net(x), 4), None)), 224, [0.485,0.456,0.406],[0.229,0.224,0.225]
    if name.startswith('dinov2'):
        from transformers import AutoModel
        m = AutoModel.from_pretrained('facebook/dinov2-' + ('small' if 's' in name.split('_')[0][6:] else 'base')).eval()
        def f(x):
            h = m(pixel_values=x).last_hidden_state
            cls, p = h[:, 0], h[:, 1:]; g = int(p.shape[1] ** .5)
            return F.adaptive_avg_pool2d(p.transpose(1, 2).reshape(len(x), -1, g, g), 4), cls
        return f, 224, [0.485,0.456,0.406],[0.229,0.224,0.225]
    if name.startswith('clip'):
        from transformers import CLIPVisionModel
        m = CLIPVisionModel.from_pretrained('openai/clip-vit-base-patch32').eval()
        def f(x):
            o = m(pixel_values=x); h = o.last_hidden_state
            p = h[:, 1:]; g = int(p.shape[1] ** .5)
            return F.adaptive_avg_pool2d(p.transpose(1, 2).reshape(len(x), -1, g, g), 4), o.pooler_output
        return f, 224, [0.4815,0.4578,0.4082],[0.2686,0.2613,0.2758]

for name in sys.argv[1:]:
    out = os.path.join(HERE, 'cache', name + '.pt')
    if os.path.exists(out): continue
    fn, res, mean, std = mk(name)
    tf = transforms.Compose([transforms.Resize((res, res)), transforms.ToTensor(), transforms.Normalize(mean, std)])
    paths, _ = list_frames(); G, C = [], []; t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(paths), 32):
            x = torch.stack([tf(Image.open(p).convert('RGB')) for p in paths[i:i+32]])
            g, c = fn(x); G.append(g.half()); C.append(None if c is None else c.half())
            if i % 640 == 0: print(name, i, f'{time.time()-t0:.0f}s', flush=True)
    torch.save({'grid': torch.cat(G), 'cls': None if C[0] is None else torch.cat(C)}, out)
    print(name, 'done', f'{time.time()-t0:.0f}s', flush=True)
