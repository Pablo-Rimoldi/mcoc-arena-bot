"""Dataset discovery, download, chronological split and window building."""
import csv
import os
import re
import zipfile
from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from config.settings import config

_NAME_RE = re.compile(r'^(\d+)_([a-z]+)\.png$')


def ensure_dataset(data_dir: str = config.DATA_DIR) -> None:
    """Download and extract the labelled frames if the folder is missing/empty."""
    if os.path.isdir(data_dir) and any(f.endswith('.png') for f in os.listdir(data_dir)):
        return
    import requests
    parent = os.path.dirname(data_dir)
    os.makedirs(parent, exist_ok=True)
    zip_path = os.path.join(parent, 'raw.zip')
    print(f"Downloading dataset from {config.DATASET_URL} ...")
    with requests.get(config.DATASET_URL, stream=True) as r:
        r.raise_for_status()
        with open(zip_path, 'wb') as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(parent)
    os.remove(zip_path)


def list_frames(data_dir: str = config.DATA_DIR) -> Tuple[List[str], List[int]]:
    """Frames sorted by capture number, with their class index.

    Files that do not match `<number>_<key>.png` (e.g. the calibration
    preview) or whose key is not a known action are ignored.
    """
    items = []
    for name in os.listdir(data_dir):
        m = _NAME_RE.match(name)
        if m and m.group(2) in config.LABEL_MAPPING:
            items.append((int(m.group(1)), os.path.join(data_dir, name),
                          config.LABEL_MAPPING[m.group(2)]))
    items.sort()
    return [p for _, p, _ in items], [l for _, _, l in items]


def capture_times(paths: List[str]) -> np.ndarray:
    """Capture time (s) of each frame. Read from config/frame_times.csv, because a
    downloaded dataset has lost the file times; new recordings use the file time."""
    table = {}
    if os.path.exists(config.FRAME_TIMES_PATH):
        with open(config.FRAME_TIMES_PATH, newline='') as f:
            table = {r['file']: float(r['captured']) for r in csv.DictReader(f)}
    times = np.array([table.get(os.path.basename(p)) or os.path.getmtime(p) for p in paths])
    if np.any(np.diff(times) < 0):
        raise ValueError('frame times are not in recording order')
    return times


def ahead_labels(labels: List[int], times: np.ndarray, seconds: float, splits,
                 tol: float = 0.125) -> np.ndarray:
    """Label each frame with the key recorded `seconds` later (+-tol), inside the
    same split. -1 where there is no such frame."""
    out = np.full(len(labels), -1)
    for start, end in splits:
        for t in range(start, end):
            err = np.abs(times[t + 1:min(t + 20, end)] - times[t] - seconds)
            if len(err) and err.min() <= tol:
                out[t] = labels[t + 1 + int(err.argmin())]
    return out


def chrono_split(n: int, train_frac: float, val_frac: float):
    """(start, end) ranges for train/val/test. Chronological: no leakage
    between neighbouring frames of different splits."""
    a = int(n * train_frac)
    b = int(n * (train_frac + val_frac))
    return (0, a), (a, b), (b, n)


def window_indices(start: int, end: int, seq_len: int) -> torch.Tensor:
    """(W, T) frame indices of every window fully inside [start, end)."""
    ends = torch.arange(start + seq_len - 1, end)
    return ends[:, None] + torch.arange(-seq_len + 1, 1)[None, :]


def prev_actions_for(labels: torch.Tensor, idx: torch.Tensor, start: int) -> torch.Tensor:
    """Ground-truth action taken just before each frame of each window."""
    prev = idx - 1
    out = labels[prev.clamp(min=0)]
    return torch.where(prev < start, torch.full_like(out, config.START_TOKEN_IDX), out)


class WindowDataset(Dataset):
    """Windows over cached features. Target = label of the last frame."""

    def __init__(self, feats: torch.Tensor, labels: List[int], start: int,
                 end: int, seq_len: int):
        self.feats = feats
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.start = start
        self.idx = window_indices(start, end, seq_len)
        self.prev = prev_actions_for(self.labels, self.idx, start)
        self.targets = self.labels[self.idx[:, -1]]

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        return self.feats[self.idx[i]], self.prev[i], self.targets[i]
