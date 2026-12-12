"""Evaluation that mirrors what happens in the game."""
from typing import List

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from config.settings import config
from src.ml.data import window_indices


@torch.no_grad()
def predict_free_running(model, feats: torch.Tensor, start: int, end: int,
                         seq_len: int, device) -> np.ndarray:
    """Predictions for every window of the stream [start, end), as in the game.

    Frame-only models: plain batched forward. Models using previous actions:
    the previous actions are the model's OWN earlier predictions (never the
    ground truth), so errors accumulate exactly as they would while playing.
    """
    model.eval()
    idx = window_indices(start, end, seq_len)
    if not model.use_prev_actions:
        out = []
        for i in range(0, len(idx), 256):
            out.append(model(feats[idx[i:i + 256]].to(device)).argmax(1).cpu())
        return torch.cat(out).numpy()

    preds: List[int] = []
    history = {}                      # frame index -> predicted action
    for row in idx:
        prev = [history.get(int(f) - 1, config.START_TOKEN_IDX) for f in row]
        logits = model(feats[row][None].to(device),
                       torch.tensor(prev, dtype=torch.long)[None].to(device))
        p = int(logits.argmax(1))
        history[int(row[-1])] = p
        preds.append(p)
    return np.array(preds)


def metrics(y_true, y_pred) -> dict:
    return {'accuracy': float(accuracy_score(y_true, y_pred)),
            'macro_f1': float(f1_score(y_true, y_pred, average='macro',
                                       labels=list(range(config.NUM_CLASSES)),
                                       zero_division=0))}


def full_report(y_true, y_pred) -> dict:
    names = [config.ACTION_NAMES[k] for k in config.LABEL_MAPPING]
    labels = list(range(config.NUM_CLASSES))
    return {
        **metrics(y_true, y_pred),
        'report': classification_report(y_true, y_pred, labels=labels,
                                        target_names=names, zero_division=0,
                                        output_dict=True),
        'confusion_matrix': confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def fit_temperature(logits: torch.Tensor, y: torch.Tensor) -> float:
    """Single temperature minimising the NLL (fit on validation data)."""
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(logits / log_t.exp(), y)
        loss.backward()
        return loss
    opt.step(closure)
    return float(log_t.exp())


def calibration_report(probs: np.ndarray, y: np.ndarray, bins: int = 10) -> dict:
    """ECE (confidence vs accuracy gap), NLL and Brier score."""
    conf, pred = probs.max(1), probs.argmax(1)
    ece = 0.0
    edges = np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    onehot = np.eye(probs.shape[1])[y]
    return {'ece': float(ece),
            'nll': float(-np.log(probs[np.arange(len(y)), y] + 1e-12).mean()),
            'brier': float(((probs - onehot) ** 2).sum(1).mean())}


def coverage_table(probs: np.ndarray, y: np.ndarray, quantiles=(0.0, 0.2, 0.4, 0.6)):
    """Accuracy / macro-F1 when abstaining on the least confident fraction."""
    conf, pred = probs.max(1), probs.argmax(1)
    rows = []
    for q in quantiles:
        thr = np.quantile(conf, q)
        m = conf >= thr
        rows.append({'coverage': float(m.mean()), 'accuracy': float((pred[m] == y[m]).mean()),
                     'macro_f1': metrics(y[m], pred[m])['macro_f1']})
    return rows
