"""Evaluate a trained model on the held-out (last 15 %) part of the data and
produce the figures used in the README.

    python scripts/test_model.py [--model models/best_model.pth]
All numbers are free-running, i.e. what the model would do in the game.
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from config.settings import config  # noqa: E402
from src.ml.data import (ahead_labels, capture_times, chrono_split,  # noqa: E402
                         ensure_dataset, list_frames, window_indices)
from src.ml.encoders import add_motion, extract_features  # noqa: E402
from src.ml.evaluate import calibration_report, coverage_table, full_report  # noqa: E402
from src.ml.model import EnsemblePredictor  # noqa: E402

NAMES = [config.ACTION_NAMES[k] for k in config.LABEL_MAPPING]


def plot_confusion(cm, path):
    cm = np.array(cm, dtype=float)
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(NAMES)), NAMES, rotation=35, ha="right")
    ax.set_yticks(range(len(NAMES)), NAMES)
    for i in range(len(NAMES)):
        for j in range(len(NAMES)):
            ax.text(j, i, f"{int(cm[i, j])}", ha="center", va="center",
                    color="white" if norm[i, j] > .5 else "black")
    ax.set_xlabel("predicted"); ax.set_ylabel("actual")
    ax.set_title("Test confusion matrix (row-normalised colours)")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def plot_distribution(labels, path):
    counts = np.bincount(labels, minlength=config.NUM_CLASSES)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar(NAMES, counts, color="#4c78a8")
    for i, c in enumerate(counts):
        ax.text(i, c, str(c), ha="center", va="bottom")
    ax.set_title("Frames per action in the dataset")
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def plot_examples(paths, labels, path, per_class=4):
    rng = np.random.RandomState(0)
    fig, axes = plt.subplots(config.NUM_CLASSES, per_class,
                             figsize=(2.3 * per_class, 2.3 * config.NUM_CLASSES))
    for c in range(config.NUM_CLASSES):
        idx = rng.choice(np.where(np.array(labels) == c)[0], per_class, replace=False)
        for k, i in enumerate(sorted(idx)):
            ax = axes[c, k]
            ax.imshow(Image.open(paths[i]).convert("RGB")); ax.axis("off")
            if k == 0:
                ax.set_title(NAMES[c], loc="left", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def plot_timeline(y_true, y_pred, path, n=200):
    fig, ax = plt.subplots(2, 1, figsize=(10, 3), sharex=True)
    for a, y, t in zip(ax, (y_true[:n], y_pred[:n]), ("actual", "predicted")):
        a.imshow(np.array(y)[None], aspect="auto", cmap="tab10", vmin=0, vmax=9)
        a.set_yticks([]); a.set_ylabel(t)
    ax[1].set_xlabel(f"first {n} test frames (colour = action)")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def plot_calibration(probs, y, path, bins=10):
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    xs, ys = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() >= 5:
            xs.append(conf[m].mean()); ys.append((pred[m] == y[m]).mean())
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ax.plot([0, 1], [0, 1], "--", color="grey"); ax.plot(xs, ys, "o-")
    ax.set_xlabel("confidence"); ax.set_ylabel("accuracy"); ax.set_title("Calibration (test)")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def plot_coverage(rows, path):
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.plot([r["coverage"] for r in rows], [r["accuracy"] for r in rows], "o-")
    ax.invert_xaxis(); ax.set_xlabel("coverage (fraction of ticks where the bot acts)")
    ax.set_ylabel("accuracy on acted ticks"); ax.set_title("Abstaining when unsure")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(config.MODEL_SAVE_DIR, "best_model.pth"))
    ap.add_argument("--results", default=os.path.join(config.RESULTS_DIR, "results.json"),
                    help="training results json (for the single-seed figures)")
    a = ap.parse_args()

    ckpt = torch.load(a.model, map_location="cpu")
    model = EnsemblePredictor.from_checkpoint(ckpt)
    T = ckpt["config"]["SEQUENCE_LENGTH"]

    ensure_dataset()
    paths, labels = list_frames()
    x = extract_features(paths, "cpu")
    if ckpt["config"]["USE_MOTION"]:
        x = add_motion(x)
    _, _, (s, e) = chrono_split(len(paths), config.TRAIN_FRAC, config.VAL_FRAC)
    target = np.asarray(labels)
    if ckpt.get("ahead"):   # the model predicts the key pressed `ahead` seconds later
        target = ahead_labels(labels, capture_times(paths), ckpt["ahead"], [(s, e)])
    y_true = target[s + T - 1:e]
    idx = window_indices(s, e, T)[torch.from_numpy(y_true >= 0)]
    y_true = y_true[y_true >= 0]
    with torch.no_grad():
        probs = torch.cat([model(x[idx[i:i + 256]]) for i in range(0, len(idx), 256)]).numpy()
    y_pred = probs.argmax(1)
    rep = full_report(y_true, y_pred)
    cal = calibration_report(probs, y_true)
    cov = coverage_table(probs, y_true)

    print(f"Test accuracy {rep['accuracy']:.3f} | macro-F1 {rep['macro_f1']:.3f}"
          f"   (stored at training time: {ckpt['test']['accuracy']:.3f} / {ckpt['test']['macro_f1']:.3f})")
    for n in NAMES:
        r = rep["report"][n]
        print(f"  {n:15s} P {r['precision']:.2f} R {r['recall']:.2f} F1 {r['f1-score']:.2f} (n={int(r['support'])})")
    print(f"Calibration: ECE {cal['ece']:.3f} NLL {cal['nll']:.3f} Brier {cal['brier']:.3f}")
    print("Coverage: " + " | ".join(f"{c['coverage']:.2f}->acc {c['accuracy']:.3f}" for c in cov))

    out = config.RESULTS_DIR
    os.makedirs(out, exist_ok=True)
    plot_confusion(rep["confusion_matrix"], os.path.join(out, "confusion_matrix.png"))
    plot_distribution(labels, os.path.join(out, "class_distribution.png"))
    plot_examples(paths, labels, os.path.join(out, "example_frames.png"))
    plot_timeline(y_true, y_pred, os.path.join(out, "predictions_timeline.png"))
    plot_calibration(probs, y_true, os.path.join(out, "calibration.png"))
    plot_coverage(cov, os.path.join(out, "coverage.png"))
    with open(os.path.join(out, "test_report.json"), "w") as f:
        json.dump({**rep, "calibration": cal, "coverage": cov}, f, indent=2)
    print(f"Figures saved in {out}")


if __name__ == "__main__":
    main()
