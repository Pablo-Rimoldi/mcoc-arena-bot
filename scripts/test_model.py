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
from src.ml.data import chrono_split, ensure_dataset, list_frames  # noqa: E402
from src.ml.evaluate import full_report, predict_free_running  # noqa: E402
from src.ml.features import extract_features  # noqa: E402
from src.ml.model import ActionPredictor  # noqa: E402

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


def plot_history(history, path):
    e = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].plot(e, [h["train_loss"] for h in history]); ax[0].set_title("Train loss")
    ax[1].plot(e, [h["accuracy"] for h in history], label="val accuracy")
    ax[1].plot(e, [h["macro_f1"] for h in history], label="val macro-F1")
    ax[1].legend(); ax[1].set_title("Validation (free-running)")
    for a in ax: a.set_xlabel("epoch")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(config.MODEL_SAVE_DIR, "best_model.pth"))
    ap.add_argument("--results", default=os.path.join(config.RESULTS_DIR, "results_frames_only.json"),
                    help="training results json (for the training-curve figure)")
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(a.model, map_location=device)
    model = ActionPredictor.from_checkpoint(ckpt).to(device)
    T = ckpt["config"]["SEQUENCE_LENGTH"]

    ensure_dataset()
    paths, labels = list_frames()
    feats = extract_features(paths, config.IMAGE_SIZE, device, config.CACHE_DIR)
    _, _, (s, e) = chrono_split(len(paths), config.TRAIN_FRAC, config.VAL_FRAC)
    y_true = np.array(labels[s + T - 1:e])
    y_pred = predict_free_running(model, feats, s, e, T, device)
    rep = full_report(y_true, y_pred)

    print(f"Test accuracy {rep['accuracy']:.3f} | macro-F1 {rep['macro_f1']:.3f}")
    for n in NAMES:
        r = rep["report"][n]
        print(f"  {n:15s} P {r['precision']:.2f} R {r['recall']:.2f} F1 {r['f1-score']:.2f} (n={int(r['support'])})")

    out = config.RESULTS_DIR
    os.makedirs(out, exist_ok=True)
    plot_confusion(rep["confusion_matrix"], os.path.join(out, "confusion_matrix.png"))
    plot_distribution(labels, os.path.join(out, "class_distribution.png"))
    plot_examples(paths, labels, os.path.join(out, "example_frames.png"))
    plot_timeline(y_true, y_pred, os.path.join(out, "predictions_timeline.png"))
    if os.path.exists(a.results):
        plot_history(json.load(open(a.results))["history"], os.path.join(out, "training_curves.png"))
    with open(os.path.join(out, "test_report.json"), "w") as f:
        json.dump(rep, f, indent=2)
    print(f"Figures saved in {out}")


if __name__ == "__main__":
    main()
