# MCOC Arena Bot

An AI that learns to play the fights of *Marvel Contest of Champions* from screenshots: it looks at the last 2.5 seconds of the game (10 frames at 4 FPS) and decides which key to press. The long-term goal is to use it as the "brain" of a bot that plays the arenas on its own.

![Example frames for each action](results/example_frames.png)

## How it works

```
 frame ──► MobileNetV2 (frozen, 2x2 spatial grid) ──► 5120 features   (computed once per frame)

 last 10 feature vectors ──► Dropout ► Linear ► GRU (2 layers) ► MLP ──► light / medium / evade / parry / special
```

| Key | Action |
|---|---|
| `w` | light attack |
| `d` | medium attack |
| `a` | evade |
| `s` | parry |
| `space` | special attack |

Design choices, and why:

- **The model only sees frames, never its own previous actions.** An earlier version also took the previous action as input. During training that input was the true one, so the network learned the shortcut "next action = previous action" and looked great on validation. In the game that input is the network's own prediction, so every mistake was fed back and errors piled up (exposure bias). Frames-only has no feedback loop. The previous-action variant is still available (`--prev-actions`, with *action dropout* to reduce the shortcut) but it did not help in our tests.
- **Honest evaluation.** Validation and test are *free-running*: the model never receives ground-truth actions, so the numbers reflect what happens in the game. Splits are chronological (70 / 15 / 15 %), so neighbouring frames never leak between train and test.
- **Frozen backbone + cached features.** The CNN is not fine-tuned, so each frame goes through it once: training runs in about a minute on a CPU and, in the game, only one CNN pass per new frame is needed. The 2x2 grid keeps *where* characters are, which global average pooling throws away.

## Results

Held-out test set, free-running (832 windows). The model has 1.6 M trainable parameters.

| | precision | recall | F1 | frames |
|---|---|---|---|---|
| light_attack | 0.81 | 0.65 | 0.72 | 315 |
| medium_attack | 0.30 | 0.19 | 0.23 | 164 |
| evade | 0.29 | 0.43 | 0.35 | 111 |
| parry | 0.48 | 0.64 | 0.55 | 233 |
| special_attack | 0.00 | 0.00 | 0.00 | 9 |
| **overall** | | | | **accuracy 0.52, macro-F1 0.37** |

This is a **modest baseline**, not a finished player. Always predicting the most common class gives ~38 %. The task is hard: the dataset has many champions and arenas, and the label is whatever key a human pressed at that moment. Special attacks are almost absent from the data (78 frames in total), so the model never learned them.

<p>
<img src="results/confusion_matrix.png" width="48%">
<img src="results/training_curves.png" width="48%">
</p>

![Actual vs predicted actions](results/predictions_timeline.png)

Class balance of the dataset (5 602 frames):

![Class distribution](results/class_distribution.png)

### Ideas to improve it
1. More data, especially `special` and `medium` attacks, and **idle frames** (the collector currently skips frames with no key pressed, so the model never learns "do nothing").
2. Fine-tune the CNN (needs a GPU) instead of using frozen features.
3. Higher resolution or motion features (frame differences).

## Project layout

```
config/settings.py        every setting in one place (paths, labels, model, training)
src/
  ml/                     features.py (backbone + cache), data.py, model.py, evaluate.py
  data_collection/        screen capture + labelled-frame recorder
  game_calibrator/        finds the game window on screen
  game_controller/        actions.py (keyboard output), navigation.py (menus, WIP)
scripts/
  collect_data.py         record gameplay -> assets/data/raw
  train.py                train (downloads the dataset if missing)
  test_model.py           evaluate + generate the figures in results/
  inference.py            play in real time
assets/config/            template images for the menus
assets/data/raw/          frames named <number>_<key>.png   (git-ignored)
models/best_model.pth     trained model
results/                  figures and reports
```

## Usage

```bash
pip install -r requirements.txt

python scripts/train.py            # ~1 min of feature extraction + a few minutes of training on CPU
python scripts/test_model.py       # test metrics + figures in results/
python scripts/inference.py --dry-run   # watch the predictions without pressing keys
python scripts/inference.py             # play (you have 3 s to focus the game window)
```

If `assets/data/raw/` is empty, `train.py` downloads the dataset from [Hugging Face](https://huggingface.co/datasets/Pablo276/mcoc_labeled_images). Everything is configured in `config/settings.py`; the most useful training options are `--epochs`, `--prev-actions` and `--action-dropout`.

### Recording your own data

```bash
python scripts/collect_data.py --seconds 600
```

Play normally with W / A / S / D / SPACE. One frame per tick is saved while a key is held, named `<number>_<key>.png`. Delete `models/cache/` (or just retrain, the cache key changes automatically) after adding data.

## Notes
- The game window is located by its red frame (`TARGET_COLOR_BGR` in the settings). If detection fails the full screen is used.
- Keys are sent with Win32 `SendInput`, falling back to pydirectinput / pyautogui / keyboard.
- Menu navigation (`src/game_controller/navigation.py`) is only a stub for now.
