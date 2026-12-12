# MCOC Arena Bot

An AI that learns to play the fights of *Marvel Contest of Champions* from screenshots: it looks at the last 2.5 seconds of the game (10 frames at 4 FPS) and decides which key to press. The long-term goal is to use it as the "brain" of a bot that plays the arenas on its own.

![Example frames for each action](results/example_frames.png)

## How it works

```
 frame ─► DINOv2-small  ┐  patch map pooled 2x2 + global token      (frozen, cached)
          CLIP ViT-B/32 ┘  → 5 760 numbers per frame
                │
                ├─ + motion: feature(t) − feature(t−1)             → 11 520 per frame
                ▼
 last 10 frames ─► standardise ─► Dropout ► Linear ► GRU (2 layers) ► MLP ─► light / medium / evade / parry / special
                                                  × 5 seeds, averaged, then temperature-scaled → calibrated probabilities
```

| Key | Action |
|---|---|
| `w` | light attack |
| `d` | medium attack |
| `a` | evade |
| `s` | parry |
| `space` | special attack |

Design choices, and why:

- **Frames only: the model never sees its own previous actions.** An earlier version took the previous action as input. In training that input was the true one, so the network learned the shortcut "next action = previous action" and looked great on validation; in the game that input is its own prediction, so every mistake was fed back and errors piled up (exposure bias, the *copycat problem*). With frames only there is no feedback loop.
- **Pretrained encoders, not trained from scratch.** Swapping the ImageNet MobileNetV2 for DINOv2 and CLIP was the single biggest improvement (see *Experiments*). Spatial information matters: global (1×1) pooling is much worse than a 2×2 or 4×4 grid.
- **Motion features** (difference of consecutive frames' features) help the DINOv2 model: enemy attack animations are what drive evade/parry.
- **Honest evaluation.** The model never receives ground-truth actions anywhere. Splits are chronological (70 / 15 / 15 %), so neighbouring frames never leak between train and test, and normalisation statistics come from the training part only.
- **Calibrated probabilities.** A temperature fitted on validation makes the confidence meaningful, so the bot can press nothing when it is unsure (`--min_conf`).

## Results

Held-out test set (last 15 % of the recording, 832 windows). Ensemble of 5 seeds:

| | precision | recall | F1 | frames |
|---|---|---|---|---|
| light_attack | 0.91 | 0.67 | 0.77 | 315 |
| medium_attack | 0.45 | 0.40 | 0.42 | 164 |
| evade | 0.39 | 0.58 | 0.47 | 111 |
| parry | 0.57 | 0.70 | 0.63 | 233 |
| special_attack | 0.33 | 0.22 | 0.27 | 9 |
| **overall** | | | | **accuracy 0.61, macro-F1 0.51** |

For reference: always predicting the most frequent class gives 0.38 accuracy, and the first version of this project (frozen MobileNetV2 + GRU) gave 0.52 accuracy / 0.37 macro-F1. A single seed of the current model ranges 0.54–0.60 accuracy / 0.41–0.49 macro-F1, so the ensemble is both better and more stable.

<p>
<img src="results/confusion_matrix.png" width="48%">
<img src="results/calibration.png" width="40%">
</p>

**Calibration and abstaining.** On the test set the expected calibration error drops from 0.096 to 0.047 with temperature scaling. Confidence is informative: if the bot acts only on its most confident ticks, accuracy on those ticks rises.

| fraction of ticks the bot acts on | 1.00 | 0.80 | 0.60 | 0.40 |
|---|---|---|---|---|
| accuracy | 0.61 | 0.67 | 0.75 | 0.81 |

![Abstaining when unsure](results/coverage.png)

![Actual vs predicted actions](results/predictions_timeline.png)

Class balance of the dataset (5 602 frames):

![Class distribution](results/class_distribution.png)

### Caveats — please read
- **This is still a baseline, not a finished player.** Evade and medium attacks are right about half the time, and `special_attack` has only 78 frames in the whole dataset (9 in the test set), so its numbers are very noisy.
- **The test set is small and was not perfectly untouched.** The final model is evaluated once, but the encoder/feature choices were compared in experiments where test numbers were also logged. Treat differences below ~0.03 as noise.
- **The labels are a human's key presses**, held across several frames (the same key repeats between consecutive frames 63 % of the time), while the bot taps a key (`--press_ms`) at every tick. Real in-game behaviour can therefore differ from these offline numbers.
- **Speed.** Two ViT encoders plus the ensemble cost about 0.45 s per frame on a busy 8-core CPU, more than the 0.25 s available at 4 FPS. On a GPU this is fast. On CPU use a lower `--fps`, or keep only DINOv2 in `ENCODERS` (a bit less accurate, about half the cost). `inference.py` warns when it is too slow.
- **No idle class**: the collector does not save frames where no key is pressed, so the model never learns "do nothing" (the confidence threshold is a partial substitute).

## Experiments

Several directions were explored in parallel (code and logs in `experiments/`). All numbers are free-running, frames-only, same split.

| Direction | Outcome |
|---|---|
| **Better frozen encoders** (`A_encoder`) | **Adopted.** DINOv2-small 2×2 + CLS + motion: test 0.596 acc / 0.479 F1 (3 seeds); CLIP B/32 higher on validation but not on test; concatenating both (`G_concat`): 0.599 / 0.504 (3 seeds). |
| Temporal architecture & training recipe (`C_recipe`): TCN, Transformer, label smoothing, EMA, mixup, soft targets… | No gain beyond seed noise. Only **seed ensembling** helped consistently, and is used. |
| Fine-tuning a CNN end to end, calibrated decisions (`D_finetune`) | MobileNetV2 with the last blocks trained: ensemble 0.58 / 0.52, comparable to the frozen encoders but 3× the inference cost. Its **calibration + abstention** ideas are used. |
| NitroGen (NVIDIA game-playing foundation model) encoder (`E1_nitrogen`) | SigLIP2 mid-layer features ≈ DINOv2 (≈0.47 F1, 2 seeds); heavy (1.9 GB) and non-commercial licence. Not adopted. |
| "Jev-like" decision models, Kev-0.8B (`F_kev`) | Not feasible on CPU (3–5 s per frame) and zero-shot accuracy 0.07: text-trained. Not adopted. |
| Vision tower of a game VLA, GameScaling-0.8B-S3 (`E2_vla`, 128 px) | With motion: test 0.613 acc / 0.530 F1 (3 seeds), without 0.598 / 0.483; validation F1 equal to DINOv2+CLIP (0.57). Within noise, needs `transformers` ≥ 5.17 (conflicts with the rest) and adds ≈0.17 s/frame: not adopted, but worth revisiting on a GPU at higher resolution. |
| Using the action history / combos (`B_history`) | Inconclusive (CPU-bound). On the *true* history, n-gram models add only ≈2 points over "repeat the previous key", and a causal HMM filter on top of the model did not help. |

### Ideas to improve it
1. More data, especially `special` and `medium` attacks, and **idle frames**.
2. Fine-tune the last encoder blocks (LoRA) on a GPU; DINOv2-base / larger CLIP were not tested.
3. A decision layer that exploits known combos (e.g. M, L, L, L, M) without feeding model errors back into the model.

## Project layout

```
config/settings.py        every setting in one place (paths, labels, model, training)
src/
  ml/                     encoders.py (DINOv2+CLIP features), data.py, model.py, evaluate.py
  data_collection/        screen capture + labelled-frame recorder
  game_calibrator/        finds the game window on screen
  game_controller/        actions.py (keyboard output), navigation.py (menus, WIP)
scripts/
  collect_data.py         record gameplay -> assets/data/raw
  train.py                train the 5-seed ensemble (downloads the dataset if missing)
  test_model.py           evaluate + generate the figures in results/
  inference.py            play in real time
experiments/              the parallel experiments summarised above
assets/data/raw/          frames named <number>_<key>.png   (git-ignored)
models/best_model.pth     trained ensemble (+ normalisation + temperature)
results/                  figures and reports
```

## Usage

```bash
pip install -r requirements.txt

python scripts/train.py                 # extracts features once (~15 min on CPU), then trains the ensemble
python scripts/test_model.py            # test metrics + figures in results/
python scripts/inference.py --dry-run   # watch the predictions without pressing keys
python scripts/inference.py --min_conf 0.5   # play, pressing nothing when unsure (3 s to focus the game)
```

If `assets/data/raw/` is empty, `train.py` downloads the dataset from [Hugging Face](https://huggingface.co/datasets/Pablo276/mcoc_labeled_images). Everything is configured in `config/settings.py`. Pretrained encoders are downloaded from Hugging Face on first use.

### Recording your own data

```bash
python scripts/collect_data.py --seconds 600
```

Play normally with W / A / S / D / SPACE. One frame per tick is saved while a key is held, named `<number>_<key>.png`. After adding data just retrain: the feature cache key changes automatically.

## Notes
- The game window is located by its red frame (`TARGET_COLOR_BGR` in the settings). If detection fails the full screen is used. Captured frames are resized to 224×224 with `INTER_AREA`, exactly like the data collector does.
- Keys are sent with Win32 `SendInput`, falling back to pydirectinput / pyautogui / keyboard.
- Menu navigation (`src/game_controller/navigation.py`) is only a stub for now.
