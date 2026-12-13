# MCOC Arena Bot

A small research project: a model that watches *Marvel Contest of Champions* fights and predicts which key a player would press. It looks at the last 2.5 seconds (10 frames at 4 FPS) and picks one of five actions. The long-term idea is to use it as the "brain" of an arena bot.

![Example frames for each action](results/example_frames.png)

> **Disclaimer.** This is an unofficial fan project for learning and research. It is **not** affiliated with, endorsed by or connected to Marvel, Kabam or any of their partners.
> *Marvel Contest of Champions*, its characters, artwork and every screenshot shown or used here belong to their respective owners; I claim no rights over them. The training frames are screenshots of the game and are not redistributed under any licence of mine.
> Automating a game can break its Terms of Service and may get your account suspended or banned. Use this code at your own risk. It is provided "as is", without warranty, and the author takes no responsibility for any consequence of using it, including bans, lost progress or damage of any kind.

## How it works

```
10 frames ─► DINOv2-small + CLIP ViT-B/32 (frozen)  ─► + motion (difference between frames)
          ─► GRU ─► light / medium / evade / parry / special
             × 5 seeds averaged, then temperature-scaled
```

| Key | Action |
|---|---|
| `w` | light attack |
| `d` | medium attack |
| `a` | evade |
| `s` | parry |
| `space` | special attack |

The choices that mattered:

- **The model never sees its own previous actions.** The first version did. In training that input was always correct, so the network just copied it; in a real fight it is the model's own guess and mistakes pile up. Using frames only removes the problem.
- **Pretrained encoders** instead of training from scratch. Going from MobileNetV2 to DINOv2 + CLIP was the biggest single gain. Keeping some spatial layout (a 2×2 grid) matters.
- **Honest evaluation.** Chronological 70/15/15 split, so neighbouring frames never end up in both train and test, and the model is always tested on its own predictions.
- **Calibrated confidence**, so the bot can skip a tick when it is unsure (`--min_conf`).

## Results

Test set: last 15% of the recording, 832 windows, 5-seed ensemble.

| | accuracy | macro-F1 |
|---|---|---|
| always the most frequent class | 0.38 | |
| first version (MobileNetV2 + GRU) | 0.52 | 0.37 |
| DINOv2 + CLIP ensemble (`best_model.pth`) | 0.61 | 0.51 |
| DINOv2 only ensemble (`dinov2_only.pth`) | 0.67 | 0.57 |

<p>
<img src="results/confusion_matrix.png" width="48%">
<img src="results/predictions_timeline.png" width="48%">
</p>

The two models are statistically tied: over four chronological splits (2-seed ensembles) DINOv2-only averages 0.58 accuracy / 0.51 F1 and DINOv2 + CLIP 0.59 / 0.49. The DINOv2-only one needs about 0.12 s per frame instead of 0.28 s, so real-time play uses DINOv2 only. Its 0.67 above is the single test split and is optimistic.

### The model used for playing predicts 0.25 s ahead

By the time a key is pressed, the frame it came from is old. `dinov2_ahead.pth` (the default of `inference.py`) is therefore trained to predict the key pressed **0.25 s after** the window. Scored against that later key, on the same 571 test windows:

| | accuracy | macro-F1 | accuracy when the key changes (152) | accuracy when it stays (419) |
|---|---|---|---|---|
| `dinov2_only.pth`, answering late | 0.62 | 0.40 | 0.20 | 0.77 |
| **`dinov2_ahead.pth`** | 0.57 | **0.46** | **0.41** | 0.64 |

It reacts to changes about twice as often and repeats the current key less well. Over four chronological splits (2-seed ensembles) it was ahead on both accuracy and F1:

| delay | current-key model, late | ahead model |
|---|---|---|
| 0.25 s | 0.50 / 0.35 | 0.58 / 0.43 |
| 0.5 s | 0.39 / 0.30 | 0.45 / 0.35 |
| 1 s | 0.27 / 0.19 | 0.48 / 0.35 |

The figures below and the coverage table are for `best_model.pth`, which predicts the current key.

Light attack and parry work reasonably well; medium and evade are right about half the time; special has only 78 frames in the whole dataset, so its score is mostly noise.

If the bot only acts when it is confident, accuracy goes up:

| ticks acted on | 100% | 80% | 60% | 40% |
|---|---|---|---|---|
| accuracy | 0.61 | 0.67 | 0.75 | 0.81 |

<p>
<img src="results/coverage.png" width="48%">
<img src="results/calibration.png" width="48%">
</p>

![Class distribution](results/class_distribution.png)

### Limits

- It is a baseline, not a finished player. It has had only short informal tries in the live game, and the 0.25 s ahead model none yet.
- The test set is small. Differences under about 0.03 are noise, and some choices were compared with test numbers visible, so 0.61 is a bit optimistic.
- The labels are a human holding keys; the bot taps them. Real behaviour may differ.
- There is no "do nothing" class, because idle frames were never recorded.
- Speed: the DINOv2-only models run at 4 FPS on an 8-core CPU; `best_model.pth` (with CLIP) is about twice as slow.
- In the live game the model over-predicts evade, spams the special and presses things between fights (no idle class). `inference.py` has `--bias`, `--special_cooldown` and `--log` to work around this; recording non-fight frames (`scripts/collect_idle.py`) is the real fix.

## Experiments

Everything was tried with the same split and free-running evaluation. Code and logs are in `experiments/`.

| Idea | Outcome |
|---|---|
| Better frozen encoders | **Adopted** (DINOv2 + CLIP, 0.60 / 0.50 on 3 seeds) |
| TCN, Transformer, label smoothing, EMA, mixup | No gain beyond noise; only seed ensembling helped |
| Fine-tuning MobileNetV2 | About as good as frozen encoders at 3× the cost; its calibration idea is used |
| NitroGen (NVIDIA) features | Same as DINOv2, heavy, non-commercial licence |
| Kev-0.8B and "Jev-like" decision models | Text-only, 3–5 s per frame on CPU, 0.07 zero-shot accuracy |
| GameScaling-0.8B vision tower | 0.61 / 0.53, within noise, dependency conflicts |
| Using action history and combos | Inconclusive; with the true history combos add only about 2 points |
| Window length 5 / 10 / 15 frames (DINOv2-only, 4 splits) | 5 is worse (F1 0.46); 10 and 15 are the same (0.505 / 0.503). Kept 10 |
| Predict the key 0.25 / 0.5 / 1 s ahead to hide latency (DINOv2-only, 4 splits) | **Adopted** at 0.25 s, see above. An earlier try shifted labels by saved frames (not a fixed time) and compared with the current key, which wrongly rejected the idea |

Next steps: more data (especially special, medium and idle frames), fine-tuning on a GPU, and a decision layer that uses known combos such as M, L, L, L, M.

## Usage

```bash
pip install -r requirements.txt

python scripts/train.py                      # extract features once (~15 min on CPU), train the ensemble
python scripts/train.py --encoders dinov2s --ahead 0.25 --out models/dinov2_ahead.pth   # the playing model
python scripts/test_model.py                 # test metrics and figures in results/
python scripts/inference.py --dry-run        # show predictions without pressing keys
python scripts/inference.py --min_conf 0.5   # play, skipping low-confidence ticks (focuses the game window first)
```

If `assets/data/raw/` is empty, `train.py` downloads the dataset from [Hugging Face](https://huggingface.co/datasets/Pablo276/mcoc_labeled_images). To record your own: `python scripts/collect_data.py --seconds 600`, play with W / A / S / D / SPACE, then retrain. Capture times of the published frames are in `config/frame_times.csv`. Settings are all in `config/settings.py`.

```
config/settings.py    all settings
src/ml/               encoders, data, model, evaluation
src/                  data_collection, game_calibrator, game_controller
scripts/              collect_data, train, test_model, inference
experiments/          the experiments above
models/               trained ensembles
results/              figures and reports
```

Menu navigation (`src/game_controller/navigation.py`) is still a stub.
