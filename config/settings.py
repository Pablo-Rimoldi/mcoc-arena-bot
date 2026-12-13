"""Single source of truth for every setting in the project."""
import os
from typing import Dict

import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))


def _p(*parts: str) -> str:
    return os.path.join(PROJECT_ROOT, *parts)


class Config:
    # ---- Paths (always absolute: scripts work from any cwd) --------------
    DATA_DIR: str = _p('assets', 'data', 'raw')
    ASSETS_DIR: str = DATA_DIR            # where the collector writes frames
    CONFIG_ASSETS_DIR: str = _p('assets', 'config')
    MODEL_SAVE_DIR: str = _p('models')
    RESULTS_DIR: str = _p('results')
    CACHE_DIR: str = _p('models', 'cache')
    DATASET_URL: str = ("https://huggingface.co/datasets/Pablo276/"
                        "mcoc_labeled_images/resolve/main/raw.zip")

    # ---- Screen capture / game area calibration --------------------------
    FPS: int = 4                          # capture rate, same in data and inference
    TARGET_COLOR_BGR = np.array([12, 0, 208])
    COLOR_TOLERANCE: int = 20
    MIN_WIDTH: int = 600
    MIN_HEIGHT: int = 400
    TOP_BAR_CROP_PERCENTAGE = 0.085
    SIDE_MARGIN = 3
    BOTTOM_MARGIN = 3
    TEMPLATE_IMAGE_PATH: str = _p('assets', 'config', 'pause.png')
    FRAME_TIMES_PATH: str = _p('config', 'frame_times.csv')
    TEMPLATE_MATCH_THRESHOLD: float = 0.85

    # ---- Labels: key pressed -> class index -------------------------------
    # Names are the ones used in the original training code.
    LABEL_MAPPING: Dict[str, int] = {
        'w': 0,       # light attack
        'd': 1,       # medium attack
        'a': 2,       # evade
        's': 3,       # parry
        'space': 4,   # special attack
    }
    ACTION_NAMES: Dict[str, str] = {
        'w': 'light_attack', 'd': 'medium_attack', 'a': 'evade',
        's': 'parry', 'space': 'special_attack',
    }
    NUM_CLASSES: int = len(LABEL_MAPPING)
    START_TOKEN_IDX: int = len(LABEL_MAPPING)   # "no/unknown previous action"

    # ---- Model -----------------------------------------------------------
    SEQUENCE_LENGTH: int = 10             # frames per window (2.5 s at 4 FPS)
    # Frozen pretrained encoders (see src/ml/encoders.py). Features per frame:
    # patch map pooled to POOL_GRID x POOL_GRID (keeps *where* things are) + global token.
    ENCODERS = ('dinov2s', 'clip_b32')
    POOL_GRID: int = 2
    USE_MOTION: bool = True               # also feed feature(t) - feature(t-1)
    # 384*(4+1) + 768*(4+1) = 5760 per frame, x2 with motion
    BACKBONE_DIM: int = (384 + 768) * (POOL_GRID * POOL_GRID + 1) * (2 if USE_MOTION else 1)
    N_SEEDS: int = 5                      # size of the final ensemble
    INPUT_DROPOUT: float = 0.3            # on backbone features (fights overfitting)
    FEATURE_DIM: int = 256
    HIDDEN_SIZE: int = 128
    NUM_LAYERS: int = 2
    DROPOUT_RATE: float = 0.3
    ACTION_EMBEDDING_DIM: int = 32
    # False -> frames only (no error feedback loop at inference time).
    USE_PREV_ACTIONS: bool = False
    # If USE_PREV_ACTIONS: probability to corrupt each previous action in
    # training, so the model cannot rely on it (exposure-bias fix).
    ACTION_DROPOUT: float = 0.5

    # ---- Training --------------------------------------------------------
    BATCH_SIZE: int = 64
    LEARNING_RATE: float = 1e-3
    WEIGHT_DECAY: float = 1e-2
    NUM_EPOCHS: int = 40
    PATIENCE: int = 8                     # early stopping on val macro-F1
    TRAIN_FRAC: float = 0.7               # chronological split
    VAL_FRAC: float = 0.15
    SEED: int = 42

    @classmethod
    def model_dict(cls) -> dict:
        """Hyper-parameters needed to rebuild the model from a checkpoint."""
        keys = ['BACKBONE_DIM', 'POOL_GRID', 'ENCODERS', 'USE_MOTION', 'INPUT_DROPOUT', 'FEATURE_DIM', 'HIDDEN_SIZE', 'NUM_LAYERS',
                'DROPOUT_RATE', 'ACTION_EMBEDDING_DIM', 'USE_PREV_ACTIONS',
                'NUM_CLASSES', 'SEQUENCE_LENGTH',
                'LABEL_MAPPING', 'START_TOKEN_IDX']
        return {k: getattr(cls, k) for k in keys}


config = Config()
