"""Real-time inference: capture the game, predict, press the key.

    python scripts/inference.py                  # play (4 FPS)
    python scripts/inference.py --dry-run        # predict only, no key presses
"""
import argparse
import os
import sys
import time
from collections import deque
from typing import Optional

import cv2
import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from config.settings import config  # noqa: E402
from src.data_collection.screen_capture import ScreenCapture  # noqa: E402
from src.game_calibrator.game_area_detector import GameAreaDetector  # noqa: E402
from src.game_controller.actions import InputController  # noqa: E402
from src.ml.features import Backbone, build_transform  # noqa: E402
from src.ml.model import ActionPredictor  # noqa: E402


class RealTimePlayer:
    def __init__(self, model_path: str, fps: int = config.FPS, press_ms: int = 80,
                 min_confidence: float = 0.0, dry_run: bool = False):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        ckpt = torch.load(model_path, map_location=self.device)
        c = ckpt['config']
        self.model = ActionPredictor.from_checkpoint(ckpt).to(self.device)
        self.backbone = Backbone(grid=c['POOL_GRID']).to(self.device)
        self.transform = build_transform(c['IMAGE_SIZE'])
        self.seq_len = c['SEQUENCE_LENGTH']
        self.start_token = c['START_TOKEN_IDX']
        self.index_to_key = {v: k for k, v in c['LABEL_MAPPING'].items()}
        print(f"Model loaded ({model_path}) on {self.device} | "
              f"uses previous actions: {self.model.use_prev_actions}")

        # One backbone pass per new frame; the GRU window is just a deque.
        self.features = deque(maxlen=self.seq_len)
        self.actions = deque(maxlen=self.seq_len + 1)   # own past predictions
        self.interval = 1.0 / max(1, fps)
        self.press_ms = press_ms
        self.min_confidence = min_confidence
        self.dry_run = dry_run

        self.capture = ScreenCapture()
        self.region = self._calibrate()
        self.input = None if dry_run else InputController()

    def _calibrate(self) -> dict:
        detector = GameAreaDetector()
        full = self.capture.capture_region(None)
        detector.calibrate(full)
        region = detector.get_mss_region()
        if region is None:
            h, w = full.shape[:2]
            region = {"left": 0, "top": 0, "width": w, "height": h}
            print("Calibration failed, using the full screen.")
        else:
            print(f"Calibration OK: {region}")
        return region

    @torch.no_grad()
    def _push_frame(self, bgr: np.ndarray) -> None:
        img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        x = self.transform(img)[None].to(self.device)
        self.features.append(self.backbone(x)[0].cpu())

    @torch.no_grad()
    def _predict(self) -> Optional[int]:
        if len(self.features) < self.seq_len:
            return None                                   # window not full yet
        feats = torch.stack(list(self.features))[None].to(self.device)
        prev = None
        if self.model.use_prev_actions:
            hist = list(self.actions)                     # predictions, oldest first
            hist = [self.start_token] * (self.seq_len + 1 - len(hist)) + hist
            # action before frame j = prediction made at frame j-1
            prev = torch.tensor(hist[:self.seq_len], dtype=torch.long)[None].to(self.device)
        probs = torch.softmax(self.model(feats, prev), dim=1)[0]
        conf, idx = probs.max(0)
        return int(idx) if float(conf) >= self.min_confidence else None

    def run(self):
        print(f"Playing at ~{config.FPS} FPS{' (dry run)' if self.dry_run else ''}. Ctrl+C to stop.")
        try:
            while True:
                t0 = time.time()
                self._push_frame(self.capture.capture_region(self.region))
                pred = self._predict()
                self.actions.append(self.start_token if pred is None else pred)
                if pred is not None:
                    key = self.index_to_key[pred]
                    print(f"-> {key} ({config.ACTION_NAMES.get(key, key)})")
                    if self.input is not None:
                        self.input.press(key, self.press_ms)
                time.sleep(max(0.0, self.interval - (time.time() - t0)))
        except KeyboardInterrupt:
            print("\nStopped.")


def main():
    ap = argparse.ArgumentParser(description="Real-time MCOC player")
    ap.add_argument("--model", default=os.path.join(config.MODEL_SAVE_DIR, "best_model.pth"))
    ap.add_argument("--fps", type=int, default=config.FPS)
    ap.add_argument("--press_ms", type=int, default=80)
    ap.add_argument("--min_conf", type=float, default=0.0,
                    help="Minimum confidence to press a key")
    ap.add_argument("--dry-run", action="store_true", help="Predict without pressing keys")
    ap.add_argument("--delay", type=float, default=3.0,
                    help="Seconds to wait so you can focus the game window")
    a = ap.parse_args()
    player = RealTimePlayer(a.model, a.fps, a.press_ms, a.min_conf, a.dry_run)
    time.sleep(a.delay)
    player.run()


if __name__ == "__main__":
    main()
