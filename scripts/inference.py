"""Real-time inference: capture the game, predict, press the key.

    python scripts/inference.py                  # play (4 FPS)
    python scripts/inference.py --dry-run        # predict only, no key presses
    python scripts/inference.py --min_conf 0.5   # press nothing when unsure
"""
import argparse
import os
import sys
import time
from collections import deque
from typing import Optional

import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from config.settings import config  # noqa: E402
from src.data_collection.screen_capture import ScreenCapture  # noqa: E402
from src.game_calibrator.game_area_detector import GameAreaDetector  # noqa: E402
from src.game_controller.actions import InputController  # noqa: E402
from src.ml.encoders import FrameEncoder, prepare_frame  # noqa: E402
from src.ml.model import EnsemblePredictor  # noqa: E402


class RealTimePlayer:
    def __init__(self, model_path: str, fps: int = config.FPS, press_ms: int = 80,
                 min_confidence: float = 0.0, dry_run: bool = False,
                 log_path: Optional[str] = None, bias: Optional[dict] = None,
                 special_cooldown: float = 3.0):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        ckpt = torch.load(model_path, map_location='cpu')
        c = ckpt['config']
        self.model = EnsemblePredictor.from_checkpoint(ckpt).to(self.device)
        self.encoder = FrameEncoder(c['ENCODERS'], c['POOL_GRID']).to(self.device)
        self.use_motion = c['USE_MOTION']
        self.seq_len = c['SEQUENCE_LENGTH']
        self.index_to_key = {v: k for k, v in c['LABEL_MAPPING'].items()}
        print(f"Model loaded ({model_path}): {len(self.model.members)}-seed ensemble, "
              f"{c['ENCODERS']}, device {self.device}")

        # One encoder pass per new frame; the GRU window is just a deque.
        self.window = deque(maxlen=self.seq_len)
        self.prev_feat: Optional[torch.Tensor] = None
        self.interval = 1.0 / max(1, fps)
        self.press_ms = press_ms
        self.min_confidence = min_confidence
        self.dry_run = dry_run
        self.special_cooldown = special_cooldown
        self._last_special = -1e9
        # additive log-probability offsets per key, to correct a live class-prior shift
        self.bias = torch.zeros(len(c['LABEL_MAPPING']))
        for k, v in (bias or {}).items():
            self.bias[c['LABEL_MAPPING'][k]] = v
        self.log = open(log_path, 'w') if log_path else None
        if self.log:
            self.log.write('t,' + ','.join(c['LABEL_MAPPING']) + ',pressed\n')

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
        feat = self.encoder([prepare_frame(bgr)])[0].cpu()
        if self.use_motion:       # same definition as training (first frame: zeros)
            diff = torch.zeros_like(feat) if self.prev_feat is None else feat - self.prev_feat
            self.prev_feat = feat
            feat = torch.cat([feat, diff])
        self.window.append(feat)

    @torch.no_grad()
    def _predict(self):
        if len(self.window) < self.seq_len:
            return None, 0.0                           # window not full yet
        x = torch.stack(list(self.window))[None].to(self.device)
        probs = self.model(x)[0]
        probs = torch.softmax(torch.log(probs.cpu() + 1e-9) + self.bias, 0)
        conf, idx = probs.max(0)
        self._last_probs = probs.tolist()
        if float(conf) < self.min_confidence:
            return None, float(conf)                   # unsure: press nothing
        return int(idx), float(conf)

    def run(self):
        print(f"Playing at ~{1 / self.interval:.0f} FPS"
              f"{' (dry run)' if self.dry_run else ''}. Ctrl+C to stop.")
        try:
            while True:
                t0 = time.time()
                self._push_frame(self.capture.capture_region(self.region))
                self._last_probs = None
                pred, conf = self._predict()
                if self.log and self._last_probs is not None:
                    key = self.index_to_key[pred] if pred is not None else ''
                    self.log.write(f"{t0:.2f}," + ','.join(f"{p:.3f}" for p in self._last_probs)
                                   + f",{key}\n")
                    self.log.flush()
                if pred is not None:
                    key = self.index_to_key[pred]
                    if key == 'space':     # the special bar needs time to refill
                        if t0 - self._last_special < self.special_cooldown:
                            pred = None
                        else:
                            self._last_special = t0
                if pred is not None:
                    print(f"-> {key} ({config.ACTION_NAMES.get(key, key)}) conf {conf:.2f}")
                    if self.input is not None:
                        self.input.press(key, self.press_ms)
                elapsed = time.time() - t0
                if elapsed > self.interval:
                    print(f"   (slow: {elapsed:.2f}s per frame, target {self.interval:.2f}s)")
                time.sleep(max(0.0, self.interval - elapsed))
        except KeyboardInterrupt:
            print("\nStopped.")


def main():
    ap = argparse.ArgumentParser(description="Real-time MCOC player")
    ap.add_argument("--model", default=os.path.join(config.MODEL_SAVE_DIR, "dinov2_ahead.pth"),
                    help="dinov2_ahead.pth (default: predicts 0.25 s ahead), dinov2_only.pth, "
                         "or best_model.pth (DINOv2+CLIP, ~2x slower)")
    ap.add_argument("--fps", type=int, default=config.FPS)
    ap.add_argument("--press_ms", type=int, default=80)
    ap.add_argument("--min_conf", type=float, default=0.0,
                    help="Minimum calibrated confidence to press a key")
    ap.add_argument("--dry-run", action="store_true", help="Predict without pressing keys")
    ap.add_argument("--log", default=None, help="CSV file with the probabilities of every tick")
    ap.add_argument("--bias", default="",
                    help="Per-key log offsets, e.g. a=-1,w=0.8 (lower evade, raise light attack)")
    ap.add_argument("--special_cooldown", type=float, default=3.0,
                    help="Minimum seconds between two special attacks")
    ap.add_argument("--delay", type=float, default=3.0,
                    help="Seconds to wait so you can focus the game window")
    a = ap.parse_args()
    player = RealTimePlayer(a.model, a.fps, a.press_ms, a.min_conf, a.dry_run, a.log,
                          {kv.split('=')[0]: float(kv.split('=')[1]) for kv in a.bias.split(',') if kv},
                          a.special_cooldown)
    if player.input is not None:
        ok = player.input.focus_window("Champions")
        print("Game window focused." if ok else
              "Could not find a window titled 'Champions': click on the game yourself.")
    time.sleep(a.delay)
    player.run()


if __name__ == "__main__":
    main()
