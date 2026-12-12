"""Record frames that are NOT a fight (result screens, menus, loading, between rounds).

    python scripts/collect_idle.py [--seconds 120]
Frames go to assets/data/idle/ and are used to teach the bot when not to press anything.
Play normally, including the moments between fights; no key is needed.
"""
import argparse
import os
import sys
import time

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import config  # noqa: E402
from src.data_collection.screen_capture import ScreenCapture  # noqa: E402
from src.game_calibrator import GameAreaDetector  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=int, default=120)
    ap.add_argument("--delay", type=int, default=4, help="Seconds to switch to the game window")
    ap.add_argument("--every", type=float, default=0.5, help="Seconds between two frames")
    a = ap.parse_args()

    out = os.path.join(config.DATA_DIR, "..", "idle")
    out = os.path.normpath(out)
    os.makedirs(out, exist_ok=True)
    start = len([f for f in os.listdir(out) if f.endswith(".png")])

    print(f"Starting in {a.delay}s - bring the game to the front.")
    time.sleep(a.delay)
    with ScreenCapture() as cap:
        det = GameAreaDetector()
        det.calibrate(cap.capture_region(None))
        region = det.get_mss_region()
        if region is None:
            print("Game area not found (the red window frame must be visible). Stopping.")
            return
        print(f"Recording to {out} for {a.seconds}s. Ctrl+C to stop.")
        n, t_end = start, time.time() + a.seconds
        try:
            while time.time() < t_end:
                t0 = time.time()
                img = cv2.resize(cap.capture_region(region), (224, 224), interpolation=cv2.INTER_AREA)
                cv2.imwrite(os.path.join(out, f"{n:06d}_idle.png"), img)
                n += 1
                time.sleep(max(0.0, a.every - (time.time() - t0)))
        except KeyboardInterrupt:
            pass
    print(f"Saved {n - start} frames.")


if __name__ == "__main__":
    main()
