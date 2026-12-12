"""Record labelled gameplay frames: one PNG per tick while a key is pressed.

    python scripts/collect_data.py [--seconds 600]
Frames go to assets/data/raw as <number>_<key>.png.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_collection.data_collector import MCOCDataCollector  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=int, default=600)
    ap.add_argument("--delay", type=int, default=4,
                    help="Seconds to switch to the game window")
    a = ap.parse_args()

    print(f"Starting in {a.delay}s - switch to the game window.")
    time.sleep(a.delay)
    collector = MCOCDataCollector()
    print(f"Saving to: {collector.get_output_dir()}")
    print("Press W, A, S, D or SPACE while playing. Ctrl+C to stop.")
    collector.start()
    try:
        time.sleep(a.seconds)
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        collector.stop()


if __name__ == "__main__":
    main()
