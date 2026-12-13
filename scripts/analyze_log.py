"""Summarise a live log written by `inference.py --log`.

    python scripts/analyze_log.py C:\\tmp\\live.csv
Shows what the bot chose against the class frequencies of the training data, how sticky the
choices are, and how often each action ran in a burst (useful to spot evade/special spam).
"""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import config  # noqa: E402


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    rows = list(csv.DictReader(open(sys.argv[1])))
    keys = list(config.LABEL_MAPPING)
    P = np.array([[float(r[k]) for k in keys] for r in rows])
    chosen = [r['pressed'] for r in rows]
    prior = np.array([1867, 1188, 731, 1738, 78], float)
    prior /= prior.sum()
    n = len(rows)
    print(f"{n} ticks\n")
    print(f"{'key':6s} {'train':>6s} {'argmax':>7s} {'mean p':>7s} {'pressed':>8s} {'longest run':>12s}")
    am = np.bincount(P.argmax(1), minlength=len(keys)) / n
    for i, k in enumerate(keys):
        run = best = 0
        for c in chosen:
            run = run + 1 if c == k else 0
            best = max(best, run)
        print(f"{k:6s} {prior[i]:6.2f} {am[i]:7.2f} {P[:, i].mean():7.2f} "
              f"{chosen.count(k) / n:8.2f} {best:12d}")
    a = P.argmax(1)
    print(f"\nsame choice as previous tick: {np.mean(a[1:] == a[:-1]):.2f}")
    print(f"mean top probability: {P.max(1).mean():.2f}")
    print(f"ticks with no key pressed: {chosen.count('') / n:.2f}")
    # prior-matching offsets (what --bias would need to bring the argmax mix to the training mix)
    L, b = np.log(P + 1e-9), np.zeros(len(keys))
    for _ in range(300):
        Q = np.exp(L + b)
        Q /= Q.sum(1, keepdims=True)
        b += 0.5 * (np.log(prior) - np.log(Q.mean(0)))
    print("full prior-matching offsets (aggressive; use about half): "
          + ", ".join(f"{k}={v:+.1f}" for k, v in zip(keys, b)))


if __name__ == "__main__":
    main()
