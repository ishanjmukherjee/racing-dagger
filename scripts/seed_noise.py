"""How much smoother is behavior cloning's mean curve with 25 seeds than with the first 5?

For each track width in a sweep: the zig-zag (mean absolute second difference
of the mean crash-free curve across budgets, in percentage points) and the
median over budgets of the standard error of the mean (seed SD / sqrt(n)),
using seeds 0-4 and seeds 0-24.

Usage: uv run python scripts/seed_noise.py SWEEP_DIR
"""

import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from racing_dagger.runs import load_reports

root = Path(sys.argv[1])
cf = defaultdict(dict)  # (width, budget) -> {seed: crash_free %}
for name, r in load_reports(root).items():
    m = re.match(r"bc_w([\d.]+)_N(\d+)_seed(\d+)", name)
    if not m:
        continue
    cf[(float(m[1]), int(m[2]))][int(m[3])] = 100 * r["eval"]["crash_free"]

widths = sorted({k[0] for k in cf}, reverse=True)
budgets = sorted({k[1] for k in cf})
print(f"{'width':>5} | {'zig-zag 5 seeds':>15} {'25 seeds':>9} | {'SE of mean 5':>12} {'25':>6} | seeds per point")
for w in widths:
    out = []
    for seeds in (range(5), range(25)):
        vals = [[cf[(w, n)][s] for s in seeds if s in cf[(w, n)]] for n in budgets]
        means = np.array([np.mean(v) for v in vals])
        zig = np.mean(np.abs(np.diff(means, 2)))
        se = np.median([np.std(v, ddof=1) / np.sqrt(len(v)) for v in vals])
        out.append((zig, se, min(len(v) for v in vals)))
    (z5, s5, n5), (z25, s25, n25) = out
    print(f"{w:>5g} | {z5:15.1f} {z25:9.1f} | {s5:12.1f} {s25:6.1f} | {n5} vs {n25}")
