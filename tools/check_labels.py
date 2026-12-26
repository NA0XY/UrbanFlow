"""Gate before retraining: regenerated hazard labels must be trainable and artefact-free.

Usage: python tools/check_labels.py <dir with hazard_YYYY.parquet>
Prints per-year positive rates and 2025 diagnostics, then "LABEL CHECK PASSED" (exit 0)
or "LABEL CHECK FAILED" (exit 1).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

MIN_RATE = 0.0005   # 0.05 % of hex-hours: below this there is nothing to learn
MAX_RATE = 0.05     # 5 %: above this "flood" is no longer a rare event

d = Path(sys.argv[1])
ok = True
rates = {}
for f in sorted(d.glob("hazard_*.parquet")):
    y = int(f.stem.split("_")[1])
    rates[y] = pc.mean(pq.read_table(f, columns=["flood_label"])["flood_label"]).as_py() or 0.0
print("positive label rate by year:", {y: f"{r:.3%}" for y, r in rates.items()})

t = pq.read_table(d / "hazard_2025.parquet", columns=["timestamp", "hex_id", "residual_water_mm", "flood_label"])
df = pd.DataFrame({"ts": pd.to_datetime(t["timestamp"].to_numpy(), utc=True),
                   "hex": pd.Categorical(t["hex_id"].to_numpy()),
                   "w": t["residual_water_mm"].to_numpy(), "lab": t["flood_label"].to_numpy()})
del t
per = df.groupby("hex", observed=True)["lab"].mean()
n90, n50 = int((per > 0.9).sum()), int((per > 0.5).sum())
cap = int((df["w"] >= 499.9).sum())
print(f"2025: hexes flooded >90% of hours: {n90}, >50%: {n50}, hex-hours at 500 mm cap: {cap}, "
      f"max depth {df['w'].max():.1f} mm, hexes ever flooded {int((per > 0).sum())}")
for ts in ("2025-10-21 18:30", "2025-10-22 09:30", "2025-10-22 10:30", "2025-10-23 02:30"):
    m = df["ts"] == pd.Timestamp(ts, tz="UTC")
    print(f"  {ts} UTC flooded hexes: {int(df.loc[m, 'lab'].sum())}")

if n90 > 5 or n50 > 50:
    print("FAIL: persistent flooding (routing-style artefact) present"); ok = False
low = [y for y, r in rates.items() if y >= 2004 and r < MIN_RATE]
high = [y for y, r in rates.items() if r > MAX_RATE]
if low:
    print(f"FAIL: positive rate below {MIN_RATE:.2%} in years {low}"); ok = False
if high:
    print(f"FAIL: positive rate above {MAX_RATE:.0%} in years {high}"); ok = False
print("LABEL CHECK", "PASSED" if ok else "FAILED")
sys.exit(0 if ok else 1)
