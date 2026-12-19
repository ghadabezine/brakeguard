"""Pack the trained E2 BrakeGuard checkpoint and the AutoHack test drive into one file for notebooks/04_demo.ipynb.

Usage: python scripts/make_demo_bundle.py <processed_dir> <checkpoint.pt> <output.npz>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

proc, ckpt, out = Path(sys.argv[1]) / "autohack", Path(sys.argv[2]), Path(sys.argv[3])
meta = pd.read_parquet(proc / "test_meta.parquet")
np.savez_compressed(
    out,
    X=np.load(proc / "test_X.npy"),
    ids=np.load(proc / "test_ids.npy").astype(np.int16),
    fy=np.load(proc / "test_frame_y.npy"),
    y=np.load(proc / "test_y.npy"),
    bus=meta["bus"].to_numpy().astype("U8"),
    t_start=meta["t_start"].to_numpy(),
    ckpt=np.frombuffer(ckpt.read_bytes(), np.uint8),
)
print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
