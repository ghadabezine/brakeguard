"""Pack everything notebooks/04_demo.ipynb needs into one file.

The bundle holds the trained E2 BrakeGuard checkpoint, the windows of the AutoHack test drive (for replay),
a few attack-free stretches of raw test-drive frames (for the attack injector), and the CAN-ID calibration and
feature scaler fitted on the training drive by Notebook 01.

Usage: python scripts/make_demo_bundle.py <data_root> <checkpoint.pt> <output.npz>
<data_root> is the folder Notebook 01 wrote to (it holds raw/ and processed/).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

root, ckpt, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
proc = root / "processed" / "autohack"
config = json.loads((root / "processed" / "config.json").read_text())

# Same attack-free stretches as SEGMENTS in the demo notebook.
SEGMENTS = {"B-CAN": (0.0, 12.5), "C-CAN": (60.0, 95.0), "P-CAN": (340.0, 375.0)}

# Reuse Notebook 01's loader to read the raw test drive.
os.environ["BRAKEGUARD_DATA_ROOT"] = str(root)
cells = json.loads((Path(__file__).resolve().parents[1] / "notebooks" / "01_data_preparation.ipynb").read_text())["cells"]
ns = {"display": print}
for i in (4, 8, 10, 12, 16):
    exec("".join(cells[i]["source"]), ns)
frames = ns["load_autohack"]("test")
raw = pd.concat([frames[(frames["bus"] == b) & (frames["t"] >= s) & (frames["t"] < e)] for b, (s, e) in SEGMENTS.items()],
                ignore_index=True)
if (raw["y"] != 0).any():
    raise ValueError("a demo segment contains attack frames")

meta = pd.read_parquet(proc / "test_meta.parquet")
cal = pd.read_parquet(proc / "calibration_table.parquet")
np.savez_compressed(
    out,
    X=np.load(proc / "test_X.npy"),
    ids=np.load(proc / "test_ids.npy").astype(np.int16),
    fy=np.load(proc / "test_frame_y.npy"),
    y=np.load(proc / "test_y.npy"),
    bus=meta["bus"].to_numpy().astype("U8"),
    t_start=meta["t_start"].to_numpy(),
    ckpt=np.frombuffer(ckpt.read_bytes(), np.uint8),
    raw_bus=raw["bus"].to_numpy().astype("U8"),
    raw_t=raw["t"].to_numpy(),
    raw_can_id=raw["can_id"].to_numpy(np.int64),
    raw_dlc=raw["dlc"].to_numpy(np.int8),
    raw_bytes=raw[[f"b{k}" for k in range(8)]].to_numpy(np.uint8),
    cal_bus=cal["bus"].to_numpy().astype("U8"),
    cal_can_id=cal["can_id"].to_numpy(np.int64),
    cal_id_idx=cal["id_idx"].to_numpy(np.int32),
    cal_med_period=cal["med_period"].to_numpy(np.float64),
    buses=np.array(config["buses"]["autohack"], dtype="U8"),
    scaler=np.frombuffer(json.dumps(config["scaler"]["autohack"]).encode(), np.uint8),
)
print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB), {len(raw):,} raw frames for the injector")
