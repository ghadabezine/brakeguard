"""Shared fixtures for the BrakeGuard tests.

The project code lives in the notebooks, so the tests load it from there instead of keeping a second copy:
the `demo` fixture runs the code cells of notebooks/04_demo.ipynb (model, Notebook 01's parsers and features,
attack injector, upload analysis) without starting the Gradio server.
"""
import json
import os
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "demo" / "brakeguard_demo_bundle.npz"
SAMPLES = ROOT / "demo" / "samples"


def notebook_code(name, skip=()):
    cells = json.loads((ROOT / "notebooks" / name).read_text())["cells"]
    out = []
    for c in cells:
        src = "".join(c["source"])
        if c["cell_type"] != "code" or src.lstrip().startswith("!") or any(s in src for s in skip):
            continue
        out.append(src)
    return out


@pytest.fixture(scope="session")
def demo():
    """Namespace of Notebook 04 with the trained E2 model loaded (about 30 s on a CPU)."""
    if not BUNDLE.exists():
        pytest.skip(f"{BUNDLE} not found")
    old = os.getcwd()
    os.chdir(ROOT)
    ns = {"__name__": "brakeguard_demo"}
    try:
        for src in notebook_code("04_demo.ipynb", skip=("import gradio",)):
            exec(compile(src, "04_demo.ipynb", "exec"), ns)
    finally:
        os.chdir(old)
    import matplotlib.pyplot as plt
    plt.close("all")
    return ns


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    import matplotlib.pyplot as plt
    plt.close("all")
