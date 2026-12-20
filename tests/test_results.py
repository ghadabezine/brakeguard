"""The saved results are complete and match the numbers printed in the report."""
import re

import pandas as pd
import pytest

from conftest import ROOT

SUMMARY = pd.read_csv(ROOT / "results" / "all_results_summary.csv")
TABLE_COLS = ["LogReg", "RandomForest", "cnn", "bilstm", "cnn_bilstm", "transformer", "brakeguard_noaux", "brakeguard"]
TABLE_ROWS = {
    "E1 same drive": ("E1_in_session", None), "E2 new drive": ("E2_cross_session", None),
    "E4 unseen B-CAN": ("E4_leave_one_bus_out", "test=B-CAN"), "E4 unseen C-CAN": ("E4_leave_one_bus_out", "test=C-CAN"),
    "E4 unseen P-CAN": ("E4_leave_one_bus_out", "test=P-CAN"), "E5 GEM-CAN": ("E5_gem_in_dataset", None),
    "E6 new vehicle": ("E6_cross_vehicle", "AutoHack->GEM"),
}


def main_table_lines():
    tex = (ROOT / "report" / "main.tex").read_text()
    body = tex[tex.index(r"\label{tab:main}"):]
    return body[:body.index(r"\bottomrule")].splitlines()


def report_main_table():
    body = "\n".join(main_table_lines())
    rows = {}
    for line in body.splitlines():
        name = line.split("&")[0].strip()
        if name in TABLE_ROWS:
            cells = [re.sub(r"\\best\{(.*?)\}", r"\1", c).strip(" \\") for c in line.split("&")[1:]]
            rows[name] = cells
    return rows


def lookup(exp, variant, model):
    m = SUMMARY[(SUMMARY["experiment"] == exp) & (SUMMARY["model"] == model)]
    m = m[m["variant"].isna()] if variant is None else m[m["variant"] == variant]
    return m


def test_report_table_lists_every_experiment():
    assert set(report_main_table()) == set(TABLE_ROWS)


@pytest.mark.parametrize("row", sorted(TABLE_ROWS))
def test_report_macro_f1_matches_the_results_file(row):
    cells = report_main_table()[row]
    exp, variant = TABLE_ROWS[row]
    for model, cell in zip(TABLE_COLS, cells):
        m = lookup(exp, variant, model)
        if cell == "--":
            assert m.empty, f"{row} {model}: result exists but the report shows --"
            continue
        assert len(m) == 1, f"{row} {model}: missing in results"
        assert round(float(m["macro_f1"].iloc[0]), 3) == pytest.approx(float(cell), abs=0.0011), f"{row} {model}"


def test_best_marks_are_on_the_best_model():
    for name, cells in report_main_table().items():
        line = next(l for l in main_table_lines() if l.strip().startswith(name + " ") and "&" in l)
        marked = [c for c in line.split("&")[1:] if r"\best" in c]
        values = [float(c) for c in cells if c != "--"]
        assert marked and all(float(re.sub(r"[^0-9.]", "", c)) == max(values) for c in marked), name


def test_every_deep_result_has_its_checkpoint():
    dl = pd.read_csv(ROOT / "results" / "dl_results.csv")
    for _, r in dl.iterrows():
        tag = r["experiment"] + (f"_{r['variant'].replace('=', '-').replace('->', '-')}" if isinstance(r["variant"], str) else "")
        assert (ROOT / "checkpoints" / f"{tag}_{r['model']}_s{r['seed']}.pt").exists(), tag
