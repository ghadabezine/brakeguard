"""The trained E2 BrakeGuard checkpoint: it must reproduce the reported test-drive scores and
behave as described in the report on injected attacks and uploaded logs."""
import re

import numpy as np
import pytest
import torch
from sklearn.metrics import f1_score, roc_auc_score

from conftest import ROOT, SAMPLES


@pytest.fixture(scope="module")
def test_drive_predictions(demo):
    # Runs the checkpoint over all 42,365 windows of the unseen AutoHack test drive (experiment E2).
    probs = []
    with torch.no_grad():
        for a in range(0, len(demo["Y"]), 4096):
            rows = np.arange(a, min(a + 4096, len(demo["Y"])))
            probs.append(demo["run"](rows)[0])
    return np.concatenate(probs)


def test_checkpoint_is_brakeguard(demo):
    ck = demo["ck"]
    assert ck["kind"] == "brakeguard" and ck["n_feat"] == 17 and ck["vocab"] == 307
    assert ck["classes"] == ["Normal", "DoS", "Fuzzing", "Spoofing", "Replay", "UDS_Spoofing"]


def test_reproduces_the_reported_e2_scores(demo, test_drive_predictions):
    # Report, Table 6 and Section 4.1: macro-F1 0.852, attack AUROC 0.993, 0.21 % false positives.
    y, proba = demo["Y"], test_drive_predictions
    pred = proba.argmax(1)
    assert len(y) == 42_365
    assert f1_score(y, pred, average="macro") == pytest.approx(0.852, abs=0.002)
    assert roc_auc_score(y > 0, 1 - proba[:, 0]) == pytest.approx(0.993, abs=0.002)
    assert ((pred > 0) & (y == 0)).sum() / (y == 0).sum() == pytest.approx(0.0021, abs=0.0005)


@pytest.mark.parametrize("bus", ["B-CAN", "C-CAN", "P-CAN"])
@pytest.mark.parametrize("attack", ["DoS", "Fuzzing"])
def test_injected_flooding_attacks_are_detected_and_named(demo, bus, attack):
    r = demo["inject_and_detect"](bus, attack, 2.0, 4.0, 1.0, seed=0)
    pred, hit = r["proba"].argmax(1), (r["fy"] > 0).any(1)
    assert hit.any()
    assert (pred[hit] > 0).mean() > 0.9
    assert demo["majority"](pred[hit])[0] == attack


@pytest.mark.parametrize("bus", ["B-CAN", "C-CAN", "P-CAN"])
def test_clean_traffic_raises_no_alarm(demo, bus):
    r = demo["inject_and_detect"](bus, "None", 2.0, 4.0, 1.0, seed=0)
    pred = r["proba"].argmax(1)
    assert r["n_injected"] == 0
    assert demo["episodes"](r["t"], pred) == []


def test_attention_points_at_injected_dos_frames(demo):
    r = demo["inject_and_detect"]("C-CAN", "DoS", 2.0, 4.0, 1.0, seed=0)
    truth = r["fy"] > 0
    mixed = np.flatnonzero(truth.any(1) & ~truth.all(1))
    hits = [truth[i][np.argsort(-r["alpha"][i])[:5]].mean() for i in mixed]
    assert np.mean(hits) > 0.9


def text_of(html):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html))


@pytest.mark.skipif(not SAMPLES.exists(), reason="demo/samples not found")
def test_upload_finds_the_dos_in_the_sample_log(demo):
    _, _, html, text, csv = demo["analyze_csv"](str(SAMPLES / "C-CAN_DoS_290-308s.csv"), "C-CAN")
    assert "ATTACK DETECTED" in text_of(html) and "C-CAN : DoS" in text_of(html)
    assert "alarm on 100% of" in text


@pytest.mark.skipif(not SAMPLES.exists(), reason="demo/samples not found")
def test_upload_of_unlabelled_two_bus_log(demo):
    # Report, Section 4.2: Spoofing on C-CAN at 211.9-231.6 s and UDS Spoofing on P-CAN at 207.0-207.6 s.
    _, _, html, _, _ = demo["analyze_csv"](str(SAMPLES / "C-CAN_and_P-CAN_205-235s_no_labels.csv"), "C-CAN")
    t = text_of(html)
    assert "C-CAN : Spoofing from 211.9 s to 231.6 s" in t
    assert "P-CAN : UDS_Spoofing from 207.0 s to 207.6 s" in t


def test_bad_file_gives_a_message_not_a_crash(demo, tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("this is not a CAN log\n1,2,3\n")
    out = demo["analyze_csv"](str(p), "C-CAN")
    assert out[0] is None and "Could not read the file" in out[2]


def test_sample_buttons_work_without_the_repo_samples(demo, tmp_path, monkeypatch):
    # In Colab the samples folder is usually absent: the buttons then build an example from the test drive.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(demo, "SAMPLE_DIRS", [])
    path = demo["load_sample"]("DoS on C-CAN")
    assert path.startswith("example_")
    _, _, html, _, _ = demo["analyze_csv"](path, "C-CAN")
    assert "C-CAN : DoS" in text_of(html)


def test_every_demo_tab_runs(demo):
    fig1, fig2, html, text = demo["inject"]("P-CAN", "DoS", 8, 10, 1.0, 0)
    assert fig1 is not None and fig2 is not None and "ATTACK DETECTED: DoS" in html
    fig1, fig2, html, text = demo["replay"]("C-CAN", 300, 400)
    assert "ATTACK DETECTED: DoS" in html
    out = demo["mystery_launch"]()
    assert len(out) == 6 and "Answer hidden" in out[3]
    assert len(demo["mystery_reveal"](out[5])) == 4
