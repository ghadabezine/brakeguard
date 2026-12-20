"""Notebook 01's CSV parsers and frame features, as used at training and inference time."""
import numpy as np
import pandas as pd
import pytest

N_FEATURES = 17


def test_hex_ids_are_parsed(demo):
    ids = demo["parse_hex_ids"](pd.Series(["2B0", "0x7E0", "000", "7ff"]), 16)
    assert list(ids) == [0x2B0, 0x7E0, 0x000, 0x7FF]


def test_payload_strings_are_parsed_and_padded(demo):
    pay = demo["parse_payload_strings"](pd.Series(["40 B2 81 14 12 20 00 14", "E9 FD 01", "00"]))
    assert pay.shape == (3, 8)
    assert list(pay[0]) == [0x40, 0xB2, 0x81, 0x14, 0x12, 0x20, 0x00, 0x14]
    assert list(pay[1, :3]) == [0xE9, 0xFD, 0x01] and not pay[1, 3:].any()


def test_autohack_csv_is_read_with_labels(demo, tmp_path):
    p = tmp_path / "log.csv"
    p.write_text("Interface,Timestamp,Arbitration_ID,DLC,Data,Label\n"
                 "C-CAN,1.000,2B0,6,E9 FD 01 07 65 7A,Normal\n"
                 "C-CAN,1.001,000,8,00 00 00 00 00 00 00 01,DoS\n"
                 "P-CAN,1.002,7E0,8,02 10 03 00 00 00 00 00,UDS_Spoofing\n")
    frames, notes, has_labels = demo["read_can_csv"](str(p), "C-CAN")
    assert has_labels and notes == []
    assert list(frames["bus"]) == ["C-CAN", "C-CAN", "P-CAN"]
    assert [demo["CLASSES"][y] for y in frames["y"]] == ["Normal", "DoS", "UDS_Spoofing"]


def test_csv_without_interface_uses_the_chosen_bus(demo, tmp_path):
    p = tmp_path / "log.csv"
    p.write_text("Timestamp,Arbitration_ID,DLC,Data\n1.0,2B0,2,E9 FD\n1.1,381,1,80\n")
    frames, notes, has_labels = demo["read_can_csv"](str(p), "P-CAN")
    assert set(frames["bus"]) == {"P-CAN"} and not has_labels and notes


def test_features_have_the_trained_shape_and_no_nan(demo):
    raw = demo["RAW"]
    frames = raw[raw["bus"] == "C-CAN"].drop(columns="bus").head(5000)
    df, F = demo["featurize"](frames, "C-CAN")
    assert F.shape[0] == len(df) == 5000
    assert F[:, demo["ck"]["cols"]].shape[1] == N_FEATURES
    assert np.isfinite(F).all()
    assert (df["id_idx"] >= 0).all() and (df["id_idx"] < demo["ck"]["vocab"]).all()


def test_written_csv_reads_back_identically(demo, tmp_path):
    raw = demo["RAW"]
    frames = raw[raw["bus"] == "P-CAN"].drop(columns="bus").head(300).reset_index(drop=True)
    p = tmp_path / "round_trip.csv"
    demo["write_can_csv"](frames, "P-CAN", p)
    back, _, has_labels = demo["read_can_csv"](str(p), "C-CAN")
    assert has_labels and len(back) == len(frames)
    assert (back["can_id"].to_numpy() == frames["can_id"].to_numpy()).all()
    assert np.allclose(back["t"].to_numpy(), frames["t"].to_numpy(), atol=1e-6)
    for k in range(8):
        n = frames["dlc"].to_numpy()
        keep = n > k
        assert (back[f"b{k}"].to_numpy()[keep] == frames[f"b{k}"].to_numpy()[keep]).all()
