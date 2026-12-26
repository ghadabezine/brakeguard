# BrakeGuard

![Tests](https://github.com/ghadabezine/brakeguard/actions/workflows/tests.yml/badge.svg)

**A small deep-learning model that detects attacks on a car's internal network and points to the malicious messages.**

![The demo reports two attacks in an unlabelled CAN log](report/figures/demo_upload.png)
*The demo scanning a log without labels from a drive the model never saw. It finds both attacks and names them correctly.*

| | On a new, unseen drive |
|---|---|
| **Finding the malicious messages** | 0.92 AUROC (0.70 without the per-message training) |
| **Detecting an attack** | 0.993 AUROC, 0.21 % false alarms |
| **Naming the attack type** | 0.852 macro-F1; a Random Forest does better here (0.962) but cannot point to messages |
| **Size and speed** | 120 K parameters, about 1 ms per window on a CPU |

**Built with:** PyTorch, scikit-learn, pandas, Gradio, pytest. **Compared with** 7 other models in 5 experiments.

**Try it:** [open the demo in Colab](https://colab.research.google.com/github/ghadabezine/brakeguard/blob/main/notebooks/04_demo.ipynb) (it asks for [this file](demo/brakeguard_demo_bundle.npz)), or read the [full report](report/main.pdf).

*Project for CS495 Deep Learning, MedTech, Fall 2026.*

## How it works

BrakeGuard reads windows of 64 consecutive CAN frames and does two things at once:
1. **Detect and classify** the window: Normal, DoS, Fuzzing, Spoofing, Replay or UDS Spoofing.
2. **Localize** the attack: score every frame in the window, so the model shows *which messages* are malicious.

Architecture: 1D convolutions → bidirectional LSTM → additive attention, plus a per-frame head trained on frame labels. It has 120 K parameters and is trained from scratch in PyTorch.

## Repository

| Path | What it is |
|---|---|
| `notebooks/01_data_preparation.ipynb` | Downloads AutoHack 2025 and GEM-CAN from Zenodo (MD5-checked), builds 17 features per frame, splits by time blocks, cuts 64-frame windows, trains Logistic Regression and Random Forest baselines |
| `notebooks/03_models.ipynb` | Trains BrakeGuard and 5 deep comparison models on the same windows and experiments, evaluates localization, and contains the **Gradio demo** (section 9) |
| `notebooks/04_demo.ipynb` | Standalone live demo of the trained model (no training needed) |
| `notebooks/03_models_executed.ipynb` | The training run behind the results below, with its outputs |
| `tests/` | Automated tests (pytest): parsers, features, model, trained checkpoint, demo, and report numbers |
| `demo/brakeguard_demo_bundle.npz` | Trained model and test drive in one file, for the demo |
| `results/` | All metrics: `all_results_summary.csv` (every model and experiment), `dl_results.csv` (deep models in full), `baseline_results.csv`, `localization_summary.csv` |
| `checkpoints/` | Trained weights for every run (about 0.4 MB each) |
| `figures/` | Figures for the report and slides |
| `report/` | Final report: `main.tex` (LaTeX, compiles with pdfLaTeX on Overleaf) and `main.pdf` |

## How to run

**On Google Colab (recommended):** open each notebook in Colab, choose a GPU runtime for Notebook 03, and run the cells top to bottom: Notebook 01 first, then Notebook 03. Both save to `MyDrive/BrakeGuard/`. Notebook 03 skips runs that already have a result, so if Colab disconnects, run it again from the top and it continues where it stopped.

**Locally:**
```bash
pip install -r requirements.txt
```
Then run `notebooks/01_data_preparation.ipynb` and `notebooks/03_models.ipynb` in Jupyter. Set `BRAKEGUARD_DATA_ROOT` to choose where the data goes (default `./data`, about 3 GB).

The training budget can be set without editing code: `BRAKEGUARD_EPOCHS`, `BRAKEGUARD_PATIENCE`, `BRAKEGUARD_MAX_TRAIN`, `BRAKEGUARD_SEEDS`, `BRAKEGUARD_EXPERIMENTS`, `BRAKEGUARD_MODELS`. The results below used `BRAKEGUARD_EPOCHS=10 BRAKEGUARD_PATIENCE=3`, seed 42, on a 4-core CPU (34 runs, 4 h 6 min in total).

### Demo
**Quickest way to try it:** open `notebooks/04_demo.ipynb` in Colab (CPU is enough) and run all cells. It needs one file, `demo/brakeguard_demo_bundle.npz` (26 MB: the trained model, the test drive, attack-free raw traffic and the training calibration). Put it in `MyDrive/BrakeGuard/`, or upload it when the notebook asks. It prints a public `gradio.live` link. The app has four tabs:

- **Mystery attack:** the app secretly injects a random attack (or none) on a random bus at a random time. BrakeGuard sees only the traffic and reports whether there is an attack, its type, when it happened and which messages it points at; then you reveal the answer. In 40 test rounds it was right 32 times; the other 8 were Spoofing attacks it detected but named Replay. It missed nothing and raised no false alarms.

- **Inject an attack:** choose a bus, an attack type (DoS, Fuzzing, Spoofing, Replay, UDS Spoofing), its start, duration and intensity. The attack frames, shaped like the real AutoHack attacks, are inserted into real attack-free traffic, processed with Notebook 01's feature code and calibration, and classified. The app shows whether the alarm goes off, which attack the model names, and whether attention points at the injected frames.
- **Replay the test drive:** the real recorded attacks of the unseen test drive.
- **Upload a CAN log:** upload a CSV in the AutoHack layout, `Interface,Timestamp,Arbitration_ID,DLC,Data[,Label]` (hex IDs; payload as hex bytes such as `40 B2 81 14 12 20 00 14`). Without an `Interface` column, the bus is picked from a menu. BrakeGuard scans every bus, lists the attack episodes it finds (time span, type) and shows the most suspicious window. If the file has a `Label` column, it also scores itself against it. Results per window can be downloaded as CSV. Only B-CAN, C-CAN and P-CAN are supported, and the first 2 s of each bus are used to warm up the timing features.

Sample logs cut from the unseen test drive are in `demo/samples/`:

| File | Contents | BrakeGuard's report |
|---|---|---|
| `C-CAN_DoS_290-308s.csv` | DoS, labelled | DoS 296.4–301.4 s; 100 % of attack windows caught, 0 false alarms |
| `P-CAN_Replay_266-286s.csv` | Replay, labelled | Replay 270.4–281.3 s; 99 % caught, 10 false alarms of 385 |
| `B-CAN_Fuzzing_and_DoS_85-135s.csv` | Replay, Fuzzing ×2, DoS, labelled | all four episodes found and named; 100 % caught, 0 false alarms |
| `C-CAN_and_P-CAN_205-235s_no_labels.csv` | no labels (truth: C-CAN Spoofing 211.7–231.7 s, P-CAN UDS 205.0–207.6 s) | Spoofing on C-CAN 211.9–231.6 s, UDS_Spoofing on P-CAN 207.0–207.6 s |

What to expect from the injector, measured with every attack on every bus: DoS, Fuzzing and UDS are caught (UDS 62–100 % of windows) and named correctly, with attention on the injected frames; Replay is caught and named, but attention cannot single out replayed frames, since they are copies of real ones; Spoofing is detected (38–100 % of windows) but mostly named Replay, the model's known weakness on the new drive. Clean traffic gives no false alarms on any bus.

`scripts/make_demo_bundle.py` rebuilds the bundle from Notebook 01's output and a checkpoint.

Notebook 03, section 9, has the same app at the end of a training run. It starts a Gradio app on the trained E2 checkpoint. It replays the **unseen test drive** for one bus and shows the attack-probability timeline against the truth, plus the attention over the most suspicious window. Start times with attacks in the test drive:

| Bus | Attacks |
|---|---|
| B-CAN | from 13 s: UDS, then Spoofing, Replay, Fuzzing and DoS |
| C-CAN | UDS at 162 s, Spoofing 212 s, Replay 237 s, DoS 296 s, Fuzzing 357 s |
| P-CAN | UDS at 189 s, DoS 257 s, Replay 271 s, Spoofing 313 s, Fuzzing 387 s |

## Tests

```bash
pip install -r requirements.txt
pytest tests -q
```

The 43 tests take about 30 s on a CPU and need no dataset download: they use `demo/brakeguard_demo_bundle.npz`, `demo/samples/`, `results/` and `checkpoints/`. The project code lives in the notebooks, so the tests run the code cells of `notebooks/04_demo.ipynb` (which copies the model from Notebook 03 and the parsers and features from Notebook 01) rather than a separate copy.

| File | What it checks |
|---|---|
| `test_parsing_and_features.py` | hex IDs and payloads are parsed; AutoHack CSVs are read with or without `Interface` and `Label`; the 17 features have no NaN; a written CSV reads back identically |
| `test_model.py` | output shapes; attention sums to 1; about 120 K parameters (110 K without the ID embedding); seeding is deterministic; the joint loss decreases when training on one batch; all comparison models share the interface |
| `test_trained_model.py` | the E2 checkpoint reproduces the reported test-drive scores (macro-F1 0.852, AUROC 0.993, 0.21 % false positives); injected DoS and Fuzzing are detected and named on every bus; clean traffic raises no alarm; attention points at injected DoS frames; the upload tab finds the attacks in the sample logs; every demo tab runs |
| `test_results.py` | every macro-F1 in the report's main table matches `results/all_results_summary.csv`; the bold marks are on the best model; every deep-learning result has its checkpoint |

## Experiments

| Experiment | Train on | Test on |
|---|---|---|
| E1 same drive | AutoHack train drive | held-out 20 s time blocks of the same drive |
| E2 new drive | AutoHack train drive | the independent AutoHack test drive |
| E4 unseen bus | two buses | the third bus, test drive (no CAN-ID information) |
| E5 GEM-CAN | GEM-CAN train blocks | GEM-CAN test blocks |
| E6 new vehicle | AutoHack (Hyundai) | all of GEM-CAN (GEM e6), attack vs normal |

The deep models use the AutoHack validation blocks for early stopping, so in E2, E4 and E6 they train on the train split only; the classical baselines trained on train + validation. In E1 the validation blocks are the test set, so the deep models train for a fixed 10 epochs there.

## Results

### Macro-F1 (main metric, higher is better)

| Experiment | LogReg | Random Forest | 1D-CNN | BiLSTM | CNN-BiLSTM (no attention) | Transformer | BrakeGuard, no frame loss | **BrakeGuard** |
|---|---|---|---|---|---|---|---|---|
| E1 same drive | 0.858 | 0.927 | – | – | 0.951 | – | – | **0.971** |
| E2 new drive | 0.888 | **0.962** | 0.870 | 0.808 | 0.821 | 0.901 | 0.835 | 0.852 |
| E4 unseen B-CAN | 0.252 | 0.522 | 0.522 | **0.713** | 0.576 | 0.472 | 0.569 | 0.656 |
| E4 unseen C-CAN | 0.640 | 0.786 | 0.702 | 0.639 | 0.682 | **0.829** | 0.738 | 0.721 |
| E4 unseen P-CAN | 0.820 | 0.889 | **0.899** | 0.876 | 0.865 | 0.888 | 0.887 | 0.885 |
| E5 GEM-CAN | **0.875** | 0.692 | 0.692 | 0.706 | 0.692 | 0.692 | 0.706 | 0.706 |
| E6 new vehicle (binary) | 0.232 | **0.987** | – | – | 0.984 | – | – | 0.959 |

### False-positive rate on normal windows (lower is better)

| Experiment | LogReg | Random Forest | 1D-CNN | BiLSTM | CNN-BiLSTM | Transformer | BrakeGuard, no frame loss | BrakeGuard |
|---|---|---|---|---|---|---|---|---|
| E1 | 3.27 % | 0.02 % | – | – | 0.32 % | – | – | 0.18 % |
| E2 | 4.09 % | 0.08 % | 0.33 % | 0.30 % | 0.31 % | 0.36 % | 0.13 % | 0.21 % |
| E4 B-CAN | 100 % | 0.83 % | 68.0 % | 4.14 % | 0.55 % | 0.83 % | 0.00 % | 11.6 % |
| E4 C-CAN | 32.0 % | 1.85 % | 4.32 % | 16.3 % | 7.78 % | 2.55 % | 11.0 % | 9.88 % |
| E4 P-CAN | 6.27 % | 1.67 % | 5.41 % | 7.39 % | 6.24 % | 5.59 % | 6.68 % | 5.66 % |
| E6 | 100 % | 0.06 % | – | – | 0.45 % | – | – | 3.45 % |

### Attack localization

Mean per-window AUROC of the frame scores against the true attack frames (0.5 = chance), on attack windows that contain both attack and normal frames.

| Experiment | BrakeGuard attention | BrakeGuard frame head | BrakeGuard **without** frame loss (attention) | Transformer attention |
|---|---|---|---|---|
| E1 same drive | 0.964 | 0.969 | – | – |
| E2 new drive | **0.920** | **0.920** | 0.697 | 0.894 |
| E4 unseen B-CAN | 0.789 | 0.840 | 0.581 | 0.896 |
| E4 unseen C-CAN | 0.911 | 0.940 | 0.671 | 0.918 |
| E4 unseen P-CAN | 0.927 | 0.940 | 0.732 | 0.917 |

On the new drive (E2), the frame BrakeGuard's attention ranks highest is a true attack frame in **88 %** of these windows, against 30 % by chance. Inference takes about 1 ms per window on a CPU.

## What the results say

- **Localization is BrakeGuard's main contribution.** It finds the attack frames with AUROC 0.92 on an unseen drive. Training the per-frame head is what makes this work: the same network trained only on window labels reaches 0.70. A window-level classifier such as a Random Forest cannot localize at all.
- **On the same drive (E1), BrakeGuard is the best model** (0.971 against 0.927 for the Random Forest), and attention improves on the same network without it (0.951).
- **On the new drive (E2), the Random Forest stays best** (0.962 against 0.852). Almost all of the gap is **Spoofing**: BrakeGuard recalls only 34 % of Spoofing windows on the new drive and misreads most of the rest as Normal or Replay, while DoS, Fuzzing and Replay are all at or above 98 %.
- **On an unseen bus (E4), deep models beat the Random Forest on two of three buses** (B-CAN: BiLSTM 0.713 and BrakeGuard 0.656 against 0.522; C-CAN: Transformer 0.829 against 0.786), but they raise more false alarms there. No single deep model wins on every bus.
- **GEM-CAN (E5)** has only 6 brake and 2 steering test windows, so its scores move a lot with one mistake. Treat them as indicative only.

## Limitations

- One seed per run. With more compute, `BRAKEGUARD_SEEDS=42,43,44` gives mean ± std.
- The deep models did not see the validation split during training, unlike the classical baselines.
- GEM-CAN's normal and attack recordings are separate sessions, so E6 can partly reflect the session rather than the attack.

## Data

- AutoHack 2025, Zenodo [10.5281/zenodo.20321379](https://doi.org/10.5281/zenodo.20321379), CC BY 4.0
- GEM-CAN, Zenodo [10.5281/zenodo.19161139](https://doi.org/10.5281/zenodo.19161139), CC BY-NC 3.0
