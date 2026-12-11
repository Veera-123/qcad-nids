# QCAD: label-free calibration of quantum kernels for unsupervised network intrusion detection

Code, configurations and per-seed results for the article

> M. Veera Brahmam, *Label-free, concentration-aware calibration of quantum kernels for unsupervised network intrusion detection*, submitted to *Quantum Machine Intelligence* (Springer).

QCAD is a one-class intrusion detector. A one-class SVM uses a projected quantum kernel, and the kernel hyper-parameters (encoding bandwidth γ and projection width β) are chosen without attack labels. To choose them, every feature column of held-out normal flows is permuted independently, and QCAD picks the setting that best separates normal flows from these pseudo-anomalies. The same rule is applied to a classical RBF one-class SVM, which turns out to be statistically equivalent to QCAD on all three datasets.

## Repository layout

```
src/                 all source code (Python)
  paths.py           repository paths; set QCAD_DATA to use another data folder
  data.py            dataset loading and preprocessing (fitted on normal training flows only)
  prep_edge.py       leakage-safe preparation and fixed split of Edge-IIoTset
  qkernel.py         vectorised statevector simulator, fidelity kernel, Pauli features, shot and gate noise
  qcad.py            QCAD, fidelity-kernel OC-SVM, label-free calibration, pseudo-anomalies, grids
  run_main.py        main comparison (14 detectors, 10 seeds, balanced test sets)
  run_extra.py       bandwidth sweep, qubits, finite shots and depolarising noise, training-set size
  run_review.py      inductive ECOD/COPOD, split audit, full test files, FPR analysis, pseudo-anomaly
                     strategies, attack categories, extra baselines, computational cost
  resources.py       circuit depth / gate counts / ESP after transpilation for the IBM Torino snapshot
  devnoise.py        QCAD under a device-calibrated (IBM Torino) noise model, density-matrix simulation
  run_ibm_hardware.py  runs the projected-kernel circuits on IBM Quantum hardware (needs your own account)
  review_stats.py    95% CIs, Wilcoxon signed-rank test, TOST equivalence test
  make_tables_rev.py LaTeX tables of the article
  make_plots_rev.py  figures of the article (vector PDF)
  validate_qiskit.py checks the simulator against Qiskit circuits
configs/
  experiments.json   every seed, grid, size and model parameter used in the paper
  data_checksums.sha256  SHA-256 of the raw dataset files used
data/                place the raw datasets here (not redistributed)
results/             per-seed JSON results of every experiment reported in the paper
scripts/
  verify_data.sh     checks the dataset files against configs/data_checksums.sha256
  reproduce_all.sh   reruns every experiment and regenerates all tables and figures
```

## Installation

Python 3.11 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Data

The datasets are public but are not redistributed here. Download them from their official sources and place the files as shown:

| Dataset | Source | Files |
|---|---|---|
| NSL-KDD | https://www.unb.ca/cic/datasets/nsl.html | `data/KDDTrain+.txt`, `data/KDDTest+.txt` |
| UNSW-NB15 | https://research.unsw.edu.au/projects/unsw-nb15-dataset | `data/UNSW_NB15_training-set.csv`, `data/UNSW_NB15_testing-set.csv` |
| Edge-IIoTset | https://ieee-dataport.org/documents/edge-iiotset-new-comprehensive-realistic-cyber-security-dataset-iot-and-iiot-applications | `data/edge/ML-EdgeIIoT-dataset.csv` |

Then run

```bash
bash scripts/verify_data.sh          # all files must report OK
cd src && python prep_edge.py        # writes data/edge/edge_train.csv, edge_test.csv, edge_prep_log.json
```

`prep_edge.py` removes identifier, payload and session fields, maps all absent-value placeholders to one token, removes 111,535 exact duplicates and 61 conflicting records, and makes a fixed 70/30 split stratified by attack category (seed 2026). Its checksums are also listed, so the split can be verified.

## Reproducing the paper

```bash
bash scripts/reproduce_all.sh
```

Each step can also be run on its own, for example

```bash
cd src
python run_main.py UNSW-NB15          # main table for one dataset
python run_review.py fpr              # false-positive analysis
python run_extra.py noise 3 9         # finite-shot / noise study for seeds 3-9
python make_tables_rev.py && python make_plots_rev.py main fpr
```

Run times on a 2-core CPU: about 1-2 h per dataset for `run_main.py`, several hours each for the robustness studies, and about 15 min per seed and dataset for `devnoise.py`. Set `OMP_NUM_THREADS=1` when running several jobs in parallel.

### Mapping from paper to code and results

| Paper item | Script | Result file(s) |
|---|---|---|
| Table 3; Online Resource 1, Tables S9-S11 and Figs. S1-S3 (main comparison) | `run_main.py` | `main_<dataset>.json` (inductive ECOD/COPOD from `review_ecdf.json`) |
| Tables 4-5 (factorial attribution, equivalence tests) | `make_tables_rev.py` | `main_<dataset>.json` |
| Table 6 (computational cost) | `run_review.py cost` | `review_cost.json` |
| Table 7 (additional classical baselines) | `run_review.py baselines` | `review_baselines_<dataset>.json` |
| Table 8; Table S5 (entire test files) | `run_review.py fulltest` | `review_fulltest_<dataset>.json` |
| Table 9, Fig. 5 (false-positive analysis) | `run_review.py fpr` | `review_fpr.json` |
| Fig. 6; Table S12 (calibration quality, selected settings) | `run_main.py` | `main_<dataset>.json` (`info.qcad_trace`, `info.qcad_grid_auroc`) |
| Fig. 7 (bandwidth and concentration) | `run_extra.py sweep` | `sweep.json` |
| Fig. 8 (number of qubits) | `run_extra.py qubits` | `qubits.json`, `qubits_s3-9.json` |
| Fig. 9 (finite shots, depolarising noise) | `run_extra.py noise` | `noise.json`, `noise_s3-9.json` |
| Table 10 (device-calibrated noise) | `devnoise.py` | `review_devnoise_<dataset>.json` |
| Table 11; Fig. S5 (attack categories) | `run_main.py`, `run_review.py category` | `main_<dataset>.json`, `review_category.json` |
| Table 12; Tables S7 and S14 (circuit resources, settings and shots) | `resources.py` | `review_resources.json` |
| Table S6 and S13 (pseudo-anomaly realism and strategies) | `run_review.py pa` | `review_pa.json` |
| Table S8 (split audit) | `run_review.py audit` | `review_audit.json` |
| Table S15 (restricted bandwidth) | `make_tables_rev.py` | `main_<dataset>.json` |
| Fig. S4 (training-set size) | `run_extra.py trainsize` | `trainsize.json`, `trainsize_s3-9.json` |
| Online Resource 1, Section S1 (Edge-IIoTset preparation log) | `prep_edge.py` | `edge_prep_log.json` |

Table and figure numbers refer to the submitted manuscript; "S" numbers refer to its Online Resource 1.

Every result file stores one record per seed, including the selected hyper-parameters (`info.qcad_gamma`, `info.qcad_beta`, `info.rbf_gamma`, `info.fqk_gamma`) and the full calibration trace (`info.qcad_trace`, criterion value for each grid point).

## Running on IBM Quantum hardware

The paper reports simulations only. To run the projected-kernel circuits on a real device:

```bash
export QISKIT_IBM_TOKEN=<your API key>
export QISKIT_IBM_INSTANCE=<your instance CRN>        # optional
cd src
python run_ibm_hardware.py --backend aer --train 60 --val 30 --test 60          # local dry run
python run_ibm_hardware.py --dataset NSL-KDD --backend least_busy \
       --train 200 --val 100 --test 200 --shots 1024 --gammas 0.05
```

With one bandwidth the hardware run needs 3 x (200 + 2x100 + 400) = 2,400 circuits of 1,024 shots. Job IDs are stored in the output JSON.

## Citation

If you use this code, please cite the article (citation details will be added on publication).

## License

MIT (see `LICENSE`). The datasets keep their own licences.
