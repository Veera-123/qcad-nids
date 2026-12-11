#!/usr/bin/env bash
# Reproduce every experiment, table and figure of the paper. Total run time on a 2-core CPU: about 2-3 days,
# dominated by the fidelity-kernel baselines and the density-matrix device-noise study.
# Each step writes JSON files to results/ and can be run on its own.
set -e
cd "$(dirname "$0")/../src"
export OMP_NUM_THREADS=1

python prep_edge.py                                   # leakage-safe Edge-IIoTset split -> data/edge/
python validate_qiskit.py                             # statevector simulator vs Qiskit (sanity check)

for ds in NSL-KDD UNSW-NB15 Edge-IIoTset; do
  python run_main.py "$ds"                            # main comparison, 10 seeds -> results/main_<ds>.json
done

python run_extra.py sweep                             # bandwidth sweep (Fig. 7)
for exp in qubits noise trainsize; do
  python run_extra.py $exp && python run_extra.py $exp 3 9   # seeds 0-2, then 3-9
done

for exp in ecdf audit fulltest fpr pa category baselines cost; do
  python run_review.py $exp                           # revision experiments -> results/review_<exp>*.json
done
python resources.py                                   # transpiled circuit resources (IBM Torino snapshot)
python devnoise.py NSL-KDD 0 4
python devnoise.py UNSW-NB15 0 4                      # device-calibrated noise model

python make_tables_rev.py                             # LaTeX tables -> tables/
python make_plots_rev.py main fpr qubits noise trainsize   # figures -> figures/
