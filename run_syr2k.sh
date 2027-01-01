#!/bin/bash

##################### SLURM (do not change) v  #####################
#SBATCH --export=ALL
#SBATCH --job-name="swiftpack-bench"
#SBATCH --nodes=1
#SBATCH --output="swiftpack-bench.%j.%N.out"
#SBATCH -t 00:45:00
##################### SLURM (do not change) ^  #####################

# create python virtual environment
python3 -m venv $(pwd)/.venv
source $(pwd)/.venv/bin/activate
pip install -r $(pwd)/requirements.txt

# SYR2K optimization steps: prints the Markdown table, writes the plot and the raw .csv into doc/benchmarks/syr2k/
python3 $(pwd)/benchmarks/syr2k_numba_bench.py 1200 $(pwd)/doc/benchmarks/syr2k/syr2k_numba_bench_1200.png

# Library ceiling: OpenBLAS dsyr2k (via SciPy) on all cores, then on one core
python3 $(pwd)/benchmarks/syr2k_blas_reference.py 1200
OPENBLAS_NUM_THREADS=1 python3 $(pwd)/benchmarks/syr2k_blas_reference.py 1200

# Roofline roofs of this machine: read bandwidth (L1, L2/L3, RAM) and dgemm GFLOP/s
python3 $(pwd)/benchmarks/roofline_probe.py
