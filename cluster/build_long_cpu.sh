#!/usr/bin/env bash
# Genuine admitted handoff only. The existing checked preparer enforces decision, count and content receipts.
set -euo pipefail
[[ $# == 2 && $2 =~ ^[0-9a-f]{64}$ ]] || { echo "usage: build_long_cpu.sh DIRECTORY SHA256_OF_handoff.json" >&2; exit 2; }
code=/data/chi-gpu1/ge96xah/f5tts/thesis  # Slurm executes a spooled copy of this script.
nas=/nas/student/DavidFrank
export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec nice -n 19 "$nas/envs/f5bw/bin/python" -B "$code/experiments/emphasis_admission/bundle_preparation/prepare_long_inputs.py" cluster --handoff "$1" --handoff-sha256 "$2" \
    --replay "$nas/f5tts/emphasis_measurements_20261204/replay.json"
