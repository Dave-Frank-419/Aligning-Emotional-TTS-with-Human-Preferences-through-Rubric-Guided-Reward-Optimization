#!/usr/bin/env bash
# Standalone pre-submission input check, intended for a fresh run name chosen after Stop 2.
set -euo pipefail
if [[ $# != 2 || ! $1 =~ ^[[:alnum:]][[:alnum:]_-]*$ || $2 != 13500 ]]; then
    echo "Usage: bash check_long_cpu.sh NEW_RUN_NAME 13500" >&2; exit 2
fi
nas=/nas/student/DavidFrank
code=/data/chi-gpu1/ge96xah/f5tts/thesis
root=$nas/f5tts/emphasis_runs_long_20261204
run=$root/runs/$1
if [[ -e $run/state.pt || -e $run/STOP || -e $run/log.jsonl ]]; then
    echo "Initial CPU check expects a fresh run name. Inspect existing output or STOP before proceeding." >&2; exit 2
fi
[[ -s $root/bundle/long/receipt.json ]] || { echo "Missing approved long-pool input receipt" >&2; exit 2; }
export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=$code/F5-TTS/src
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export EMPHASIS_ESD=/data/chi-gpu1/ge96xah/data/ESD
export HF_HOME=$nas/hf_cache HF_HUB_CACHE=$nas/hf_cache/hub HF_XET_CACHE=$nas/hf_cache/xet
export XDG_CACHE_HOME=$root/cache MPLCONFIGDIR=$root/cache/matplotlib
export TMPDIR=$root/tmp/check_${SLURM_JOB_ID:?submit this CPU check through sbatch}
mkdir -p "$TMPDIR" "$root/cache"
exec "$nas/envs/f5bw/bin/python" -B "$code/experiments/emphasis_dpo/train_dpo_markers_long.py" \
    --bundle "$root/bundle" --pool long --run "$run" --steps 13500 \
    --save 1800,3600,5400,7200,9000,10800,12600,13500 --state-every 100 \
    --slot-draw all --pairs-per-step 20 --monitor-times 0.02,0.05,0.1,0.2,0.5,0.8 \
    --val-max 4 --min-free-gb 15 --check
