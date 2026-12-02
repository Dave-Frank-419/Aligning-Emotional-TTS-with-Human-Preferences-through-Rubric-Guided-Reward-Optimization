#!/usr/bin/env bash
#SBATCH --job-name=emphasis_pool
#SBATCH --time=08:00:00
#SBATCH --partition=students
#SBATCH --gres=gpu:rtx4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --chdir=/data/chi-gpu1/ge96xah/f5tts
#SBATCH --output=/nas/student/DavidFrank/f5tts/logs/%x_%A_%a.out

# Usage: sbatch --array=1-2 thesis/cluster/emphasis_pool.sh
# One array element per shard. Resubmit a single shard with --array=1 or --array=2.
set -euo pipefail
umask 022
nas=/nas/student/DavidFrank
code=/data/chi-gpu1/ge96xah/f5tts/thesis
python=$nas/envs/f5bw/bin/python
esd=/data/chi-gpu1/ge96xah/data/ESD
pool=$nas/f5tts/emphasis_pool_wide_20261202
bundle=$pool/bundle
checkpoint=$pool/marker_step_16000.pt
out=$pool/generated
generator=$code/experiments/emphasis_pool/generate_pool.py
shard=${SLURM_ARRAY_TASK_ID:?submit with --array=1-2}
case "$shard" in 1|2) ;; *) echo "Shard must be 1 or 2" >&2; exit 2 ;; esac
export TMPDIR="$pool/tmp/${SLURM_JOB_ID:?}"
mkdir -p "$TMPDIR"
unset TRANSFORMERS_CACHE HUGGINGFACE_HUB_CACHE
export HF_HOME="$nas/hf_cache" HF_HUB_CACHE="$nas/hf_cache/hub" HF_XET_CACHE="$nas/hf_cache/xet"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH="$code/F5-TTS/src"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export XDG_CACHE_HOME="$pool/cache" MPLCONFIGDIR="$pool/cache/matplotlib" CUDA_CACHE_PATH="$pool/cache/cuda"
args=(--requests "$bundle/requests.jsonl" --vectors "$bundle/vectors" --vocab "$bundle/vocab.txt" --checkpoint "$checkpoint" --esd "$esd" --out "$out" --shard "$shard/2")
CUDA_VISIBLE_DEVICES=-1 "$python" -B "$generator" "${args[@]}" --check
"$python" -B "$generator" "${args[@]}"
