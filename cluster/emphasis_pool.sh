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
# Long pool: sbatch --array=1-6%2 thesis/cluster/emphasis_pool.sh long RECEIPT_SHA256
# Resubmit a single failed shard with its original array index and pool argument.
set -euo pipefail
umask 022
nas=/nas/student/DavidFrank
code=/data/chi-gpu1/ge96xah/f5tts/thesis
python=$nas/envs/f5bw/bin/python
esd=/data/chi-gpu1/ge96xah/data/ESD
wide_pool=$nas/f5tts/emphasis_pool_wide_20261202
checkpoint=$wide_pool/marker_step_16000.pt
pool_mode=${1:-wide}
case "$pool_mode" in
  wide) pool=$wide_pool; generator=$code/experiments/emphasis_pool/generate_pool.py; shards=2 ;;
  long) pool=$nas/f5tts/emphasis_pool_long_20261204; generator=$code/experiments/emphasis_pool_long/generate_pool.py; shards=6 ;;
  *) echo "Unknown pool" >&2; exit 2 ;;
esac
bundle=$pool/bundle
out=$pool/generated
shard=${SLURM_ARRAY_TASK_ID:?submit as a job array}
[[ "$shard" =~ ^[1-9][0-9]*$ ]] && (( shard <= shards )) || { echo "Invalid shard" >&2; exit 2; }
export TMPDIR="$pool/tmp/${SLURM_JOB_ID:?}"
mkdir -p "$TMPDIR"
unset TRANSFORMERS_CACHE HUGGINGFACE_HUB_CACHE
export HF_HOME="$nas/hf_cache" HF_HUB_CACHE="$nas/hf_cache/hub" HF_XET_CACHE="$nas/hf_cache/xet"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH="$code/F5-TTS/src"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export XDG_CACHE_HOME="$pool/cache" MPLCONFIGDIR="$pool/cache/matplotlib" CUDA_CACHE_PATH="$pool/cache/cuda"
args=(--requests "$bundle/requests.jsonl" --vectors "$bundle/vectors" --vocab "$bundle/vocab.txt" --checkpoint "$checkpoint" --esd "$esd" --out "$out" --shard "$shard/$shards")
if [[ "$pool_mode" == long ]]; then
  receipt=$bundle/bundle_receipt.json
  expected_receipt=${2:?long pool needs the SHA-256 from the handoff}
  [[ "$expected_receipt" =~ ^[0-9a-f]{64}$ ]] || { echo "Invalid receipt digest" >&2; exit 2; }
  actual_receipt=$(sha256sum "$receipt")
  [[ "${actual_receipt%% *}" == "$expected_receipt" ]] || { echo "Wrong receipt" >&2; exit 2; }
  checker=$code/experiments/emphasis_pool_long/verify_long_requests.py
  expected_checker=$("$python" -B -c 'import json, sys; print(json.load(open(sys.argv[1]))["request_verifier_sha256"])' "$receipt")
  actual_checker=$(sha256sum "$checker")
  [[ "${actual_checker%% *}" == "$expected_checker" ]] || { echo "Wrong verifier" >&2; exit 2; }
  CUDA_VISIBLE_DEVICES=-1 "$python" -B "$checker" --bundle "$bundle" --old-requests "$wide_pool/bundle/requests.jsonl"
  date --iso-8601=seconds
  nvidia-smi --query-gpu=name,uuid --format=csv,noheader
fi
CUDA_VISIBLE_DEVICES=-1 "$python" -B "$generator" "${args[@]}" --check
"$python" -B "$generator" "${args[@]}"
if [[ "$pool_mode" == long ]]; then date --iso-8601=seconds; fi
