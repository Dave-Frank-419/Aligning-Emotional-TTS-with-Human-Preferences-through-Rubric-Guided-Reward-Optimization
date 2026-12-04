#!/usr/bin/env bash
#SBATCH --job-name=emphasis_dpo
#SBATCH --time=24:00:00
#SBATCH --partition=students
#SBATCH --gres=gpu:rtx4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --chdir=/data/chi-gpu1/ge96xah/f5tts
#SBATCH --output=/nas/student/DavidFrank/f5tts/logs/%x_%A.out

# Usage: sbatch thesis/cluster/emphasis_dpo.sh continue narrow_long 2700
# Usage: sbatch thesis/cluster/emphasis_dpo.sh fresh wide_matched 900
# Usage: sbatch thesis/cluster/emphasis_dpo.sh long six_voice_emphasis 13500
set -euo pipefail
umask 022
nas=/nas/student/DavidFrank
code=/data/chi-gpu1/ge96xah/f5tts/thesis
python=$nas/envs/f5bw/bin/python
root=$nas/f5tts/emphasis_runs_20261203
bundle=$root/bundle
trainer=$code/experiments/emphasis_dpo/train_dpo_markers.py
[[ $# == 3 ]] || { echo "usage: emphasis_dpo.sh {continue|fresh|long} run_name target_update" >&2; exit 2; }
mode=$1
name=$2
target=$3
[[ $name =~ ^[[:alnum:]][[:alnum:]_-]*$ && $target =~ ^[1-9][0-9]{0,5}$ ]] || { echo "Invalid run name or target" >&2; exit 2; }
stride=300
extra=()
case "$mode" in
    continue) pool=first; first=900; ((target > first)) || { echo "Continuation requires a target above 900" >&2; exit 2; } ;;
    fresh) pool=wide; first=0; ((target == 900)) || { echo "The matched wide fit is fixed at 900" >&2; exit 2; } ;;
    long)
        pool=long; first=0; stride=1800
        ((target == 13500)) || { echo "The long emphasis run is fixed at 13500 updates" >&2; exit 2; }
        root=$nas/f5tts/emphasis_runs_long_20261204
        bundle=$root/bundle
        trainer=$code/experiments/emphasis_dpo/train_dpo_markers_long.py
        extra=(--slot-draw all --pairs-per-step 20 --monitor-times 0.02,0.05,0.1,0.2,0.5,0.8 --val-max 4 --min-free-gb 15)
        ;;
    *) echo "Use continue, fresh or long" >&2; exit 2 ;;
esac
run=$root/runs/$name
mkdir -p "$run" "$root/tmp" "$root/cache"
exec 9>"$run/.submit.lock"
flock -n 9 || { echo "Another job owns this run folder" >&2; exit 1; }
identity=$run/.pool
if [[ -f $identity ]]; then
    [[ $(<"$identity") == "$pool" ]] || { echo "This folder belongs to a different pool" >&2; exit 1; }
else
    [[ ! -e $run/state.pt && ! -e $run/log.jsonl ]] || { echo "Unidentified existing training output" >&2; exit 1; }
    echo "$pool" > "$identity.tmp"
    mv "$identity.tmp" "$identity"
fi
if [[ -f $run/STOP ]]; then
    echo "The author has stopped this run. Review its STOP file before resubmission."
    exit 0
fi
if [[ $mode == continue && ! -e $run/state.pt ]]; then
    [[ -s $root/original/state.pt && -s $root/original/log.jsonl ]] || { echo "Missing original step-900 state or its log" >&2; exit 1; }
    if [[ -e $run/log.jsonl ]] && ! cmp -s "$root/original/log.jsonl" "$run/log.jsonl"; then
        echo "Continuation log already advanced but restart state is missing" >&2
        exit 1
    fi
    cp "$root/original/state.pt" "$run/state.importing"
    cp "$root/original/log.jsonl" "$run/log.importing"
    mv "$run/log.importing" "$run/log.jsonl"
    mv "$run/state.importing" "$run/state.pt"
fi
resume=()
if [[ -s $run/state.pt ]]; then
    [[ -s $run/log.jsonl ]] || { echo "Missing log beside the restart state" >&2; exit 1; }
    resume=(--resume)
elif [[ ( $mode == fresh || $mode == long ) && -f $run/log.jsonl && ! -e $run/state.pt ]]; then
    # A preemption before the first durable state restarts the same seeded initialisation.
    if [[ -e $run/model_300.pt ]] || grep -Eq '"event": "(saved|resumed)"|"step": [1-9][0-9]{2,}' "$run/log.jsonl"; then
        echo "Training log reaches a durable update but state is missing" >&2; exit 1
    fi
    mv "$run/log.jsonl" "$run/before_first_state.${SLURM_JOB_ID:?}.jsonl"
elif [[ -e $run/state.pt || -e $run/log.jsonl ]]; then
    echo "Incomplete state or log before the first durable update; inspect this run folder" >&2
    exit 1
fi

export TMPDIR="$root/tmp/${SLURM_JOB_ID:?}"
mkdir -p "$TMPDIR"
unset TRANSFORMERS_CACHE HUGGINGFACE_HUB_CACHE
export EMPHASIS_ESD=/data/chi-gpu1/ge96xah/data/ESD
export HF_HOME="$nas/hf_cache" HF_HUB_CACHE="$nas/hf_cache/hub" HF_XET_CACHE="$nas/hf_cache/xet"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH="$code/F5-TTS/src"
export PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.8,max_split_size_mb:128
export XDG_CACHE_HOME="$root/cache" MPLCONFIGDIR="$root/cache/matplotlib" CUDA_CACHE_PATH="$root/cache/cuda"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
saves=()
for ((step=first+stride; step<target; step+=stride)); do saves+=("$step"); done
saves+=("$target")
save_list=$(IFS=,; echo "${saves[*]}")
args=(--bundle "$bundle" --pool "$pool" --run "$run" --steps "$target" --save "$save_list" --state-every 100 "${extra[@]}" "${resume[@]}")
date --iso-8601=seconds
nvidia-smi --query-gpu=name,memory.total --format=csv
CUDA_VISIBLE_DEVICES=-1 "$python" -B "$trainer" "${args[@]}" --check
"$python" -B "$trainer" "${args[@]}"
date --iso-8601=seconds
