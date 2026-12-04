#!/usr/bin/env bash
#SBATCH --job-name=emphasis_setup
#SBATCH --time=02:00:00
#SBATCH --partition=students
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --chdir=/data/chi-gpu1/ge96xah/f5tts
#SBATCH --output=/nas/student/DavidFrank/f5tts/logs/%x_%j.out
set -euo pipefail
umask 022
[[ $# == 2 ]] || { echo "Usage: emphasis_score_setup.sh ARCHIVE SHA256" >&2; exit 2; }
nas=/nas/student/DavidFrank
code=/data/chi-gpu1/ge96xah/f5tts/thesis
python=$nas/envs/f5bw/bin/python
config=$nas/f5tts/emphasis_measurement_inputs/config_parent.json
work=$nas/f5tts/emphasis_measurements_20261204/runtime/${SLURM_JOB_ID:?submit with sbatch}
mkdir -p "$work/tmp" "$work/cache" "$work/matplotlib" "$work/numba"
export CUDA_VISIBLE_DEVICES=-1 TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache" MPLCONFIGDIR="$work/matplotlib" NUMBA_CACHE_DIR="$work/numba"
export HF_HOME="$nas/hf_cache" HF_HUB_CACHE="$nas/hf_cache/hub" HF_XET_CACHE="$nas/hf_cache/xet"
unset TRANSFORMERS_CACHE HUGGINGFACE_HUB_CACHE
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_DISABLE_TELEMETRY=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
"$python" -B "$code/experiments/emphasis_scoring/install_score_inputs.py" --nas "$nas" --archive "$1" --sha256 "$2"
revision=e8727524f962ee844a7319d92be39ac1bd25655a
snapshot="$HF_HUB_CACHE/models--openai--whisper-small.en/snapshots/$revision"
if [[ ! -d "$snapshot" ]]; then
    download_log="$work/whisper_small_download.log"
    if HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 "$python" -B - "$config" "$revision" >"$download_log" 2>&1 <<'PY'
import csv,json,sys
from huggingface_hub import snapshot_download
with open(json.load(open(sys.argv[1]))["assets_csv"],newline="",encoding="utf-8-sig") as src:
    names=[r["file"] for r in csv.DictReader(src) if r["group"]=="shared_detector_alignment"]
if not names:raise SystemExit("Missing Whisper-small.en file inventory")
snapshot_download("openai/whisper-small.en",revision=sys.argv[2],allow_patterns=names)
PY
    then
        echo "Downloaded pinned whisper-small.en. $download_log"
    else
        echo "MISSING whisper-small.en. Detector and word checks will report their status. $download_log"; cat "$download_log"
    fi
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ready=()
missing=()
for stage in detector whisper wavlm audiojev acoustics words; do
    report="$work/assets_$stage.log"
    if bash "$code/cluster/emphasis_score.sh" "$config" assets "$stage" >"$report" 2>&1; then
        echo "READY $stage  $report"; ready+=("$stage")
    else
        echo "MISSING $stage  $report"; cat "$report"; missing+=("$stage")
    fi
done
echo "ready: ${ready[*]:-none}; not ready: ${missing[*]:-none}"
exit 0
