#!/usr/bin/env bash
#SBATCH --job-name=emphasis_measure
#SBATCH --time=10:00:00
#SBATCH --partition=students
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --chdir=/data/chi-gpu1/ge96xah/f5tts
#SBATCH --output=/nas/student/DavidFrank/f5tts/logs/%x_%j.out
set -euo pipefail
umask 022
nas=/nas/student/DavidFrank
code=/data/chi-gpu1/ge96xah/f5tts/thesis
config=${1:?measurement JSON required}
stage=${2:?stage required}
[[ -s "$config" ]] || { echo "Missing config: $config" >&2; exit 2; }
scratch=$nas/f5tts/emphasis_measurements_20261204/runtime/${SLURM_JOB_ID:?submit with sbatch}
export TMPDIR="$scratch/tmp" XDG_CACHE_HOME="$scratch/cache" MPLCONFIGDIR="$scratch/matplotlib" NUMBA_CACHE_DIR="$scratch/numba" CUDA_CACHE_PATH="$scratch/cuda" TORCH_HOME="$scratch/torch"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR" "$CUDA_CACHE_PATH" "$TORCH_HOME"
unset TRANSFORMERS_CACHE HUGGINGFACE_HUB_CACHE
export HF_HOME="$nas/hf_cache" HF_HUB_CACHE="$nas/hf_cache/hub" HF_XET_CACHE="$nas/hf_cache/xet"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH="$code/F5-TTS/src"
folder="$code/experiments/emphasis_scoring"
case "$stage" in
 assets)
   [[ $# == 3 ]] || { echo "CONFIG assets INSTRUMENT" >&2; exit 2; }
   instrument=$3; export CUDA_VISIBLE_DEVICES=-1
   program="$folder/check_environment.py"; args=(--config "$config" --instrument "$instrument") ;;
 check|render)
   [[ $# == 2 ]] || exit 2
   instrument=render; program="$folder/render_export.py"; args=(--config "$config")
   if [[ "$stage" == check ]]; then export CUDA_VISIBLE_DEVICES=-1; args+=(--check); fi ;;
 export-pack)
   [[ $# == 2 ]] || exit 2
   instrument=words; export CUDA_VISIBLE_DEVICES=-1
   program="$folder/export_words.py"; args=(--config "$config" --pack) ;;
 pack-return)
   [[ $# == 2 ]] || exit 2
   instrument=replay; export CUDA_VISIBLE_DEVICES=-1
   program="$folder/pack_return.py"; args=(--config "$config") ;;
 replay)
   [[ $# == 2 ]] || exit 2
   instrument=replay; export CUDA_VISIBLE_DEVICES=-1
   program="$folder/pool_scores.py"; args=(--config "$config" --stage replay) ;;
 *)
   [[ $# == 3 || $# == 5 ]] || { echo "CONFIG INSTRUMENT wide|long|export [SHARD COUNT]" >&2; exit 2; }
   instrument=$stage; program="$folder/pool_scores.py"
   if [[ $stage == words && $3 == export ]]; then
     [[ $# == 3 ]] || exit 2
     program="$folder/export_words.py"; args=(--config "$config")
   else
     args=(--config "$config" --stage "$stage" --pool "$3" --shard "${4:-1}" --shards "${5:-1}")
   fi ;;
esac
case "$instrument" in
  detector|whisper|wavlm|replay|render) environment=f5bw ;;
  words|acoustics) environment=jev; export CUDA_VISIBLE_DEVICES=-1 ;;
  audiojev) environment=jev ;;
  *) echo "Unknown instrument" >&2; exit 2 ;;
esac
python="$nas/envs/$environment/bin/python"
[[ -x "$python" ]] || { echo "Missing $environment" >&2; exit 2; }
# A packaged model may import a dependency only when it reads its first recording.
# Recheck the instrument in its own wide job before it can load a model or score a clip.
if [[ "$program" == "$folder/pool_scores.py" && "${3:-}" == wide ]]; then
    CUDA_VISIBLE_DEVICES=-1 "$python" -B "$folder/check_environment.py" --config "$config" --instrument "$instrument"
fi
exec "$python" -B "$program" "${args[@]}"
